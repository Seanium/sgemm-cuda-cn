在 [Part 7（Kernel 7）](../k7-bank-conflicts/) 中，线性化重排 `Bs` 虽然将读取侧 Bank Conflict 压至 0-way，却因彻底破坏单线程连续性而丧失全部 `LDS.128` 与 `STS.128`，性能反降 11.1%。沿经典矩阵转置的思路，能否保留行主序布局、仅在 `Bs` 每行末尾追加无用填充列（Extra-Col Padding）来错开 32-Bank 映射，同时保住 128-bit 向量化访存？**Kernel 8**（`8_kernel_bank_extra_col.cuh`）在 NVIDIA RTX A6000（Ampere GA102, $4096 \times 4096$ FP32）上给出了同样否定的工程答案：实测吞吐量 **16,459.2 GFLOP/s**（70.8% cuBLAS），虽比 Kernel 7 略高 245.8 GFLOP/s，仍比基线 Kernel 6 落后 **9.7%**。

| Kernel | A6000 吞吐量（GFLOP/s） | 相对 cuBLAS | 相对 Kernel 6 | `Bs` 布局与核心变动 |
| :--- | :---: | :---: | :---: | :--- |
| [Kernel 5: 2D Blocktiling](../k5-2d-blocktiling/) | `15,971.7` | 68.7% | -12.4% | 标量 32-bit 访存，8×8 寄存器外积 |
| **[Kernel 6: Vectorized Mem Access](../k6-vectorize/)** | **`18,237.3`** | **78.4%** | **基线（0%）** | `As` 转置 + `float4` 128-bit 访存，行宽 `BN = 128` |
| [Kernel 7: Avoid Bank Conflicts (Linearize)](../k7-bank-conflicts/) | `16,213.4` | 69.7% | -11.1% | `Bs` 线性重排为 `[8][8][16]`，读端 0 冲突但退回标量 |
| **Kernel 8: Avoid Bank Conflicts (Offset)** | **`16,459.2`** | **70.8%** | **-9.7%** | `Bs` 行尾填充 `extraCols = 5`，行宽变为 `133` |
| Kernel 0: cuBLAS (FP32) | `23,249.6` | 100.0% | +27.5% | NVIDIA 汇编级全精度 FP32 参考基线 |

<div class="intuition-box">

<div class="box-label">核心微架构结论</div>

Kernel 8 的 `extraCols = 5` 同时踩中了三重物理约束：**第一**，内层循环的 `dotIdx * 133` 对同一 Warp 全部 32 个线程是相同常数，对同行步长为 8 的读冲突消除效果严格为零；**第二**，行宽 `133` 不是 4 的倍数，直接击碎 16 字节对齐，将写端无冲突的 `1 × STS.128` 劣化为 `4 × STS`（**4-way 写冲突**），并使读端 8 步循环中有 6 步退化为 `LDS.64` 或标量 `LDS`（且冲突恶化至 **4-way**）；**第三**，算术强度完全不变，但每 K-Tile 的 SMEM 访存指令数从 37 条膨胀至 **68 条**（+83.8%），持续挤压 MIO 队列与 `FFMA` 发射带宽。

</div>

---

## 1. 数论第一性原理：奇偶对齐互斥定理与交互模拟

在审阅 Kernel 8 源码之前，先从 32-Bank 模映射与 128-bit 地址对齐两条硬件铁律出发，定量证明朴素列填充为何在整数域中存在不可调和的刚性矛盾。

<div class="formula-card">

<div class="box-label">定理 · 奇偶对齐互斥定理（Extra-Col Padding vs 128-bit Alignment）</div>

设二维共享内存数组每行逻辑宽为 `Stride`（单位：`float`），末尾追加 `Pad` 个填充元素，有效行跨度为 $S_{\text{eff}} = \text{Stride} + \text{Pad}$。

1. **跨行 32 路无冲突条件**：若同一 Warp 的 32 个线程（$\text{lane} \in \{0, \dots, 31\}$）按步长 $S_{\text{eff}}$ 跨行读取同列元素，地址为 $a_0 + \text{lane} \cdot S_{\text{eff}}$，由同余方程 $\text{lane}_1 \cdot S_{\text{eff}} \equiv \text{lane}_2 \cdot S_{\text{eff}} \pmod{32}$ 可得冲突路数为 $\gcd(S_{\text{eff}}, 32)$。达到 1-way 零冲突的充要条件为：
   $$\gcd(S_{\text{eff}}, 32) = 1 \iff 2 \nmid S_{\text{eff}} \quad\text{（}S_{\text{eff}}\text{ 必须为奇数）}$$
2. **全行 128-bit 向量化对齐条件**：`LDS.128` / `STS.128` 要求目标字节地址为 16 字节（即 4 个 `float`）的整数倍。要求任意行 $r \ge 0$ 的行首地址 $4 \cdot r \cdot S_{\text{eff}}$ 均满足 16 字节对齐，充要条件为：
   $$16 \mid 4 S_{\text{eff}} \iff 4 \mid S_{\text{eff}} \quad\text{（}S_{\text{eff}} \equiv 0 \pmod 4\text{）}$$
3. **互斥证明**：若满足条件 2（$4 \mid S_{\text{eff}}$），则 $4 \mid \gcd(S_{\text{eff}}, 32)$，于是跨行冲突路数必满足：
   $$\text{way}(S_{\text{eff}}) = \gcd(S_{\text{eff}}, 32) \ge 4$$
   反之，若满足条件 1（$S_{\text{eff}}$ 为奇数），则 $S_{\text{eff}} \bmod 4 \in \{1, 3\}$，**所有非 4 倍数行均丧失 16 字节对齐**，无法对任意行发射 `LDS.128` / `STS.128`。

**推论**：单纯增加固定标量列填充，**不可能**同时满足「全 32 行跨行 0 冲突」与「全行 128-bit 向量化对齐」。

</div>

### 交互实验：动手验证 32-Bank 冲突与 `float4` 对齐的互斥边界

使用下方 32-Bank 模拟器调节 **矩阵列宽 Stride**（16–128）与 **Extra-Col Padding**（`+0` 到 `+4`），实时观察冲突路数与 128-bit 对齐指标的联动变化：

<div data-widget="sgemm-bank-sim"></div>

建议依次验证以下四组参数组合：

1. **基线（Stride = `32` 或 `128`，Padding = `+0`）**：有效行跨度满足 `eff % 4 == 0`（`4-float 对齐 ✓`），但 $\gcd(128, 32) = 32$，跨行 32 路访问全部折叠到 Bank 0（**32-way 冲突**，仅命中 `1 / 32` 个 Bank）。
2. **奇数填充（Stride = `128`，Padding = `+1` 或 `+3`）**：有效跨度变为 `129` 或 `131`，与 32 互质（$\gcd = 1$），冲突立刻清零至 **1-way（32 / 32 Bank 全命中）**——但右侧对齐指标立刻翻红：**破坏 `float4` 对齐 ✗**。注：Kernel 8 的 `extraCols = 5`（有效跨度 `133`）与 `+1` 在模 4 与模 32 下同余等价（$133 \equiv 1 \pmod 4$ 且 $\gcd(133, 32) = 1$），同样落入破坏对齐的区间。
3. **偶非 4 倍数填充（Stride = `128`，Padding = `+2`）**：有效跨度 `130` 既破坏 `float4` 对齐（$130 \bmod 4 = 2$，仅剩 8B 对齐），又保留 $\gcd(130, 32) = 2$ 的 **2-way 冲突**（命中 `16 / 32` 个 Bank），两头落空。
4. **4 倍数填充（Stride = `128`，Padding = `+4`）**：有效跨度 `132` 维持 **`4-float 对齐 ✓`**，全 32 行跨行仍有 $\gcd(132, 32) = 4$ 的 **4-way 冲突**（命中 `8 / 32` 个 Bank）——但对于只需错开偶奇两路的 `As` 转置写冲突，这恰好是精确的零冲突解（详见第 5 节推导）。

---

## 2. Kernel 8 完整源码与 `runner.cu` 启动几何核查

下面给出上游 `upstream/src/kernels/8_kernel_bank_extra_col.cuh` 的完整 103 行代码。相较于 [Kernel 6](../k6-vectorize/)，本内核仅在 3 处围绕 `Bs` 引入了 `extraCols = 5`：**声明数组（第 25–26 行）**、**写入 `Bs`（第 56–60 行）** 与 **读取 `Bs`（第 73–75 行）**，`As` 转置加载与 `C` 的向量化写回逻辑完全不变。

```cpp
#pragma once

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#define CEIL_DIV(M, N) (((M) + (N)-1) / (N))

template <const int BM, const int BN, const int BK, const int TM, const int TN>
__global__ void sgemmResolveBankExtraCol(int M, int N, int K, float alpha,
                                         float *A, float *B, float beta,
                                         float *C) {
  const uint cRow = blockIdx.y;
  const uint cCol = blockIdx.x;

  // BN/TN are the number of threads to span a column
  const int threadCol = threadIdx.x % (BN / TN);
  const int threadRow = threadIdx.x / (BN / TN);

  // allocate space for the current blocktile in smem
  __shared__ float As[BM * BK];
  const int extraCols = 5;
  __shared__ float Bs[BK * (BN + extraCols)];

  // Move blocktile to beginning of A's row and B's column
  A += cRow * BM * K;
  B += cCol * BN;
  C += cRow * BM * N + cCol * BN;

  // calculating the indices that this thread will load into SMEM
  // we'll load 128bit / 32bit = 4 elements per thread at each step
  const uint innerRowA = threadIdx.x / (BK / 4);
  const uint innerColA = threadIdx.x % (BK / 4);
  const uint innerRowB = threadIdx.x / (BN / 4);
  const uint innerColB = threadIdx.x % (BN / 4);

  // allocate thread-local cache for results in registerfile
  float threadResults[TM * TN] = {0.0};
  float regM[TM] = {0.0};
  float regN[TN] = {0.0};

  // outer-most loop over block tiles
  for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {
    // populate the SMEM caches
    // transpose A while loading it
    float4 tmp =
        reinterpret_cast<float4 *>(&A[innerRowA * K + innerColA * 4])[0];
    As[(innerColA * 4 + 0) * BM + innerRowA] = tmp.x;
    As[(innerColA * 4 + 1) * BM + innerRowA] = tmp.y;
    As[(innerColA * 4 + 2) * BM + innerRowA] = tmp.z;
    As[(innerColA * 4 + 3) * BM + innerRowA] = tmp.w;

    tmp = reinterpret_cast<float4 *>(&B[innerRowB * N + innerColB * 4])[0];
    Bs[innerRowB * (BN + extraCols) + innerColB * 4 + 0] = tmp.x;
    Bs[innerRowB * (BN + extraCols) + innerColB * 4 + 1] = tmp.y;
    Bs[innerRowB * (BN + extraCols) + innerColB * 4 + 2] = tmp.z;
    Bs[innerRowB * (BN + extraCols) + innerColB * 4 + 3] = tmp.w;
    __syncthreads();

    // advance blocktile
    A += BK;     // move BK columns to right
    B += BK * N; // move BK rows down

    // calculate per-thread results
    for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
      // block into registers
      for (uint i = 0; i < TM; ++i) {
        regM[i] = As[dotIdx * BM + threadRow * TM + i];
      }
      for (uint i = 0; i < TN; ++i) {
        regN[i] = Bs[dotIdx * (BN + extraCols) + threadCol * TN + i];
      }
      for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
        for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {
          threadResults[resIdxM * TN + resIdxN] +=
              regM[resIdxM] * regN[resIdxN];
        }
      }
    }
    __syncthreads();
  }

  // write out the results
  for (uint resIdxM = 0; resIdxM < TM; resIdxM += 1) {
    for (uint resIdxN = 0; resIdxN < TN; resIdxN += 4) {
      // load C vector into registers
      float4 tmp = reinterpret_cast<float4 *>(
          &C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN])[0];
      // perform GEMM update in reg
      tmp.x = alpha * threadResults[resIdxM * TN + resIdxN] + beta * tmp.x;
      tmp.y = alpha * threadResults[resIdxM * TN + resIdxN + 1] + beta * tmp.y;
      tmp.z = alpha * threadResults[resIdxM * TN + resIdxN + 2] + beta * tmp.z;
      tmp.w = alpha * threadResults[resIdxM * TN + resIdxN + 3] + beta * tmp.w;
      // write back
      reinterpret_cast<float4 *>(
          &C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN])[0] =
          tmp;
    }
  }
}
```

### 启动配置与共享内存占用核查（`upstream/src/runner.cu` 第 265–287 行）

在大矩阵基准路径（$M \ge 128, N \ge 128$）下，`runSgemmResolveBankExtraCol` 沿用与 Kernel 6/7 完全一致的模板参数与线程网格：

$$BM = 128, \quad BN = 128, \quad BK = 8, \quad TM = 8, \quad TN = 8, \quad \text{blockDim.x} = \frac{128 \times 128}{8 \times 8} = 256\text{（8 Warps）}$$

- **静态共享内存开销**：`As` 占 $128 \times 8 \times 4 = 4{,}096\text{ B}$，`Bs` 占 $8 \times (128 + 5) \times 4 = 4{,}256\text{ B}$，单 Block 合计 **$8{,}352\text{ B} \approx 8.16\text{ KB}$**（仅比 Kernel 6 多 160 B / +1.95%）。在 GA102 每 SM 100 KB 共享内存上限下，这 160 字节绝不会拉低 SM Occupancy（瓶颈在寄存器而非 SMEM 容量）。
- **小矩阵回退分支核查**：当 $M < 128$ 或 $N < 128$ 时，`runner.cu` 回退启动 `BM = 64, BN = 64`（`blockDim = 64` 线程）。与 Kernel 7 不同，Kernel 8 没有硬编码 `16` 或 `8`，但仍继承了 Kernel 6 的单次搬运缺陷：64 线程每轮仅加载 $64 \times 4 = 256$ 个 `float`，遗漏了 `As`、`Bs`（各 512 个 `float`）的后半部分。基准集 $\{128, \dots, 4096\}$ 全部走大矩阵分支，因此未触发该缺陷。

---

## 3. `extraCols = 5` 的三重微架构陷阱（全链路数学剖析）

将线程编号写为 Warp 号 $w \in [0, 7]$ 与 Lane 号 $l \in [0, 31]$ 的标准分解 $\text{threadIdx.x} = 32w + l$，对应到 Kernel 8 中涉及 `Bs` 的四个关键坐标为：

$$\text{innerRowB} = \left\lfloor \frac{32w + l}{32} \right\rfloor = w, \qquad \text{innerColB} = (32w + l) \bmod 32 = l$$

$$\text{threadRow} = \left\lfloor \frac{32w + l}{16} \right\rfloor = 2w + \left\lfloor \frac{l}{16} \right\rfloor, \qquad \text{threadCol} = (32w + l) \bmod 16 = l \bmod 16$$

将上述坐标逐一代入 `Bs` 的读取端与写入端，即可精准定位 `extraCols = 5` 触发的三重微架构陷阱。

### 3.1 陷阱一：全 Warp 公共常数无法消除行内读冲突

考察内层循环第 74 行的 `Bs` 读取地址及其模 32 映射（$BN + \text{extraCols} = 133$，$TN = 8$）：

$$\text{idx}_{\text{read}}(\text{dotIdx}, l, i) = \text{dotIdx} \cdot 133 + (l \bmod 16) \cdot 8 + i$$

$$\text{bank}_{\text{read}}(\text{dotIdx}, l, i) = \bigl(\underbrace{\text{dotIdx} \cdot 133}_{\text{Warp Uniform 常数 } C} + (l \bmod 16) \cdot 8 + i\bigr) \bmod 32$$

在执行内层循环的任意第 `dotIdx` 步时，同一 Warp 的全部 32 个线程访问的是 `Bs` 的**同一行**，因此 $\text{dotIdx} \cdot 133$ 对所有 32 个 Lane 而言是完全相同的常数 $C$（进一步化简，$133 = 4 \times 32 + 5 \implies C \equiv 5 \cdot \text{dotIdx} \pmod{32}$）。

比较同一 Warp 内任意满足 `threadCol` 相差 4 的两个线程 $k$ 与 $k + 4$（$k \in \{0, 1, 2, 3, 8, 9, 10, 11\}$）：

$$\bigl(C + 8(k + 4) + i\bigr) - \bigl(C + 8k + i\bigr) = 32 \equiv 0 \pmod{32}$$

公因子 $C$ 在作差时精确抵消！把全部 32 个线程的 Bank 编号统一循环右移 $5 \cdot \text{dotIdx}$ 位，只是把碰撞点从 Bank `{0, 1, 2, 3}` 整体搬到了 Bank `{(5·dotIdx) % 32, ...}`，**线程间的 Bank 碰撞拓扑丝毫未变**。

> **核心结论**：行尾 Padding 仅改变**行与行之间**（跨行）的相对 Bank 偏移，对**同一行内**（同 `dotIdx`）由步长 `TN = 8` 造成的 Bank Conflict 消除效果严格为零。

### 3.2 陷阱二：133 击碎 16B 对齐——写端 4-way 冲突与读端三态退化

由于 $133 = 4 \times 33 + 1 \equiv 1 \pmod 4$，行宽不再是 4 的倍数，128-bit 向量化访存所需要的 16 字节对齐条件在读写两端同时崩塌。

#### 写端退化（第 56–60 行）：0-way `STS.128` $\to$ 四条 4-way 标量 `STS`

对于 Warp $w$（`innerRowB = w`），每行起始偏移 $133w \bmod 4 = w \bmod 4$：在 8 个 Warp 中，有 6 个 Warp（$w \in \{1, 2, 3, 5, 6, 7\}$）的行首地址**非 16 字节对齐**，无法通过 `reinterpret_cast<float4*>` 发射 `STS.128`。代码被迫将其手写拆解为 4 条 32-bit 标量 `STS`：

$$\text{idx}_{\text{store}}(w, l, j) = 133w + 4l + j, \qquad j \in \{0, 1, 2, 3\}$$

对 32 取模（利用 $133 \equiv 5 \pmod{32}$）：

$$\text{bank}_{\text{store}}(w, l, j) = (5w + 4l + j) \bmod 32$$

在固定 Warp $w$ 和分量 $j$ 的单条标量 `STS` 指令中，$5w + j$ 为全 Warp 常数，32 个线程以固定步长 $s = 4$ 写入 32 个互异地址。由数论冲突公式：

$$\text{冲突路数} = \gcd(4, 32) = \mathbf{4\text{-way}}, \qquad \text{命中独立 Bank 数} = \frac{32}{4} = \mathbf{8 / 32}$$

具体地，对任意 $r \in [0, 7]$，四个相隔 8 的线程 $l \in \{r,\; r+8,\; r+16,\; r+24\}$ 满足 $4(r + 8t) = 4r + 32t \equiv 4r \pmod{32}$，写入互异地址（间距 32 floats = 128 B）却精准撞进同一个 Bank！Kernel 6 中 0 冲突、满载 128 B/cycle 的 **`1 × STS.128`**，被劣化成了 **4 条各带 4-way 冲突、有效带宽仅 32 B/cycle 的标量 `STS`**。

#### 读端三态退化（第 73–75 行）：循环展开后的周期性对齐崩塌

由于外层 `for (uint dotIdx = 0; dotIdx < 8; ++dotIdx)` 循环界是编译期常量 `BK = 8`，NVCC 将其完全展开，并逐次检查每步 `dotIdx` 的行首对齐属性。因 `threadCol * 8` 恒为 8 的倍数（满足 16B 对齐），每步读取的最终字节对齐完全由 `dotIdx * 133` 对 4 取模决定：

$$(\text{dotIdx} \cdot 133 + \text{threadCol} \cdot 8) \bmod 4 = \text{dotIdx} \bmod 4$$

展开后的 8 个 `dotIdx` 步自动分裂为三种截然不同的指令形态与硬件子事务（Wavefront Phase）行为：

| `dotIdx` 取值 | 行首对齐（$\bmod 4$） | 编译器生成指令（每步） | 单条指令硬件分相 | 活跃 Bank 数 / 相 | 冲突路数 | 有效带宽 / 相 | 每步 Bank 周期数 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0, 4`**（2 步） | `0`（16B 对齐） | **`2 × LDS.128`** | 4 相 × 8 线程（Quarter-Warp） | `16 / 32` | **2-way** | 64 B/cycle | `2 × 4 × 2 = 16` |
| **`2, 6`**（2 步） | `2`（仅 8B 对齐） | **`4 × LDS.64`** | 2 相 × 16 线程（Half-Warp） | **`8 / 32`** | **4-way** | 32 B/cycle | `4 × 2 × 4 = 32` |
| **`1, 3, 5, 7`**（4 步） | `1, 3`（仅 4B 对齐） | **`8 × LDS`**（32-bit） | 1 相 × 32 线程（半 Warp 广播合并） | **`4 / 32`** | **4-way** | 16 B/cycle | `8 × 1 × 4 = 32` |

<div class="formula-card">

<div class="box-label">关键推导 · 为何退化为 `LDS.64` 后冲突反而从 2-way 恶化至 4-way？</div>

1. **在 `LDS.128`（`dotIdx = 0, 4`）中**：单条指令全 Warp 请求 $32 \times 16 = 512\text{ B}$，硬件将其拆为 4 个 **8 线程 Quarter-Warp 相**（Lanes `0..7`、`8..15`、`16..23`、`24..31`）。在 Phase 0（Lanes `0..7`）内，每个线程取 4 个连续 Bank，仅存在 `(0, 4)`、`(1, 5)`、`(2, 6)`、`(3, 7)` 四对 **2-way 碰撞**，激活 $4 \times 4 = 16$ 个 Bank。
2. **在 `LDS.64`（`dotIdx = 2, 6`）中**：单条指令全 Warp 请求 $32 \times 8 = 256\text{ B}$，硬件拆为 2 个 **16 线程 Half-Warp 相**（Lanes `0..15` 与 `16..31`）。在 Phase 0 内，**全部 16 个互异 `threadCol = 0..15` 同时进入 Crossbar 仲裁**！以 `dotIdx = 2`（基址 $266 \equiv 10 \pmod{32}$）、加载 `i = 0, 1` 为例：
   - `threadCol = 0, 4, 8, 12` 均命中 Bank `{10, 11}`；
   - `threadCol = 1, 5, 9, 13` 均命中 Bank `{18, 19}`；
   - `threadCol = 2, 6, 10, 14` 均命中 Bank `{26, 27}`；
   - `threadCol = 3, 7, 11, 15` 均命中 Bank `{2, 3}`。
   16 个互异 64-bit 地址全部挤进仅 **8 个 Bank**，形成 **4-way Bank Conflict**（每相耗时 4 周期，单条 `LDS.64` 耗时 8 周期，4 条合计 32 周期）。
3. **在标量 `LDS`（`dotIdx = 1, 3, 5, 7`）中**：单相 32 线程里后半 Warp（Lanes `16..31`）与前半 Warp（Lanes `0..15`）访问相同地址触发硬件广播，剩余 16 个步长为 8 的互异地址仅命中 $32 / \gcd(8, 32) = \mathbf{4}$ 个 Bank，每 Bank 碰撞 $16 / 4 = \mathbf{4}$ 次（**4-way 冲突**）。

将 8 步循环汇总，每个 K-Tile 内 `Bs` 读取指令总数高达：
$$N_{\text{LDS}}(B_s) = 2 \times 2 + 2 \times 4 + 4 \times 8 = 4 + 8 + 32 = \mathbf{44\text{ 条（平均 }5.5\text{ 条/步）}}$$
总 Bank 周期数从 Kernel 6 的 $8 \times 16 = 128$ 周期暴涨至 $2 \times 16 + 2 \times 32 + 4 \times 32 = \mathbf{224}$ **周期（+75%）**！

</div>

### 3.3 陷阱三：`scripts/bank_calc.py` 的跨行建模错配与源码勘误

为什么作者会尝试 `extraCols` 填充？答案保留在上游仓库的离线模拟脚本 `upstream/scripts/bank_calc.py` 中：该脚本验证的并不是 Kernel 8 的**同行跨步访问**，而是**跨 16 行的多行访问模型**。

{% details 完整源码与勘误剖析：`upstream/scripts/bank_calc.py`（33 行） %}

```python
banks_naive = lambda r, c: (r * 32 + c) % 32
banks_one_extra = lambda r, c: (r * 33 + c) % 32

ITEMS_PER_WARP = 8


def printBankConflicts(bank_fun):
    for c in range(1):
        banks = []
        for i in range(32):
            row = (i * ITEMS_PER_WARP) // 16 
            col = (i * ITEMS_PER_WARP + c) % 16
            banks.append((i, row, col, bank_fun(row, col)))
        print("Step", c, "\n", "\n".join(["(" + ",".join(str(x) for x in i) + ")" for i in banks]))
        d = {k: 0 for k in range(32)}
        for i in banks:
            d[i[-1]] += 1

        count = 0
        for key, val in d.items():
            if val > 0:
                count += 1

        print(
            f"Bank conflicts (Step {c}): {sorted(d.items(), key=lambda item: item[1], reverse=True)[0][1]}, banks accessed: {count}/32\n"
        )


print("---NAIVE---")
printBankConflicts(banks_naive, 32)

print("\n---EXTRA COL---")
printBankConflicts(banks_one_extra, 33)
```

**1. 脚本所建模型的精确数学含义（跨行访存）**

对 Warp 内 32 个线程 $i \in [0, 31]$，脚本第 11–12 行构造的二维坐标为：

$$\text{row}(i) = \left\lfloor \frac{8i}{16} \right\rfloor = \left\lfloor \frac{i}{2} \right\rfloor \in [0, 15], \qquad \text{col}(i) = (8i) \bmod 16 = \begin{cases} 0, & i \text{ 为偶数} \\ 8, & i \text{ 为奇数} \end{cases}$$

32 个线程跨越了 **16 个不同的行**（每行 2 个线程，分别在列 0 与列 8）：
- **`banks_naive`（行宽 32）**：$(32r + c) \bmod 32 = c \bmod 32$。16 个偶数线程全部落入 Bank `0`，16 个奇数线程全部落入 Bank `8` $\implies$ **16-way 冲突**，仅命中 **`2 / 32`** 个 Bank。
- **`banks_one_extra`（行宽 33，`+1` Padding）**：$(33r + c) \bmod 32 = (r + c) \bmod 32$。16 个偶数线程均匀铺开在 Bank `0..15`，16 个奇数线程铺开在 Bank `8..23`；仅交集 Bank `8..15` 重叠 2 次 $\implies$ 冲突骤降至 **2-way**，活跃 Bank 数从 `2 / 32` 跃升至 **`24 / 32`**。

**2. 建模前提错配**

脚本得出 `+1` Padding 有效的核心前提是 **`row` 随线程号 `i` 变化**。但在 Kernel 8 的实际内层循环里，`row = dotIdx` 对全 Warp 恒定不变，变化的是列号 `threadCol * 8`。把跨行模型下的优化策略套用到同行访问上，自然无法消除冲突。

**3. 上游草稿脚本的一处实参笔误**

注意第 7 行定义为单参数函数 `def printBankConflicts(bank_fun):`，而第 30、33 行调用时传入了两个实参 `printBankConflicts(banks_naive, 32)` 与 `printBankConflicts(banks_one_extra, 33)`，直接运行会触发 `TypeError`。删去多余的第二个参数即可正常运行并复现上述 `16-way (2/32)` $\to$ `2-way (24/32)` 统计结果。

{% enddetails %}

---

## 4. 算术强度、MIO 指令账本与 K6 / K7 / K8 全景对照

与 Kernel 6、Kernel 7 相同，Kernel 8 没有改变任何分块尺寸（$BM = BN = 128, BK = 8, TM = TN = 8$），两级算术强度保持完全恒定：

$$\text{AI}_{\text{GMEM}} = \frac{2 \cdot BM \cdot BN \cdot BK}{4 \cdot (BM \cdot BK + BK \cdot BN)} = \frac{BM \cdot BN}{2(BM + BN)} = 32.0\text{ FLOP/B}$$

$$\text{AI}_{\text{SMEM}} = \frac{2 \cdot TM \cdot TN}{4 \cdot (TM + TN)} = \frac{TM \cdot TN}{2(TM + TN)} = 2.0\text{ FLOP/B}$$

真正拉开三个内核实测吞吐量差距的，是**每个 K-Tile（每线程 512 次 `FFMA`）内的 MIO 访存指令总数**、**`FFMA : LDS` 发射比**以及 **写端与读端的冲突叠加**：

| 微架构指标（RTX A6000, $4096^3$, 每 Warp / K-Tile） | [Kernel 6（Vectorize）](../k6-vectorize/) | [Kernel 7（Linearize）](../k7-bank-conflicts/) | Kernel 8（Extra-Col = 5） |
| :--- | :---: | :---: | :---: |
| `Bs` 共享内存容量（每 Block） | 4,096 B（4.00 KB） | 4,096 B（4.00 KB） | 4,256 B（4.16 KB，+160 B） |
| `As` 写指令与冲突 | `4 × STS`（2-way） | `4 × STS`（2-way） | `4 × STS`（2-way） |
| `Bs` 写指令与冲突 | **`1 × STS.128`（0-way）** | `4 × STS`（2-way） | `4 × STS`（**4-way**） |
| `As` 读指令与冲突（8 步合计） | `16 × LDS.128`（0-way 广播） | `16 × LDS.128`（0-way 广播） | `16 × LDS.128`（0-way 广播） |
| `Bs` 读指令（8 步合计） | **`16 × LDS.128`**（2 条/步） | `64 × LDS`（8 条/步） | **`44` 条**（`4×128 + 8×64 + 32×32`，5.5 条/步） |
| `Bs` 读冲突与活跃 Bank | 2-way（16/32 Bank） | **0-way**（16/32 Bank） | **2-way / 4-way**（4–16/32 Bank，未消除） |
| **SMEM 总访存指令数 / K-Tile** | **37 条** | **88 条**（+137.8%） | **68 条**（+83.8%） |
| **内层 `FFMA : LDS` 指令比** | **`16.0 : 1`** | `6.40 : 1` | **`8.53 : 1`** |
| 寻址整数算术开销 | 低（2 次幂移位） | 高（`%2, /2, *4, *16`） | 中（`*133` 常量乘加，展开后部分折叠） |
| **A6000 实测性能（GFLOP/s）** | **`18,237.3`** | `16,213.4`（-11.1%） | **`16,459.2`**（-9.7%） |

### 为什么 Kernel 8（`16,459.2`）比 Kernel 7（`16,213.4`）略快 245.8 GFLOP/s？

从上表可以直接读出精确的微架构原因：
1. **MIO 队列压力比 Kernel 7 轻 22.7%**：Kernel 8 在 `dotIdx = 0, 2, 4, 6` 四个偶数步中抢救下了 `4 × LDS.128` 与 `8 × LDS.64`，使每个 K-Tile 的 SMEM 访存指令总数从 Kernel 7 的 88 条降至 **68 条**，`FFMA : LDS` 发射比由 `6.40 : 1` 回升至 `8.53 : 1`。
2. **省去写端复杂整数算术**：Kernel 8 的读取端无运行时 `% 2` / `/ 2` 位拆解，展开后的 `dotIdx * 133` 可由编译器折叠为立即数偏移，减轻了对 GA102 复用型 INT32/FP32 执行单元的争抢。

但这些边际优势远远无法弥补它相对 Kernel 6 的三重硬伤（指令数 +83.8%、写端新增 4-way 冲突、读端 6 步恶化至 4-way 冲突），最终性能仍大幅落后 Kernel 6 达 **1,778.1 GFLOP/s**。

---

## 5. 工业级零冲突方案推导与工程自检

既然线性化重排（Kernel 7）破坏线程内连续性、奇数行填充（Kernel 8）破坏 16 字节对齐，现代高性能 CUDA SGEMM（以及 CUTLASS / cuBLAS）如何在**不丢失一条 `LDS.128` / `STS.128`** 的前提下彻底驯服 Bank Conflict？

{% details 延伸推导：保留 128-bit 向量化前提下的三种工业级零冲突架构 %}

**方案一：对齐友好的 `+4` Padding——专治 `As` 的 2-way 转置写冲突**

虽然 `+4` Padding 无法消除 32 路全列冲突（$\gcd(132, 32) = 4$），但它对 Kernel 6/7/8 中一直被忽视的 **`As` 转置写 2-way 冲突**却是精确解。将 `As` 的行宽从 `BM = 128` 改为 **`BM + 4 = 132`**（`__shared__ float As[BK * (BM + 4)]`）：
- **读取端 100% 保留 `LDS.128`**：行首偏移 `dotIdx * 132` 恒为 4 的倍数（16 字节对齐），读取 `As` 的 `2 × LDS.128` 零退化；
- **写入端 2-way 冲突彻底清零**：在阶段 A 转置写入 `As[(innerColA * 4 + j) * 132 + innerRowA]` 时，同一 Warp 内偶 Lane（`innerColA = 0`）与奇 Lane（`innerColA = 1`）写入偏移之差从 $4 \times 128 = 512 \equiv 0 \pmod{32}$ 变为：
  $$\Delta\text{idx} = 4 \times 132 = 528 = 16 \times 32 + 16 \equiv \mathbf{16} \pmod{32}$$
  当 16 个偶 Lane 落入 Bank `0..15` 时，16 个奇 Lane 精准错开至 Bank `16..31`——单条标量 `STS` 激活全部 **32 / 32 个 Bank**，**0-way 冲突**！

**方案二：Warp 级分块重排（Warptiling，见 [Part 10: Kernel 10](../k10-warptiling/)）**

Kernel 10 将单 Block 缩减为 4 个 Warp（128 线程），每个 Warp 在 `WM × WN = 64 × 64` 区域内按 `WMITER × WNITER` 子迭代排布线程网格。这既优化了 `LDS.128` 在 Warp 内的跨度与广播模式，又把寄存器复用与 `FFMA` 流水线深度推高到足以完全掩盖残留 SMEM 延迟的区间，在 A6000 上直接跑出 **21,779.3 GFLOP/s（93.7% cuBLAS）**。

**方案三：128-bit 粒度 XOR Swizzling（cuBLAS / CUTLASS / FlashAttention 标准解法）**

不增加任何填充列（零额外 SMEM 容量损耗），将每行按 16 字节（1 个 `float4` = 4 个连续 Bank）切分为向量块 $\text{vec\_col} \in [0, 31]$，在写入与读取 SMEM 时仅对向量块坐标执行按行异或置换：

$$\text{phys\_vec\_col} = \text{vec\_col} \oplus (\text{row} \bmod 8)$$

- **严格保持 16 字节对齐**：异或作用在 `float4` 向量块粒度而非单个 `float` 上，每个向量块内部 4 个连续 `float` 的物理偏移始终是 4 的倍数，**100% 保留 `STS.128` 与 `LDS.128`**。
- **双射零冲突证明**：在固定 `row` 下，$f(v) = v \oplus (\text{row} \bmod 8)$ 是集合 $\{0, \dots, 7\}$ 上的双射（不同列绝不碰撞）；在固定 `vec_col` 下，相邻 8 行（`row = 0..7`）映射到互异的 8 个 `float4` 块（覆盖 $8 \times 4 = 32$ 个不同 Bank）。因此无论是按行读取还是按列跨行访问，都能实现 **0-way Conflict + 128 B/cycle 满载带宽**。

{% enddetails %}

{% details 工程自检 Q&A：3 个问题检验对 Padding 与 Bank 对齐的掌握 %}

**Q1：如果把 Kernel 8 的 `extraCols = 5` 改成 `extraCols = 1`（行宽 129）或 `extraCols = 4`（行宽 132），`Bs` 的读冲突能消除吗？性能会如何变化？**  
A：都不能消除 `Bs` 的同行读冲突，因为 `dotIdx * (BN + extraCols)` 始终是 Warp Uniform 常数。具体表现如下：
- 改为 `extraCols = 1`（行宽 129）：$129 \equiv 1 \pmod 4$ 且 $129 \equiv 1 \pmod{32}$，与 `extraCols = 5` 在对齐和冲突行为上完全一致（写端仍为 4-way 标量 `STS`，读端仍为平均 5.5 条混合指令），仅省下 $8 \times 4 \times 4 = 128\text{ B}$ 的 SMEM 空间，实测性能几乎与 `extraCols = 5` 持平。
- 改为 `extraCols = 4`（行宽 132）：$132 \equiv 0 \pmod 4$，**恢复全部 16B 对齐**！写端可重新改回 0-way 的 `1 × STS.128`，读端 8 步全部恢复 `2 × LDS.128`（仍为 2-way 冲突），性能将直接回归 Kernel 6 水平（约 18.2 TFLOP/s），而多出的 `extraCols = 4` 对 `Bs` 既无收益也无额外害处。

**Q2：Kernel 8 多分配了 $8 \times 5 \times 4 = 160\text{ B}$ 共享内存，这是导致它比 Kernel 6 慢 9.7% 的原因吗？**  
A：不是。Kernel 6 单 Block 占用 8,192 B（8 KB）SMEM，Kernel 8 占用 8,352 B（8.16 KB）。RTX A6000 每个 SM 最多可配置 100 KB SMEM，即使按共享内存计算上限也可容纳 $\lfloor 100 / 8.16 \rfloor = 12$ 个 Block；而实际每 Block 256 线程、每线程占用约 100+ 寄存器，单 SM 驻留 Block 数早已被 65,536 寄存器堆上限锁定在 2 个 Block（仅用 16.3 KB SMEM）。因此这 160 B 对 Occupancy 影响为零，掉速 100% 源自 16B 对齐破坏引发的 MIO 指令膨胀与 4-way 冲突。

**Q3：既然 Kernel 8 的读端 `dotIdx = 2, 6` 退化成了 4 条 `LDS.64`，为什么总 Bank 周期数（32 周期）会和 8 条标量 `LDS` 一样多，甚至比 `2 × LDS.128`（16 周期）多出一倍？**  
A：关键在硬件子事务宽度与广播机制的交互。`LDS.128` 每相仅仲裁 8 个线程（`threadCol = 0..7`），步长 8 在 8 线程中仅产生 2-way 冲突，激活 16/32 Bank；而 `LDS.64` 每相仲裁 16 个线程（`threadCol = 0..15`），全部 16 个互异地址同时竞争，每 4 个线程（`k, k+4, k+8, k+12`）撞入同一对 Bank，触发 **4-way 冲突**、仅激活 8/32 Bank，每条 `LDS.64` 的有效数据吞吐折半，4 条合计正好消耗 32 个 Bank 周期（与 8 条 4-way 标量 `LDS` 的 Bank 周期打平，仅胜在 MIO 发射指令数少一半）。

{% enddetails %}

---

<div class="takeaway">

**Kernel 7 & Kernel 8 负优化对照总结与下一步路线**

1. **对齐优先于盲目消冲突**：在 GPU 上，128-bit 向量化指令（`LDS.128` / `STS.128`）对 MIO 队列与发射带宽的贡献远大于消除 2-way Bank Conflict 的边际收益。任何破坏 16 字节对齐的标量列填充（奇数 Padding）都会得不偿失。
2. **先分清访问维度再选布局工具**：行尾 Padding 只对**跨行访问**生效，对**同行跨步访问**的偏移是 Warp Uniform 常数，数学上严格无效。若需在不丢 `LDS.128` 的前提下同时解决跨行与跨列冲突，应使用 `+4` 对齐填充（仅适用于 2-way 场景如 `As` 转置写）或 **128-bit 粒度 XOR Swizzling**。
3. **继续主线优化**：明确“必须守住 Kernel 6 的 128-bit 向量化骨架”后，进入 **[Part 9：Kernel 9 模板化超参数自动调优 →](../k9-autotuning/)**，系统探索 GA102 上 `(BM, BN, BK, TM, TN)` 与 `static_assert` 硬件守卫的最优组合；或回看 **[Part 7：Kernel 7 线性化重排对照](../k7-bank-conflicts/)** 完整串联两类 SMEM 负优化的微架构证据链。

</div>
