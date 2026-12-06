在 CUDA 性能调优中，消除 Shared Memory Bank Conflict 常被视为无条件成立的准则。然而，Simon Boehm 在博客正文中略过的实验分支 **Kernel 7**（`7_kernel_resolve_bank_conflicts.cuh`）给出了一个极具教学价值的微架构反例：在 NVIDIA RTX A6000（Ampere GA102）的 $4096 \times 4096$ FP32 SGEMM 基准测试中，将 `Bs` 读取端的 Bank Conflict 压至 **0-way** 后，实测吞吐量反而从 Kernel 6 的 **18,237.3 GFLOP/s** 下跌至 **16,213.4 GFLOP/s**（**-11.1%**），几乎回落到未向量化的 Kernel 5 水平。

| Kernel | A6000 吞吐量（GFLOP/s） | 相对 cuBLAS | 相对 Kernel 6 | 核心变动 |
| :--- | :---: | :---: | :---: | :--- |
| Kernel 5: 2D Blocktiling | `15,971.7` | 68.7% | -12.4% | 标量 32-bit 访存，8×8 寄存器外积 |
| **Kernel 6: Vectorized Mem Access** | **`18,237.3`** | **78.4%** | **基线（0%）** | `As` 就地转置 + `float4` 128-bit 向量化 |
| **Kernel 7: Avoid Bank Conflicts (Linearize)** | **`16,213.4`** | **69.7%** | **-11.1%** | `Bs` 线性化重排，读端 0 冲突但退回标量 `LDS`/`STS` |
| Kernel 8: Avoid Bank Conflicts (Offset) | `16,459.2` | 70.8% | -9.7% | `Bs` 行尾填充 `extraCols = 5`（详见 [Part 8](../k8-bank-extra-col/)） |
| Kernel 0: cuBLAS (FP32) | `23,249.6` | 100.0% | +27.5% | NVIDIA 汇编级参考基线 |

Simon Boehm 在原文 Kernel 9 脚注中提到，他跳过 Kernel 7 与 Kernel 8 是因为它们虽然消除或尝试消除了共享内存冲突，整体却更慢。本章从 GA102 片上存储体的物理约束出发，完整审计 Kernel 6 的四个 SMEM 访问阶段，逐行证明 Kernel 7 的张量重排映射，并用精确的**活跃 Bank 周期账本**与 **MIO 指令队列账本**揭示这次负优化的全部微架构根因。

<div class="intuition-box">
<div class="box-label">核心微架构结论</div>

Bank Conflict 路数只是共享内存 Crossbar 上的局部计数，而非吞吐量的充分指标。决定 SMEM 访存性能的真正指标是两个乘积项的平衡：**每周期活跃 Bank 数**（决定有效 SRAM 带宽）与**单条指令承载的字节数**（决定 MIO 队列压力与 Warp Scheduler 发射占用）。Kernel 7 将 `Bs` 读端从 `2 × LDS.128`（2-way 冲突）改写为 `8 × LDS`（0-way 冲突），每周期活跃 Bank 数依然停留在 **16/32**（有效带宽同为 64 B/cycle），却使内层 `Bs` 读指令数暴涨 **4 倍**，并在写入端凭空引入新的 **2-way 写冲突**。

</div>

---

## 1. 硬件第一性原理：32-Bank 交错映射、数论冲突定理与 128-bit 四相拆分

在 NVIDIA Ampere（GA102 / RTX A6000）架构中，每个 SM 的片上 Shared Memory 与 L1 数据缓存共享统一 SRAM 阵列，其中共享内存被组织为 **32 个独立的 32-bit（4 字节）宽存储体（Bank）**，按连续 4 字节字（1 个 `float`）循环交错编址。

<div class="formula-card">
<div class="box-label">GA102 32-Bank 映射与理论峰值带宽</div>

对于 `float` 数组中的逻辑下标 $\text{idx}_{\text{float}}$（对应字节偏移 $\text{addr}_{\text{byte}} = 4 \cdot \text{idx}_{\text{float}}$），其物理 Bank 编号与单 SM 理论峰值带宽为：

$$\text{bank}(\text{idx}_{\text{float}}) = \left\lfloor \frac{\text{addr}_{\text{byte}}}{4} \right\rfloor \bmod 32 = \text{idx}_{\text{float}} \bmod 32$$

$$\text{BW}_{\text{SMEM/SM}} = 32\text{ banks} \times 4\text{ B/bank} = 128\text{ B/cycle}$$

</div>

在 Warp（32 线程）粒度上分析任意共享内存指令，必须同时遵守以下三条硬件机制：

1. **同址广播与多播免费（Broadcast / Multicast）**：同一 Warp 内多个 Lane 访问**完全相同的字节地址**时，硬件只从该 Bank 读取一次并将结果广播给所有请求线程，产生 **0-way 冲突**。注意，广播只减少冲突，不会凭空增加活跃 Bank 数量。
2. **同 Bank 异址串行化（$k$-way Bank Conflict）**：若同一时钟周期内有 $k$ 个**互异地址**映射到同一个 Bank，Crossbar 无法在同一周期内并行驱动同一 Bank 的读写端口，硬件被迫将该次事务串行拆分为 **$k$ 个周期**服务，该 Bank 对应的有效带宽衰减为峰值的 $1/k$。
3. **128-bit 宽指令的四相拆分（`LDS.128` / `STS.128`）**：每条 128-bit 访存指令让 32 个线程各读写 16 字节，全 Warp 总计 $32 \times 16 = 512$ 字节，是单周期 Crossbar 带宽（128 B）的 4 倍。硬件将其自动切分为 **4 个 8 线程子事务（Quarter-Warp Wavefront：Lanes `0..7`、`8..15`、`16..23`、`24..31`）**，每个子事务恰好请求 $8 \times 16 = 128$ 字节。无冲突时每子事务耗时 1 周期（共 4 周期），且整条指令在 SM 的 **MIO（Memory Input/Output）指令队列**中仅占用 **1 个发射槽位**。

### 数论推导：跨步标量访问的精确冲突路数

设 Warp 内 32 个线程执行标量 32-bit `LDS` 或 `STS`，Lane $l \in \{0, 1, \dots, 31\}$ 访问互异的 `float` 下标 $a_l = a_0 + s \cdot l$（固定步长 $s \ge 1$）。两个不同线程 $l_1, l_2$ 落入同一 Bank 当且仅当：

$$a_0 + s \cdot l_1 \equiv a_0 + s \cdot l_2 \pmod{32} \iff s(l_1 - l_2) \equiv 0 \pmod{32}$$

令最大公约数 $d = \gcd(s, 32)$，记 $s = d s'$、$32 = d m$，其中 $m = \frac{32}{d}$ 且 $\gcd(s', m) = 1$。将同余式两边同除以 $d$：

$$s'(l_1 - l_2) \equiv 0 \pmod{m} \iff m \mid (l_1 - l_2)$$

因此，所有满足 $l_1 \equiv l_2 \pmod{m}$ 的线程均碰撞到同一 Bank，而模 $m$ 不同的线程必落入不同 Bank。于是 32 个线程在 32 个 Bank 上的分布完全确定：

$$\text{命中独立 Bank 数} = m = \frac{32}{\gcd(s, 32)}, \qquad \text{冲突路数} = \frac{32}{m} = \gcd(s, 32)$$

**推论**：对于 32 线程全互异的标量跨步访存，**1-way 零冲突的充要条件是 $\gcd(s, 32) = 1$，即步长 $s$ 必须为奇数**。只要 $s$ 是 2 的幂（如 $s = 4, 8, 16, 32$），冲突路数直接等于 $\min(s, 32)$。

### 交互实验：验证步长模 32 冲突律与 128-bit 对齐约束

在进入 Kernel 6 与 Kernel 7 的源码审计前，利用下方 32-Bank 模拟器动手验证跨步模映射与 `float4` 对齐之间的刚性制约：

<div class="interactive-widget" data-widget="sgemm-bank-sim"></div>

建议依次调整以下三组参数，直接观察 **命中独立 Bank 数**、**最大冲突路数** 与 **128-bit 向量化对齐** 的联动跳变：

1. **`Stride = 16`，`Padding = +0`**：有效跨度为 `16`（$\gcd(16, 32) = 16$），产生 **16-way 冲突**，仅命中 `2 / 32` 个 Bank。这对应 Kernel 7 将 `Bs` 内维设为 `16` 后的跨行步长特性：单线程沿 `i` 方向每次跳 16 个 `float`，既丧失连续性也无法向量化。
2. **`Stride = 128`，`Padding = +0`**：有效跨度为 `128`（$\gcd(128, 32) = 32$），所有 32 个跨行地址全部折叠到同一 Bank（**32-way 冲突**）。这正是 Kernel 6 中 `BM = 128`、`BN = 128` 行宽在模 32 下归零的根源，直接导致 `As` 转置写入时奇偶 Lane 碰撞。
3. **`Stride = 128`，对比 `Padding = +1` 与 `+4`**：设为 `+1` 时有效跨度 `129` 与 32 互质，冲突瞬间降为 **1-way（32/32 Bank 全命中）**，但右侧立即标红 **破坏 `float4` 对齐**；改为 `+4` 后有效跨度 `132` 恢复 `4-float 对齐`，冲突回升至 **4-way**（但对只需错开奇偶两路的 `As` 写冲突已可彻底清零，详见第 5 节）。

---

## 2. 基线全量审计：Kernel 6 的冲突究竟发生在哪条指令？

查阅 `upstream/src/runner.cu` 中的 `runSgemmResolveBankConflicts`（以及 `runSgemmVectorize`），在大矩阵路径（$M \ge 128, N \ge 128$）下，Kernel 6 与 Kernel 7 共享完全相同的默认分块配置：

$$BM = 128, \quad BN = 128, \quad BK = 8, \quad TM = 8, \quad TN = 8$$

每个 Thread Block 的线程总数与 Warp 划分为：

$$\text{blockDim.x} = \frac{BM \times BN}{TM \times TN} = \frac{128 \times 128}{8 \times 8} = 256\text{ 线程} = 8\text{ Warps}$$

将任意线程编号写成 Warp 号 $w \in [0, 7]$ 与 Lane 号 $l \in [0, 31]$ 的组合 $\text{threadIdx.x} = 32w + l$，可精确解出 Kernel 6/7 中的全部 6 个局部坐标：

| 坐标变量 | 源码表达式 | 用 $(w, l)$ 展开 | Warp $w$ 内部取值规律 |
| :--- | :--- | :--- | :--- |
| `threadCol` | `tid % (BN / TN)` $= \text{tid} \bmod 16$ | $l \bmod 16$ | Lanes `0..15` 与 `16..31` 均取 `0..15`（**仅 16 个互异值**） |
| `threadRow` | `tid / (BN / TN)` $= \lfloor \text{tid}/16 \rfloor$ | $2w + \lfloor l/16 \rfloor$ | Lanes `0..15` 为 $2w$；Lanes `16..31` 为 $2w+1$（**仅 2 个互异值**） |
| `innerRowA` | `tid / (BK / 4)` $= \lfloor \text{tid}/2 \rfloor$ | $16w + \lfloor l/2 \rfloor$ | 相邻偶奇 Lane $(2k, 2k+1)$ 共享同一 `innerRowA` |
| `innerColA` | `tid % (BK / 4)` $= \text{tid} \bmod 2$ | $l \bmod 2$ | 偶 Lane 取 `0`，奇 Lane 取 `1` |
| `innerRowB` | `tid / (BN / 4)` $= \lfloor \text{tid}/32 \rfloor$ | $w$ | **全 Warp 统一常量**（Warp Uniform） |
| `innerColB` | `tid % (BN / 4)` $= \text{tid} \bmod 32$ | $l$ | 严格等于 Lane 号 `0..31` |

基于上述精确坐标，对 Kernel 6 的全部 4 个共享内存访存阶段逐一执行模 32 审计：

### 阶段 A：转置写入 `As`（GMEM $\to$ SMEM）

```cpp
float4 tmp = reinterpret_cast<float4 *>(&A[innerRowA * K + innerColA * 4])[0];
As[(innerColA * 4 + 0) * BM + innerRowA] = tmp.x;
As[(innerColA * 4 + 1) * BM + innerRowA] = tmp.y;
As[(innerColA * 4 + 2) * BM + innerRowA] = tmp.z;
As[(innerColA * 4 + 3) * BM + innerRowA] = tmp.w;
```

对第 $j \in \{0, 1, 2, 3\}$ 条标量 `STS`，将 $BM = 128$、$\text{innerRowA} = 16w + \lfloor l/2 \rfloor$、$\text{innerColA} = l \bmod 2$ 代入下标：

$$\text{idx}_A(w, l, j) = \bigl(4(l \bmod 2) + j\bigr) \cdot 128 + 16w + \lfloor l/2 \rfloor$$

因为 $128 \equiv 0 \pmod{32}$，第一项对 32 取模恒为 0：

$$\text{bank}_A(w, l, j) = (16w + \lfloor l/2 \rfloor) \bmod 32$$

同一 Warp 内，偶数 Lane $2k$（`innerColA = 0`）与奇数 Lane $2k+1$（`innerColA = 1`）算出**完全相同的 Bank 编号**，但写入地址相差 $4 \times 128 = 512$ 个 `float`（2,048 字节）。因此 **4 条标量 `STS` 每条均触发 2-way 写冲突**，每次仅激活 16/32 个 Bank。（注：Kernel 7 与 Kernel 8 均未修改 `As` 的任何读写逻辑。）

### 阶段 B：向量化写入 `Bs`（GMEM $\to$ SMEM）

```cpp
reinterpret_cast<float4 *>(&Bs[innerRowB * BN + innerColB * 4])[0] =
    reinterpret_cast<float4 *>(&B[innerRowB * N + innerColB * 4])[0];
```

Warp $w$ 中 `innerRowB = w` 恒定，`innerColB = l`，编译器生成 **1 条 `STS.128`**。四相拆分后：
- Phase 0（Lanes `0..7`）写 `Bs[128w + 0..31]` $\to$ Bank `0..31`；
- Phase 1（Lanes `8..15`）写 `Bs[128w + 32..63]` $\to$ Bank `0..31`；
- Phase 2/3 同理，每一相双射覆盖全部 32 个 Bank $\implies$ **0-way 冲突，满载 128 B/cycle**。

### 阶段 C：内层循环读取 `As`（SMEM $\to$ Register）

```cpp
for (uint i = 0; i < TM; ++i) {
  regM[i] = As[dotIdx * BM + threadRow * TM + i];
}
```

对单个线程，`i = 0..7` 地址严格连续且基址为 8 的倍数（16B 对齐），NVCC 生成 **2 条 `LDS.128`**（`i = 0..3` 与 `i = 4..7`）。在 Warp $w$ 内：
- Phase 0/1（Lanes `0..15`）全部拥有 `threadRow = 2w`，访问完全相同的地址 `dotIdx * 128 + 16w + (0..3)`；
- Phase 2/3（Lanes `16..31`）全部拥有 `threadRow = 2w + 1`，访问完全相同的地址 `dotIdx * 128 + 16w + 8 + (0..3)`。

每个 8 线程子事务内所有线程请求同一地址，由硬件广播直接服务 $\implies$ **0-way 冲突**。

### 阶段 D：内层循环读取 `Bs`（SMEM $\to$ Register）—— 核心 2-way 冲突源

```cpp
for (uint i = 0; i < TN; ++i) {
  regN[i] = Bs[dotIdx * BN + threadCol * TN + i];
}
```

编译器同样将其向量化为 **2 条 `LDS.128`**（`i = 0..3` 与 `i = 4..7`）。考察第一条 `LDS.128`（`i = 0..3`）的 Phase 0 子事务（Lanes `0..7`，此时 `threadCol = l`，且 $128 \cdot \text{dotIdx} \equiv 0 \pmod{32}$）：

| Phase 0 Lane（`threadCol`） | 访问 `Bs` 行内下标（`i = 0..3`） | 命中 Bank 编号（$\bmod 32$） | 冲突状态 |
| :---: | :---: | :---: | :--- |
| Lane 0（`0`） | `0, 1, 2, 3` | **`0, 1, 2, 3`** | 与 Lane 4 碰撞 |
| Lane 1（`1`） | `8, 9, 10, 11` | **`8, 9, 10, 11`** | 与 Lane 5 碰撞 |
| Lane 2（`2`） | `16, 17, 18, 19` | **`16, 17, 18, 19`** | 与 Lane 6 碰撞 |
| Lane 3（`3`） | `24, 25, 26, 27` | **`24, 25, 26, 27`** | 与 Lane 7 碰撞 |
| Lane 4（`4`） | `32, 33, 34, 35` | **`0, 1, 2, 3`** | **2-way Conflict** |
| Lane 5（`5`） | `40, 41, 42, 43` | **`8, 9, 10, 11`** | **2-way Conflict** |
| Lane 6（`6`） | `48, 49, 50, 51` | **`16, 17, 18, 19`** | **2-way Conflict** |
| Lane 7（`7`） | `56, 57, 58, 59` | **`24, 25, 26, 27`** | **2-way Conflict** |

冲突机制一目了然：由于每线程块宽 `TN = 8`，每个 `threadCol` 的后半段 `i = 4..7` 占据着 Bank `4..7, 12..15, 20..23, 28..31`；在第一条 `LDS.128` 执行期间，这 16 个 Bank 完全闲置，而 Lanes `4..7` 跨步 $4 \times 8 = 32$ 后模 32 绕回，精准撞上 Lanes `0..3` 正在访问的 16 个 Bank。Phase 1（Lanes `8..15`）、Phase 2（Lanes `16..23`）、Phase 3（Lanes `24..31`）与第二条 `LDS.128`（整体右移 4 个 Bank）呈现出完全对称的结构：每个子事务仅激活 **16/32 个 Bank（有效带宽 64 B/cycle）**，产生 **2-way Bank Conflict**。

| Kernel 6 访存阶段 | 执行频次（每 K-Tile / Warp） | 生成 SASS 指令 | 冲突路数 | 活跃 Bank 数 |
| :--- | :---: | :---: | :---: | :---: |
| 阶段 A：写 `As`（转置） | 1 次 | `4 × STS` | **2-way** | 16 / 32 |
| 阶段 B：写 `Bs` | 1 次 | `1 × STS.128` | 0-way | **32 / 32** |
| 阶段 C：读 `As` | 8 次（`dotIdx = 0..7`） | `16 × LDS.128` | 0-way（广播） | 4 / 32（广播满足） |
| 阶段 D：读 `Bs` | 8 次（`dotIdx = 0..7`） | `16 × LDS.128` | **2-way** | 16 / 32 |

{% details 自测推导 1：若 Kernel 6 的 Bs 读取未能向量化为 LDS.128，退化为标量 32-bit LDS 会是几路冲突？ %}

固定 `dotIdx` 与 `i`，考察 32 个线程同时执行标量 32-bit `LDS` 读取 `Bs[dotIdx * 128 + threadCol * 8 + i]`：

1. **先做广播去重**：Warp 内 Lanes `0..15` 与 Lanes `16..31` 拥有完全相同的 `threadCol = 0..15`，因此后半 Warp 与前半 Warp 访问完全相同的 16 个地址，硬件触发广播，全 Warp 只有 **16 个互异地址**进入 Crossbar 仲裁。
2. **再算模 32 命中 Bank 数**：这 16 个互异地址以步长 $s = 8$ 递增，其 Bank 编号为 $(8 \cdot \text{threadCol} + i) \bmod 32$。由于 $\gcd(8, 32) = 8$，所有 16 个地址仅落入：
   $$m = \frac{32}{\gcd(8, 32)} = 4\text{ 个 Bank}$$
   例如 `i = 0` 时仅命中 Bank `{0, 8, 16, 24}`。
3. **计算单 Bank 碰撞次数**：16 个互异地址均匀落入 4 个 Bank，每个 Bank 被 $16 / 4 = \mathbf{4}$ 个互异地址同时命中 $\implies$ **4-way Bank Conflict**，有效带宽暴跌至 $4 \times 4 = 16\text{ B/cycle}$！

这一结论直接解释了 [Part 8](../k8-bank-extra-col/) 中 Kernel 8 的灾难：当 `extraCols = 5` 破坏 16 字节对齐、迫使 `LDS.128` 退化为标量 `LDS` 时，`Bs` 读冲突不仅没有消失，反而从 2-way 恶化成了 4-way。

{% enddetails %}

---

## 3. Kernel 7 完整源码与线性化索引的严格等价证明

为了消除阶段 D 中 `Bs` 读取的 2-way 冲突，Kernel 7 没有采用列填充（Padding），而是直接重构了 `Bs` 在共享内存中的三维存储布局：在将 `B` 从 GMEM 写入 `Bs` 时就地完成一次行内转置（上游代码称之为 `"linearize" Bs`），使得内层循环中相邻 `threadCol` 读取的是物理上严格相邻的 `float`。

### 完整源码：`upstream/src/kernels/7_kernel_resolve_bank_conflicts.cuh`

相较于 Kernel 6，Kernel 7 仅改动了 **写入 `Bs`（第 55–60 行）** 与 **读取 `Bs`（第 73–75 行）**，`As` 与 `C` 的读写逻辑逐字相同：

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
__global__ void sgemmResolveBankConflicts(int M, int N, int K, float alpha,
                                          float *A, float *B, float beta,
                                          float *C) {
  const uint cRow = blockIdx.y;
  const uint cCol = blockIdx.x;

  // BN/TN are the number of threads to span a column
  const int threadCol = threadIdx.x % (BN / TN);
  const int threadRow = threadIdx.x / (BN / TN);

  // allocate space for the current blocktile in smem
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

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

    // "linearize" Bs while storing it
    tmp = reinterpret_cast<float4 *>(&B[innerRowB * N + innerColB * 4])[0];
    Bs[((innerColB % 2) * 4 + innerRowB * 8 + 0) * 16 + innerColB / 2] = tmp.x;
    Bs[((innerColB % 2) * 4 + innerRowB * 8 + 1) * 16 + innerColB / 2] = tmp.y;
    Bs[((innerColB % 2) * 4 + innerRowB * 8 + 2) * 16 + innerColB / 2] = tmp.z;
    Bs[((innerColB % 2) * 4 + innerRowB * 8 + 3) * 16 + innerColB / 2] = tmp.w;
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
        regN[i] = Bs[(dotIdx * 8 + i) * 16 + threadCol];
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

### 推导：证明读写两端索引的严格数学等价性

第 57–60 行看似复杂的写入下标 `((innerColB % 2) * 4 + innerRowB * 8 + j) * 16 + innerColB / 2` 与第 74 行读取下标 `(dotIdx * 8 + i) * 16 + threadCol` 之间，本质上是一次精确的**欧几里得带余除法分解与三维张量轴置换**。

<div class="formula-card">
<div class="box-label">张量轴置换与带余除法证明（BN = 128, TN = 8, BK = 8）</div>

1. **逻辑坐标还原**：第 56 行从全局内存载入的 `float4` 分量 `tmp.{x,y,z,w}`（记分量序号 $j \in \{0, 1, 2, 3\}$）对应当前 $B$ 瓦片中的二维坐标 $(r, c)$：
   $$r = \text{innerRowB} \in [0, 7], \qquad c = 4 \cdot \text{innerColB} + j \in [0, 127]$$
2. **按 $TN = 8$ 做带余除法**：令 $\text{innerColB} = 2q + p$，其中商 $q = \lfloor \text{innerColB}/2 \rfloor \in [0, 15]$，余数 $p = \text{innerColB} \bmod 2 \in \{0, 1\}$。代入列号 $c$：
   $$c = 4(2q + p) + j = 8q + (4p + j)$$
   因为 $p \in \{0, 1\}$ 且 $j \in \{0, 1, 2, 3\}$，必有 $0 \le 4p + j \le 7 < 8$。由带余除法唯一性立即得出消费该元素的线程列号 `threadCol` 与线程内偏移 `i`：
   $$\text{threadCol} = \left\lfloor \frac{c}{8} \right\rfloor = q = \left\lfloor \frac{\text{innerColB}}{2} \right\rfloor, \qquad i = c \bmod 8 = 4p + j = (\text{innerColB} \bmod 2) \cdot 4 + j$$
3. **三维张量重排（轴 1 与轴 2 互换）**：Kernel 6 将 `Bs` 视为 `[BK][BN/TN][TN]` $= [8][16][8]$，地址为 $(r \cdot 16 + \text{threadCol}) \cdot 8 + i$；Kernel 7 将后两维转置为 `[BK][TN][BN/TN]` $= [8][8][16]$，令同一 `i` 对应的 16 个 `threadCol` 连续存放：
   $$\text{idx}_{\text{K7}}(r, i, \text{threadCol}) = (r \cdot 8 + i) \cdot 16 + \text{threadCol}$$
4. **代入验证**：将第 2 步的 $r, i, \text{threadCol}$ 代入即得第 57–60 行的精确写入公式：
   $$\text{idx}_{\text{store}} = \bigl(\text{innerRowB} \cdot 8 + (\text{innerColB} \bmod 2) \cdot 4 + j\bigr) \cdot 16 + \left\lfloor \frac{\text{innerColB}}{2} \right\rfloor$$
   当内层循环遍历 $r = \text{dotIdx} \in [0, 7]$、$i \in [0, 7]$ 时，第 74 行读取 `Bs[(dotIdx * 8 + i) * 16 + threadCol]` 精确命中同一物理槽位。

</div>

### 源码硬编码与小矩阵回退陷阱（`runner.cu` 核查）

第 57–60 行和第 74 行直接硬编码了数字常量 `8`（代表 `TN`）和 `16`（代表 `BN / TN`），而未使用模板参数。对照 `upstream/src/runner.cu` 中的 `runSgemmResolveBankConflicts`：当 $M < 128$ 或 $N < 128$ 时，宿主端回退启动 `BM = 64, BN = 64, BK = 8, TM = 8, TN = 8`。此时会同时触发两个隐蔽缺陷：
- **瓦片搬运减半**（继承自 Kernel 6）：线程数变为 $(64 \times 64)/(8 \times 8) = 64$，每轮仅搬运 $64 \times 4 = 256$ 个 `float`，遗漏了 `As`、`Bs`（各 512 个 `float`）的一半元素；
- **硬编码维度错配**：实际 `BN / TN = 8`，但内核仍按 `16` 列展开，导致读写地址与逻辑线程列完全错位。之所以官方基准测试未暴露该错误，是因为基准集合 $\{128, 256, 512, 1024, 2048, 4096\}$ 全部满足 $M, N \ge 128$。

---

## 4. 微架构复盘：为什么「0-way 读冲突」反而慢了 11.1%？

在读取端 `Bs[(dotIdx * 8 + i) * 16 + threadCol]` 中，固定 `dotIdx` 与 `i` 后：
- Lanes `0..15` 的 `threadCol` 为 `0..15`，访问 16 个连续 `float`（若 `i` 为偶数命中 Bank `0..15`，若 `i` 为奇数命中 Bank `16..31`），16 个互异地址零冲突；
- Lanes `16..31` 的 `threadCol` 同样为 `0..15`，访问与 Lanes `0..15` **完全相同的 16 个地址**，硬件广播免费合并。

因此 Kernel 7 确实做到了 **`Bs` 读取 0-way Bank Conflict**。但从以下四笔定量账本可以清楚看到，这项改动在微架构层面造成了全面净亏损。

### 4.1 算术强度（AI）纹丝未动，但指令级计算访存比崩塌 2.5 倍

先计算每 Block-Tile（沿 $K$ 推进 $BK = 8$）的 GMEM 算术强度与每步 `dotIdx` 的 SMEM 算术强度：

$$\text{AI}_{\text{GMEM}} = \frac{2 \cdot BM \cdot BN \cdot BK}{4 \cdot (BM \cdot BK + BK \cdot BN)} = \frac{BM \cdot BN}{2(BM + BN)} = \frac{128 \times 128}{2 \times 256} = 32.0\text{ FLOP/B}$$

$$\text{AI}_{\text{SMEM}} = \frac{2 \cdot TM \cdot TN}{4 \cdot (TM + TN)} = \frac{TM \cdot TN}{2(TM + TN)} = \frac{8 \times 8}{2 \times (8 + 8)} = 2.0\text{ FLOP/B}$$

Kernel 5、6、7 的分块几何与搬运总字节数完全一致，**GMEM 与 SMEM 算术强度未改变哪怕 1%**。真正决定三者性能落差的，是**单条指令的字节吞吐宽度**（Bytes/Instruction）与**计算/访存指令比**：

- 在 Kernel 7 的读取循环中，同一线程将 `i` 加 1，地址跳跃 **16 个 `float`（64 字节）**，彻底失去线程内连续性。NVCC 无法生成 `LDS.128`，被迫发射 **8 条独立的 32-bit 标量 `LDS`**。
- 考察单步 `dotIdx`（每线程执行 $TM \times TN = 64$ 次 `FFMA`）：
  - **Kernel 6**：`2 × LDS.128`（`As`）+ `2 × LDS.128`（`Bs`）= **4 条 SMEM 加载指令** $\implies \text{FFMA} : \text{LDS} = 64 : 4 = \mathbf{16 : 1}$（平均 `16.0 B/inst`）。
  - **Kernel 7**：`2 × LDS.128`（`As`）+ `8 × LDS`（`Bs`）= **10 条 SMEM 加载指令** $\implies \text{FFMA} : \text{LDS} = 64 : 10 = \mathbf{6.4 : 1}$（平均 `6.4 B/inst`）。

内层 SMEM 加载指令数膨胀 **2.5 倍**，`Bs` 加载指令数膨胀 **4.0 倍**，直接退回 Kernel 5 的水平！

### 4.2 活跃 Bank 周期账本：有效 SMEM 读带宽原地踏步

表面上看，Kernel 7 把 2-way 冲突降到了 0-way，似乎应该让 SMEM 读取快一倍。然而计算每周期真正被激活的 Bank 数量后，这一幻觉立刻破灭：

- 每个 `dotIdx` 步，整个 32 线程 Warp 只有 16 个不同的 `threadCol`，总计只需从 `Bs` 读取 $16 \times 8 = 128$ 个互异 `float`（**512 字节**）。
- **Kernel 7（8 条标量 `LDS`，0-way 冲突）**：每条标量 `LDS` 只有 16 个互异地址（后半 Warp 广播复用），每次仅激活 **16 / 32 个 Bank**，有效数据吞吐仅为 $16 \times 4 = \mathbf{64\text{ B/cycle}}$。读完 512 字节需要 $512 / 64 = \mathbf{8}$ **个 Bank 周期**，同时消耗 **8 个 MIO 队列槽位** 与 **8 个 Warp Scheduler 发射周期**。
- **Kernel 6（2 条 `LDS.128`，2-way 冲突）**：每个 Quarter-Warp 子事务（8 线程 × 16 B = 128 B）虽因 2-way 冲突拆成 2 周期完成，但每周期激活的同样是 **16 / 32 个 Bank**（有效带宽同样为 **64 B/cycle**），且整整 512 字节请求仅消耗 **2 个 MIO 队列槽位** 与 **2 个 Warp Scheduler 发射周期**！

也就是说，Kernel 7 的「0-way 冲突」根本没有把 Crossbar 利用率从 16 Bank 提升到 32 Bank，只是把 2-way 冲突替换成了**等带宽的半数 Bank 闲置**，却为此付出了 **4 倍的指令发射代价**。

### 4.3 写端雪上加霜：失去 `STS.128` 并凭空引入 2-way 写冲突

更严重的是，为了配合读取端的 `[8][8][16]` 布局，Kernel 7 的写入端（第 57–60 行）同样失去了 `STS.128`，被迫拆解为 4 条标量 `STS`。下面对全部四个向量分量 $j \in \{0, 1, 2, 3\}$（对应 `tmp.x, y, z, w`）做模 32 写冲突核查：

对 Warp $w \in [0, 7]$ 内的 Lane $l \in [0, 31]$，代入 `innerRowB = w` 与 `innerColB = l`：

$$\text{idx}_{\text{store}}(w, l, j) = \bigl((l \bmod 2) \cdot 4 + 8w + j\bigr) \cdot 16 + \lfloor l / 2 \rfloor = 128w + 64(l \bmod 2) + 16j + \lfloor l / 2 \rfloor$$

对 32 取模。由于 $128w \equiv 0 \pmod{32}$ 且 $64(l \bmod 2) \equiv 0 \pmod{32}$，前两项全部归零：

$$\text{bank}_{\text{store}}(w, l, j) = \bigl(16j + \lfloor l / 2 \rfloor\bigr) \bmod 32 = \begin{cases} \lfloor l / 2 \rfloor \in [0, 15], & j \in \{0, 2\}\text{（`tmp.x`、`tmp.z`）} \\ 16 + \lfloor l / 2 \rfloor \in [16, 31], & j \in \{1, 3\}\text{（`tmp.y`、`tmp.w`）} \end{cases}$$

检验任意分量 $j$ 的偶奇线程对 $l = 2k$ 与 $l = 2k + 1$（$k = 0, \dots, 15$）：
- 两者拥有相同的 $\lfloor l / 2 \rfloor = k$，落入**完全相同的 Bank**；
- 两者写入的物理下标之差为：
  $$\Delta\text{idx} = \text{idx}_{\text{store}}(w, 2k+1, j) - \text{idx}_{\text{store}}(w, 2k, j) = 64\text{ floats} = 256\text{ B} \ne 0$$

结论：**Kernel 7 不仅毁掉了 Kernel 6 中无冲突的 `1 × STS.128`，还将其劣化成了 4 条全部带有 2-way 写冲突的标量 `STS`**！

### 4.4 MIO 队列节流与 GA102 双用途 INT32/FP32 通路争抢

汇总每个 K-Tile 迭代（$BK = 8$，每线程 512 次 `FFMA`）中单个 Warp 的全部 SMEM 访存账本：

| 指标（每 Warp / 每 K-Tile 迭代） | Kernel 6（Vectorize） | Kernel 7（Linearize） | 相对 Kernel 6 变化 |
| :--- | :---: | :---: | :--- |
| `As` 写入指令与冲突 | `4 × STS`（2-way） | `4 × STS`（2-way） | 无变化 |
| `Bs` 写入指令与冲突 | **`1 × STS.128`（0-way）** | `4 × STS`（**2-way**） | 指令 **4.0×**，新增写冲突 |
| `As` 读取指令与冲突（8 步合计） | `16 × LDS.128`（0-way） | `16 × LDS.128`（0-way） | 无变化 |
| `Bs` 读取指令与冲突（8 步合计） | **`16 × LDS.128`（2-way）** | `64 × LDS`（0-way） | 指令 **4.0×**，有效带宽仍 64 B/cycle |
| **SMEM 总访存指令数 / K-Tile** | **37 条** | **88 条** | **+137.8%（2.38× MIO 队列压力）** |
| **内层 `FFMA : LDS` 指令比** | **16.0 : 1** | **6.4 : 1** | **-60%（退回 Kernel 5 水平）** |
| **A6000 实测吞吐量（$4096^3$）** | **`18,237.3 GFLOP/s`** | **`16,213.4 GFLOP/s`** | **-2,023.9 GFLOP/s（-11.1%）** |

在 Ampere GA102（RTX A6000）微架构上，上述指令暴涨会叠加触发两重硬件瓶颈：

1. **MIO 队列背压（`Stall MIO Throttle`）与 Warp Scheduler 发射抢占**：GA102 每个 SM 的 4 个处理子分区（Sub-partition）共享同一个 SMEM / L1 单元和有限深度的 MIO 指令队列。每 K-Tile 的 SMEM 指令从 37 条飙升至 88 条，使 MIO 队列更早满载并阻塞后续 Warp 发射；同时每个 Warp Scheduler 在每步 `dotIdx` 必须多花 6 个发射周期给标量 `LDS`，直接挤压 `FFMA` 的发射密度。
2. **GA102 共享 FP32/INT32 数据通路争抢**：不同于每 SM 仅 64 个 FP32 单元的 A100（GA100），RTX A6000（GA102）每个子分区拥有 16 个纯 FP32 单元与 16 个 **FP32/INT32 复用单元**（共 128 FP32/SM）。Kernel 7 在 `Bs` 写入端新增的 `% 2`、`/ 2`、`* 4`、`* 16` 以及读取端每次迭代的跨步寻址指令需要占用 INT32 管线，在并发发射时会直接抢占该周期内一半的 FP32 算力。

---

## 5. 工程自测推导与延伸对照

{% details 自测推导 2：为什么 Kernel 7 的实测性能（16,213.4 GFLOP/s）恰好只比 Kernel 5（15,971.7 GFLOP/s）快 1.5%？ %}

将 Kernel 5、6、7 的核心访存指令并排对照即可看清差距来源：

| 访存环节 | Kernel 5 | Kernel 6 | Kernel 7 |
| :--- | :--- | :--- | :--- |
| 内层 `dotIdx` 读 `As` + `Bs` | `8 LDS + 2 LDS.128`（共 **10 条**） | `2 LDS.128 + 2 LDS.128`（共 **4 条**） | `2 LDS.128 + 8 LDS`（共 **10 条**） |
| GMEM $\to$ SMEM 加载 | `8 × LDG.E`（含循环） | `2 × LDG.E.128`（无循环） | `2 × LDG.E.128`（无循环） |
| SMEM 写入 | `8 × STS`（含循环） | `4 × STS + 1 × STS.128` | `8 × STS`（均带 2-way 冲突） |
| Epilogue `C` 读写 | `64 LDG + 64 STG` | `16 LDG.128 + 16 STG.128` | `16 LDG.128 + 16 STG.128` |

Kernel 6 相比 Kernel 5 获得的 +2,265.6 GFLOP/s 收益由两部分组成：内层循环将 SMEM 加载从 10 条压到 4 条，以及外层 GMEM/Epilogue 的 `float4` 向量化。Kernel 7 把 `Bs` 读端从 `2 LDS.128` 退回 `8 LDS`，使得内层 SMEM 加载总数从 4 条退回 **10 条**（与 Kernel 5 持平），同时写端 `Bs` 退回带 2-way 冲突的 4 条标量 `STS` 并增加整数寻址开销，抹掉了 Kernel 6 领先 Kernel 5 的绝大部分收益，仅保留了 GMEM `LDG.E.128` 与 Epilogue `STG.E.128` 带来的约 +241.7 GFLOP/s（+1.5%）净剩余。

{% enddetails %}

{% details 自测推导 3：如何在保留 LDS.128 / STS.128 的前提下，真正消除共享内存 Bank Conflict？ %}

Kernel 7 失败的根源在于它破坏了单个线程内部的 `float4` 连续性。工业级 CUDA GEMM 在不牺牲 128-bit 向量化指令的前提下，采用三种正交机制解决 Bank Conflict：

1. **对齐友好的 `+4` 列填充（专治 `As` 转置写的 2-way 冲突）**：
   回到第 2 节阶段 A，将 `As` 的行宽从 `BM = 128` 改为 **`BM + 4 = 132`**。
   - 读取 `As` 时，行首偏移 `dotIdx * 132` 恒为 4 的倍数（16 字节对齐），**`2 × LDS.128` 100% 保留**；
   - 写入 `As` 时，偶 Lane（`innerColA = 0`）与奇 Lane（`innerColA = 1`）的物理偏移差变为 $4 \times 132 = 528 \equiv \mathbf{16} \pmod{32}$。偶 Lane 落入 Bank `0..15` 时奇 Lane 恰好错开至 Bank `16..31`，**彻底清零 `As` 的 2-way 写冲突**！
2. **Warp 级分块重排（Warptiling，见 [Part 10](../k10-warptiling/)）**：
   显式规划单个 Warp 在 $M, N$ 两个方向上的线程布局与子迭代（`WMITER` / `WNITER`），提高每个 Warp 内的寄存器复用与 FMA/LDS 比例，让 SMEM 事务延迟被庞大的 `FFMA` 流水线充分掩盖。
3. **128-bit 粒度 XOR Swizzling（CUTLASS / cuBLAS 标准方案）**：
   不增加任何填充列，而是以 16 字节（1 个 `float4` = 4 个 Bank）为单位块，对块列号执行按行异或置换：
   $$\text{phys\_vec\_col} = \text{vec\_col} \oplus (\text{row} \bmod 8)$$
   由于置换严格保持在 `float4` 边界上，每个 128-bit 向量内部 4 个 `float` 依然连续且 16 字节对齐，能够同时达成 **`LDS.128`/`STS.128` 全保留 + 0-way 冲突 + 128 B/cycle 满带宽**。

{% enddetails %}

---

<div class="takeaway">

**Kernel 7 的三条微架构工程法则**

1. **绝不为消除局部 Bank Conflict 牺牲 128-bit 向量化**：在 `LDS.128` 退化为 4 条标量 `LDS` 后，MIO 队列拥塞与 Warp Scheduler 发射损失远超 2-way 冲突本身的周期代价。
2. **用「活跃 Bank 数 + MIO 指令数」双指标审计 SMEM 优化**：衡量一次共享内存重排是否有效，必须同时核对两项——每周期活跃 Bank 数是否真正上升（如从 16 升至 32），以及访存指令数是否未发生膨胀。
3. **承上启下**：既然线性化重排（Kernel 7）因破坏线程内连续性而失败，那么在每行末尾加填充列（Extra-Col Padding）能否保住 `LDS.128`？进入 **[Part 8：Kernel 8 Extra-Col 列填充与对齐互斥定理 →](../k8-bank-extra-col/)** 继续检验；或回看 **[Part 6：Kernel 6 `float4` 向量化与转置](../k6-vectorize/)** 对照基线指令流。

</div>
