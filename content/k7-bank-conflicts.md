在 [Kernel 6（向量化 SMEM 与 GMEM 访存）](../k6-vectorize/) 将性能推进至 `18,237.3 GFLOP/s`（78.4% cuBLAS）之后，NVIDIA Nsight Compute 性能分析器仍然指向一项显著的微架构差距：当前内核存在 **Shared Memory Bank Conflict（共享内存存储体冲突）**，而 cuBLAS 则几乎完全避免了这类冲突。为此，Simon Boehm 在 `siboehm/SGEMM_CUDA` 仓库中先后编写了两个专门攻克 Bank Conflict 的实验内核：**Kernel 7**（`7_kernel_resolve_bank_conflicts.cuh`，共享内存 `Bs` 线性化重排）与 **Kernel 8**（`8_kernel_bank_extra_col.cuh`，列填充偏移，见 [Part 8](../k8-bank-extra-col/)）。

在博客原文中，Simon Boehm 跳过了这两个内核，仅在 Kernel 9 标题旁注中给出如下说明<d-footnote>原文出自 `siboehm.com/articles/22/CUDA-MMM` 的 Kernel 9 标题旁注（Sidenote 48）：“I skipped kernels 7 and 8, which I wrote while figuring out how to best eliminate shared memory bank conflicts. They eliminate the conflicts but were overall still slower, so I won’t cover them here.”</d-footnote>：

> “我跳过了 Kernel 7 和 Kernel 8，这两个内核是我研究如何最佳消除共享内存 Bank Conflict 时写的。它们消除了冲突，但整体运行速度反而更慢，因此这里不再展开讨论。”

尽管被正文略过，这两个实验在 GPU 底层优化中具有极高的工程诊断价值：**Kernel 7 确实将 `Bs` 读取阶段的 Bank Conflict 压低到了 0-way，但代价是彻底破坏 128-bit 向量化访存（`LDS.128` 与 `STS.128`）并额外引入 2-way 写冲突，导致吞吐量反而比 Kernel 6 倒退了 11.1%。** 本章完整收录上游 `README.md` 基准数据与 `src/kernels/7_kernel_resolve_bank_conflicts.cuh`、`src/runner.cu` 启动代码，并从 32-Bank 交叉开关、PTX / SASS 指令形态、MIO（Memory Input/Output）指令队列与 Roofline 模型四个层面定量拆解这场“负优化”。

---

## 基准性能全景（译自 `README.md`）

在 NVIDIA RTX A6000（Ampere 架构 GA102，Compute Capability 8.6）上，上游仓库 `README.md` 记录了全系列内核在 $M = N = K = 4096$ FP32 矩阵乘法下的吞吐量实测数据。注意原表按 4096×4096 实测 GFLOP/s 升序排列，因此 Kernel 7 与 Kernel 8 均落在 Kernel 6 之前：

![NVIDIA RTX A6000 上各版本 SGEMM 内核与 cuBLAS 跨矩阵尺寸的性能曲线（来自上游 README.md）](/assets/images/benchmark_results.png)

| 内核版本 | A6000 实测算力 (GFLOP/s) | 相对 cuBLAS 性能 | 相对 Kernel 6 变化 |
| :--- | ---: | ---: | ---: |
| 1: Naive | `309.0` | 1.3% | -98.3% |
| 2: GMEM Coalescing | `1986.5` | 8.5% | -89.1% |
| 3: SMEM Caching | `2980.3` | 12.8% | -83.7% |
| 4: 1D Blocktiling | `8474.7` | 36.5% | -53.5% |
| 5: 2D Blocktiling | `15971.7` | 68.7% | -12.4% |
| **7: Avoid Bank Conflicts (Linearize)** | **`16213.4`** | **69.7%** | **-11.1%** |
| 8: Avoid Bank Conflicts (Offset) | `16459.2` | 70.8% | -9.7% |
| 11: Double Buffering | `17278.3` | 74.3% | -5.3% |
| **6: Vectorized Mem Access** | **`18237.3`** | **78.4%** | **基线 (0.0%)** |
| 9: Autotuning | `19721.0` | 84.8% | +8.1% |
| 10: Warptiling | `21779.3` | 93.7% | +19.4% |
| 0: cuBLAS (FP32) | `23249.6` | 100.0% | +27.5% |

在 $4096 \times 4096$ 规模下，Kernel 7 仅测得 **16,213.4 GFLOP/s**（69.7% cuBLAS），较 Kernel 6 骤降 **2,023.9 GFLOP/s**（-11.1%），几乎把 Kernel 6 引入 `float4` 向量化与 `As` 转置所赚取的 +2,265.6 GFLOP/s 收益吞噬殆尽。

---

## 共享内存 32-Bank 机制与 Kernel 6 全量冲突审计

要理解 Kernel 7 试图修复什么、以及它究竟破坏了什么，必须先建立 Ampere（GA102）片上 Shared Memory（SMEM，共享内存）的精确硬件模型，并对 Kernel 6 的全部四个 SMEM 访存阶段做逐一审计。

### 1. Ampere 32-Bank Crossbar 与 128-bit 四相拆分

在 GA102 的每个 SM（Streaming Multiprocessor，流多处理器）中，共享内存按 32 个独立的 32-bit（4 字节）宽 SRAM Bank（存储体）循环交错编址。对于按 `float`（4 字节）索引的共享内存元素，其所属 Bank 编号为：

$$\text{bank}(\text{idx}_{\text{float}}) = \left\lfloor \frac{\text{addr}_{\text{byte}}}{4} \right\rfloor \bmod 32 = \text{idx}_{\text{float}} \bmod 32$$

片上 Crossbar（交叉开关）每时钟周期可从全部 32 个 Bank 中各服务 1 个 32-bit 请求，因此单个 SM 的共享内存理论峰值带宽为：

$$\text{BW}_{\text{SMEM/SM}} = 32\text{ banks} \times 4\text{ B/bank} = 128\text{ B/cycle}$$

共享内存访问的周期成本由三条核心硬件规则决定：

1. **同址广播免费（Broadcast / Multicast）**：同一 Warp（32 线程）内若多个 Lane 读取完全相同的字节地址，硬件只从对应 Bank 读取一次并免费广播给所有请求线程，产生 **0-way 冲突**。
2. **同 Bank 异址串行化（$k$-way Bank Conflict）**：若同一时钟周期内有 $k$ 个**不同**的 32-bit 字地址落入同一个 Bank，该请求被串行拆分为 $k$ 个周期完成，有效带宽衰减为峰值的 $1/k$。对于 32 个线程以常数步长 $s$（单位：`float`）访问互异地址 $a_l = a_0 + s \cdot l$ 的 32-bit 标量指令，由初等数论可得：
   $$\text{活跃 Bank 数} = \frac{32}{\gcd(s, 32)}, \qquad \text{冲突路数} = \gcd(s, 32)$$
3. **128-bit 指令四相拆分（`LDS.128` / `STS.128`）**：一条 128-bit 向量共享内存指令要求每个线程读写 16 字节（全 Warp 共 $32 \times 16 = 512$ 字节），超过单周期 128 字节的 Crossbar 上限。因此硬件将一条 `LDS.128` / `STS.128` 自动拆分为 **4 个 8 线程子事务（Quarter-Warp Wavefront）**：Lanes `0..7`、`8..15`、`16..23`、`24..31`。每个子事务请求 $8 \times 16 = 128$ 字节，无冲突时每相耗时 1 周期（4 周期完成全 Warp，但只占用 **1 个 MIO 指令发射槽位**）。

### 2. Kernel 6 四个 SMEM 访存阶段的全量审计

在默认启动参数 $BM = BN = 128$、$BK = TM = TN = 8$ 下，每个 Thread Block 包含 $(128 \times 128)/(8 \times 8) = 256$ 个线程（8 个 Warp），线程二维坐标映射为：

- `threadCol = threadIdx.x % 16`（范围 $0\dots 15$）
- `threadRow = threadIdx.x / 16`（范围 $0\dots 15$）

这意味着任意一个 Warp（以 Warp 0 为例）内部，Lanes `0..15` 共享 `threadRow = 0` 且遍历 `threadCol = 0..15`；Lanes `16..31` 共享 `threadRow = 1` 且同样遍历 `threadCol = 0..15`。逐一检查 Kernel 6 的四个 SMEM 访问阶段：

| 访存阶段 | 代码位置与指令形态 | Bank 映射分析 | 冲突与带宽结论 |
| :--- | :--- | :--- | :--- |
| **A. 写 `As`**（转置存储） | 4 条标量 `STS` | Warp $w$ 内 `innerRowA = 16w + \lfloor l/2 \rfloor`，`innerColA = l \bmod 2`；因 $BM = 128 \equiv 0 \pmod{32}$，$\text{bank}(l) = (16w + \lfloor l/2 \rfloor) \bmod 32$ | 偶数 Lane $2k$ 与奇数 Lane $2k+1$ 撞同 Bank、地址差 512 float → **2-way 写冲突**（K7 未修改） |
| **B. 写 `Bs`**（直接向量存） | 1 条 `STS.128` | Warp $w$ 内 `innerRowB = w`，`innerColB = l`；每 8 线程子事务连续覆盖 32 个 float，双射命中全部 32 个 Bank | **0-way 冲突**，满载 **128 B/cycle** |
| **C. 读 `As`**（加载 `regM`） | 每 `dotIdx` 2 条 `LDS.128` | Lanes `0..15` 齐读 `threadRow = 0`（Bank `0..3` / `4..7`），Lanes `16..31` 齐读 `threadRow = 1`（Bank `8..11` / `12..15`），两组 Bank 互不重叠 | 硬件广播直接服务 → **0-way 冲突** |
| **D. 读 `Bs`**（加载 `regN`） | 每 `dotIdx` 2 条 `LDS.128` | 步长 `TN = 8`；第一相 Lanes `0..3` 与 Lanes `4..7` 绕回模 32 后撞在同一组 16 个 Bank 上 | **2-way 读冲突**，仅激活 16/32 Bank（**64 B/cycle**） |

阶段 D 正是 Kernel 7 试图消除的目标冲突源。考察 Kernel 6 内层循环第一条 `LDS.128`（读取 `i = 0..3`）的第一个 8 线程子事务（Lanes `0..7`，对应 `threadCol = 0..7`）：

| Warp Lane (`threadCol`) | 访问 `Bs` 行内下标 (`i = 0..3`) | 命中 Bank 编号 ($\bmod 32$) | 冲突状态 |
| :---: | :---: | :---: | :--- |
| Lane 0 (`0`) | `0, 1, 2, 3` | `0, 1, 2, 3` | 与 Lane 4 碰撞 |
| Lane 1 (`1`) | `8, 9, 10, 11` | `8, 9, 10, 11` | 与 Lane 5 碰撞 |
| Lane 2 (`2`) | `16, 17, 18, 19` | `16, 17, 18, 19` | 与 Lane 6 碰撞 |
| Lane 3 (`3`) | `24, 25, 26, 27` | `24, 25, 26, 27` | 与 Lane 7 碰撞 |
| Lane 4 (`4`) | `32, 33, 34, 35` | `0, 1, 2, 3` | **2-way Conflict** |
| Lane 5 (`5`) | `40, 41, 42, 43` | `8, 9, 10, 11` | **2-way Conflict** |
| Lane 6 (`6`) | `48, 49, 50, 51` | `16, 17, 18, 19` | **2-way Conflict** |
| Lane 7 (`7`) | `56, 57, 58, 59` | `24, 25, 26, 27` | **2-way Conflict** |

Bank `4..7, 12..15, 20..23, 28..31` 对应各线程的 `i = 4..7`，在第一条 `LDS.128` 执行期间完全闲置；而 Lanes `4..7` 的 `i = 0..3` 绕回模 32 后正好与 Lanes `0..3` 撞车。于是该 `LDS.128` 每个 8 线程子事务仅用到 16/32 个 Bank，需要 2 个 Bank 周期完成（有效带宽 64 B/cycle）。

---

## 完整源码与启动封装

### 1. 内核完整源码：`src/kernels/7_kernel_resolve_bank_conflicts.cuh`

以下为 `siboehm/SGEMM_CUDA` 仓库中 Kernel 7 的完整原始代码（逐字保留）：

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

### 2. 启动配置封装：`src/runner.cu`（第 241–263 行）

```cpp
void runSgemmResolveBankConflicts(int M, int N, int K, float alpha, float *A,
                                  float *B, float beta, float *C) {
  const uint BK = 8;
  const uint TM = 8;
  const uint TN = 8;
  if (M >= 128 and N >= 128) {
    const uint BM = 128;
    const uint BN = 128;
    dim3 gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
    dim3 blockDim((BM * BN) / (TM * TN));
    sgemmResolveBankConflicts<BM, BN, BK, TM, TN>
        <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  } else {
    // this is a hacky solution to the underlying problem
    // of not having proper bounds checking in the kernel
    const uint BM = 64;
    const uint BN = 64;
    dim3 gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
    dim3 blockDim((BM * BN) / (TM * TN));
    sgemmResolveBankConflicts<BM, BN, BK, TM, TN>
        <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  }
}
```

---

## 逐行源码解析：线性化（Linearize）重排与硬编码局限

对照 `6_kernel_vectorize.cuh`，Kernel 7 的全部改动仅限于 **`Bs` 写入端（第 55–60 行）** 与 **`Bs` 读取端（第 73–75 行）**，`As` 转置加载、外积计算以及 `C` 的 `float4` 向量化写回均与 Kernel 6 保持逐字一致：

```diff
- reinterpret_cast<float4 *>(&Bs[innerRowB * BN + innerColB * 4])[0] =
-     reinterpret_cast<float4 *>(&B[innerRowB * N + innerColB * 4])[0];
+ // "linearize" Bs while storing it
+ tmp = reinterpret_cast<float4 *>(&B[innerRowB * N + innerColB * 4])[0];
+ Bs[((innerColB % 2) * 4 + innerRowB * 8 + 0) * 16 + innerColB / 2] = tmp.x;
+ Bs[((innerColB % 2) * 4 + innerRowB * 8 + 1) * 16 + innerColB / 2] = tmp.y;
+ Bs[((innerColB % 2) * 4 + innerRowB * 8 + 2) * 16 + innerColB / 2] = tmp.z;
+ Bs[((innerColB % 2) * 4 + innerRowB * 8 + 3) * 16 + innerColB / 2] = tmp.w;
```

```diff
  for (uint i = 0; i < TN; ++i) {
-   regN[i] = Bs[dotIdx * BN + threadCol * TN + i];
+   regN[i] = Bs[(dotIdx * 8 + i) * 16 + threadCol];
  }
```

### 1. 索引重排的数学等价性：行内 $16 \times 8 \to 8 \times 16$ 局部转置

在默认配置 $BN = 128,\; TN = 8,\; BK = 8$ 下，共享内存 `Bs` 共存放 $BK \times BN = 8 \times 128 = 1024$ 个 `float`。每行 128 个元素逻辑上划分给 $BN / TN = 16$ 个 `threadCol`（范围 $0\dots 15$），每个 `threadCol` 负责其中连续的 $TN = 8$ 列（局部列索引 $i \in [0, 7]$）。

- **GMEM 读取坐标**：第 56 行每个线程用 `float4` 从全局内存加载 `B[r, c]` 的 4 个连续元素，其中：
  $$r = \text{innerRowB} = \left\lfloor \frac{\text{threadIdx.x}}{32} \right\rfloor \in [0, 7], \qquad c = 4 \cdot \text{innerColB} + j \in [0, 127]$$
  这里 $\text{innerColB} = \text{threadIdx.x} \bmod 32 \in [0, 31]$，$j \in \{0, 1, 2, 3\}$ 对应 `tmp.x/y/z/w`。
- **将列号 $c$ 拆分为 `(threadCol, i)`**：由于每个线程负责 $TN = 8$ 列，正好覆盖 2 个连续的 `float4` 向量，因此：
  $$\text{threadCol} = \left\lfloor \frac{c}{8} \right\rfloor = \left\lfloor \frac{4 \cdot \text{innerColB} + j}{8} \right\rfloor = \left\lfloor \frac{\text{innerColB}}{2} \right\rfloor$$
  $$i = c \bmod 8 = (\text{innerColB} \bmod 2) \cdot 4 + j$$
- **写入下标与读取下标的双射验证**：将上两式代入第 57–60 行的 `Bs` 写入下标，立即得到：
  $$\text{idx}_{\text{store}} = \big((\text{innerColB} \bmod 2) \cdot 4 + \text{innerRowB} \cdot 8 + j\big) \cdot 16 + \left\lfloor \frac{\text{innerColB}}{2} \right\rfloor = (r \cdot 8 + i) \cdot 16 + \text{threadCol}$$
  这与内层循环第 74 行的读取下标 `Bs[(dotIdx * 8 + i) * 16 + threadCol]`（其中 `dotIdx` 对应行号 $r$）严格一一对应。

从张量布局的角度看，Kernel 7 把 `Bs` 从 Kernel 6 的三维视图 `[BK][BN / TN][TN]` = `[8][16][8]`，在线性化写入时沿后两维转置为了 **`[BK][TN][BN / TN]` = `[8][8][16]`**，使得同一 `dotIdx`、同一局部索引 `i` 下，相邻 `threadCol` 所需的元素在内存中连续排布。

### 2. 硬编码常量与小矩阵回退分支的越界隐患

源码第 57–60 行和第 74 行直接硬编码了常量 `8`（代表 `TN`）与 `16`（代表 `BN / TN`），而非使用模板参数 `TN` 与 `BN / TN`。在 `runner.cu` 中，当矩阵尺寸满足 $M < 128$ 或 $N < 128$ 时，宿主端会回退到 `BM = 64, BN = 64` 分支：

- 此时 `__shared__ float Bs[BK * BN]` 仅分配 $8 \times 64 = 512$ 个 `float`，`BN / TN = 8`。
- 然而第 74 行依然按跨度 `16` 访问 `Bs[(dotIdx * 8 + i) * 16 + threadCol]`，当 `dotIdx = 7, i = 7, threadCol = 7` 时下标高达 $(7 \times 8 + 7) \times 16 + 7 = 1015 \ge 512$，构成共享内存越界访问（同时 64 个线程在单次 `float4` 加载中也只填充了 `Bs` 的前 4 行）。因此 Kernel 7 仅在 `BM = BN = 128, BK = TM = TN = 8` 的主路径下成立。

---

## PTX / SASS 指令级分析与 MIO 队列账本

Kernel 7 的核心矛盾在于：**通过标量重排把 `Bs` 读取的冲突路数从 2-way 降到 0-way，却在 PTX / SASS 层面付出了四重高昂代价。**

### 1. 读取端：确实 0-way 冲突，但 `LDS.128` 退化为 4 倍标量 `LDS` 且有效带宽零增长

在 Kernel 6 中，内层循环对单个线程而言连续读取 8 个元素 `Bs[dotIdx * 128 + threadCol * 8 + i]`（`i = 0..7`），且起始偏移 `threadCol * 8` 保证 16 字节对齐。NVCC 后端自动将这 8 次 `float` 读取合并为 **2 条 128-bit 向量指令 `LDS.128`**（PTX 为 `ld.shared.v4.f32`）：

```ptx
// Kernel 6 内层循环读取 Bs（单 dotIdx 步，编译器自动向量化）
ld.shared.v4.f32  {rN0, rN1, rN2, rN3}, [bs_addr + 0];    // SASS: LDS.128
ld.shared.v4.f32  {rN4, rN5, rN6, rN7}, [bs_addr + 16];   // SASS: LDS.128
```

而在 Kernel 7 中，同一线程访问 `i` 与 `i + 1` 的地址跨度变为 **16 个 `float`（64 字节）**，不再连续。编译器完全失去向量化条件，只能逐元素生成 **8 条独立的 32-bit 标量 `LDS` 指令**（PTX 为 `ld.shared.f32`）：

```ptx
// Kernel 7 内层循环读取 Bs（单 dotIdx 步，被迫退化为 8 条标量加载）
ld.shared.f32  rN0, [bs_addr + 0];     // SASS: LDS (stride = 64B)
ld.shared.f32  rN1, [bs_addr + 64];    // SASS: LDS
ld.shared.f32  rN2, [bs_addr + 128];   // SASS: LDS
ld.shared.f32  rN3, [bs_addr + 192];   // SASS: LDS
ld.shared.f32  rN4, [bs_addr + 256];   // SASS: LDS
ld.shared.f32  rN5, [bs_addr + 320];   // SASS: LDS
ld.shared.f32  rN6, [bs_addr + 384];   // SASS: LDS
ld.shared.f32  rN7, [bs_addr + 448];   // SASS: LDS
```

关键悖论出现在**有效 Bank 利用率**的计算上：

- 在一个 32 线程 Warp 内，`threadCol = threadIdx.x % 16` 只有 **16 个互异取值**，Lanes `16..31` 与 Lanes `0..15` 读取完全相同的 `Bs` 元素。因此每 `dotIdx` 步全 Warp 总计只需从 `Bs` 读取 $16 \times 8 = 128$ 个互异 `float`（**512 字节**）。
- **Kernel 6（2 条 `LDS.128`，2-way 冲突）**：每条 `LDS.128` 服务 64 个互异 `float`（256 字节）。受 2-way 冲突限制，每周期激活 **16/32 个 Bank（64 B/cycle）**，读完 512 字节需 $512 / 64 = 8$ 个 Bank 周期，仅发射 **2 条指令**。
- **Kernel 7（8 条标量 `LDS`，0-way 冲突）**：每条标量 `LDS` 中，Lanes `0..15` 命中 16 个连续 Bank（偶数 `i` 为 Bank `0..15`，奇数 `i` 为 Bank `16..31`），Lanes `16..31` 触发硬件广播。尽管报告为 **0-way 冲突**，但每周期**依然只激活 16/32 个 Bank（64 B/cycle）**！读完同样 512 字节仍需 $8$ 个 Bank 周期，却发射了 **8 条标量 `LDS` 指令**。

换言之，Kernel 7 在读取端实现了“零带宽增益 + 4 倍指令膨胀”。

### 2. 写入端：失去 `STS.128`，反而新引入 2-way 写冲突

在 Kernel 6 中，写入 `Bs` 是一条完美无冲突的 `STS.128`（PTX `st.shared.v4.f32`），满载 128 B/cycle。而在 Kernel 7 中，`tmp.x/y/z/w` 被分散写入步长为 16 个 `float`（64 字节）的四个地址，写入被迫拆解为 **4 条标量 `STS` 指令**（PTX `st.shared.f32`），并附带额外的位运算/移位地址计算。

更严重的是，对 Warp $w$（固定 `innerRowB = w`，`innerColB = l` $\in [0, 31]$）校验写入分量 $j \in \{0, 1, 2, 3\}$ 时的共享内存下标：

$$\text{idx}_j(l) = \big(8w + 4(l \bmod 2) + j\big) \cdot 16 + \left\lfloor \frac{l}{2} \right\rfloor = 128w + 64(l \bmod 2) + 16j + \left\lfloor \frac{l}{2} \right\rfloor$$

对 32 取模（由于 $128w \equiv 0 \pmod{32}$ 且 $64(l \bmod 2) \equiv 0 \pmod{32}$）：

$$\text{bank}_j(l) = \left(16j + \left\lfloor \frac{l}{2} \right\rfloor\right) \bmod 32$$

- 当 $j \in \{0, 2\}$ 时，$\text{bank}_j(l) = \lfloor l/2 \rfloor \in [0, 15]$；
- 当 $j \in \{1, 3\}$ 时，$\text{bank}_j(l) = 16 + \lfloor l/2 \rfloor \in [16, 31]$。

在全部 4 条标量 `STS` 指令中，偶数 Lane $2k$ 与奇数 Lane $2k+1$ 始终映射到**同一个 Bank**，写入地址却相差 64 个 `float`（256 字节），导致原本 0-way 冲突的 `STS.128` 退化成了 **4 条各带 2-way 写冲突的标量 `STS`**！

### 3. 每 Warp / 每 K-Tile（$BK = 8$）全量指令与 MIO 压力账本

将单个 Warp 在一次外层 `bkIdx` 迭代（$BK = 8$）内的全部共享内存与计算指令汇总对比：

| 统计维度（每 Warp / 每 K-Tile 迭代） | Kernel 6 | Kernel 7 | 变化对比 |
| :--- | :---: | :---: | :--- |
| `As` 写 SMEM（GMEM $\to$ SMEM 转置） | 4 条标量 `STS` (2-way) | 4 条标量 `STS` (2-way) | 不变 |
| `Bs` 写 SMEM（GMEM $\to$ SMEM） | **1 条 `STS.128` (0-way)** | **4 条标量 `STS` (2-way)** | 指令数 **4.0×**，且新增 2-way 写冲突 |
| `As` 读 SMEM（$8$ 步 `dotIdx` 合计） | 16 条 `LDS.128` (0-way) | 16 条 `LDS.128` (0-way) | 不变 |
| `Bs` 读 SMEM（$8$ 步 `dotIdx` 合计） | **16 条 `LDS.128` (2-way)** | **64 条标量 `LDS` (0-way)** | 指令数 **4.0×**，有效读带宽仍为 64 B/cycle |
| **总 SMEM 访存指令数（`LDS` + `STS`）** | **37 条** | **88 条** | **+137.8% (2.38×)** |
| 外积计算指令数（`FFMA`） | 512 条 | 512 条 | 不变 |
| **`FFMA` / SMEM 指令比** | **13.84 : 1** | **5.82 : 1** | 计算/访存指令比腰斩 |

在 Ampere SM 微架构中，4 个 Warp Scheduler（线程束调度器）共享容量有限的 **MIO（Memory Input/Output）指令队列**，所有 `LDS` / `STS` 指令均须入队等待 LSU（Load/Store Unit）派发。当每轮 K-Tile 的 SMEM 指令总数从 37 条骤增至 88 条时：

1. **MIO 队列严重节流（`Stall MIO Throttle`）**：高频密集的标量 `LDS` 迅速填满 MIO 队列，迫使 Warp Scheduler 暂停发射后续指令。
2. **指令发射槽位与记分牌竞争**：每个 Warp Scheduler 每周期仅能发射 1 条指令；多出的 51 条 SMEM 指令及配套整数偏移运算直接挤占 `FFMA` 的发射窗口，并拉长寄存器依赖链的记分牌等待（`Stall Short Scoreboard`）。

---

## Roofline 模型视角：为何消除冲突未带来任何算力收益

结合 RTX A6000（GA102）的双层 Roofline 参数，可以从算术强度（Arithmetic Intensity，AI）上直接定位 Kernel 7 退化的结构性根源：

1. **全局内存（GMEM）层 Roofline**：
   - 每个 Block Tile（$BM = BN = 128,\; BK = 8$）执行浮点运算 $2 \times 128 \times 128 \times 8 = 262{,}144\text{ FLOPs}$，从 GMEM 读取 $(128 \times 8 + 8 \times 128) \times 4 = 8{,}192\text{ B}$，Tile 级算术强度为：
     $$\text{AI}_{\text{GMEM, tile}} = \frac{262{,}144\text{ FLOPs}}{8{,}192\text{ B}} = 32.0\text{ FLOP/B}$$
   - 在 $4096 \times 4096 \times 4096$ 规模下，叠加 L2 Cache 跨 Block 复用后，整卡问题级算术强度高达 $2 \times 4096^3 / (3 \times 4096^2 \times 4) \approx 682.7\text{ FLOP/B}$，远高于 RTX A6000 的 GMEM 拐点（$30{,}000\text{ GFLOP/s} \div 768\text{ GB/s} \approx 39.1\text{ FLOP/B}$）。因此 K6 与 K7 均不属于 GMEM 带宽瓶颈，且两者的 GMEM 访存量完全一致。
2. **共享内存（SMEM）层 Roofline（单 SM 视角）**：
   - RTX A6000 单个 SM 具备 128 个 FP32 CUDA Core，理论峰值算力为 $128 \times 2 = 256\text{ FLOP/cycle/SM}$；SMEM 峰值带宽为 $128\text{ B/cycle/SM}$，因此 SMEM Roofline 拐点为：
     $$\text{Ridge}_{\text{SMEM}} = \frac{256\text{ FLOP/cycle}}{128\text{ B/cycle}} = 2.0\text{ FLOP/B}$$
   - 考察单个 32 线程 Warp 在一次 `dotIdx` 迭代中的工作量：
     - 浮点计算量：$32 \times (TM \times TN) \times 2 = 32 \times 64 \times 2 = 4{,}096\text{ FLOPs}$（在单 SM 峰值下需 $4{,}096 / 256 = 16$ 个计算周期）。
     - 唯一共享内存读字节数（计入广播合并）：`As` 读取 $2 \times 8 \times 4 = 64\text{ B}$，`Bs` 读取 $16 \times 8 \times 4 = 512\text{ B}$，再加上按 $BK = 8$ 均摊的 SMEM 写入 $128\text{ B}$，合计 $704\text{ B}$。
     - SMEM 有效算术强度：
       $$\text{AI}_{\text{SMEM}} = \frac{4{,}096\text{ FLOPs}}{704\text{ B}} \approx 5.82\text{ FLOP/B} \gg 2.0\text{ FLOP/B}$$
   - 即使 `Bs` 读取因 2-way 冲突或半幅 Bank 激活导致带宽减半至 64 B/cycle，读完 512 字节也只需 $512 / 64 = 8$ 个 SMEM 周期，仍远低于 16 个计算周期。

Roofline 计算彻底揭示了真相：**Kernel 6 在 RTX A6000 上并非受限于 SMEM 字节带宽，而是受限于指令发射效率、MIO 队列调度与访存延迟隐藏。** Kernel 7 不仅没有提升 `Bs` 的 SMEM 有效带宽（仍为 64 B/cycle），反而将 SMEM 发射指令数暴增 2.38 倍并在写端凭空制造 2-way 冲突，直接恶化了指令发射与 MIO 队列这一真正瓶颈，最终导致实测算力从 `18,237.3` 滑落至 `16,213.4 GFLOP/s`。

---

## 工程启示

- **Bank Conflict 路数不是终极指标，活跃 Bank 数与向量指令宽度才是**：消除 Bank Conflict 只有在同步提升每周期活跃 Bank 数（例如从 16/32 提升至 32/32）且不破坏 128-bit 向量化指令时，才能转化为真实吞吐量收益。
- **宁可保留带 2-way 冲突的 `LDS.128`，也不要退化为 4 倍数量的标量 `LDS`**：在 Ampere 及后续架构中，MIO 指令队列容量与 Warp Scheduler 发射带宽是稀缺资源，单条宽指令对发射槽位的节省往往压倒标量零冲突的微弱收益。
- **兼得 `LDS.128` 与 0-way 冲突的现代路径**：在后续章节的 [Kernel 10（Warptiling）](../k10-warptiling/) 中，通过重构 Block $\to$ Warp $\to$ Thread 三级分块来优化 Warp 局部性与寄存器供给；而在工业级 GEMM 库（如 CUTLASS / CuTe）中，则通过在 16 字节向量粒度上实施 **XOR Swizzle（异或交错地址映射）**，在不拆散连续 4 个 `float` 对齐的前提下打散同相 8 线程的 Bank 分布，从而真正同时实现 `LDS.128` / `STS.128` 与 0-way Bank Conflict。

---

<div class="next-section" markdown="1">

线性化布局虽然把 `Bs` 读冲突压到了 0-way，却因毁掉 `LDS.128` / `STS.128` 并引入 2-way 写冲突而慢了 11.1%。在下一章 **[Part 8：Kernel 8 Extra-Col 列填充与 bank_calc.py →](../k8-bank-extra-col/)** 中，我们将继续剖析 Simon Boehm 的第二套方案——行尾填充 `extraCols = 5`，看传统教科书 Padding 为何同样落入 16 字节对齐与跨度碰撞的陷阱。

</div>
