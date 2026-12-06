在 [Part 7（Kernel 7：共享内存线性化重排）](../k7-bank-conflicts/) 中，Simon Boehm 通过将共享内存 `Bs` 沿后两维局部转置，虽然把读取端的 Shared Memory Bank Conflict（共享内存存储体冲突）降至 0-way，却因彻底摧毁 `LDS.128` / `STS.128` 向量指令并引入 2-way 写冲突，导致吞吐量跌至 `16,213.4 GFLOP/s`（比 [Kernel 6](../k6-vectorize/) 慢 11.1%）。作为第二套对比实验，Simon Boehm 在 **Kernel 8**（`src/kernels/8_kernel_bank_extra_col.cuh`）中转而采用教科书上经典的**额外列填充**（Extra-Col Padding）方案——给 `Bs` 的每一行末尾追加 `extraCols = 5` 个填充元素，并在仓库中保留了配套离线计算脚本 `scripts/bank_calc.py`。

在博客原文中，Simon Boehm 同样跳过了 Kernel 8，仅在 Kernel 9 标题旁注中一笔带过<d-footnote>原文出自 `siboehm.com/articles/22/CUDA-MMM` 的 Kernel 9 标题旁注（Sidenote 48）：“I skipped kernels 7 and 8, which I wrote while figuring out how to best eliminate shared memory bank conflicts. They eliminate the conflicts but were overall still slower, so I won’t cover them here.”</d-footnote>：

> “我跳过了 Kernel 7 和 Kernel 8，这两个内核是我研究如何最佳消除共享内存 Bank Conflict 时写的。它们消除了冲突，但整体运行速度反而更慢，因此这里不再展开讨论。”

实测结果显示，在 NVIDIA RTX A6000（$4096 \times 4096$ FP32）上，Kernel 8 吞吐量为 **16,459.2 GFLOP/s**（70.8% cuBLAS），较 Kernel 7 小幅回升 `245.8 GFLOP/s`（+1.5%），但仍落后 Kernel 6（`18,237.3 GFLOP/s`）达 **9.7%**。更值得深究的是其背后的微架构反直觉现象：**`extraCols = 5` 不仅在数学上对 `Bs` 的行内读取冲突完全无效，反而因打破 16 字节对齐制造了更严重的 4-way 读/写冲突；它之所以仍比 Kernel 7 略快，纯粹是因为偶数步保住了部分 `LDS.128` / `LDS.64` 宽指令，降低了 MIO（Memory Input/Output）队列发射压力。** 本章完整呈现上游源码、启动封装、基准数据与 `bank_calc.py`，并从 32-Bank 模运算、PTX / SASS 汇编形态与双层 Roofline 模型逐层剖析。

---

## 基准性能全景（译自 `README.md`）

上游仓库 `siboehm/SGEMM_CUDA` 的 `README.md` 记录了全部 12 个内核在 NVIDIA RTX A6000（Ampere 架构 GA102，Compute Capability 8.6）上的基准评测结果。原表按 $4096 \times 4096$ 矩阵规模下的实测 GFLOP/s 升序排列，Kernel 7 与 Kernel 8 均位于 Kernel 6 之前：

![NVIDIA RTX A6000 上各版本 SGEMM 内核与 cuBLAS 跨矩阵尺寸的性能曲线（来自上游 README.md）](/assets/images/benchmark_results.png)

| 内核版本 | A6000 实测算力 (GFLOP/s) | 相对 cuBLAS 性能 | 相对 Kernel 6 变化 |
| :--- | ---: | ---: | ---: |
| 1: Naive | `309.0` | 1.3% | -98.3% |
| 2: GMEM Coalescing | `1986.5` | 8.5% | -89.1% |
| 3: SMEM Caching | `2980.3` | 12.8% | -83.7% |
| 4: 1D Blocktiling | `8474.7` | 36.5% | -53.5% |
| 5: 2D Blocktiling | `15971.7` | 68.7% | -12.4% |
| 7: Avoid Bank Conflicts (Linearize) | `16213.4` | 69.7% | -11.1% |
| **8: Avoid Bank Conflicts (Offset)** | **`16459.2`** | **70.8%** | **-9.7%** |
| 11: Double Buffering | `17278.3` | 74.3% | -5.3% |
| **6: Vectorized Mem Access** | **`18237.3`** | **78.4%** | **基线 (0.0%)** |
| 9: Autotuning | `19721.0` | 84.8% | +8.1% |
| 10: Warptiling | `21779.3` | 93.7% | +19.4% |
| 0: cuBLAS (FP32) | `23249.6` | 100.0% | +27.5% |

复现与剖析流程（译自上游 `README.md` 的 Setup 说明）：

1. 安装依赖：CUDA Toolkit 12、Python（含 Seaborn）、CMake、Ninja（见 `environment.yml`）。
2. 在 `CMakeLists.txt` 中按目标 GPU 的 Compute Capability 配置 NVCC 编译参数（例如 `set(CUDA_COMPUTE_CAPABILITY 80)`）。
3. 编译构建：`mkdir build && cd build && cmake .. && cmake --build .`
4. 运行 Kernel 8：`DEVICE=<device_id> ./sgemm 8`
5. 使用 NVIDIA Nsight Compute（`ncu`）采集硬件计数器与 Bank Conflict 报告：`make profile KERNEL=8`

---

## 完整源码与启动封装

### 1. 内核完整源码：`src/kernels/8_kernel_bank_extra_col.cuh`

以下为 `siboehm/SGEMM_CUDA` 仓库中 Kernel 8 的完整原始实现（全部 103 行逐字保留）：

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

### 2. 启动配置封装：`src/runner.cu`（第 265–287 行）

宿主端启动参数与 Kernel 6、Kernel 7 保持完全一致，主路径采用 $BM = BN = 128$、$BK = TM = TN = 8$，每个 Thread Block 包含 $(128 \times 128) / (8 \times 8) = 256$ 个线程（8 个 Warp）：

```cpp
void runSgemmResolveBankExtraCol(int M, int N, int K, float alpha, float *A,
                                 float *B, float beta, float *C) {
  const uint BK = 8;
  const uint TM = 8;
  const uint TN = 8;
  if (M >= 128 and N >= 128) {
    const uint BM = 128;
    const uint BN = 128;
    dim3 gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
    dim3 blockDim((BM * BN) / (TM * TN));
    sgemmResolveBankExtraCol<BM, BN, BK, TM, TN>
        <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  } else {
    // this is a hacky solution to the underlying problem
    // of not having proper bounds checking in the kernel
    const uint BM = 64;
    const uint BN = 64;
    dim3 gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
    dim3 blockDim((BM * BN) / (TM * TN));
    sgemmResolveBankExtraCol<BM, BN, BK, TM, TN>
        <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  }
}
```

---

## 逐行源码解析：`extraCols = 5` 与 Kernel 6 的精确差异

将 `8_kernel_bank_extra_col.cuh` 与基线 [Kernel 6（`6_kernel_vectorize.cuh`）](../k6-vectorize/) 逐行比对，全部修改仅集中在 `Bs` 的共享内存声明、写入与读取三处；`As` 的转置加载、$8 \times 8$ 寄存器外积计算以及 `C` 的 `float4` 向量化写回均原封不动：

```diff
   // allocate space for the current blocktile in smem
   __shared__ float As[BM * BK];
-  __shared__ float Bs[BK * BN];
+  const int extraCols = 5;
+  __shared__ float Bs[BK * (BN + extraCols)];
```

```diff
-    reinterpret_cast<float4 *>(&Bs[innerRowB * BN + innerColB * 4])[0] =
-        reinterpret_cast<float4 *>(&B[innerRowB * N + innerColB * 4])[0];
+    tmp = reinterpret_cast<float4 *>(&B[innerRowB * N + innerColB * 4])[0];
+    Bs[innerRowB * (BN + extraCols) + innerColB * 4 + 0] = tmp.x;
+    Bs[innerRowB * (BN + extraCols) + innerColB * 4 + 1] = tmp.y;
+    Bs[innerRowB * (BN + extraCols) + innerColB * 4 + 2] = tmp.z;
+    Bs[innerRowB * (BN + extraCols) + innerColB * 4 + 3] = tmp.w;
```

```diff
       for (uint i = 0; i < TN; ++i) {
-        regN[i] = Bs[dotIdx * BN + threadCol * TN + i];
+        regN[i] = Bs[dotIdx * (BN + extraCols) + threadCol * TN + i];
       }
```

逐项检查这三处改动的静态属性：

1. **共享内存容量与 Occupancy（占用率）影响**：
   - `As` 保持 $128 \times 8 = 1{,}024$ 个 `float`（4,096 B）；
   - `Bs` 从 $8 \times 128 = 1{,}024$ 个 `float`（4,096 B）扩大至 $8 \times (128 + 5) = 1{,}064$ 个 `float`（4,256 B），仅增加 160 字节（+3.9%）；
   - 单 Block 总共享内存用量由 8,192 B 微增至 8,352 B。在 GA102（每 SM 最高 100 KB SMEM、最多 48 个常驻 Warp）上，该增量远未触及 SMEM 容量上限，不会降低线程块占用率。
2. **模板参数通用性与小矩阵分支说明**：
   - 相比 Kernel 7 在代码中硬编码了跨度 `16` 与 `8`，Kernel 8 全程使用模板参数 `BN + extraCols` 与 `TN`，不会在 `BM = BN = 64` 分支上因跨度硬编码触发 `Bs` 下标越界；不过与 Kernel 6、Kernel 7 相同，当 `runner.cu` 回退到 `BM = BN = 64` 时，Block 仅有 64 个线程，单次 `float4` 加载仅覆盖 `As` 的前 32 行与 `Bs` 的前 4 行，因此主测试路径始终对应 `BM = BN = 128` 的大矩阵配置。
3. **设计初衷**：
   - 在 [Kernel 7](../k7-bank-conflicts/) 将 `Bs` 线性重排后，读取端连续访问被彻底拆散，完全丧失了向量化机会。Kernel 8 试图保留每行内部 `threadCol * TN + i`（`i = 0..7`）连续排布的结构，仅通过在行尾附加与 32 互质的填充列 `extraCols = 5`（行跨度变为 $128 + 5 = 133$），寄希望于错开 Bank 编号以消除冲突。

---

## 共享内存 Bank 冲突与 16 字节对齐双重失效证明

在 Ampere（GA102）SM 中，共享内存由 32 个 32-bit（4 字节）宽的 SRAM Bank 循环交错组成，按 `float` 索引的 Bank 映射为 $\text{bank}(\text{idx}) = \text{idx} \bmod 32$，Crossbar（交叉开关）单周期峰值带宽为 $32 \times 4 = 128\text{ B/cycle}$。同时，128-bit 向量访存指令（`LDS.128` / `STS.128`）要求起始地址严格满足 **16 字节（即 4 个 `float`）对齐**，64-bit 指令（`LDS.64`）要求 **8 字节（2 个 `float`）对齐**。

以此硬件约束检验 Kernel 8 的写入端与读取端，会发现 `extraCols = 5` 触发了**写入端恶化**与**读取端双重失效**。

### 1. 写入端（`B → Bs`，第 56–60 行）：丧失 `STS.128` 并新引入 4-way 写冲突

在主路径 $BM = BN = 128$、$BK = TM = TN = 8$ 下，256 个线程构成 8 个 Warp（编号 $w \in [0, 7]$），每个 Warp 内的 32 个 Lane（编号 $l \in [0, 31]$）计算得到：

$$\text{innerRowB} = \left\lfloor \frac{\text{threadIdx.x}}{32} \right\rfloor = w, \qquad \text{innerColB} = \text{threadIdx.x} \bmod 32 = l$$

即同一个 Warp 内的全部 32 个线程共同写入 `Bs` 的同一行 `w`，每个线程把从全局内存经 `LDG.E.128` 读回的 `float4`（`tmp.x/y/z/w`）写入行内偏移 `4l + j`（$j \in \{0, 1, 2, 3\}$）。

**第一重打击：16 字节对齐被破坏，无法使用 `STS.128`。**

第 $w$ 行的行首偏移为 $133w$ 个 `float`（$532w$ 字节）。由于 $133 \bmod 4 = 1$：

- 只有 $w \in \{0, 4\}$ 两行满足 16 字节对齐；
- 其余 6 个 Warp（$w \in \{1, 2, 3, 5, 6, 7\}$）的行首地址均不是 16 字节的整数倍，硬件禁止对其执行 128-bit 向量存储（强行 `reinterpret_cast<float4 *>` 会直接触发 `misaligned address` 运行时异常）。

因此源码第 57–60 行被迫将 `float4` 拆解为 4 次独立的 32-bit 标量赋值，NVCC 编译出 **4 条标量 `STS` 指令**（PTX 为 `st.shared.f32`）。

**第二重打击：步长 4 标量写引发 4-way Bank Conflict，写带宽暴跌至峰值的 25%。**

考察第 $w$ 个 Warp 在执行第 $j$ 条标量 `STS` 指令时，Lane $l$ 写入的共享内存下标与 Bank 编号（注意 $133 \equiv 5 \pmod{32}$）：

$$\text{idx}_j(w, l) = 133w + 4l + j$$

$$\text{bank}_j(w, l) = (5w + 4l + j) \bmod 32$$

对同一个 Warp 而言，$5w + j$ 是全 Warp 共享的常数，相邻 Lane 之间的 Bank 步长为 $s = 4$。由初等数论可得：

$$\text{冲突路数} = \gcd(4, 32) = 4\text{-way}, \qquad \text{活跃 Bank 数} = \frac{32}{\gcd(4, 32)} = 8 / 32$$

具体而言，Lane $l$、$l + 8$、$l + 16$、$l + 24$ 写入 4 个互异地址（相距 $32, 64, 96$ 个 `float`），却精准撞在同一个 Bank 上。以 Warp 0 写入 `tmp.x`（$w = 0, j = 0$）为例：

| 冲突组 | 发起写入的 4 个 Lane | 写入 `Bs` 下标（`float`） | 命中 Bank 编号 | 冲突状态 |
| :---: | :---: | :---: | :---: | :--- |
| 组 0 | `0, 8, 16, 24` | `0, 32, 64, 96` | **Bank 0** | **4-way Conflict** |
| 组 1 | `1, 9, 17, 25` | `4, 36, 68, 100` | **Bank 4** | **4-way Conflict** |
| 组 2 | `2, 10, 18, 26` | `8, 40, 72, 104` | **Bank 8** | **4-way Conflict** |
| 组 3 | `3, 11, 19, 27` | `12, 44, 76, 108` | **Bank 12** | **4-way Conflict** |
| 组 4 | `4, 12, 20, 28` | `16, 48, 80, 112` | **Bank 16** | **4-way Conflict** |
| 组 5 | `5, 13, 21, 29` | `20, 52, 84, 116` | **Bank 20** | **4-way Conflict** |
| 组 6 | `6, 14, 22, 30` | `24, 56, 88, 120` | **Bank 24** | **4-way Conflict** |
| 组 7 | `7, 15, 23, 31` | `28, 60, 92, 124` | **Bank 28** | **4-way Conflict** |

其余 24 个 Bank 在该条 `STS` 执行期间完全闲置！原本在 Kernel 6 中只需 **1 条 0-way 冲突的 `STS.128`**（4 个 8 线程子事务各 1 周期，共 4 个 Bank 周期，满载 128 B/cycle），在 Kernel 8 中退化成了 **4 条各带 4-way 冲突的标量 `STS`**（共需 $4 \times 4 = 16$ 个 Bank 周期，写带宽骤降至 32 B/cycle），甚至比 Kernel 7 的 2-way 写冲突（8 个 Bank 周期，64 B/cycle）还慢一倍。

### 2. 读取端（`Bs → regN`，第 73–75 行）：行尾填充对行内冲突恒等无效且加剧碰撞

再考察内层循环对 `Bs` 的读取（其中 `threadCol = threadIdx.x % 16` $\in [0, 15]$，`TN = 8`）：

```cpp
for (uint i = 0; i < TN; ++i) {
  regN[i] = Bs[dotIdx * (BN + extraCols) + threadCol * TN + i];
}
```

**一般性数学证明（任意行尾填充 $\Delta = \text{extraCols} \ge 0$ 均无效）：**

在任意一次固定的 `dotIdx` 迭代中，同一 Warp 内的全部 32 个线程执行完全相同的 `dotIdx`。设行尾填充列数为任意非负整数 $\Delta$（Kernel 8 中 $\Delta = 5$），则各线程读取元素的 Bank 编号为：

$$\text{bank}(\text{dotIdx}, \text{threadCol}, i) = \Big(\big(128 + \Delta\big) \cdot \text{dotIdx} + 8 \cdot \text{threadCol} + i\Big) \bmod 32 = \Big(\underbrace{(\Delta \cdot \text{dotIdx}) \bmod 32}_{\text{全 Warp 公共常数偏移 } C} + 8 \cdot \text{threadCol} + i\Big) \bmod 32$$

由于 $C = (\Delta \cdot \text{dotIdx}) \bmod 32$ 对同一 Warp 内的 32 个线程取**完全相同的值**，它仅仅对 32 个 Bank 编号做了一次整体循环平移，**丝毫不改变任意两个线程之间的 Bank 差值**：

$$\text{bank}(\text{dotIdx}, \text{threadCol}_a, i) - \text{bank}(\text{dotIdx}, \text{threadCol}_b, i) \equiv 8(\text{threadCol}_a - \text{threadCol}_b) \pmod{32}$$

由此可以直接得出一条确定性结论：**行尾列填充仅对“跨行访问”（同一 Warp 内不同线程访问不同行）有效；对于 Kernel 8 这种同一 Warp 齐读同一行 `dotIdx` 的行内步长访问，无论 `extraCols` 取 1、5 还是任何整数，都绝无可能消除 Bank 碰撞。** 具体分为两种情形：

- 若 $\Delta \equiv 0 \pmod{4}$（例如 `extraCols = 4`）：每行起始地址仍保持 16 字节对齐，编译器维持 `LDS.128` 与 `STS.128`，冲突仍为 Kernel 6 的 2-way，属于零收益、纯浪费 SMEM 的空操作。
- 若 $\Delta \not\equiv 0 \pmod{4}$（如 Kernel 8 的 `extraCols = 5` 或常见的 `extraCols = 1`）：不仅未能消除 2-way 冲突，反而按 `dotIdx mod 4` 的周期性破坏了 6/8 行上的 16 字节对齐，迫使编译器把 `LDS.128` 降级为 `LDS.64` 和标量 `LDS`——**而从 `LDS.128` 降级到 `LDS.64` / 标量 `LDS` 后，单次访存事务覆盖的 `threadCol` 跨度扩大，冲突路数反而从 2-way 恶化为 4-way！**

对 `BK = 8` 全部展开后的 8 步 `dotIdx` 逐一验算如下：

| `dotIdx` | 行首偏移 `dotIdx * 133`（`float`） | 起始地址对齐 | 公共 Bank 平移 $C$ | 编译器可生成的最宽指令 | 单步 `Bs` 加载指令数 | 单相覆盖 `threadCol` 集合 | 读取端冲突路数与活跃 Bank |
| :---: | :---: | :---: | :---: | :--- | :---: | :---: | :--- |
| `0` | `0` | **16 B** | `0` | `ld.shared.v4.f32`（`LDS.128`） | **2** | 8 线程/相（`0..7` / `8..15`） | 2-way（16/32 Bank，64 B/cycle） |
| `1` | `133` | 4 B | `5` | `ld.shared.f32`（标量 `LDS`） | **8** | 32 线程同发（含 16 个互异 `threadCol`） | **4-way**（仅 4/32 Bank，16 B/cycle） |
| `2` | `266` | 8 B | `10` | `ld.shared.v2.f32`（`LDS.64`） | **4** | 16 线程/相（全部 `0..15`） | **4-way**（仅 8/32 Bank，32 B/cycle） |
| `3` | `399` | 4 B | `15` | `ld.shared.f32`（标量 `LDS`） | **8** | 32 线程同发（含 16 个互异 `threadCol`） | **4-way**（仅 4/32 Bank，16 B/cycle） |
| `4` | `532` | **16 B** | `20` | `ld.shared.v4.f32`（`LDS.128`） | **2** | 8 线程/相（`0..7` / `8..15`） | 2-way（16/32 Bank，64 B/cycle） |
| `5` | `665` | 4 B | `25` | `ld.shared.f32`（标量 `LDS`） | **8** | 32 线程同发（含 16 个互异 `threadCol`） | **4-way**（仅 4/32 Bank，16 B/cycle） |
| `6` | `798` | 8 B | `30` | `ld.shared.v2.f32`（`LDS.64`） | **4** | 16 线程/相（全部 `0..15`） | **4-way**（仅 8/32 Bank，32 B/cycle） |
| `7` | `931` | 4 B | `3` | `ld.shared.f32`（标量 `LDS`） | **8** | 32 线程同发（含 16 个互异 `threadCol`） | **4-way**（仅 4/32 Bank，16 B/cycle） |

为什么 `dotIdx = 1, 3, 5, 7` 退化为标量 `LDS` 后，冲突反而从 2-way 恶化成了 **4-way**？

- 在 `LDS.128` 中，硬件按 8 线程（Quarter-Warp）拆分发射，第一相仅含 `threadCol = 0..7`，因此只有相距 4 的两组（如 `0` 与 `4`）碰撞，呈现 **2-way 冲突**（16/32 Bank 活跃）；
- 一旦退化为 32-bit 标量 `LDS`，全 Warp 32 个线程在同一个周期同时发起请求（Lanes `0..15` 覆盖全部 16 个互异 `threadCol`，Lanes `16..31` 与前者同址广播）。此时 `threadCol ∈ {0, 4, 8, 12}` 四个互异地址全部撞在 Bank `(C + i) mod 32`，`{1, 5, 9, 13}` 全部撞在 Bank `(C + 8 + i) mod 32`，以此类推——**整条指令仅激活 4/32 个 Bank（16 B/cycle），冲突直接翻倍为 4-way！**
- 同理，在 `dotIdx = 2, 6` 的 `LDS.64` 中，硬件按 16 线程（Half-Warp）拆分为两相，第一相 Lanes `0..15` 同样一次性包含全部 16 个 `threadCol`，每相激活 8/32 个 Bank（32 B/cycle），同样触发 **4-way 冲突**。

---

## PTX / SASS 指令级分析、MIO 队列账本与 Roofline 模型

### 1. 展开循环后的 PTX / SASS 指令形态对比

在 `BK = 8` 这一编译期常量循环完全展开后，Kernel 8 对 `Bs` 的存储与三类对齐步长的加载在 PTX / SASS 层面呈现如下结构：

```ptx
// 1. B -> Bs 写入端（所有 Warp 均被迫拆为 4 条标量写，各带 4-way 冲突）
ld.global.v4.f32   {t0, t1, t2, t3}, [b_gmem_addr];    // SASS: LDG.E.128
st.shared.f32      [bs_store_addr + 0],  t0;           // SASS: STS (4-way conflict)
st.shared.f32      [bs_store_addr + 4],  t1;           // SASS: STS (4-way conflict)
st.shared.f32      [bs_store_addr + 8],  t2;           // SASS: STS (4-way conflict)
st.shared.f32      [bs_store_addr + 12], t3;           // SASS: STS (4-way conflict)

// 2. Bs -> regN 读取端：dotIdx = 0, 4（16B 对齐，保住 2 条 LDS.128，2-way 冲突）
ld.shared.v4.f32   {rN0, rN1, rN2, rN3}, [bs_row04 + 0];   // SASS: LDS.128
ld.shared.v4.f32   {rN4, rN5, rN6, rN7}, [bs_row04 + 16];  // SASS: LDS.128

// 3. Bs -> regN 读取端：dotIdx = 2, 6（仅 8B 对齐，退化为 4 条 LDS.64，4-way 冲突）
ld.shared.v2.f32   {rN0, rN1}, [bs_row26 + 0];         // SASS: LDS.64
ld.shared.v2.f32   {rN2, rN3}, [bs_row26 + 8];         // SASS: LDS.64
ld.shared.v2.f32   {rN4, rN5}, [bs_row26 + 16];        // SASS: LDS.64
ld.shared.v2.f32   {rN6, rN7}, [bs_row26 + 24];        // SASS: LDS.64

// 4. Bs -> regN 读取端：dotIdx = 1, 3, 5, 7（仅 4B 对齐，退化为 8 条标量 LDS，4-way 冲突）
ld.shared.f32      rN0, [bs_row1357 + 0];              // SASS: LDS (4/32 banks)
ld.shared.f32      rN1, [bs_row1357 + 4];              // SASS: LDS (4/32 banks)
ld.shared.f32      rN2, [bs_row1357 + 8];              // SASS: LDS (4/32 banks)
ld.shared.f32      rN3, [bs_row1357 + 12];             // SASS: LDS (4/32 banks)
ld.shared.f32      rN4, [bs_row1357 + 16];             // SASS: LDS (4/32 banks)
ld.shared.f32      rN5, [bs_row1357 + 20];             // SASS: LDS (4/32 banks)
ld.shared.f32      rN6, [bs_row1357 + 24];             // SASS: LDS (4/32 banks)
ld.shared.f32      rN7, [bs_row1357 + 28];             // SASS: LDS (4/32 banks)
```

### 2. 每 Warp / 每 K-Tile（$BK = 8$）全量指令与 Bank 周期账本

将单个 Warp 在一次外层 `bkIdx` 迭代（$BK = 8$）内的共享内存指令数、Bank 周期下界与计算指令数横向对比 Kernel 6、Kernel 7 与 Kernel 8：

| 对比维度（每 Warp / 每 K-Tile 迭代，$BM=BN=128, BK=TM=TN=8$） | Kernel 6（Vectorize） | Kernel 7（Linearize） | Kernel 8（Extra-Col = 5） |
| :--- | :--- | :--- | :--- |
| `Bs` 共享内存占用 | `1024` floats（4.00 KB） | `1024` floats（4.00 KB） | `1064` floats（4.16 KB） |
| `As` 写 SMEM（GMEM → SMEM 转置） | 4 条标量 `STS`（2-way） | 4 条标量 `STS`（2-way） | 4 条标量 `STS`（2-way） |
| `Bs` 写 SMEM（GMEM → SMEM） | **1 条 `STS.128`（0-way）** | 4 条标量 `STS`（2-way）+ 重排算术 | 4 条标量 `STS`（**4-way**） |
| `As` 读 SMEM（8 步 `dotIdx` 合计） | 16 条 `LDS.128`（0-way） | 16 条 `LDS.128`（0-way） | 16 条 `LDS.128`（0-way） |
| `Bs` 读 SMEM（8 步 `dotIdx` 合计） | **16 条 `LDS.128`（2-way）** | 64 条标量 `LDS`（0-way） | **44 条混合指令**（4 `LDS.128` + 8 `LDS.64` + 32 `LDS`） |
| **总 SMEM 访存指令数（`LDS` + `STS`）** | **37 条** | 88 条（**2.38×**） | **68 条**（**1.84×**，比 K7 少 20 条） |
| 外积计算指令数（`FFMA`） | 512 条 | 512 条 | 512 条 |
| **`FFMA` / SMEM 指令比** | **13.84 : 1** | 5.82 : 1 | **7.53 : 1** |
| `Bs` 读 SMEM 有效带宽与 Bank 周期下界（读 4,096 B 互异数据） | 64 B/cycle → **64 周期** | 64 B/cycle → **64 周期** | 均值 **23.3 B/cycle** → **176 周期** |
| A6000 实测性能（$4096^2$ FP32） | **18,237.3 GFLOP/s（78.4%）** | 16,213.4 GFLOP/s（69.7%） | **16,459.2 GFLOP/s（70.8%）** |

### 3. 双层 Roofline 与微架构诊断：为何冲突更重的 K8 反而略快于 K7？

借助 RTX A6000（GA102）的双层 Roofline 模型，可以同时回答两个关键问题：

1. **为什么 Kernel 8 比 Kernel 6 慢了 9.7%（-1,778.1 GFLOP/s）？**
   - **GMEM 层 Roofline（三者完全相同）**：单个 Block Tile 计算 $2 \times 128 \times 128 \times 8 = 262{,}144\text{ FLOPs}$，从 GMEM 加载 $(128 \times 8 + 8 \times 128) \times 4 = 8{,}192\text{ B}$，Tile 级算术强度为 $32.0\text{ FLOP/B}$；在 $4096^3$ 规模下经 L2 Cache 复用后整卡算术强度高达 $682.7\text{ FLOP/B}$，远超 A6000 的 GMEM 拐点（$30{,}000\text{ GFLOP/s} \div 768\text{ GB/s} \approx 39.1\text{ FLOP/B}$），因此 GMEM 并非差异来源。
   - **SMEM 层 Roofline（结构性翻转）**：GA102 单 SM 具备 128 个 FP32 CUDA Core，理论峰值算力为 $256\text{ FLOP/cycle/SM}$；SMEM Crossbar 理论峰值带宽为 $128\text{ B/cycle/SM}$，对应 SMEM Roofline 拐点为 $2.0\text{ FLOP/B}$。
   - 单个 Warp 在 1 轮 K-Tile（$BK = 8$）中执行 $32 \times 64 \times 8 \times 2 = 32{,}768\text{ FLOPs}$，在单 SM 峰值下对应 **$32{,}768 / 256 = 128$ 个计算周期**。
   - 在 Kernel 6 中，`Bs` 8 步读取的互异字节数为 $8 \times 512 = 4{,}096\text{ B}$，以 64 B/cycle 只需 **64 个 Bank 周期**，加上 `As` 读写与 `Bs` 写入总计约 92 个 Bank 周期，低于 128 个计算周期，尚有充足隐藏空间。
   - 而在 Kernel 8 中，`Bs` 8 步读取的 Bank 周期下界暴增至：
     $$T_{\text{Bs, read}} = \underbrace{2 \times \frac{512}{64}}_{\text{dotIdx}=0,4} + \underbrace{2 \times \frac{512}{32}}_{\text{dotIdx}=2,6} + \underbrace{4 \times \frac{512}{16}}_{\text{dotIdx}=1,3,5,7} = 16 + 32 + 128 = 176\text{ cycles}$$
     平均有效读带宽仅 $4{,}096 / 176 \approx 23.3\text{ B/cycle}$！再计入 `Bs` 写入的 16 个 Bank 周期与 `As` 读写的 24 个周期，每轮 K-Tile 的 SMEM Bank 周期下界高达 **216 周期**，**直接反超了 128 个 FP32 计算周期**！与此同时，SMEM 访存指令数从 37 条攀升至 68 条（+83.8%），使 Kernel 8 陷入 **SMEM Crossbar 串行化 + MIO 队列节流**的双重瓶颈。

2. **为什么 Bank 冲突更严重的 Kernel 8（`16,459.2 GFLOP/s`），实测反而略快于 0 读冲突的 Kernel 7（`16,213.4 GFLOP/s`）？**
   - 这恰恰印证了 Ampere SM 上 **MIO 指令队列容量与 Warp Scheduler 指令发射槽位**的决定性权重：
   - Kernel 7 每轮 K-Tile 需要向 MIO 队列塞入 **88 条**共享内存指令，且在 `Bs` 写入端附带密集的 `innerColB % 2`、`innerColB / 2` 位移/乘加地址计算，将 `FFMA / SMEM` 指令比压低到 `5.82 : 1`，导致严重的 `Stall MIO Throttle` 与指令发射拥堵；
   - Kernel 8 凭借在 `dotIdx = 0, 4` 保住 `LDS.128`、在 `dotIdx = 2, 6` 保住 `LDS.64`，将每轮 K-Tile 的 SMEM 指令总数削减了 **20 条（-22.7%，降至 68 条）**，把 `FFMA / SMEM` 指令比拉回 `7.53 : 1`，且读写地址计算仅需线性常数步长，无需非线性重排算术。MIO 发射压力的缓解足以抵消更重的 Bank 串行化惩罚，最终让 Kernel 8 以 `+245.8 GFLOP/s` 的微弱优势领先于 Kernel 7。

---

## 配套实验脚本：`scripts/bank_calc.py`（Bank Conflict 离线模拟器）

上游仓库在 `scripts/bank_calc.py` 中保留了 Simon Boehm 构思列填充方案时编写的 Python 离线模拟脚本，用于对比行跨度 32（无填充）与行跨度 33（+1 列填充）下单个 32 线程 Warp 的 Bank 分布与最大冲突路数。

### 1. 完整源码：`scripts/bank_calc.py`

以下为上游仓库中 `scripts/bank_calc.py` 的全部 33 行原始代码（逐字保留）：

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

### 2. 脚本数学模型、精确输出与源码笔误勘正

1. **脚本中的线程到二维坐标映射（跨行访存模型）**：
   - 脚本遍历 Warp 内的 32 个线程 `i = 0..31`，设 `ITEMS_PER_WARP = 8`，并在外层仅检查 `c = 0`（`range(1)`），计算每个线程访问的 `(row, col)`：
     $$\text{row}(i) = \left\lfloor \frac{8i}{16} \right\rfloor = \left\lfloor \frac{i}{2} \right\rfloor \in [0, 15], \qquad \text{col}(i) = (8i) \bmod 16 = \begin{cases} 0, & i\text{ 为偶数} \\ 8, & i\text{ 为奇数} \end{cases}$$
   - 这对应 **32 个线程横跨 16 个不同行**，每行仅有 2 个线程，分别读取该行的第 0 列与第 8 列。

2. **两种行跨度的精确统计结果**：
   - **`banks_naive`（行跨度 32，无填充）**：$(32r + c) \bmod 32 = c \bmod 32$，与行号 $r$ 完全无关。16 个偶数线程全部命中 **Bank 0**，16 个奇数线程全部命中 **Bank 8**，统计输出为：
     `Bank conflicts (Step 0): 16, banks accessed: 2/32`（**16-way 冲突**，仅利用 2/32 个 Bank）。
   - **`banks_one_extra`（行跨度 33，+1 列填充）**：$(33r + c) \bmod 32 = (r + c) \bmod 32$。16 个偶数线程（$c = 0$）依次落入 Bank `0..15`，16 个奇数线程（$c = 8$）依次落入 Bank `8..23`；其中 Bank `0..7` 与 `16..23` 各被访问 1 次，仅 Bank `8..15` 重叠 2 次，统计输出为：
     `Bank conflicts (Step 0): 2, banks accessed: 24/32`（冲突从 **16-way 骤降至 2-way**，活跃 Bank 数从 `2/32` 跃升至 **`24/32`**）。
   - 若将脚本中的填充列数改为 Kernel 8 所用的 `+5`（即 `lambda r, c: (r * 37 + c) % 32`），由于 $\gcd(5, 32) = 1$ 且 $5 \times 13 \equiv 1 \pmod{32}$，同余方程 $5(r_1 - r_2) \equiv 8 \pmod{32}$ 在 $r_1, r_2 \in [0, 15]$ 上同样恰有 8 组解（$r_1 - r_2 = 8$），因此统计结果同样是 **2-way 冲突、24/32 个 Bank 活跃**。

3. **上游草稿脚本中的一处函数签名笔误**：
   - 注意第 7 行定义为单参数函数 `def printBankConflicts(bank_fun):`，而第 30 行与第 33 行调用时多传入了行宽参数 `printBankConflicts(banks_naive, 32)` 与 `printBankConflicts(banks_one_extra, 33)`。直接执行会抛出：
     ```text
     TypeError: printBankConflicts() takes 1 positional argument but 2 were given
     ```
   - 删除调用处多余的第二个实参（改为 `printBankConflicts(banks_naive)` 与 `printBankConflicts(banks_one_extra)`）即可正常运行并复现上述统计结果。这也直观印证了该脚本是作者在实验迭代过程中随手编写的验证草稿。

### 3. 离线脚本与 Kernel 8 真实访存的本质错位

对照 `bank_calc.py` 与 `8_kernel_bank_extra_col.cuh`，可以一针见血地定位此次实验失利的认知根源：

| 对比维度 | `scripts/bank_calc.py` 模拟场景 | `8_kernel_bank_extra_col.cuh` 真实 `Bs` 读取 |
| :--- | :--- | :--- |
| 同一 Warp 内线程的**行号**变化 | `row = i // 2` 随线程号遍取 `0..15`（**跨行访问**） | 全 Warp 共享同一个 `dotIdx`（**单行访问**） |
| 同一 Warp 内线程的**列号**变化 | 仅取 `{0, 8}` 两列 | `threadCol * 8 + i` 按步长 8 横跨全行 128 列 |
| 行尾增加 `extraCols` 的数学效应 | 给不同行引入不同偏移 `(r * extraCols) mod 32`，**有效打散冲突** | 给全 Warp 加上相同常数 `(dotIdx * extraCols) mod 32`，**零打散效果** |
| 16 字节向量对齐约束 | 脚本按 32-bit 标量模型计算，未建模 `LDS.128` / `STS.128` 对齐 | 真实内核高度依赖 16B 对齐；`extraCols = 5` 摧毁 `STS.128` 与 6/8 步 `LDS.128` |

简言之，**`bank_calc.py` 验证成功的是“跨行同列访存”场景，而 Kernel 8 把该结论直接套用到了“同行跨步访存 + 128-bit 向量化”场景**，最终两头落空。

---

## 工程结论：Padding 的适用边界与现代替代路径

综合 Kernel 6、Kernel 7 与 Kernel 8 的完整对照实验，可以沉淀出三条在 CUDA 高性能算子开发中反复成立的硬准则：

1. **行尾 Padding（Extra-Col）只对跨行访存有效，且与 `float4` 向量化存在天然张力**：
   - 在共享内存矩阵转置（列读行写）等**跨行访问**场景中，经典 `+1`（标量）或 `+4`（向量化，以 16 字节为单位错开，在行宽为 128 字节整数倍时需配合布局重构）填充能够立竿见影地消除 32-way / 16-way 冲突；
   - 但在**同行步长读取**场景中，行尾填充属于恒等平移，对冲突零作用；若填充列数不是 4 的倍数（如 `extraCols = 5`），更会直接击穿 `LDS.128` / `STS.128` 对齐前提。
2. **不要为消除单个 Profiler 告警而牺牲 128-bit 向量指令**：
   - Kernel 7 与 Kernel 8 从两个不同方向验证了同一规律：在 Ampere 及更新架构中，保住 `LDS.128` / `STS.128` 以维持高 `FFMA / SMEM` 指令比、避免 MIO 队列节流，优先级远高于盲目消灭 2-way Bank Conflict。
3. **兼得 128-bit 向量化与 0-way 冲突的现代方案**：
   - 在本项目的下一阶段演进中，[Kernel 9（自动调优）](../k9-autotuning/) 与 [Kernel 10（Warptiling）](../k10-warptiling/) 果断放弃了对 `Bs` 的标量重排与非对齐填充，保留完整的 128-bit 向量化访存，转而通过扩大分块维度、搜索最优寄存器/SMEM 配比与引入 Warp 级分块将算力推升至 `21,779.3 GFLOP/s`（93.7% cuBLAS）；
   - 而在工业级 GEMM 库（如 CUTLASS / CuTe）中，若需彻底消灭 `LDS.128` 残余冲突，则会在 **16 字节（`float4`）原子粒度**上施加 **XOR Swizzle（异或交错地址映射）**——每 4 个连续 `float` 内部保持 16 字节严格对齐，仅通过高位地址异或置换不同 `float4` 向量所在的 Bank 组，从而在不增加任何标量指令的前提下同时实现 `LDS.128` / `STS.128` 与 0-way Bank Conflict。

---

<div class="next-section" markdown="1">

Kernel 7 与 Kernel 8 两条“硬消 Bank Conflict”的支线实验到此收官：二者均因牺牲 128-bit 向量化与 MIO 发射效率而落后于 Kernel 6。在下一章 **[Part 9：Kernel 9 模板化参数与自动调优（Autotuning） →](../k9-autotuning/)** 中，我们将回归 Kernel 6 的向量化基线，通过全面模板参数化与自动化网格搜索，把实测算力从 `18,237.3 GFLOP/s` 一举拉升至 **`19,721.0 GFLOP/s`（84.8% cuBLAS）**。

</div>
