在 Kernel 5 通过二维块分块（2D Blocktiling）将性能推升至约 16 TFLOP/s 后，GPU 性能分析器显示 Warp 仍频繁因内存流水线拥塞而停顿。本节完整翻译 Simon Boehm 原文关于 **Kernel 6（向量化共享内存与全局内存访存）** 的开发日志，并附上 `src/kernels/6_kernel_vectorize.cuh` 完整源码与逐段中文注解。通过将共享内存中的 `As` 矩阵转置以触发编译器自动生成 128-bit `LDS.128` 指令，并借助 `reinterpret_cast<float4 *>` 向编译器承诺全局内存的 128-bit 对齐以生成 `LDG.E.128` / `STG.E.128` 指令，SGEMM 性能在最终基准测试中跃升至 **18,237.3 GFLOP/s（18.24 TFLOP/s，达到 cuBLAS 的 78.4%）**。

## Kernel 6：向量化 SMEM 与 GMEM 访存

我此前已经暗示过的第一个优化，就是对 `As` 进行**转置（Transpose）**。这样做能够让我们使用向量化的共享内存加载指令（在 SASS 汇编中为 `LDS.128`）从 `As` 中读取数据。下图给出了与 Kernel 5 相同的三层内循环可视化示意图，唯一区别在于 `As` 在共享内存中已经以转置后的布局存放：

![Kernel 6 中 As 在共享内存内转置后的三层内循环与 dotIdx 展开示意图：现在从 As 加载 regM 也能与 Bs 加载 regN 一样使用向量化 SMEM 加载（LDS.128）](/assets/images/kernel_6_As_transpose.png)

查看生成的汇编代码<d-footnote>原文此处附有 Godbolt 汇编对比链接（Compiler Explorer），展示了将 `As` 转置后，内层循环从 `As` 加载至寄存器阵列 `regM` 的 SASS 指令由原先的多条 32-bit `LDS` 变更为 128-bit 向量加载指令 `LDS.128`。</d-footnote>，我们可以看到：原先需要 32-bit `LDS` 指令来将 `As` 加载到寄存器中的操作，现在也变成了 128-bit 的 `LDS.128` 指令——与此前 `Bs` 的加载方式完全一致。仅这一项改动，就带来了约 **500 GFLOP/s**（约 **3%**）的加速。

接下来，我们将使用向量数据类型——具体来说是 `float4`——把所有针对全局内存（GMEM）的加载与写回操作全部向量化。

核心代码如下所示<d-footnote>原文此处附有完整 Kernel 6 的 Godbolt 链接，用于查看 `reinterpret_cast<float4 *>` 生成的 `LDG.E.128`、`STG.E.128` 与 `LDS.128` 等 SASS 汇编指令。</d-footnote>：

```cpp
float4 tmp =
    reinterpret_cast<float4 *>(&A[innerRowA * K + innerColA * 4])[0];
// 在 GMEM 到 SMEM 的搬运过程中顺带完成 A 的转置
As[(innerColA * 4 + 0) * BM + innerRowA] = tmp.x;
As[(innerColA * 4 + 1) * BM + innerRowA] = tmp.y;
As[(innerColA * 4 + 2) * BM + innerRowA] = tmp.z;
As[(innerColA * 4 + 3) * BM + innerRowA] = tmp.w;

reinterpret_cast<float4 *>(&Bs[innerRowB * BN + innerColB * 4])[0] =
    reinterpret_cast<float4 *>(&B[innerRowB * N + innerColB * 4])[0];
__syncthreads();
```

这使得原本的 32-bit 全局内存加载与存储指令（`LDG.E` 和 `STG.E`）被替换为了对应的 128-bit 宽指令（`LDG.E.128` 和 `STG.E.128`）。

起初我曾感到困惑，为什么下面这种写法：

```cpp
reinterpret_cast<float4 *>(&Bs[innerRowB * BN + innerColB * 4])[0] =
    reinterpret_cast<float4 *>(&B[innerRowB * N + innerColB * 4])[0];
```

会比手动展开这四次访存（或者使用 `#pragma unroll`）更快：

```cpp
Bs[innerRowB * BN + innerColB * 4 + 0] = B[innerRowB * N + innerColB * 4 + 0];
Bs[innerRowB * BN + innerColB * 4 + 1] = B[innerRowB * N + innerColB * 4 + 1];
Bs[innerRowB * BN + innerColB * 4 + 2] = B[innerRowB * N + innerColB * 4 + 2];
Bs[innerRowB * BN + innerColB * 4 + 3] = B[innerRowB * N + innerColB * 4 + 3];
```

按理说，编译器难道不应该能够把第二种写法自动合并，同样生成 128-bit 加载指令吗？

我认为原因在于：编译器无法验证传入 Kernel 的 `float* B` 指针是否满足 **128-bit 对齐**，而这正是使用 `LDG.E.128` 的硬性前提条件。因此，`reinterpret_cast` 的唯一作用，就是向编译器**承诺** `float* B` 指针在运行时一定是对齐的。<d-footnote>可以将其与共享内存（SMEM）加载作对比：在 SMEM 中编译器能够自动生成向量化加载指令（无需 `reinterpret_cast`），因为共享内存是由编译器而非用户代码管理的，编译器可以静态确定其起始地址与步长均满足 128-bit 对齐。</d-footnote>

Kernel 6 达到了 **19 TFLOP/s**<d-footnote>注：原文撰写阶段在 RTX A6000 上记录为约 19 TFLOP/s；在仓库 `README.md` 最终统一口径的 $4096 \times 4096 \times 4096$ FP32 基准测试表中，Kernel 6 实测为 **18,237.3 GFLOP/s（18.24 TFLOP/s）**，达到 cuBLAS（`23,249.6 GFLOP/s`）的 **78.4%**，相较 Kernel 5（`15,971.7 GFLOP/s`，68.7% cuBLAS）提升了 **+14.2%**。</d-footnote>。尽管如此，性能分析器依然暴露出不少问题区域和优化空间：我们遇到了**共享内存 Bank Conflict**（cuBLAS 避免了这一问题），当前的 **Occupancy（占用率）** 比实际所需的更高，而且我们还没有实现任何**双缓冲（Double Buffering）**（CUTLASS 文档似乎表明这项技术相当有效）。

不过在深入处理那些较复杂的问题之前，让我们先摘取一些触手可及的果实：对 Kernel 的分块参数进行**自动调优（Autotuning）**。

---

## 上游完整源码：`src/kernels/6_kernel_vectorize.cuh`

以下为 `siboehm/SGEMM_CUDA` 仓库中 Kernel 6 的完整原始代码：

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
__global__ void sgemmVectorize(int M, int N, int K, float alpha, float *A,
                               float *B, float beta, float *C) {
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

    reinterpret_cast<float4 *>(&Bs[innerRowB * BN + innerColB * 4])[0] =
        reinterpret_cast<float4 *>(&B[innerRowB * N + innerColB * 4])[0];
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
        regN[i] = Bs[dotIdx * BN + threadCol * TN + i];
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

### 配套启动配置（摘自 `src/runner.cu`）

```cpp
void runSgemmVectorize(int M, int N, int K, float alpha, float *A, float *B,
                       float beta, float *C) {
  const uint BK = 8;
  const uint TM = 8;
  const uint TN = 8;
  if (M >= 128 and N >= 128) {
    const uint BM = 128;
    const uint BN = 128;
    dim3 gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
    dim3 blockDim((BM * BN) / (TM * TN));
    sgemmVectorize<BM, BN, BK, TM, TN>
        <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  } else {
    const uint BM = 64;
    const uint BN = 64;
    dim3 gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
    dim3 blockDim((BM * BN) / (TM * TN));
    sgemmVectorize<BM, BN, BK, TM, TN>
        <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  }
}
```

---

## 源码逐段工程注解

1. **线程块与向量化搬运索引（第 79–97 行）**：
   - 在标准配置 $BM = BN = 128, BK = 8, TM = TN = 8$ 下，每个 Block 包含 $(128 \times 128) / (8 \times 8) = 256$ 个线程（即 8 个 Warp）。
   - `As` 与 `Bs` 各自恰好包含 $128 \times 8 = 1024$ 个 `float`，按每线程每次读取 1 个 `float4`（4 个 `float` = 128 bit）计算，256 个线程**单步即可填满整个 SMEM 分块**（$256 \times 4 = 1024$），因此 Kernel 5 中用于多轮搬运的 `strideA` / `strideB` 循环被完全移除。
   - `innerRowA = threadIdx.x / (BK / 4)` 将每 2 个连续线程映射至 `A` 的同一行（`innerColA` 取 `0` 或 `1`，分别负责列 `0..3` 与 `4..7`）；`innerRowB = threadIdx.x / (BN / 4)` 将每 32 个连续线程（恰好 1 个完整 Warp）映射至 `B` 的同一行（`innerColB` 取 `0..31`，覆盖整行 128 个 `float`）。
2. **`A` 的 128-bit 向量加载与就地转置写入（第 108–113 行）**：
   - 通过 `reinterpret_cast<float4 *>(&A[innerRowA * K + innerColA * 4])[0]` 发射单条 `LDG.E.128` 将 4 个连续 `float` 读入寄存器 `tmp`。
   - 随后将 `tmp.x`、`tmp.y`、`tmp.z`、`tmp.w` 拆开，按列主序偏移 `(innerColA * 4 + c) * BM + innerRowA` 写入 `As`。此时 `As` 在共享内存中的逻辑排布由 `[BM][BK]`（$128 \times 8$）转置为 `[BK][BM]`（$8 \times 128$）。
3. **`B` 的 128-bit 端到端向量化搬运（第 115–116 行）**：
   - `B` 无需转置，源地址与目标地址均通过 `reinterpret_cast<float4 *>` 直接完成 128-bit 读取与 128-bit 写入，分别编译为 `LDG.E.128` 与 `STS.128`。
4. **内层 `dotIdx` 循环触发双侧 `LDS.128` 自动向量化（第 124–138 行）**：
   - 由于 `As` 已转置为 `[BK][BM]`，第 127 行 `As[dotIdx * BM + threadRow * TM + i]` 随着 `i` 递增访问**连续地址**，且基址 `dotIdx * 128 + threadRow * 8` 为编译期可知的 16 字节对齐偏移，编译器自动将 8 次标量读合并为 2 条 `LDS.128`。
   - 第 130 行读取 `Bs` 同样生成 2 条 `LDS.128`，使每轮 `dotIdx` 的共享内存加载指令数从 Kernel 5 的 10 条（8 条 `LDS` + 2 条 `LDS.128`）骤降至 4 条 `LDS.128`。
5. **结果写回阶段（Epilogue）的向量化（第 142–158 行）**：
   - 写回 $C = \alpha AB + \beta C$ 时，`resIdxN` 以步长 4 推进，使用 `float4` 以 `LDG.E.128` 读取 `C` 的旧值，在寄存器中完成 4 路乘加更新，再以 `STG.E.128` 写回全局内存，将每线程写回阶段的 GMEM 访存指令数压缩为原来的 $1/4$。

---

## 基准性能对照（RTX A6000，$4096 \times 4096 \times 4096$ FP32）

| 版本 | 核心优化 | 实测算力（GFLOP/s） | 相对 cuBLAS | 相对上一版本增益 |
| :--- | :--- | ---: | ---: | ---: |
| Kernel 5 | 2D Blocktiling（$8\times 8$ 寄存器外积） | `15,971.7` | 68.7% | 基线 |
| Kernel 6（仅转置 `As`） | 启用 `As` 侧 `LDS.128` 自动向量化 | 约 `16,470`（+500） | ~70.8% | +3.1% |
| **Kernel 6（完整版）** | `As` 转置 + GMEM `float4`（`LDG/STG.E.128`） | **`18,237.3`** | **78.4%** | **+14.2%** |
| Kernel 0（cuBLAS） | NVIDIA 官方 FP32 参考实现 | `23,249.6` | 100.0% | — |
