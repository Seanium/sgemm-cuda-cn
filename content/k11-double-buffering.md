本章包含两大部分：首先完整译出 Simon Boehm 原著工作日志的收尾三节——**正在推进的工作（Kernel 11）**、**结语**与**延伸阅读与参考资料**；随后完整收录上游仓库 `siboehm/SGEMM_CUDA` 中的同步双缓冲实现 **`src/kernels/11_kernel_double_buffering.cuh`**、宿主端启动配置 **`src/runner.cu`** 以及自动调优脚本 **`scripts/kernel_11_autotuner.sh`**，并结合 RTX A6000 基准测试数据、Roofline 算术强度模型、SM 占用率公式与 PTX/SASS 微架构剖析，定量解释为何该内核的吞吐量从 [Kernel 10](../k10-warptiling/) 的 `21,779.3 GFLOP/s` 回落至 `17,278.3 GFLOP/s`（cuBLAS 的 74.3%）。

## 正在推进的工作：Kernel 11

如果后续有时间回到这篇文章继续推进，以下是我接下来会重点探索的几个方向：

1. **双缓冲**（Double Buffering），用于在计算与内存加载之间实现更充分的交错重叠。现阶段可以先参考 [CUTLASS Pipelining](https://github.com/NVIDIA/cutlass/blob/master/media/docs/efficient_gemm.md#pipelining)。在 CUTLASS 中，双缓冲是在两个存储层级上同时实施的：**GMEM $\Rightarrow$ SMEM**，以及 **SMEM $\Rightarrow$ 寄存器文件**（Register File）。
   - 在 Hopper 架构中，NVIDIA 引入了面向 **Warp 专业化**（Warp Specialization）的新指令，例如允许部分 Warp 使用比其他 Warp 更少的寄存器。将这种能力与“无需先经过寄存器、直接从 GMEM 加载数据到 SMEM”的专用指令结合起来，可以有效缓解寄存器压力。
2. **彻底消除 SMEM Bank Conflict**。这可以通过 [优化 SMEM 中的数据布局](https://github.com/NVIDIA/cutlass/blob/master/media/docs/implicit_gemm_convolution.md#shared-memory-layouts) 来实现。
3. **深入理解 [Triton](https://github.com/openai/triton) 中实现的 GEMM 内核**，具体方式是检视其编译生成的 PTX 代码。

## 结语

撰写这篇文章的体验与我此前那篇 [在 CPU 上优化 SGEMM](https://siboehm.com/articles/22/Fast-MMM-on-CPU) 的文章颇为相似：迭代式地优化 SGEMM，是深入理解硬件性能特征的最佳途径之一。在编写这些 CUDA 程序的过程中，令我感到意外的是——一旦我先为内核的预期运作方式画出一张清晰的可视化示意图，把实际代码写出来竟然出奇地轻松。

此外，**幂律**（Powerlaws）无处不在。我只用了两个周末就写完了前 6 个内核，达到峰值 FLOPs 的 80%（相对 cuBLAS）；而为了借助自动调优（Autotuning）和 Warptiling 把性能推进到 94%，我又额外花了四个周末。随着代码不断打磨，我在编写过程中获得的知识增量也呈现出明显的边际递减，因此我决定把追逐最后 6% 性能的工作留到以后再做。

本文的所有代码均已开源发布在 [GitHub](https://github.com/siboehm/SGEMM_CUDA) 上。

最后，衷心感谢 [Godbolt.org](https://godbolt.org/)（用于检视 PTX 与 SASS 汇编）和 [Excalidraw](https://excalidraw.com/)（用于绘制内核示意图）的作者们！这两款工具使用起来都是一种享受，极大地加快了我的学习速度。

---

## 延伸阅读与参考资料

- 我之所以开始撰写这篇工作日志，是因为偶然看到了 [wangzyon 的 GitHub 仓库](https://github.com/wangzyon/NVIDIA_SGEMM_PRACTICE)，最初我在他的内核基础上做实验，随后从零开始重写了全部代码。与此高度相关的还有这篇介绍 [CUTLASS 库的 NVIDIA 官方博客](https://developer.nvidia.com/blog/cutlass-linear-algebra-cuda/)。
- 必读官方文档：[CUDA Toolkit Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html) 与 [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide)。[Kernel Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) 则包含更多关于缓存、流水线等底层硬件细节，以及各项可采集性能指标的深入说明。
- ETH Zurich 教授 Onur Mutlu 在 YouTube 上公开了他的课程录像，与本文最相关的是 [Computer Architecture](https://www.youtube.com/playlist?list=PL5Q2soXY2Zi-Mnk1PxjEIG32HAGILkTOF)（计算机体系结构）和 [Acceleration on Heterogeneous Systems](https://www.youtube.com/playlist?list=PL5Q2soXY2Zi_OwkTgEyA6tk3UsoPBH737)（异构系统加速）。
- [*Understanding Latency Hiding on GPUs*](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/EECS-2016-143.pdf)（理解 GPU 上的延迟隐藏）：一篇博士论文（Vasily Volkov, 2016），深入探讨了如何设计工作负载以充分榨干内存带宽与计算吞吐。由于成文于 2016 年，文中仅覆盖较早期的 GPU 架构；关于 Warp 同步编程（warp-synchronous programming）的章节现已过时，现代写法请参阅 [Using CUDA Warp-Level Primitives](https://developer.nvidia.com/blog/using-cuda-warp-level-primitives/)。
- NVIDIA 工程师 Lei Mao 在其 [技术博客](https://leimao.github.io/tags/CUDA/) 上发布了大量高质量的 CUDA 内容，其中包括关于 [正确的 CUDA 错误处理实践](https://leimao.github.io/blog/Proper-CUDA-Error-Checking/) 的文章。
- 关于理解 SASS 汇编，目前似乎尚无成体系的优质官方资料；官方文档可查阅 [CUDA Binary Utilities](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html)。更具实操价值的途径可能是研读开源 SASS 汇编器，例如 Da Yan 开发的 [turingas](https://github.com/daadaada/turingas)。
- 我也在持续收集兼具可读性与高性能的 CUDA 代码范例以供学习：
  - ONNX Runtime 的 [CUDA Provider](https://github.com/microsoft/onnxruntime/tree/main/onnxruntime/core/providers/cuda)，例如其 [Softmax 的 Warp 级实现](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/core/providers/cuda/math/softmax_warpwise_impl.cuh)。
  - NVIDIA 的开源库 [CUTLASS](https://github.com/NVIDIA/cutlass)，例如其 [GEMM 设备端实现](https://github.dev/NVIDIA/cutlass/blob/master/include/cutlass/gemm/device/gemm.h)——该实现利用双缓冲预取最内层维度，而这正是我当前内核中尚未补齐的一环。

---

## RTX A6000 全内核基准测试与性能回落全景

尽管博客正文在 Kernel 10 处暂告一段落，上游仓库 `siboehm/SGEMM_CUDA` 实际提交并测试了 **Kernel 11**（`11_kernel_double_buffering.cuh`）。以下为上游 `README.md` 在 **NVIDIA RTX A6000**（Ampere GA102）上测得的完整性能对比图与 $4096 \times 4096$ FP32 SGEMM 基准表：

![RTX A6000 上全部 11 个手写 SGEMM 内核与 cuBLAS 的跨尺寸吞吐量对比曲线（来源：siboehm/SGEMM_CUDA README.md）](assets/images/benchmark_results.png)

对于 $M = N = K = 4096$ 的单精度矩阵乘法，总浮点运算量为 $2 \times 4096^3 = 137{,}438{,}953{,}472\text{ FLOPs} \approx 137.44\text{ GFLOP}$。按吞吐量从低到高排列（保留上游 `README.md` 原始顺序与精确数值），各内核实测表现如下：

| Kernel | 吞吐量（GFLOP/s） | 相对 cuBLAS 性能 | $4096^2$ 等效耗时（ms） | 相对 Kernel 10 变化 |
| :--- | ---: | ---: | ---: | ---: |
| 1: Naive | `309.0` | 1.3% | 444.79 | -98.6% |
| 2: GMEM Coalescing | `1,986.5` | 8.5% | 69.19 | -90.9% |
| 3: SMEM Caching | `2,980.3` | 12.8% | 46.12 | -86.3% |
| 4: 1D Blocktiling | `8,474.7` | 36.5% | 16.22 | -61.1% |
| 5: 2D Blocktiling | `15,971.7` | 68.7% | 8.61 | -26.7% |
| 7: Avoid Bank Conflicts (Linearize) | `16,213.4` | 69.7% | 8.48 | -25.6% |
| 8: Avoid Bank Conflicts (Offset) | `16,459.2` | 70.8% | 8.35 | -24.4% |
| **11: Double Buffering** | **`17,278.3`** | **74.3%** | **7.95** | **-20.7%** |
| 6: Vectorized Mem Access | `18,237.3` | 78.4% | 7.54 | -16.3% |
| 9: Autotuning | `19,721.0` | 84.8% | 6.97 | -9.5% |
| 10: Warptiling | `21,779.3` | 93.7% | 6.31 | 0.0%（基线） |
| 0: cuBLAS | `23,249.6` | 100.0% | 5.91 | +6.8% |

数据呈现出鲜明的反直觉现象：构建在 [Kernel 10（Warptiling）](../k10-warptiling/) 之上的双缓冲内核 **Kernel 11**，在 $4096 \times 4096$ 尺寸下仅跑出 `17,278.3 GFLOP/s`（耗时 `7.95 ms`），不仅较 Kernel 10 的 `21,779.3 GFLOP/s` 暴跌 **20.7%**（损失 `4,501.0 GFLOP/s`），甚至比尚未引入 Warptiling 的 [Kernel 6](../k6-vectorize/)（`18,237.3 GFLOP/s`）与 [Kernel 9](../k9-autotuning/)（`19,721.0 GFLOP/s`）还要慢。下文直接检视完整源码，从结构与微架构两层定位根因。

---

## 完整源码：`11_kernel_double_buffering.cuh` 与启动配置

### 内核源码：`src/kernels/11_kernel_double_buffering.cuh`

以下为上游仓库 `src/kernels/11_kernel_double_buffering.cuh` 的完整原始代码（共 220 行，逐字保留）：

```cpp
#pragma once

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#define CEIL_DIV(M, N) (((M) + (N)-1) / (N))

namespace db {

template <const int BM, const int BN, const int BK, const int rowStrideA,
          const int rowStrideB>
__device__ void loadFromGmem(const int N, const int K, float *A, float *B,
                             float *As, float *Bs, const int innerRowA,
                             const int innerColA, const int innerRowB,
                             const int innerColB) {
  for (uint offset = 0; offset + rowStrideA <= BM; offset += rowStrideA) {
    float4 tmp = reinterpret_cast<float4 *>(
        &A[(innerRowA + offset) * K + innerColA * 4])[0];
    // transpose A while storing it
    As[(innerColA * 4 + 0) * BM + innerRowA + offset] = tmp.x;
    As[(innerColA * 4 + 1) * BM + innerRowA + offset] = tmp.y;
    As[(innerColA * 4 + 2) * BM + innerRowA + offset] = tmp.z;
    As[(innerColA * 4 + 3) * BM + innerRowA + offset] = tmp.w;
  }

  for (uint offset = 0; offset + rowStrideB <= BK; offset += rowStrideB) {
    reinterpret_cast<float4 *>(
        &Bs[(innerRowB + offset) * BN + innerColB * 4])[0] =
        reinterpret_cast<float4 *>(
            &B[(innerRowB + offset) * N + innerColB * 4])[0];
  }
}

template <const int BM, const int BN, const int BK, const int WM, const int WN,
          const int WMITER, const int WNITER, const int WSUBM, const int WSUBN,
          const int TM, const int TN>
__device__ void
processFromSmem(float *regM, float *regN, float *threadResults, const float *As,
                const float *Bs, const uint warpRow, const uint warpCol,
                const uint threadRowInWarp, const uint threadColInWarp) {
  for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
    // populate registers for whole warptile
    for (uint wSubRowIdx = 0; wSubRowIdx < WMITER; ++wSubRowIdx) {
      for (uint i = 0; i < TM; ++i) {
        regM[wSubRowIdx * TM + i] =
            As[(dotIdx * BM) + warpRow * WM + wSubRowIdx * WSUBM +
               threadRowInWarp * TM + i];
      }
    }
    for (uint wSubColIdx = 0; wSubColIdx < WNITER; ++wSubColIdx) {
      for (uint i = 0; i < TN; ++i) {
        regN[wSubColIdx * TN + i] =
            Bs[(dotIdx * BN) + warpCol * WN + wSubColIdx * WSUBN +
               threadColInWarp * TN + i];
      }
    }

    // execute warptile matmul
    for (uint wSubRowIdx = 0; wSubRowIdx < WMITER; ++wSubRowIdx) {
      for (uint wSubColIdx = 0; wSubColIdx < WNITER; ++wSubColIdx) {
        // calculate per-thread results
        for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
          for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {
            threadResults[(wSubRowIdx * TM + resIdxM) * (WNITER * TN) +
                          (wSubColIdx * TN) + resIdxN] +=
                regM[wSubRowIdx * TM + resIdxM] *
                regN[wSubColIdx * TN + resIdxN];
          }
        }
      }
    }
  }
}

} // namespace db

template <const int BM, const int BN, const int BK, const int WM, const int WN,
          const int WNITER, const int TM, const int TN, const int NUM_THREADS>
__global__ void __launch_bounds__(NUM_THREADS)
    sgemmDoubleBuffering(const int M, const int N, const int K,
                         const float alpha, float *A, float *B, float beta,
                         float *C) {
  const uint cRow = blockIdx.y;
  const uint cCol = blockIdx.x;

  // Placement of the warp in the threadblock tile
  const uint warpIdx = threadIdx.x / WARPSIZE; // the warp this thread is in
  const uint warpCol = warpIdx % (BN / WN);
  const uint warpRow = warpIdx / (BN / WN);

  // size of the warp subtile
  constexpr uint WMITER = (WM * WN) / (WARPSIZE * TM * TN * WNITER);
  constexpr uint WSUBM = WM / WMITER; // 64/2=32
  constexpr uint WSUBN = WN / WNITER; // 32/2=16

  // Placement of the thread in the warp subtile
  const uint threadIdxInWarp = threadIdx.x % WARPSIZE;         // [0, 31]
  const uint threadColInWarp = threadIdxInWarp % (WSUBN / TN); // i%(16/4)
  const uint threadRowInWarp = threadIdxInWarp / (WSUBN / TN); // i/4

  // allocate space for the current blocktile in SMEM
  __shared__ float As[2 * BM * BK];
  __shared__ float Bs[2 * BK * BN];

  // setup double buffering split
  bool doubleBufferIdx = threadIdx.x >= (NUM_THREADS / 2);

  // Move blocktile to beginning of A's row and B's column
  A += cRow * BM * K;
  B += cCol * BN;
  // Move C_ptr to warp's output tile
  C += (cRow * BM + warpRow * WM) * N + cCol * BN + warpCol * WN;

  // calculating the indices that this thread will load into SMEM
  // for the loading, we're pretending like there's half as many threads
  // as there actually are
  const uint innerRowA = (threadIdx.x % (NUM_THREADS / 2)) / (BK / 4);
  const uint innerColA = (threadIdx.x % (NUM_THREADS / 2)) % (BK / 4);
  constexpr uint rowStrideA = ((NUM_THREADS / 2) * 4) / BK;
  const uint innerRowB = (threadIdx.x % (NUM_THREADS / 2)) / (BN / 4);
  const uint innerColB = (threadIdx.x % (NUM_THREADS / 2)) % (BN / 4);
  constexpr uint rowStrideB = (NUM_THREADS / 2) / (BN / 4);

  // allocate thread-local cache for results in registerfile
  float threadResults[WMITER * TM * WNITER * TN] = {0.0};
  // we cache into registers on the warptile level
  float regM[WMITER * TM] = {0.0};
  float regN[WNITER * TN] = {0.0};

  if (doubleBufferIdx == 0) {
    // load first (B0)
    db::loadFromGmem<BM, BN, BK, rowStrideA, rowStrideB>(
        N, K, A, B, As, Bs, innerRowA, innerColA, innerRowB, innerColB);
  }
  __syncthreads();

  // outer-most loop over block tiles
  for (uint bkIdx = 0; bkIdx < K; bkIdx += 2 * BK) {
    if (doubleBufferIdx == 0) {
      // process current (B0)
      db::processFromSmem<BM, BN, BK, WM, WN, WMITER, WNITER, WSUBM, WSUBN, TM,
                          TN>(regM, regN, threadResults, As, Bs, warpRow,
                              warpCol, threadRowInWarp, threadColInWarp);
      __syncthreads();

      // process current+1 (B1)
      if (bkIdx + BK < K) {
        db::processFromSmem<BM, BN, BK, WM, WN, WMITER, WNITER, WSUBM, WSUBN,
                            TM, TN>(regM, regN, threadResults, As + (BM * BK),
                                    Bs + (BK * BN), warpRow, warpCol,
                                    threadRowInWarp, threadColInWarp);
      }
      __syncthreads();

      // load current + 2 (B0)
      if (bkIdx + 2 * BK < K) {
        db::loadFromGmem<BM, BN, BK, rowStrideA, rowStrideB>(
            N, K, A + 2 * BK, B + 2 * BK * N, As, Bs, innerRowA, innerColA,
            innerRowB, innerColB);
      }
    } else {
      // load current + 1 (B1)
      if (bkIdx + BK < K) {
        db::loadFromGmem<BM, BN, BK, rowStrideA, rowStrideB>(
            N, K, A + BK, B + BK * N, As + (BM * BK), Bs + (BK * BN), innerRowA,
            innerColA, innerRowB, innerColB);
      }
      __syncthreads();

      // process current (B0)
      db::processFromSmem<BM, BN, BK, WM, WN, WMITER, WNITER, WSUBM, WSUBN, TM,
                          TN>(regM, regN, threadResults, As, Bs, warpRow,
                              warpCol, threadRowInWarp, threadColInWarp);
      __syncthreads();

      // process current+1 (B1)
      if (bkIdx + BK < K) {
        db::processFromSmem<BM, BN, BK, WM, WN, WMITER, WNITER, WSUBM, WSUBN,
                            TM, TN>(regM, regN, threadResults, As + (BM * BK),
                                    Bs + (BK * BN), warpRow, warpCol,
                                    threadRowInWarp, threadColInWarp);
      }
    }

    A += 2 * BK;     // move BK columns to right
    B += 2 * BK * N; // move BK rows down
    __syncthreads();
  }

  // write out the results
  for (uint wSubRowIdx = 0; wSubRowIdx < WMITER; ++wSubRowIdx) {
    for (uint wSubColIdx = 0; wSubColIdx < WNITER; ++wSubColIdx) {
      // move C pointer to current warp subtile
      float *C_interim = C + (wSubRowIdx * WSUBM) * N + wSubColIdx * WSUBN;
      for (uint resIdxM = 0; resIdxM < TM; resIdxM += 1) {
        for (uint resIdxN = 0; resIdxN < TN; resIdxN += 4) {
          // load C vector into registers
          float4 tmp = reinterpret_cast<float4 *>(
              &C_interim[(threadRowInWarp * TM + resIdxM) * N +
                         threadColInWarp * TN + resIdxN])[0];
          // perform GEMM update in reg
          const int i = (wSubRowIdx * TM + resIdxM) * (WNITER * TN) +
                        wSubColIdx * TN + resIdxN;
          tmp.x = alpha * threadResults[i + 0] + beta * tmp.x;
          tmp.y = alpha * threadResults[i + 1] + beta * tmp.y;
          tmp.z = alpha * threadResults[i + 2] + beta * tmp.z;
          tmp.w = alpha * threadResults[i + 3] + beta * tmp.w;
          // write back
          reinterpret_cast<float4 *>(
              &C_interim[(threadRowInWarp * TM + resIdxM) * N +
                         threadColInWarp * TN + resIdxN])[0] = tmp;
        }
      }
    }
  }
}
```

### 宿主端启动配置与编译期断言：`src/runner.cu`（L392–L451）

Kernel 11 的网格配置、调优后超参（含 A100 注释配置与 A6000 生效配置）以及全部 10 条 `static_assert` 约束定义在 `src/runner.cu` 中：

```cpp
void runSgemmDoubleBuffering(int M, int N, int K, float alpha, float *A,
                             float *B, float beta, float *C) {
  // Settings for A100
  // const uint K11_NUM_THREADS = 256;
  // const uint K11_BN = 128;
  // const uint K11_BM = 64;
  // const uint K11_BK = 16;
  // const uint K11_WN = 32;
  // const uint K11_WM = 32;
  // const uint K11_WNITER = 2;
  // const uint K11_TN = 4;
  // const uint K11_TM = 4;
  // Settings for A6000
  const uint K11_NUM_THREADS = 256;
  const uint K11_BN = 256;
  const uint K11_BM = 128;
  const uint K11_BK = 16;
  const uint K11_WN = 32;
  const uint K11_WM = 128;
  const uint K11_WNITER = 1;
  const uint K11_TN = 8;
  const uint K11_TM = 8;
  dim3 blockDim(K11_NUM_THREADS);

  constexpr uint NUM_WARPS = K11_NUM_THREADS / 32;

  // warptile in threadblocktile
  static_assert((K11_BN % K11_WN == 0) and (K11_BM % K11_WM == 0));
  static_assert((K11_BN / K11_WN) * (K11_BM / K11_WM) == NUM_WARPS);

  // threads in warpsubtile
  static_assert((K11_WM * K11_WN) % (WARPSIZE * K11_TM * K11_TN * K11_WNITER) ==
                0);
  constexpr uint K11_WMITER =
      (K11_WM * K11_WN) / (32 * K11_TM * K11_TN * K11_WNITER);
  // warpsubtile in warptile
  static_assert((K11_WM % K11_WMITER == 0) and (K11_WN % K11_WNITER == 0));

  static_assert((K11_NUM_THREADS / 2 * 4) % K11_BK == 0,
                "NUM_THREADS*4 must be multiple of BK to avoid quantization "
                "issues during GMEM->SMEM tiling (loading only parts of the "
                "final row of Bs during each iteraion)");
  static_assert((K11_NUM_THREADS / 2 * 4) % K11_BN == 0,
                "NUM_THREADS*4 must be multiple of BN to avoid quantization "
                "issues during GMEM->SMEM tiling (loading only parts of the "
                "final row of As during each iteration)");
  static_assert(K11_BN % (16 * K11_TN) == 0,
                "BN must be a multiple of 16*TN to avoid quantization effects");
  static_assert(K11_BM % (16 * K11_TM) == 0,
                "BM must be a multiple of 16*TM to avoid quantization effects");
  static_assert((K11_BM * K11_BK) % (4 * K11_NUM_THREADS / 2) == 0,
                "BM*BK must be a multiple of 4*256 to vectorize loads");
  static_assert((K11_BN * K11_BK) % (4 * K11_NUM_THREADS / 2) == 0,
                "BN*BK must be a multiple of 4*256 to vectorize loads");

  dim3 gridDim(CEIL_DIV(N, K11_BN), CEIL_DIV(M, K11_BM));
  sgemmDoubleBuffering<K11_BM, K11_BN, K11_BK, K11_WM, K11_WN, K11_WNITER,
                       K11_TM, K11_TN, K11_NUM_THREADS>
      <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}
```

---

## 核心架构设计：半块 Warp 错相双缓冲状态机

Kernel 11 的设计意图非常直接：在不使用 Ampere 异步拷贝硬件原语（`cp.async`）的前提下，仅靠标准的同步加载与 `__syncthreads()`，尝试在 **Thread Block** 内部实现 GMEM 加载与 SMEM 计算的并发重叠。具体由四大机制构成：

### 1. 共享内存 Ping-Pong 槽位（48 KB 满载）

第 106–107 行将共享内存容量翻倍为前后两个独立缓冲区 **Buffer 0（`B0`）** 与 **Buffer 1（`B1`）**：

- `B0`：`As[0 .. BM*BK - 1]` 与 `Bs[0 .. BK*BN - 1]`；
- `B1`：`As[BM*BK .. 2*BM*BK - 1]` 与 `Bs[BK*BN .. 2*BK*BN - 1]`。

在 RTX A6000 默认配置（$BM = 128,\; BN = 256,\; BK = 16$）下，单次加载分块占用 $(128 \times 16 + 16 \times 256) \times 4\text{ B} = 24\text{ KB}$，双缓冲静态共享内存总量为：

$$\text{SMEM}_{\text{K11}} = 2 \times (128 \times 16 + 16 \times 256) \times 4\text{ B} = 49{,}152\text{ B} = 48\text{ KB}$$

恰好顶满 CUDA 静态 `__shared__` 内存的 48 KB/Block 默认上限。

### 2. 线程块对半拆分与加载索引重映射

第 110 行通过 `bool doubleBufferIdx = threadIdx.x >= (NUM_THREADS / 2)` 将 256 个线程（8 个 Warp）沿 Warp 边界对半切分：

- **Half 0**（`doubleBufferIdx == 0`）：`threadIdx.x` $\in [0, 127]$，对应 Warp 0–3；
- **Half 1**（`doubleBufferIdx == 1`）：`threadIdx.x` $\in [128, 255]$，对应 Warp 4–7。

在 Warptile 几何划分上，$BM/WM = 128/128 = 1$、$BN/WN = 256/32 = 8$，因此 8 个 Warp 在 $128 \times 256$ 的 Blocktile 内呈 $1 \times 8$ 横向排布（`warpRow = 0`，`warpCol = warpIdx`），每个 Warp 内设 `WNITER = 1`、`WMITER = 2`（`WSUBM = 64`、`WSUBN = 32`），单线程负责 $2 \times (8 \times 8) = 128$ 个 FP32 输出累加器。

由于每次 `loadFromGmem` 仅由**半个线程块**（128 线程）执行，第 121–126 行的加载坐标对 `NUM_THREADS / 2 = 128` 取模：

- `A`（$128 \times 16 = 512$ 个 `float4`）：`innerRowA = tid_half / 4`，`innerColA = tid_half % 4`，`rowStrideA = (128 * 4) / 16 = 32`。单条搬运线程需迭代 $128 / 32 = 4$ 轮，完成 4 次 128-bit 加载与 16 次转置标量写入。
- `B`（$16 \times 256 = 1024$ 个 `float4`）：`innerRowB = tid_half / 64`，`innerColB = tid_half % 64`，`rowStrideB = 128 / 64 = 2`。单条搬运线程需迭代 $16 / 2 = 8$ 轮，完成 8 次 128-bit 向量化加载与写入。

与全块参与搬运的 Kernel 10 相比，每次搬运中单条负责加载的线程工作量翻倍。

### 3. 步长为 `2 * BK` 的三阶段错相主循环

注意：Kernel 11 并非 Hopper 架构意义上“生产者 Warp 只搬运、消费者 Warp 只计算”的永久分工——因为 8 个 Warp 分别持有输出矩阵 $C$ 中互不重叠的 $128 \times 32$ 区域，**Half 0 与 Half 1 必须对 $K$ 维上的全部切片都执行 `processFromSmem`**。为此，主循环每次步进 `2 * BK`（同时消化 `B0` 和 `B1` 两块切片），由 3 个 `__syncthreads()` 将每轮迭代切分为三个同步阶段：

| 执行阶段 | Half 0（Warp 0–3）动作 | Half 1（Warp 4–7）动作 | 活跃计算 Warp | 槽位访问状态 | 阶段尾屏障 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **Prologue**（循环前） | `loadFromGmem(tile 0 -> B0)` | 空闲等待 | 0 / 8 | 写 `B0` | `__syncthreads()` |
| **Stage 1** | `processFromSmem(B0)` | `loadFromGmem(tile k+1 -> B1)` | **4 / 8** | 读 `B0` $\parallel$ 写 `B1` | `__syncthreads()`（分支内 #1） |
| **Stage 2** | `processFromSmem(B1)` | `processFromSmem(B0)` | **8 / 8** | 全块只读 `B0` 与 `B1` | `__syncthreads()`（分支内 #2） |
| **Stage 3** | `loadFromGmem(tile k+2 -> B0)` | `processFromSmem(B1)` | **4 / 8** | 写 `B0` $\parallel$ 读 `B1` | 指针 `+2*BK` 后 `__syncthreads()`（#3） |

### 4. 工程细节与分支内 `__syncthreads()` 的底层行为

阅读完整源码还可以发现三处容易被忽略的底层细节：

1. **分支内 `__syncthreads()` 为何未死锁但属未定义行为**：在标准 CUDA C++ 规范中，若 `__syncthreads()` 出现在不同线程走不同分支的 `if/else` 中，属于未定义行为（Undefined Behavior）。Kernel 11 在 Ampere 上能正常运行，依赖两个隐含前提：其一，`doubleBufferIdx` 严格按 Warp 边界切分（无 Warp 内分支分化）；其二，编译器将两分支里的两处 `__syncthreads()` 均翻译为相同的硬件栅栏指令 `BAR.SYNC 0x0`，且 Volta/Ampere 的独立线程调度（Independent Thread Scheduling, ITS）按计数而非单一 PC 汇合。一旦编译器在不同优化级别下重排指令或合并屏障，这种写法存在潜在风险。
2. **隐式常量依赖**：第 91、96、101 行直接使用了 `WARPSIZE`，但本头文件并未定义该常量——它隐式依赖上游 `src/kernels.cuh` 中先包含的 `10_kernel_warptiling.cuh`（`const int WARPSIZE = 32;`）。
3. **注释残留**：第 189–190 行代码实际将指针推进 `A += 2 * BK` 与 `B += 2 * BK * N`，但行尾注释仍保留了从 Kernel 10 复制而来的 `move BK columns to right` 与 `move BK rows down`。

---

## 深度性能剖析：Roofline 模型、PTX/SASS 与 SM 占用率

为何在结构上引入“加载与计算重叠”之后，实测性能反而比无双缓冲的 Kernel 10 下跌了 20.7%？下面从 Roofline 算术强度、关键路径时间墙、SM 占用率与 PTX/SASS 指令级四个层面给出定量答案。

### 1. Roofline 与算术强度悖论

先计算单块分块在全局内存（GMEM）和共享内存（SMEM）两个层级上的理论算术强度（Arithmetic Intensity, AI）。每个 $BM \times BN \times BK$ 分块执行 $2 \cdot BM \cdot BN \cdot BK$ 次浮点运算，从 GMEM 加载 $4 \cdot BK \cdot (BM + BN)$ 字节，因此 GMEM 级算术强度为：

$$\text{AI}_{\text{GMEM}} = \frac{2 \cdot BM \cdot BN \cdot BK}{4 \cdot BK \cdot (BM + BN)} = \frac{BM \cdot BN}{2(BM + BN)}\;\text{FLOP/Byte}$$

代入 Kernel 10（$BM=128,\; BN=128$）与 Kernel 11（$BM=128,\; BN=256$）：

$$\text{AI}_{\text{GMEM, K10}} = \frac{128 \times 128}{2(128 + 128)} = 32.0\;\text{FLOP/Byte}, \qquad \text{AI}_{\text{GMEM, K11}} = \frac{128 \times 256}{2(128 + 256)} = 42.67\;\text{FLOP/Byte}$$

再看 SMEM $\rightarrow$ 寄存器层级的算术强度。在 `processFromSmem` 的每步 `dotIdx` 中，单线程读取 $M_{\text{reg}} = \text{WMITER}\cdot TM$ 个 `As` 元素与 $N_{\text{reg}} = \text{WNITER}\cdot TN$ 个 `Bs` 元素，执行 $2 \cdot M_{\text{reg}} \cdot N_{\text{reg}}$ 次浮点运算：

$$\text{AI}_{\text{SMEM}} = \frac{2 \cdot M_{\text{reg}} \cdot N_{\text{reg}}}{4(M_{\text{reg}} + N_{\text{reg}})}\;\text{FLOP/Byte}$$

- Kernel 10（$M_{\text{reg}} = 1 \times 8 = 8,\; N_{\text{reg}} = 4 \times 4 = 16$）：$\text{AI}_{\text{SMEM, K10}} = \frac{2 \times 8 \times 16}{4 \times 24} = 2.67\;\text{FLOP/Byte}$。
- Kernel 11（$M_{\text{reg}} = 2 \times 8 = 16,\; N_{\text{reg}} = 1 \times 8 = 8$）：$\text{AI}_{\text{SMEM, K11}} = \frac{2 \times 16 \times 8}{4 \times 24} = 2.67\;\text{FLOP/Byte}$。

对照 RTX A6000 的 Roofline 硬件脊点（Ridge Point）：标称 FP32 峰值约 $30\;\text{TFLOP/s}$（cuBLAS 实测 $23.25\;\text{TFLOP/s}$）、GDDR6 显存带宽 $768\;\text{GB/s}$：

$$\text{AI}_{\text{ridge}} = \frac{30{,}000\;\text{GFLOP/s}}{768\;\text{GB/s}} \approx 39.1\;\text{FLOP/Byte}$$

这里揭示了第一个核心悖论：**Kernel 11 的 GMEM 算术强度（$42.67\;\text{FLOP/Byte}$）比 Kernel 10 高出 33%，SMEM 算术强度完全一致，且在叠加 ~80% L2 缓存命中率后，二者早已稳稳处于 Roofline 模型的算力受限（Compute-Bound）平台区。** 此时决定实际吞吐量的上限不再是 GMEM 带宽，而是 **SM 内部的指令发射效率、Warp 调度器填充率与流水线停顿比例**。Kernel 11 为了隐藏已经不再主导瓶颈的 GMEM 延迟，在计算侧付出了极其高昂的代价。

### 2. SM 占用率崩溃与 Warp 调度器饥饿

将 RTX A6000（GA102，Compute Capability 8.6，84 个 SM，每 SM 含 4 个子分区/Warp Scheduler、65,536 个 32-bit 寄存器、最高 100 KB 共享内存）上的资源账目逐项对比 Kernel 10 与 Kernel 11：

| 硬件资源 / 调度指标 | Kernel 10（Warptiling） | Kernel 11（Double Buffering） | 性能影响解读 |
| :--- | :---: | :---: | :--- |
| 每 Block 线程数 / Warp 数 | 128（4 Warps） | 256（8 Warps） | K11 线程块翻倍 |
| 静态 SMEM 占用 / Block | 16 KB | **48 KB**（触及静态上限） | SMEM 上限将 K11 压至 $\le 2$ Block/SM |
| 累加与缓存数组基线寄存器 / 线程 | `128 + 8 + 16 = 152` | `128 + 16 + 8 = 152` | 基线持平 |
| 含指针/双分支总寄存器 / 线程（估算） | ~168–192 | **~184–208** | 双分支活变量并集推高寄存器需求 |
| 每 Block 寄存器总占用 | ~21.5K–24.6K | **~47.1K–53.2K** | 超过每 SM 64K 寄存器文件的一半 |
| **每 SM 驻留 Block 数（Occupancy）** | **2 Blocks/SM**（共 8 Warps） | **1 Block/SM**（共 8 Warps） | **K11 彻底丧失跨 Block 延迟隐藏** |
| 每 SM 驻留 Warp 数 / 调度器配额 | 8 Warps（2 Warps/SMSP） | 8 Warps（2 Warps/SMSP） | 表面相同，但活跃度截然不同 |
| **计算阶段活跃计算 Warp / SMSP** | 全程 **2 Warps/SMSP**（跨块交错） | Stage 1 & 3 仅 **1 Warp/SMSP** | **单 Warp 无法隐藏 `LDS` 延迟** |
| $4096^2$ 网格规模与波次（84 SM） | 1024 Blocks（$1024/168 = 6.10 \rightarrow 7$ 波） | 512 Blocks（$512/84 = 6.10 \rightarrow 7$ 波） | 尾波量化效率同为 87.1%，非差异主因 |

注意其中最致命的差异——**每 SM 驻留块数从 2 跌至 1**：

- **Kernel 10 的隐式跨块流水线**：单 SM 驻留 2 个独立的 128 线程 Block。当 Block A 执行到 `loadFromGmem` 等待 GMEM 返回或卡在 `__syncthreads()` 时，Block B 仍在全速向 4 个 Warp Scheduler 喂入 `FFMA` 指令。这在无需显式双缓冲代码的情况下，天然实现了**块间计算与访存重叠**。
- **Kernel 11 的调度器饥饿**：256 线程单块占用超过 45K 寄存器（哪怕仅按 160 寄存器/线程保守下界计算，$256 \times 160 = 40{,}960 > 32{,}768$），每 SM 绝对只能驻留 **1 个 Block**。在 Stage 1 与 Stage 3 中，4 个 Warp 执行搬运后即停在屏障前，SM 的 4 个 Warp Scheduler 每个只剩下 **1 个活跃计算 Warp**。Ampere 架构下共享内存读取指令 `LDS` 的延迟高达约 23–29 个周期；当一个 Warp Scheduler 仅有 1 个 Warp 可调度时，一旦遭遇 `LDS` 数据依赖（`STALL_SHORT_SCOREBOARD`）或发射等待，调度器没有任何备选 Warp 可切换，FP32 流水线直接出现大面积气泡。

### 3. 三阶段屏障放大的关键路径时间墙

设单半块（4 Warps）执行一次 `processFromSmem` 的耗时为 $T_{\text{comp, half}}$，全块（8 Warps）并发执行 `processFromSmem` 的耗时为 $T_{\text{comp, full}}$，单半块执行一次 `loadFromGmem`（24 KB）的耗时为 $T_{\text{load}}$。

在 $4096 \times 4096$ 算力受限且 L2 命中率约 80% 的工况下，$T_{\text{load}} < T_{\text{comp, half}}$。每轮步进 `2 * BK`（处理 2 个切片）的实际墙上时钟耗时为：

$$T_{\text{K11, 2-tiles}} = \underbrace{\max(T_{\text{comp, half}},\; T_{\text{load}})}_{\text{Stage 1: 4 Warp 计算 + 4 Warp 空等}} + \underbrace{T_{\text{comp, full}}}_{\text{Stage 2: 8 Warp 满载}} + \underbrace{\max(T_{\text{comp, half}},\; T_{\text{load}})}_{\text{Stage 3: 4 Warp 计算 + 4 Warp 空等}} + 3\,T_{\text{bar}}$$

由于每 SM 只有 1 个 Block，在 Stage 1 中 Half 1 搬完 `B1` 后必须在 `__syncthreads()` 处空转等待 Half 0 算完 `B0`；在 Stage 3 中 Half 0 搬完下一轮 `B0` 后必须在 `__syncthreads()` 处空转等待 Half 1 算完 `B1`。更糟糕的是，因为 Stage 1 和 Stage 3 中每个调度器仅有 1 个计算 Warp 无法隐藏 `LDS` 延迟，单半块计算效率远低于满占用率的一半，即：

$$T_{\text{comp, half}} > \frac{1}{2}\,T_{\text{comp, full}} \quad \Longrightarrow \quad 2\,T_{\text{comp, half}} + T_{\text{comp, full}} > 2\,T_{\text{comp, full}}$$

最终结果是：为了完成 2 个 $K$ 维切片的等效计算量，线程块被迫穿过 **3 个顺序屏障墙**，其中 2 个阶段处于半块闲置、单 Warp 停顿的低效状态。

### 4. PTX / SASS 指令级瓶颈分析

进一步下沉到 NVCC 针对 `sm_86`（RTX A6000）生成的 PTX 与 SASS 汇编层面，Kernel 11 的微架构损耗体现在四个具体指令现象上：

1. **核心 SASS 指令映射与 `As` 转置的 4-way 写 Bank Conflict**：
   - `loadFromGmem` 中 `A` 的加载（L21–L27）编译为 4 条 `LDG.E.128`（PTX `ld.global.v4.f32`）紧接 16 条标量 `STS`（32-bit 共享内存存储）。检查一个 Warp 内 32 条线程（`tid_half` $\in [0, 31]$）写入 `As[(innerColA * 4 + c) * BM + innerRowA + offset]` 时的 Bank 编号：由于 `BM = 128` 恰好是 32 的整数倍（$128 \equiv 0 \pmod{32}$），行偏移项 `(innerColA * 4 + c) * 128` 对 Bank 模 32 的贡献恒为 0，因此：
     $$\text{Bank}(t) = (\text{innerRowA} + \text{offset}) \bmod 32 = \left(\left\lfloor \frac{t}{4} \right\rfloor + \text{offset}\right) \bmod 32$$
     同一 Warp 中每 4 条连续线程（`innerColA = 0, 1, 2, 3`）拥有完全相同的 `innerRowA`，它们在每条 `STS` 指令上全部撞击**同一个 SMEM Bank**，触发稳定的 **4-way SMEM 写 Bank Conflict**，将 `As` 写入延迟放大 4 倍。
   - 相比之下，`Bs` 的加载与存储（L30–L35）编译为 8 组 `LDG.E.128` + `STS.128`（PTX `st.shared.v4.f32`），同一 Warp 32 条线程连续覆盖 128 个 `float`，按 4 个无冲突相位写入 32 个 Bank，实现 **0-way 冲突**。
   - `processFromSmem`（L47–L60）中 `TM = 8`、`TN = 8` 且首地址分别按 `threadRowInWarp * 8` 与 `threadColInWarp * 8` 对齐（满足 16 字节对齐），NVCC 在 `-O3` 下可将内层循环自动向量化为每步 `dotIdx` 发射 4 条 `LDS.128`（填充 `regM[16]`）与 2 条 `LDS.128`（填充 `regN[8]`），随后发射 $16 \times 8 = 128$ 条 `FFMA` 指令。

2. **GA102 共享 FP32/INT32 数据通路竞争**：
   - Ampere GA102 的每个 SM 子分区（SMSP）配备 16 个专用 FP32 单元和 16 个 **FP32/INT32 复用单元**（共 32 FP32/SMSP）。只有当子分区连续发射纯 FP32 指令（如 `FFMA`）时，才能吃满每周期 32 次 FMA 的双倍吞吐。
   - 在 Kernel 11 的 Stage 1 与 Stage 3 中，负责 `loadFromGmem` 的 4 个 Warp 与负责 `processFromSmem` 的 4 个 Warp 共处同一组 4 个 SMSP。加载 Warp 频繁发射 `IMAD`、`IADD3`、`LEA`（地址计算）与 `LDG`/`STS`（MIO 队列指令），不仅抢占了 MIO（Memory Input/Output）共享指令队列（阻塞计算 Warp 的 `LDS.128` 发射），其 `INT32` 地址运算还会直接占满 16 个复用单元，迫使并发的 `FFMA` 发射速率瞬间折半。

3. **4 倍内联展开导致的指令缓存（I-Cache）膨胀**：
   - 观察主循环（L142–L192）：由于 `if (doubleBufferIdx == 0) ... else ...` 将两条路径完全拆开，`processFromSmem` 在循环体内被静态内联了 **4 次**（L145、L152、L175、L182），`loadFromGmem` 在核函数内被内联了 **3 次**（L136、L161、L168）。
   - 单次 `processFromSmem` 的内层外积包含 $16 \times 8 = 128$ 条 `FFMA` 加地址与 `LDS` 指令（每步 `dotIdx` 约 150 条 16 字节 SASS 指令 $\approx 2.4\;\text{KB}$）。由于 `BK = 16` 是编译期常量，若 NVCC 对 `dotIdx` 循环做部分或完全展开，4 份拷贝的机器码体积可迅速膨胀至数十至上百 KB，远超单 SMSP 仅约 12 KB 的 L0 指令缓存（L0I），诱发频繁的指令提取停顿（`STALL_NO_INSTRUCTION`）。

4. **双分支合流推高寄存器活跃区间**：
   - 在典型 PTX/SASS 片段中，两套 `loadFromGmem`（指向 `B0` 与 `B1` 的不同基址）和 4 套 `processFromSmem` 共用同一份 `threadResults[128]`，编译器必须为整块所有线程统一分配“两个分支寄存器需求的并集”，这正是每线程寄存器用量冲破 184–208 个、锁死 1 Block/SM 占用率的直接推手。

```ptx
// Kernel 11 主循环典型 PTX/SASS 行为抽象（单线程视角）
// 1. Half 0 / Half 1 在加载阶段（每线程 4 次 A + 8 次 B）：
ld.global.v4.f32   {%f0, %f1, %f2, %f3}, [%rdA];        // SASS: LDG.E.128
st.shared.f32      [%rAs + 0],    %f0;                  // SASS: STS (4-way bank conflict!)
st.shared.f32      [%rAs + 512],  %f1;                  // BM*4 = 512B 步长
st.shared.f32      [%rAs + 1024], %f2;
st.shared.f32      [%rAs + 1536], %f3;
...
ld.global.v4.f32   {%f4, %f5, %f6, %f7}, [%rdB];        // SASS: LDG.E.128
st.shared.v4.f32   [%rBs], {%f4, %f5, %f6, %f7};        // SASS: STS.128 (0-way conflict)
bar.sync           0;                                   // SASS: BAR.SYNC 0x0 (Stage 1/2/3 墙)

// 2. 计算阶段单步 dotIdx（循环体内共静态内联 4 份）：
ld.shared.v4.f32   {%rM0, %rM1, %rM2, %rM3}, [%rAsRead]; // SASS: LDS.128 (×4 填满 regM[16])
ld.shared.v4.f32   {%rN0, %rN1, %rN2, %rN3}, [%rBsRead]; // SASS: LDS.128 (×2 填满 regN[8])
fma.rn.f32         %acc0, %rM0, %rN0, %acc0;             // SASS: FFMA (×128, 受单 Warp 延迟与 INT32 竞争制约)
```

---

## 配套自动调优脚本：`scripts/kernel_11_autotuner.sh`

上游仓库为 Kernel 11 配备了穷举式超参搜索脚本 `scripts/kernel_11_autotuner.sh`，通过 `sed` 动态改写 `src/runner.cu` 中的 9 个编译期常量，调用 `make` 重编译并在 8 秒超时保护下实测吞吐量。

### 完整源码：`scripts/kernel_11_autotuner.sh`

```bash
#!/usr/bin/env bash

set -u 

# Define the range of values for each parameter
BK_VALUES=(8 16 32 64)
BM_VALUES=(64 128 256)
BN_VALUES=(64 128 256)
WM_VALUES=(32 64 128 256)
WN_VALUES=(32 64 128 256)
WNITER_VALUES=(1 2 4 8)
TM_VALUES=(4 8 16 32)
TN_VALUES=(4 8 16 32)
NUM_THREADS_VALUES=(128 256)

cd "$(dirname "$0")"
cd "../build"

RUNNER="../src/runner.cu"
OUTPUT="../benchmark_results/kernel_11_autotune_results.txt"

# Clear the output file
echo "" > $OUTPUT

# Set GPU to use
export DEVICE="0"
WARPSIZE=32


TOTAL_CONFIGS="$(( ${#BK_VALUES[@]} * ${#BM_VALUES[@]} * ${#BN_VALUES[@]} * ${#WM_VALUES[@]} * ${#WN_VALUES[@]} * ${#WNITER_VALUES[@]} * ${#TM_VALUES[@]} * ${#TN_VALUES[@]} * ${#NUM_THREADS_VALUES[@]} ))"
CONFIG_NUM=0

# Loop through all combinations of parameters
for BK in "${BK_VALUES[@]}"; do
for BM in "${BM_VALUES[@]}"; do
for BN in "${BN_VALUES[@]}"; do
for WM in "${WM_VALUES[@]}"; do
for WN in "${WN_VALUES[@]}"; do
for WN_ITER in "${WNITER_VALUES[@]}"; do
for TM in "${TM_VALUES[@]}"; do
for TN in "${TN_VALUES[@]}"; do
for NUM_THREADS in "${NUM_THREADS_VALUES[@]}"; do
echo ""
CONFIG_NUM=$(( CONFIG_NUM + 1 ))
# skip configurations that don't fullfil preconditions
NUM_WARPS=$(( NUM_THREADS / 32 ))
if ! (( BN % WN == 0 && BM % WM == 0 )); then
  echo "Error: BN % WN must be 0 and BM % WM must be 0."
  continue
fi
if ! (( (BN / WN) * (BM / WM) == NUM_WARPS )); then
  echo "Error: (BN / WN) * (BM / WM) must be equal to NUM_WARPS."
  continue
fi
if ! (( (WM * WN) % (WARPSIZE * TM * TN * WN_ITER) == 0 )); then
  echo "Error: (WM * WN) % (WARPSIZE * TM * TN * WN_ITER) must be 0."
  continue
fi
WM_ITER=$(( (WM * WN) / (WARPSIZE * TM * TN * WN_ITER) ))
if ! (( WM % WM_ITER == 0 && WN % WN_ITER == 0 )); then
  echo "Error: WM % WM_ITER must be 0 and WN % WN_ITER must be 0."
  continue
fi
if ! (( (NUM_THREADS * 4) % BK == 0 )); then
  echo "Error: (NUM_THREADS * 4) % BK must be 0."
  continue
fi
if ! (( (NUM_THREADS * 4) % BN == 0 )); then
  echo "Error: (NUM_THREADS * 4) % BN must be 0."
  continue
fi
if ! (( BN % (16 * TN) == 0 )); then
  echo "Error: BN must be a multiple of 16 * TN."
  continue
fi
if ! (( BM % (16 * TM) == 0 )); then
  echo "Error: BM must be a multiple of 16 * TM."
  continue
fi
if ! (( (BM * BK) % (4 * NUM_THREADS) == 0 )); then
  echo "Error: (BM * BK) % (4 * NUM_THREADS) must be 0."
  continue
fi
if ! (( (BN * BK) % (4 * NUM_THREADS) == 0 )); then
  echo "Error: (BN * BK) % (4 * NUM_THREADS) must be 0."
  continue
fi

# Update the parameters in the source code
sed -i "s/const uint K11_NUM_THREADS = .*/const uint K11_NUM_THREADS = $NUM_THREADS;/" $RUNNER
sed -i "s/const uint K11_BN = .*/const uint K11_BN = $BN;/" $RUNNER
sed -i "s/const uint K11_BM = .*/const uint K11_BM = $BM;/" $RUNNER
sed -i "s/const uint K11_BK = .*/const uint K11_BK = $BK;/" $RUNNER
sed -i "s/const uint K11_WM = .*/const uint K11_WM = $WM;/" $RUNNER
sed -i "s/const uint K11_WN = .*/const uint K11_WN = $WN;/" $RUNNER
sed -i "s/const uint K11_WNITER = .*/const uint K11_WNITER = $WN_ITER;/" $RUNNER
sed -i "s/const uint K11_TM = .*/const uint K11_TM = $TM;/" $RUNNER
sed -i "s/const uint K11_TN = .*/const uint K11_TN = $TN;/" $RUNNER

# Rebuild the program
make

echo "($CONFIG_NUM/$TOTAL_CONFIGS): BK=$BK BM=$BM BN=$BN WM=$WM WN=$WN WN_ITER=$WN_ITER TM=$TM TN=$TN NUM_THREADS=$NUM_THREADS" |& tee -a $OUTPUT
# Run the benchmark and get the result
# Kill the program after 8 seconds if it doesn't finish
timeout -v 8 ./sgemm 11 | tee -a $OUTPUT
done
done
done
done
done
done
done
done
done
```

### 调优脚本的工程审视与两处隐蔽偏差

1. **9 维笛卡尔积与前置剪枝**：原始参数网格规模高达 $4 \times 3 \times 3 \times 4 \times 4 \times 4 \times 4 \times 4 \times 2 = 73{,}728$ 种组合。脚本通过 Warptile 整除守恒条件剪枝，并用 `timeout -v 8` 防止低占用率或极端寄存器溢出配置拖死整批搜索。
2. **前置约束与 `runner.cu` 的半块因子偏差**：对照 `scripts/kernel_11_autotuner.sh`（L64–L87）与 `src/runner.cu`（L430–L445）可见，脚本中的向量加载整除检查仍直接沿用了 Kernel 10 的全块公式 `(NUM_THREADS * 4) % BK == 0`、`% BN == 0` 以及 `(BM * BK) % (4 * NUM_THREADS) == 0`、`(BN * BK) % (4 * NUM_THREADS) == 0`；而 `runner.cu` 中针对 Kernel 11 编写的 `static_assert` 实际按半块线程数 `K11_NUM_THREADS / 2` 校验（例如当 `NUM_THREADS = 128, BN = 256` 时，`(128 * 4) % 256 == 0` 在脚本中放行，但 `(128 / 2 * 4) % 256 == 256 % 256 == 0` 恰好通过；而当 `BM = 128, BK = 8, NUM_THREADS = 256` 时，脚本会因 `1024 % 1024 == 0` 放行，但对于满足半块整除却不满足全块整除的合法配置——例如 `BM = 64, BK = 8, NUM_THREADS = 256` 时 `BM * BK = 512` 能被 `4 * 128 = 512` 整除却不能被 `4 * 256 = 1024` 整除——脚本会直接误杀）。
3. **缺失 48 KB 静态共享内存上限剪枝**：脚本未拦截 $2 \times (BM \cdot BK + BK \cdot BN) \times 4 > 49{,}152$ 字节的组合（例如 `BM = 256, BN = 256, BK = 32` 需要 $128\;\text{KB}$ 静态 SMEM），导致这类配置白白进入 `make` 阶段并触发 `ptxas` 报错。

---

<div class="next-section" markdown="1">

Kernel 11 证明了在没有硬件异步搬运支持的情况下，用半块 Warp 强行错相双缓冲只会换来三阶段屏障墙、1 Block/SM 占用率塌陷与单 Warp 调度器饥饿。在下一章 **[Part 12：Kernel 12（`cuda::memcpy_async` 双缓冲）与现代演进 →](../k12-double-buffering-async/)** 中，继续深入仓库的最后一个内核，看作者如何启用 Ampere 硬件异步拷贝与双 `cuda::barrier` 消除半块闲置，并衔接到 CUTLASS、Hopper TMA/WGMMA 与 Blackwell TMEM 的工业级演进路线。

</div>
