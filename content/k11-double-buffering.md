在本章，我们正式告别单缓冲主循环，进入 Simon Boehm 原文的工作日志收尾部分与仓库中的首个双缓冲内核 **Kernel 11（`11_kernel_double_buffering.cuh`）**。首先完整译出原文结尾的三节——**正在推进的工作（Kernel 11）**、**结语**与**延伸阅读与参考资料**；随后完整收录 `src/kernels/11_kernel_double_buffering.cuh` 与配套的自动调优脚本 `scripts/kernel_11_autotuner.sh`，并深入剖析为何在 RTX A6000（4096×4096 FP32）上，半块 Warp 分工双缓冲反而从 Kernel 10 的 **21,779.3 GFLOP/s** 回落至 **17,278.3 GFLOP/s（74.3% cuBLAS）**。

## 正在推进的工作：Kernel 11

如果后续有时间回到这篇文章继续完善，我接下来会重点研究以下几个方向：

1. **双缓冲（Double Buffering）**，以实现计算与访存加载之间更充分的交错重叠。现阶段可以先参考 [CUTLASS Pipelining](https://github.com/NVIDIA/cutlass/blob/master/media/docs/efficient_gemm.md#pipelining)。在 CUTLASS 中，双缓冲是在两个层级上同时实施的：**GMEM $\Rightarrow$ SMEM**，以及 **SMEM $\Rightarrow$ 寄存器文件（Register File）**。
   - 在 Hopper 架构中，NVIDIA 引入了面向 **Warp 专业化（Warp Specialization）** 的新指令，例如允许部分 Warp 使用比其他 Warp 更少的寄存器。将这种机制与“无需经由寄存器、直接从 GMEM 加载数据到 SMEM”的专用指令结合起来，能够显著缓解寄存器压力。
2. **彻底消除 SMEM Bank Conflict**。这可以通过[优化共享内存中的数据布局（Shared Memory Layouts）](https://github.com/NVIDIA/cutlass/blob/master/media/docs/implicit_gemm_convolution.md#shared-memory-layouts)来实现。
3. **深入理解 [Triton](https://github.com/openai/triton) 中实现的 GEMM 内核**，具体方法是通过反汇编审视其生成的 PTX 代码。

## 结语

撰写这篇文章的体验与我此前那篇[在 CPU 上优化 SGEMM](https://siboehm.com/articles/22/Fast-MMM-on-CPU) 的文章非常相似：通过迭代式优化 SGEMM，是深入理解硬件性能特征的最佳途径之一。在编写 CUDA 程序的过程中，让我感到意外的是——一旦我先为内核的预期工作方式画出一张清晰的可视化示意图，把代码实际写出来竟然出奇地轻松。

此外，**幂律（Power laws）无处不在**。我只用了两个周末就写完了前 6 个内核，达到峰值性能的 80%（相对 cuBLAS）；而为了借助自动调优（Autotuning）和 Warptiling 把性能推进到 94%，我又额外花了四个周末。随着代码不断打磨，我在编写过程中获得的认知增量也呈现明显的边际递减，因此我决定把追逐最后 6% 性能的工作留到以后再做。

本文的所有代码均已开源发布在 [GitHub](https://github.com/siboehm/SGEMM_CUDA) 上。

最后，衷心感谢 [Godbolt.org](https://godbolt.org/)（用于检视 PTX 与 SASS 汇编）和 [Excalidraw](https://excalidraw.com/)（用于绘制内核数据流与分块图）的作者们！这两款工具使用起来都是一种享受，极大地加快了我的学习速度。

---

## 延伸阅读与参考资料

- 我之所以开始撰写这篇工作日志，是因为偶然看到了 [wangzyon 的 GitHub 仓库](https://github.com/wangzyon/NVIDIA_SGEMM_PRACTICE)，最初我在他的内核基础上做实验，随后从零开始重写了全部代码。与此高度相关的还有这篇介绍 [CUTLASS 库的 NVIDIA 官方博客](https://developer.nvidia.com/blog/cutlass-linear-algebra-cuda/)。
- 必读官方文档：[CUDA Toolkit Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html) 与 [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide)。[Kernel Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) 则进一步涵盖了缓存、执行流水线等底层硬件细节，以及各项可采集的性能剖析指标。
- ETH Zurich 教授 Onur Mutlu 在 YouTube 上公开了他的课程录像，其中与本文最相关的是 [Computer Architecture（计算机体系结构）](https://www.youtube.com/playlist?list=PL5Q2soXY2Zi-Mnk1PxjEIG32HAGILkTOF) 和 [Acceleration on Heterogeneous Systems（异构系统加速）](https://www.youtube.com/playlist?list=PL5Q2soXY2Zi_OwkTgEyA6tk3UsoPBH737)。
- [*Understanding Latency Hiding on GPUs*（理解 GPU 上的延迟隐藏）](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/EECS-2016-143.pdf)：Vasily Volkov 于 2016 年发表的博士论文，深入探讨了如何设计工作负载以同时吃满显存带宽与计算吞吐。由于成文于 2016 年，文中仅覆盖较早期的 GPU 架构；关于 Warp 同步编程（warp-synchronous programming）的章节已过时，现代写法请参考 [Using CUDA Warp-Level Primitives](https://developer.nvidia.com/blog/using-cuda-warp-level-primitives/)。
- NVIDIA 工程师 Lei Mao 的[技术博客（CUDA 专栏）](https://leimao.github.io/tags/CUDA/)上有大量高质量 CUDA 文章，包括关于[正确的 CUDA 错误检查实践](https://leimao.github.io/blog/Proper-CUDA-Error-Checking/)。
- 关于理解 SASS 指令集，目前似乎缺乏系统完善的官方资料，官方文档可参考 [CUDA Binary Utilities](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html)。更具实操价值的途径是研读开源 SASS 汇编器，例如 Da Yan 开发的 [turingas](https://github.com/daadaada/turingas)。
- 我也在持续收集兼具可读性与高性能的 CUDA 代码范例供学习参考：
  - ONNX Runtime 的 [CUDA Provider](https://github.com/microsoft/onnxruntime/tree/main/onnxruntime/core/providers/cuda)，例如其 [Warp 级 Softmax 实现](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/core/providers/cuda/math/softmax_warpwise_impl.cuh)。
  - NVIDIA 的开源库 [CUTLASS](https://github.com/NVIDIA/cutlass)，例如其 [GEMM 设备端实现](https://github.dev/NVIDIA/cutlass/blob/master/include/cutlass/gemm/device/gemm.h)——该实现利用双缓冲预取最内层维度，而这正是我当前内核中尚未补齐的一环。

---

## 源码精析：Kernel 11（半块 Warp 分工双缓冲）

尽管博客正文在 Kernel 10 处暂告一段落，但上游仓库提交了实现同步双缓冲的 **Kernel 11（`src/kernels/11_kernel_double_buffering.cuh`）**（以及下一章的异步流水线原型 Kernel 12）。Kernel 11 被纳入了上游 `README.md` 的 4096×4096 基准测试表：在 RTX A6000 上测得 **17,278.3 GFLOP/s（74.3% cuBLAS）**，反而比 Kernel 10（21,779.3 GFLOP/s，93.7% cuBLAS）低了约 20.7%。下面先给出 Kernel 11 的完整源码，再逐段剖析其设计逻辑与性能倒退的根源。

### 完整源码：`src/kernels/11_kernel_double_buffering.cuh`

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

### Kernel 11 逐段工程剖析

在 `src/runner.cu` 中，Kernel 11 的默认启动参数为：`NUM_THREADS = 256`（8 个 Warp）、`BM = 128`、`BN = 256`、`BK = 16`、`WM = 128`、`WN = 32`、`WNITER = 1`（推导出 `WMITER = 2`）、`TM = 8`、`TN = 8`。其核心改动集中在以下四个方面：

1. **共享内存翻倍构成 Ping-Pong 缓冲区（L105–L106）**：
   - `As[2 * BM * BK]` 与 `Bs[2 * BK * BN]` 将共享内存分为前槽位 `B0`（偏移 `0`）与后槽位 `B1`（偏移 `BM * BK` 和 `BK * BN`）。
   - 在上述默认配置下，静态共享内存占用为 $2 \times (128 \times 16 + 16 \times 256) \times 4\text{ B} = 49,152\text{ B} = 48\text{ KB}$，恰好触及 CUDA 默认静态共享内存上限（48 KB/Block）。
2. **线程块一分为二的“错相”生产者/消费者分工（L109, L120–L125）**：
   - 通过 `bool doubleBufferIdx = threadIdx.x >= (NUM_THREADS / 2)`，将 8 个 Warp 对半划分为 **Half 0**（Warp 0–3）与 **Half 1**（Warp 4–7）。
   - 因为只有一半线程参与某次 `loadFromGmem`，搬运索引统一对 `NUM_THREADS / 2` 取模，`rowStrideA` 与 `rowStrideB` 也相应减半（每条负责加载的线程要承担原来 2 倍的 GMEM 搬运循环次数）。
   - 注意：这并非 Hopper 意义上“专职生产、专职消费”的永久分工——因为全部 8 个 Warp 各自持有矩阵 `C` 中互不重叠的 `WM × WN` 输出块，Half 0 与 Half 1 都必须对所有 K 维分块执行 `processFromSmem`。因此 Kernel 11 采用了一种**交替加载、错相计算**的 3 阶段循环。
3. **步长为 `2 * BK` 的三阶段同步主循环（L141–L191）**：
   - 进入循环前，仅 Half 0 加载首个分块 `B0`，随后 `__syncthreads()`。
   - 每次循环推进 `2 * BK`，由三个 `__syncthreads()` 切分为三个阶段：
     - **阶段 1**：Half 0 计算 `B0`，同时 Half 1 从 GMEM 加载 `bkIdx + BK` 到 `B1`；随后同步。
     - **阶段 2**：Half 0 计算 `B1`，同时 Half 1 计算 `B0`（全块 8 个 Warp 均在计算，无 GMEM 加载）；随后同步。
     - **阶段 3**：Half 0 从 GMEM 加载 `bkIdx + 2 * BK` 到 `B0`，同时 Half 1 计算 `B1`；推进指针 `A += 2 * BK; B += 2 * BK * N;` 并同步。
4. **为何实测性能反而跌至 17,278.3 GFLOP/s（较 K10 下降 20.7%）？**
   - **三阶段屏障放大了关键路径**：在算力受限的 SGEMM 中，加载时间 $T_{\text{load}}$ 远小于计算时间 $T_{\text{comp}}$。阶段 1 中 Half 1 完成加载后必须干等 Half 0 算完 `B0`；阶段 3 中 Half 0 完成加载后必须干等 Half 1 算完 `B1`。整个线程块为了完成 **2 个分块** 的计算，竟然被迫串行穿过 **3 个计算阶段的时间墙**！
   - **半数 Warp 闲置导致调度器饥饿**：每线程累加器 `threadResults[128]` 加上 `regM[16]`、`regN[8]` 和两分支合并后的地址寄存器，使单线程寄存器用量高达约 170–190 个，256 线程单块占用约 46K 寄存器，每 SM 仅能驻留 **1 个线程块（8 Warp）**。当阶段 1 与阶段 3 仅剩 4 个 Warp 参与计算时，SM 内的 4 个 Warp Scheduler 每个只分到 **1 个活跃 Warp**，无法掩盖 `FFMA` / `LDS` 的指令发射延迟，直接造成大面积算力空转。

---

---

## 配套调优脚本：`scripts/kernel_11_autotuner.sh`

上游仓库同时提供了针对 Kernel 11 的穷举式自动调优脚本 `scripts/kernel_11_autotuner.sh`，通过 `sed` 动态改写 `src/runner.cu` 中的编译期常量并调用 `make` 重编译实测。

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

### 调优脚本要点与隐藏细节

1. **搜索空间与前置剪枝**：9 维网格共有 $4 \times 3 \times 3 \times 4 \times 4 \times 4 \times 4 \times 4 \times 2 = 73,728$ 种组合；通过整除性与 Warptile 几何约束剪枝后，仅保留合法配置进行编译测试，并设置 `timeout -v 8` 防止潜在死锁或超低占用率配置卡死搜索流程。
2. **脚本剪枝与 `runner.cu` 的一处微妙偏差**：仔细对照 `scripts/kernel_11_autotuner.sh`（L64–L87）与 `src/runner.cu`（L430–L445）会发现，脚本中的向量加载整除检查仍沿用了 Kernel 10 的公式 `(NUM_THREADS * 4) % BK == 0` 和 `(BM * BK) % (4 * NUM_THREADS) == 0`，而 `runner.cu` 为 Kernel 11 编写的 `static_assert` 实际要求 `(K11_NUM_THREADS / 2 * 4) % K11_BK == 0` 与 `(K11_BM * K11_BK) % (4 * K11_NUM_THREADS / 2) == 0`（因为 Kernel 11 仅用半数线程加载）。同时脚本未在剪枝阶段拦截静态共享内存超过 48 KB 的组合（如 `BM=256, BN=256, BK=32` 需要 $2 \times 16384 \times 4 = 128\text{ KB}$），这些组合会在 `make` 阶段直接编译失败。



---

<div class="next-section" markdown="1">

Kernel 11 用半块分工换来的三阶段屏障与寄存器膨胀反而拉低了吞吐量。在下一章 **[Part 12：Kernel 12（`cuda::memcpy_async` 双缓冲）与现代演进 →](../k12-double-buffering-async/)** 中，看作者如何启用 Ampere 硬件异步拷贝消除寄存器中转与半块闲置，并与 CUTLASS / Hopper TMA / Blackwell TMEM 接轨。

</div>
