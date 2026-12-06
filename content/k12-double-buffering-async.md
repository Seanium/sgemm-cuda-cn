在 Kernel 11（Part 11）中，将 Thread Block 硬拆为“一半加载、一半计算”并借助 `__syncthreads()` 进行三阶段错相协作，因调优阶段仅半数 Warp 参与计算及寄存器并集膨胀，性能反而跌至 17,278.3 GFLOP/s。为此，`siboehm/SGEMM_CUDA` 仓库的最后一个内核 **`12_kernel_double_buffering.cuh`（`runSgemmDoubleBuffering2`）** 转向了 Ampere 架构硬件原生支持的异步拷贝机制：**`cuda::memcpy_async` + 双 `cuda::barrier`**。

本章完整收录 Kernel 12 的源代码并逐行分析其三段式流水线设计及仍存留的性能短板，最后将视野扩展至工业界 **CUTLASS / cuBLAS 如何拿满 SIMT FP32 最后 6% 性能，以及向 Tensor Core MMA / Hopper TMA + WGMMA / Blackwell TMEM 的跨代演进**。

## 完整源码与设计剖析：`src/kernels/12_kernel_double_buffering.cuh`

为了彻底消除 Kernel 11 中的半块 Warp 闲置与“GMEM $\rightarrow$ 寄存器 $\rightarrow$ SMEM”中转带宽，作者在 `src/kernels/12_kernel_double_buffering.cuh` 中引入了 Ampere 架构硬件异步拷贝接口 `cuda::memcpy_async` 与双 `cuda::barrier`，实现了**全块协同的软件流水线双缓冲**。

### 完整源码：`src/kernels/12_kernel_double_buffering.cuh`

```cpp
#pragma once

#include <algorithm>
#include <cassert>
#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda/barrier>
#include <cuda_runtime.h>

#define CEIL_DIV(M, N) (((M) + (N)-1) / (N))

namespace {
template <const int BM, const int BN, const int BK, const int rowStrideA,
          const int rowStrideB, typename T>
__device__ void loadFromGmem(int N, int K, float *A, float *B, float *As,
                             float *Bs, int innerRowA, int innerColA,
                             int innerRowB, int innerColB, T &barrier) {

  for (uint offset = 0; offset + rowStrideA <= BM; offset += rowStrideA) {
    cuda::memcpy_async(&As[(innerColA * 4 + 0) * BM + innerRowA + offset],
                       &A[(innerRowA + offset) * K + innerColA * 4],
                       cuda::aligned_size_t<sizeof(float)>(sizeof(float)),
                       barrier);
    cuda::memcpy_async(&As[(innerColA * 4 + 1) * BM + innerRowA + offset],
                       &A[(innerRowA + offset) * K + innerColA * 4 + 1],
                       cuda::aligned_size_t<sizeof(float)>(sizeof(float)),
                       barrier);
    cuda::memcpy_async(&As[(innerColA * 4 + 2) * BM + innerRowA + offset],
                       &A[(innerRowA + offset) * K + innerColA * 4 + 2],
                       cuda::aligned_size_t<sizeof(float)>(sizeof(float)),
                       barrier);
    cuda::memcpy_async(&As[(innerColA * 4 + 3) * BM + innerRowA + offset],
                       &A[(innerRowA + offset) * K + innerColA * 4 + 3],
                       cuda::aligned_size_t<sizeof(float)>(sizeof(float)),
                       barrier);
  }

  for (uint offset = 0; offset + rowStrideB <= BK; offset += rowStrideB) {
    cuda::memcpy_async(&Bs[(innerRowB + offset) * BN + innerColB * 4],
                       &B[(innerRowB + offset) * N + innerColB * 4],
                       cuda::aligned_size_t<sizeof(float4)>(sizeof(float4)),
                       barrier);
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

} // namespace

/*
 * @tparam BM The threadblock size for M dimension SMEM caching.
 * @tparam BN The threadblock size for N dimension SMEM caching.
 * @tparam BK The threadblock size for K dimension SMEM caching.
 * @tparam WM M dim of continuous tile computed by each warp
 * @tparam WN N dim of continuous tile computed by each warp
 * @tparam WMITER The number of subwarp tiling steps in M dimension.
 * @tparam WNITER The number of subwarp tiling steps in N dimension.
 * @tparam TM The per-thread tile size for M dimension.
 * @tparam TN The per-thread tile size for N dimension.
 */
template <const int BM, const int BN, const int BK, const int WM, const int WN,
          const int WNITER, const int TM, const int TN, const int NUM_THREADS>
__global__ void __launch_bounds__(NUM_THREADS)
    runSgemmDoubleBuffering2(int M, int N, int K, float alpha, float *A,
                             float *B, float beta, float *C) {
  auto block = cooperative_groups::this_thread_block();
  __shared__ cuda::barrier<cuda::thread_scope::thread_scope_block> frontBarrier;
  __shared__ cuda::barrier<cuda::thread_scope::thread_scope_block> backBarrier;
  auto frontBarrierPtr = &frontBarrier;
  auto backBarrierPtr = &backBarrier;
  if (block.thread_rank() == 0) {
    init(&frontBarrier, block.size());
    init(&backBarrier, block.size());
  }
  __syncthreads();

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

  // Move blocktile to beginning of A's row and B's column
  A += cRow * BM * K;
  B += cCol * BN;
  // Move C_ptr to warp's output tile
  C += (cRow * BM + warpRow * WM) * N + cCol * BN + warpCol * WN;

  // calculating the indices that this thread will load into SMEM
  // we'll load 128bit / 32bit = 4 elements per thread at each step
  const uint innerRowA = threadIdx.x / (BK / 4);
  const uint innerColA = threadIdx.x % (BK / 4);
  constexpr uint rowStrideA = (NUM_THREADS * 4) / BK;
  const uint innerRowB = threadIdx.x / (BN / 4);
  const uint innerColB = threadIdx.x % (BN / 4);
  constexpr uint rowStrideB = NUM_THREADS / (BN / 4);

  // allocate thread-local cache for results in registerfile
  float threadResults[WMITER * TM * WNITER * TN] = {0.0};
  // we cache into registers on the warptile level
  float regM[WMITER * TM] = {0.0};
  float regN[WNITER * TN] = {0.0};

  int As_offset = 0;
  int Bs_offset = 0;

  // double-buffering: load first blocktile into SMEM
  loadFromGmem<BM, BN, BK, rowStrideA, rowStrideB>(
      N, K, A, B, As + As_offset * BM * BK, Bs + Bs_offset * BK * BN, innerRowA,
      innerColA, innerRowB, innerColB, (*frontBarrierPtr));

  // outer-most loop over block tiles
  for (uint bkIdx = 0; bkIdx < K - BK; bkIdx += BK) {
    // double-buffering: load next blocktile into SMEM
    loadFromGmem<BM, BN, BK, rowStrideA, rowStrideB>(
        N, K, A + BK, B + BK * N, As + (1 - As_offset) * BM * BK,
        Bs + (1 - Bs_offset) * BK * BN, innerRowA, innerColA, innerRowB,
        innerColB, (*backBarrierPtr));

    // compute the current blocktile
    (*frontBarrierPtr).arrive_and_wait();
    processFromSmem<BM, BN, BK, WM, WN, WMITER, WNITER, WSUBM, WSUBN, TM, TN>(
        regM, regN, threadResults, As + As_offset * BM * BK,
        Bs + Bs_offset * BK * BN, warpRow, warpCol, threadRowInWarp,
        threadColInWarp);
    A += BK;     // move BK columns to right
    B += BK * N; // move BK rows down

    As_offset = 1 - As_offset;
    Bs_offset = 1 - Bs_offset;
    // swap the front and back barriers
    auto tmp = frontBarrierPtr;
    frontBarrierPtr = backBarrierPtr;
    backBarrierPtr = tmp;

    __syncthreads();
  }

  // compute the last blocktile
  (*frontBarrierPtr).arrive_and_wait();
  processFromSmem<BM, BN, BK, WM, WN, WMITER, WNITER, WSUBM, WSUBN, TM, TN>(
      regM, regN, threadResults, As + As_offset * BM * BK,
      Bs + Bs_offset * BK * BN, warpRow, warpCol, threadRowInWarp,
      threadColInWarp);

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

### Kernel 12 逐段工程剖析

在 `src/runner.cu` 中，Kernel 12 的默认配置为：`NUM_THREADS = 128`（4 个 Warp）、`BM = 128`、`BN = 128`、`BK = 16`、`WM = 64`、`WN = 64`、`WNITER = 4`（推导出 `WMITER = 1`）、`TM = 8`、`TN = 4`。双缓冲共享内存占用为 $2 \times (128 \times 16 + 16 \times 128) \times 4\text{ B} = 32\text{ KB}$（远低于 K11 的 48 KB，GA102 单 SM 100 KB 共享内存可容纳最多 3 个线程块）。

1. **硬件异步拷贝与双屏障初始化（L108–L117）**：
   - 使用 `<cuda/barrier>` 在共享内存中声明 `frontBarrier` 与 `backBarrier`（作用域为 `thread_scope_block`），由 `thread_rank() == 0` 线程初始化预期到达数 `block.size()`，再以 `__syncthreads()` 确保所有线程可见。
   - 当 `cuda::memcpy_async` 绑定 `cuda::barrier` 并在 `sm_80+`（Ampere 及更新架构）上编译时，NVCC 将其降级为 PTX 的 `cp.async` 与 `cp.async.mbarrier.arrive`（SASS 中对应 `LDGSTS` 指令）：数据直接从 GMEM/L2 经由异步拷贝引擎写入 SMEM，**完全绕过寄存器文件**，且拷贝指令本身非阻塞发射。
2. **标准软件流水三段式结构（Prologue / Main Loop / Epilogue，L165–L203）**：
   - **序言（Prologue，L165–L168）**：全体 128 个线程协作发起第 0 块数据的异步加载，绑定至 `frontBarrierPtr`，目标为槽位 `0`。
   - **主循环（Main Loop，L171–L195）**：`bkIdx` 以 `BK` 为步长遍历至 `K - BK`：
     1. 立即发起**下一块**（`A + BK`, `B + BK * N`）到相反槽位（`1 - offset`）的异步加载，绑定至 `backBarrierPtr`；
     2. 调用 `(*frontBarrierPtr).arrive_and_wait()`，阻塞等待**当前块**异步拷贝完成；
     3. 全块 100% 的 Warp 同时进入 `processFromSmem` 计算当前槽位，在此期间下一块的 `LDGSTS` 在后台并行执行；
     4. 翻转槽位索引 `As_offset = 1 - As_offset; Bs_offset = 1 - Bs_offset;` 并交换 `frontBarrierPtr` 与 `backBarrierPtr`；
     5. 调用 `__syncthreads()`，防止跑得快的 Warp 进入下一次迭代后过早覆写其他 Warp 仍在读取的旧前槽位。
   - **尾声（Epilogue，L197–L203）**：等待最后一个分块就绪并完成最后一次 `processFromSmem`。
3. **隐藏在 `loadFromGmem` 中的关键性能短板（L22–L47）**：
   - **矩阵 B（L41–L46）**：使用 `cuda::aligned_size_t<sizeof(float4)>(sizeof(float4))`（16 字节对齐），完美映射到 Ampere 的 `cp.async.cg.shared.global`（128-bit，绕过 L1 直接从 L2 写入 SMEM，单条 `LDGSTS.E.BYPASS.128` 完成 4 个 `float`）。
   - **矩阵 A（L22–L39）**：由于 Kernel 12 延续了在写入 `As` 时实时转置的设计，源端相邻的 4 个 `float` 被分散写入 `As` 中相隔 `BM` 的 4 个非连续地址，因此被迫拆成 **4 次 4 字节（`sizeof(float)`）标量 `cuda::memcpy_async`**！在 Ampere 硬件上，只有 16 字节传输支持 L1 旁路（`cp.async.cg`），4 字节传输退化为 `cp.async.ca`，不仅使矩阵 A 的 `LDGSTS` 指令发射数暴增 **4 倍**、加剧 MIO/LSU 队列压力，还浪费了 L1 缓存带宽。
   - **缺少第二级（SMEM $\rightarrow$ 寄存器）双缓冲与多级环形缓冲**：K12 每轮仍需同时付出 `cuda::barrier` 同步与 `__syncthreads()` 开销，且在 `processFromSmem` 的 `dotIdx` 内层循环中未对 `regM`/`regN` 实施寄存器级预取。


---

## 架构对比与前沿演进：从 K11/K12 到 cuBLAS、CUTLASS 与 Tensor Core

| 维度 | Kernel 10（Warptiling） | Kernel 11（半块分工双缓冲） | Kernel 12（`cp.async` 双缓冲） | 现代 cuBLAS / CUTLASS（SIMT & Tensor Core） |
| :--- | :--- | :--- | :--- | :--- |
| **缓冲级数与路径** | 单缓冲（GMEM $\rightarrow$ RF $\rightarrow$ SMEM） | 双缓冲（GMEM $\rightarrow$ RF $\rightarrow$ SMEM） | 双缓冲（`cp.async` GMEM $\rightarrow$ SMEM，绕过 RF） | 多级环形缓冲（3–4 级 `cp.async` / TMA）+ RF 级双缓冲 |
| **线程/Warp 分工** | 全体同步加载 $\rightarrow$ 全体计算 | 对半错相分工（每 `2*BK` 经过 3 次屏障） | 全体发起异步预取 $\rightarrow$ 全体计算 | Ampere 全块流水；Hopper 专用 Producer/Consumer Warp Specialization |
| **矩阵 A 加载指令** | `LDG.E.128` + 4×`STS.32` | `LDG.E.128` + 4×`STS.32`（半块负载加倍） | 4× 4B `cp.async.ca`（转置破坏 16B 对齐） | 16B `cp.async.cg` / TMA + SMEM XOR Swizzle |
| **SMEM $\rightarrow$ RF 流水** | 无（单级 `regM`/`regN`） | 无 | 无 | 寄存器 ping-pong 预取，彻底掩盖 `LDS.128` 延迟 |
| **4096×4096 实测（A6000）** | **21,779.3 GFLOP/s（93.7%）** | **17,278.3 GFLOP/s（74.3%）** | 实验原型（待去除 A 标量 `cp.async` 与冗余同步） | **23,249.6 GFLOP/s（100% FP32）**；Tensor Core TF32/FP16 可达 150–300+ TFLOP/s |

工业级 GEMM 库之所以能拿下 K10 之后的最后 6% 并向更高算力维度跃迁，依靠的是两层演进：

1. **吃透 SIMT FP32 最后 6%**：
   - **两级软件流水线**：外层使用 3–4 级 `cp.async` 环形队列（`cp.async.commit_group` / `cp.async.wait_group`）掩盖 200–400 周期的显存/L2 延迟；内层在寄存器侧建立 `regM[2]`/`regN[2]` 双缓冲，用当前 `dotIdx` 的 `FFMA` 掩盖下一拍 `dotIdx + 1` 的 `LDS.128`（~25 周期）延迟。
   - **XOR Swizzle 共享内存布局**：无需额外 padding 列，通过地址异或映射同时保证 128-bit `cp.async.cg` / `LDS.128` 向量化对齐与零 Bank Conflict。
   - **CTA 光栅化重排（Threadblock Swizzling）与 Split-K / Stream-K**：按空间局部性重排 Block 调度顺序以提高 84 个 SM 间的 L2 缓存命中率，并在瘦长/小规模矩阵上拆分 K 维消除尾效应（Wave Quantization）。
   - **SASS 级指令交错与 Reuse Cache 调优**：cuBLAS 对 `FFMA.reuse` 标位与寄存器 Bank 冲突做了精细的手工调度。
2. **跃迁至现代 Tensor Core 架构（Ampere $\rightarrow$ Hopper $\rightarrow$ Blackwell）**：
   - **Ampere（`sm_80`/`sm_86`）**：Warp 级同步矩阵指令 `mma.sync`（SASS 中为 `HMMA`），将单周期吞吐从 FP32 SIMT 提升 4×（TF32）至 8×（FP16/BF16）。
   - **Hopper（`sm_90`）**：引入 **TMA（Tensor Memory Accelerator）** 与 **WGMMA（Warpgroup MMA）**，并结合 `setmaxnreg.inc` / `setmaxnreg.dec` 动态寄存器重分配——专职 Producer Warp 仅占用极少寄存器（如 24–40 个）负责单线程发射 TMA 异步块传输，释放出的寄存器全部划归 Consumer Warpgroup（可达 232–240 个/线程）用于大型 `wgmma.mma_async` 累加器，从硬件层面根治了 Kernel 11 尝试 Warp 分工时遭遇的寄存器并集膨胀与半块算力闲置难题。
   - **Blackwell（`sm_100`）**：进一步推出片上专用 **TMEM（Tensor Memory）** 存放累加器，彻底解耦矩阵计算与通用寄存器文件（RF），并通过单线程异步 `tcgen05.mma` 与 2-CTA 协同计算把 GEMM 流水线推进到新的硬件范式。
