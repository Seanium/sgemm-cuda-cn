经过前六轮结构性优化（全局内存合并、共享内存分块、1D/2D 寄存器分块、`float4` 向量化与 `As` 转置），我们在 RTX A6000 上已经达到 **18,237.3 GFLOP/s（78.4% cuBLAS）**。在跳过实测反而变慢的 Bank Conflict 专项实验（Kernel 7 与 Kernel 8）后，Kernel 9 将现有算子彻底参数化，通过自动化脚本系统搜索分块超参数空间，将 4096×4096×4096 FP32 SGEMM 性能进一步推升至 **19,721.0 GFLOP/s（19.72 TFLOP/s，达到 cuBLAS 的 84.8%）**。

## Kernel 9：自动调优（Autotuning）<d-footnote>我跳过了 Kernel 7 和 Kernel 8，这两个内核是我此前探索如何最佳消除共享内存 Bank Conflict（存储体冲突）时编写的。它们确实消除了冲突，但整体运行速度反而更慢，因此此处不再展开。</d-footnote>

截至目前，我们已经累积了五个模板参数：

- `BM`、`BN` 和 `BK`，用于指定每次从全局内存（GMEM）缓存到共享内存（SMEM）的数据量。
- `TM` 和 `TN`，用于指定从共享内存（SMEM）缓存到寄存器（Register）的数据量。

在 Kernel 6 中，这些参数被硬编码为 `BM=BN=128` 以及 `BK=TM=TN=8`。我编写了一个 Bash 脚本，用于遍历所有合理的参数组合并对它们的运行时间进行基准测试。要实现这一点，我必须确保两件事：

- 明确哪些参数组合是合理的，并跳过不合理的组合。<d-footnote>一个不合理配置的例子：我希望将所有 SMEM 加载都向量化，因此 `BM * BK`（即 `As` 的元素总数）必须能被 `4 * NUM_THREADS` 整除——因为在 GMEM 到 SMEM 的加载循环的每一次迭代中，Block 内的每个线程都会发起一次 4 路宽（128-bit）的向量化加载。</d-footnote>
- 确保内核实现对于筛选后剩余的约 400 种不同超参数配置都是完全正确的。

为此对代码进行的一系列必要改造，最终花了我相当长的时间。

事实证明，最优参数会因 GPU 型号的不同而发生相当大的变化。<d-footnote>我猜这就是为什么像 Triton 这样的编译器会内置自动调优（Autotuning）例程。我也很好奇 cuBLAS 内部是如何处理的——他们很可能在 cuBLAS 二进制文件里内置了一张预计算好的映射表，将 `{GPU 型号, 矩阵尺寸, 数据类型, ...}` 直接映射到最优的 GEMM 实现。</d-footnote> 在我的 RTX A6000 上，将参数调整为 `BM=BN=128`、`BK=16`、`TM=TN=8` 使性能提升了 5%，从约 19 TFLOP/s 提升至约 20 TFLOP/s（在完整基准测试表中精确值为从 18,237.3 GFLOP/s 提升至 19,721.0 GFLOP/s）。而在一块 NVIDIA A100 SMX4 40GB 上，这同一套配置仅跑出 12 TFLOP/s，比自动调优器在该卡上找到的最优配置（`BM=BN=64`、`BK=16`、`TM=TN=4`，达到 12.6 TFLOP/s）低了 6%。<d-footnote>A100 的 FP32 算力低于 A6000，这也是其绝对 FLOP/s 数值偏低的原因（cuBLAS 在 A100 上的 FP32 SGEMM 达到 14.7 TFLOP/s）。NVIDIA 官方标称 A100 的 FP32 峰值为 19.5 TFLOP/s，而 A6000 为 38.7 TFLOP/s。</d-footnote>

我无法确切解释为什么恰恰是这些特定参数组合产生了最优性能。自动调优确实行之有效，每一个高性能计算库都在使用它，但这种“知其然而不知其所以然”的结果也让人感到十分不痛快。<d-footnote>我确信，只要有足够的时间、足够底层的硬件性能计数器（Performance Counters）访问权限，再加上和 NVIDIA 工程师面对面交流的机会，我终究能把背后的原因彻底弄明白。怀着“计算机归根结底是可以被理解的”这样一种坚定信念，是一件好事。</d-footnote>

## 完整源码：`src/kernels/9_kernel_autotuned.cuh`

下面是上游仓库 `siboehm/SGEMM_CUDA` 中 Kernel 9 的完整内核源码：

```cpp
#pragma once

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#define CEIL_DIV(M, N) (((M) + (N)-1) / (N))
const int K9_NUM_THREADS = 256;

template <const int BM, const int BN, const int BK, const int TM, const int TN>
__global__ void __launch_bounds__(K9_NUM_THREADS)
    sgemmAutotuned(int M, int N, int K, float alpha, float *A, float *B,
                   float beta, float *C) {
  const uint cRow = blockIdx.y;
  const uint cCol = blockIdx.x;

  // size of warptile
  constexpr int WM = TM * 16;
  constexpr int WN = TN * 16;
  // iterations of warptile
  constexpr int WMITER = CEIL_DIV(BM, WM);
  constexpr int WNITER = CEIL_DIV(BN, WN);

  // Placement of the thread in the warptile
  const int threadCol = threadIdx.x % (WN / TN);
  const int threadRow = threadIdx.x / (WN / TN);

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
  constexpr uint rowStrideA = (K9_NUM_THREADS * 4) / BK;
  const uint innerRowB = threadIdx.x / (BN / 4);
  const uint innerColB = threadIdx.x % (BN / 4);
  constexpr uint rowStrideB = K9_NUM_THREADS / (BN / 4);

  // allocate thread-local cache for results in registerfile
  float threadResults[WMITER * WNITER * TM * TN] = {0.0};
  float regM[TM] = {0.0};
  float regN[TN] = {0.0};

  // outer-most loop over block tiles
  for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {
    // populate the SMEM caches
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
    __syncthreads();

    for (uint wmIdx = 0; wmIdx < WMITER; ++wmIdx) {
      for (uint wnIdx = 0; wnIdx < WNITER; ++wnIdx) {
        // calculate per-thread results
        for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
          // block into registers
          for (uint i = 0; i < TM; ++i) {
            regM[i] = As[dotIdx * BM + (wmIdx * WM) + threadRow * TM + i];
          }
          for (uint i = 0; i < TN; ++i) {
            regN[i] = Bs[dotIdx * BN + (wnIdx * WN) + threadCol * TN + i];
          }
          for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
            for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {
              threadResults[(wmIdx * TM + resIdxM) * (WNITER * TN) +
                            wnIdx * TN + resIdxN] +=
                  regM[resIdxM] * regN[resIdxN];
            }
          }
        }
      }
    }
    __syncthreads();
    // advance blocktile
    A += BK;     // move BK columns to right
    B += BK * N; // move BK rows down
  }

  // write out the results
  for (uint wmIdx = 0; wmIdx < WMITER; ++wmIdx) {
    for (uint wnIdx = 0; wnIdx < WNITER; ++wnIdx) {
      float *C_interim = C + (wmIdx * WM * N) + (wnIdx * WN);
      for (uint resIdxM = 0; resIdxM < TM; resIdxM += 1) {
        for (uint resIdxN = 0; resIdxN < TN; resIdxN += 4) {
          // load C vector into registers
          float4 tmp = reinterpret_cast<float4 *>(
              &C_interim[(threadRow * TM + resIdxM) * N + threadCol * TN +
                         resIdxN])[0];
          // perform GEMM update in reg
          const int i =
              (wmIdx * TM + resIdxM) * (WNITER * TN) + wnIdx * TN + resIdxN;
          tmp.x = alpha * threadResults[i + 0] + beta * tmp.x;
          tmp.y = alpha * threadResults[i + 1] + beta * tmp.y;
          tmp.z = alpha * threadResults[i + 2] + beta * tmp.z;
          tmp.w = alpha * threadResults[i + 3] + beta * tmp.w;
          // write back
          reinterpret_cast<float4 *>(&C_interim[(threadRow * TM + resIdxM) * N +
                                                threadCol * TN + resIdxN])[0] =
              tmp;
        }
      }
    }
  }
}
```

### 核心代码逐段解析

1. **固定线程数与 `__launch_bounds__(K9_NUM_THREADS)`（第 11–14 行）**：
   - 在 Kernel 5 和 Kernel 6 中，每个 Block 的线程数直接耦合于 `(BM * BN) / (TM * TN)`。一旦开放超参搜索（例如 `BM=BN=256, TM=TN=4`），耦合公式会要求单 Block 启动 $4096$ 个线程，直接突破 CUDA 1024 线程/Block 的硬件上限；反之，若 `BM=BN=64, TM=TN=8`，单 Block 又仅剩 64 线程（2 个 Warp），无法喂饱 SM 内的 4 个 Warp Scheduler。
   - Kernel 9 将 `K9_NUM_THREADS` 解耦并固定为 `256`（8 个 Warp），同时通过 `__launch_bounds__(K9_NUM_THREADS)` 向 `ptxas` 显式承诺该 Kernel 每个 Block 最多只启动 256 个线程，从而允许编译器按 256 线程/Block 的上限规划寄存器分配预算（而不必按默认 1024 线程保守压低寄存器）。
2. **子块迭代维度 `WM / WN / WMITER / WNITER`（第 20–29 行）**：
   - 将 256 个线程固定排布为 $16 \times 16$ 的逻辑二维网格（因为 `WN / TN == 16` 恒成立，故 `threadCol = threadIdx.x % 16`、`threadRow = threadIdx.x / 16`）。
   - 单轮子块计算覆盖的矩阵尺寸为 `WM = 16 * TM` 行、`WN = 16 * TN` 列；为了覆盖整个 `BM × BN` 的 Block Tile，沿行方向循环 `WMITER = BM / WM` 次，沿列方向循环 `WNITER = BN / WN` 次。
   - 注意：作者在注释中将 `WM × WN` 称为“warptile”，但实际上它是由全部 256 个线程（8 个 Warp）共同执行的 Block 子分块迭代；真正按 32 线程 Warp 划分局部性的 Warptiling 将在下一章 Kernel 10 中正式登场。
3. **泛化的 `float4` 向量化搬运循环（第 42–71 行）**：
   - 相比 Kernel 6 默认一次循环即可搬完 `As` 与 `Bs`，当 `BM * BK > 1024` 或 `BK * BN > 1024` 时，256 个线程单次 `float4` 加载（共 $256 \times 4 = 1024$ 个 `float`）不足以填满整个共享内存分块。
   - 因此引入 `rowStrideA = (K9_NUM_THREADS * 4) / BK` 和 `rowStrideB = K9_NUM_THREADS / (BN / 4)`，以 `offset` 为步长循环搬运多行，同时保留了将 `A` 在写入 `As` 时原地转置的优化，保证后续计算阶段读 `As` 时沿 `M` 维度连续访问。
4. **三级外积计算与 `float4` 写回（第 74–126 行）**：
   - 每个线程在寄存器中维护大小为 `WMITER * WNITER * TM * TN = (BM * BN) / 256` 的累加数组 `threadResults`。
   - 内层对每个 `(wmIdx, wnIdx)` 子块执行 `BK` 次外积累加；完成全部 `K` 维归约后，写回阶段以步长 4 沿 `N` 维用 `float4` 执行 `LDG.E.128` 读旧 `C`、完成 `alpha * acc + beta * C` 更新并执行 `STG.E.128` 向量化写回。

## 启动配置与编译期断言：`src/runner.cu`

为了在编译阶段立即拦截违背向量化对齐或整除条件的非法配置，`src/runner.cu` 中的启动包装函数 `runSgemmAutotuned` 添加了 6 条 `static_assert` 约束，并保留了 RTX A6000 与 A100 两套调优结果：

```cpp
void runSgemmAutotuned(int M, int N, int K, float alpha, float *A, float *B,
                       float beta, float *C) {
  // A100
  // const uint K9_BK = 16;
  // const uint K9_TM = 4;
  // const uint K9_TN = 4;
  // const uint K9_BM = 64;
  // const uint K9_BN = 64;
  // A6000
  const uint K9_BK = 16;
  const uint K9_TM = 8;
  const uint K9_TN = 8;
  const uint K9_BM = 128;
  const uint K9_BN = 128;
  dim3 blockDim(K9_NUM_THREADS);

  static_assert(
      (K9_NUM_THREADS * 4) % K9_BK == 0,
      "NUM_THREADS*4 must be multiple of K9_BK to avoid quantization issues "
      "during GMEM->SMEM tiling (loading only parts of the final row of Bs "
      "during each iteraion)");
  static_assert(
      (K9_NUM_THREADS * 4) % K9_BN == 0,
      "NUM_THREADS*4 must be multiple of K9_BN to avoid quantization issues "
      "during GMEM->SMEM tiling (loading only parts of the final row of As "
      "during each iteration)");
  static_assert(
      K9_BN % (16 * K9_TN) == 0,
      "K9_BN must be a multiple of 16*K9_TN to avoid quantization effects");
  static_assert(
      K9_BM % (16 * K9_TM) == 0,
      "K9_BM must be a multiple of 16*K9_TM to avoid quantization effects");
  static_assert((K9_BM * K9_BK) % (4 * K9_NUM_THREADS) == 0,
                "K9_BM*K9_BK must be a multiple of 4*256 to vectorize loads");
  static_assert((K9_BN * K9_BK) % (4 * K9_NUM_THREADS) == 0,
                "K9_BN*K9_BK must be a multiple of 4*256 to vectorize loads");

  dim3 gridDim(CEIL_DIV(N, K9_BN), CEIL_DIV(M, K9_BM));
  sgemmAutotuned<K9_BM, K9_BN, K9_BK, K9_TM, K9_TN>
      <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}
```

> 注：上游 `runner.cu` 前两条 `static_assert` 的报错提示文本中把 `As` 与 `Bs` 写反了——`(K9_NUM_THREADS * 4) % K9_BK == 0` 实际约束的是搬运 `As` 时的 `rowStrideA`，而 `(K9_NUM_THREADS * 4) % K9_BN == 0` 实际约束的是搬运 `Bs` 时的 `rowStrideB`，断言表达式本身完全正确。

## 完整自动化搜索脚本：`scripts/kernel_9_autotuner.sh`

下面是仓库中用于执行网格搜索（Grid Search）的完整 Bash 调优脚本：

```bash
#!/usr/bin/env bash

set -u

# Define the range of values for each parameter
BK_VALUES=(8 16 32 64)
TM_VALUES=(4 8 16 32)
TN_VALUES=(4 8 16 32)
BM_VALUES=(64 128 256)
BN_VALUES=(64 128 256)
NUM_THREADS_VALUES=(256)

cd "$(dirname "$0")"
cd "../build"

RUNNER="../src/runner.cu"
KERNEL="../src/kernels/9_kernel_autotuned.cuh"
OUTPUT="../benchmark_results/kernel_9_autotune_results.txt"

# Clear the output file
echo "" > $OUTPUT

# Set GPU to use
export DEVICE="2"

TOTAL_CONFIGS="$(( ${#NUM_THREADS_VALUES[@]} * ${#BK_VALUES[@]} * ${#TM_VALUES[@]} * ${#TN_VALUES[@]} * ${#BM_VALUES[@]} * ${#BN_VALUES[@]} ))"
CONFIG_NUM=0

# Loop through all combinations of parameters
for bk in ${BK_VALUES[@]}; do
  for tm in ${TM_VALUES[@]}; do
    for tn in ${TN_VALUES[@]}; do
      for bm in ${BM_VALUES[@]}; do
        for bn in ${BN_VALUES[@]}; do
          for nt in ${NUM_THREADS_VALUES[@]}; do
            echo ""
            CONFIG_NUM=$(( $CONFIG_NUM + 1 ))

            # skip configurations that don't fullfil preconditions
            config="BK=$bk TM=$tm TN=$tn BM=$bm BN=$bn NT=$nt"
            if [[ $(( ($nt * 4) % bk )) -ne 0 ]]; then
              echo "VECTORIZE: Skipping $config because (NUM_THREADS * 4) % BK = $(( ($nt * 4) % bk )) != 0))"
              continue
            fi
            if [[ $(( ($nt * 4) % bn )) -ne 0 ]]; then
              echo "VECTORIZE: Skipping $config because (NUM_THREADS * 4) % BN = $(( ($nt * 4) % bn )) != 0))"
              continue
            fi
            if [[ $(( $bn % (16 * $tn ) )) -ne 0 ]]; then
              echo "QUANTIZATION: Skipping $config because BN % (16 * TN) = $(( $bn % (16 * $tn ) )) != 0))"
              continue
            fi
            if [[ $(( $bm % (16 * $tm ) )) -ne 0 ]]; then
              echo "QUANTIZATION: Skipping $config because BM % (16 * TM) = $(( $bm % (16 * $tm ) )) != 0))"
              continue
            fi
            if [[ $(( ($bm * $bk) % ( 4 * $nt ) )) -ne 0 ]]; then
              echo "VECTORIZE: Skipping $config because (BM * BK) % (4 * NUM_THREADS) = $(( ($bm * $bk) % ( 4 * 256 ) )) != 0))"
              continue
            fi
            if [[ $(( ($bn * $bk) % ( 4 * $nt ) )) -ne 0 ]]; then
              echo "VECTORIZE: Skipping $config because (BN * BK) % (4 * NUM_THREADS) = $(( ($bn * $bk) % ( 4 * 256 ) )) != 0))"
              continue
            fi

            # Update the parameters in the source code
            sed -i "s/const uint K9_BK = .*/const uint K9_BK = $bk;/" $RUNNER
            sed -i "s/const uint K9_TM = .*/const uint K9_TM = $tm;/" $RUNNER
            sed -i "s/const uint K9_TN = .*/const uint K9_TN = $tn;/" $RUNNER
            sed -i "s/const uint K9_BM = .*/const uint K9_BM = $bm;/" $RUNNER
            sed -i "s/const uint K9_BN = .*/const uint K9_BN = $bn;/" $RUNNER
            sed -i "s/const int K9_NUM_THREADS = .*/const int K9_NUM_THREADS = $nt;/" $KERNEL
            
            # Rebuild the program
            make 

            echo "($CONFIG_NUM/$TOTAL_CONFIGS): BK=$bk TM=$tm TN=$tn BM=$bm BN=$bn NUM_THREADS=$nt" |& tee -a $OUTPUT
            # Run the benchmark and get the result
            # Kill the program after 4 seconds if it doesn't finish
            timeout -v 4 ./sgemm 9 | tee -a $OUTPUT
          done
        done
      done
    done
  done
done
```

### 脚本工作流拆解

1. **笛卡尔积空间与前置剪枝**：
   - 脚本定义的原始参数网格规模为 $4 \times 4 \times 4 \times 3 \times 3 \times 1 = 576$ 组配置（当早期实验同时扫描多种 `NUM_THREADS` 如 `{128, 256, 512}` 时，合法配置约在 400 组量级；在最终提交的固定 `NUM_THREADS=(256)` 版本中，经 6 条 `VECTORIZE` / `QUANTIZATION` 规则剪枝后剩余 **133 组**合法配置）。
   - 这 6 条 `if` 过滤条件与 `runner.cu` 中的 6 条 `static_assert` 一一对应，确保进入编译环节的参数不会因整除失败而在 `make` 阶段报错浪费时间。
2. **源码原地替换与增量编译**：
   - 由于 `BM/BN/BK/TM/TN` 全部是 C++ 编译期模板实参（`template <const int ...>`），脚本通过 `sed -i` 直接改写 `runner.cu` 与 `9_kernel_autotuned.cuh` 中的常量定义，再调用 `make` 仅重新编译受影响的翻译单元。
3. **超时熔断保护（`timeout -v 4 ./sgemm 9`）**：
   - 某些通过了语法整除检查的配置（例如 `BM=BN=256`）会导致单线程累加器数量达到 $256$ 个，直接突破每线程 255 寄存器的硬件上限并引发严重的本地内存溢出（Register Spilling），或者在共享内存超限时失败。设置 4 秒超时机制可以自动终止极端低效的配置，保证整轮自动调优顺利完成。

## 性能基准与跨 GPU 架构对比

| GPU 型号 | Kernel / 参数配置 | 实测吞吐量 | 相对该卡 cuBLAS 比例 | 备注 |
| :--- | :--- | ---: | ---: | :--- |
| **RTX A6000 (GA102, SM 8.6)** | K6 默认 (`BM=BN=128, BK=8, TM=TN=8`) | 18,237.3 GFLOP/s | 78.4% | 向量化与 `As` 转置基线 |
| **RTX A6000 (GA102, SM 8.6)** | **K9 最优 (`BM=BN=128, BK=16, TM=TN=8`)** | **19,721.0 GFLOP/s** | **84.8%** | `BK` 翻倍带来 +8.1% 基准提升 |
| **RTX A6000 (GA102, SM 8.6)** | cuBLAS FP32 参考 | 23,249.6 GFLOP/s | 100.0% | 4096×4096×4096 矩阵基线 |
| **A100 SMX4 40GB (GA100, SM 8.0)** | A6000 最优配置 (`BM=BN=128, BK=16, TM=TN=8`) | 12.0 TFLOP/s | 81.6% | 跨卡直接迁移存在 6% 性能损失 |
| **A100 SMX4 40GB (GA100, SM 8.0)** | **A100 最优 (`BM=BN=64, BK=16, TM=TN=4`)** | **12.6 TFLOP/s** | **85.7%** | 更小分块换取更高占用率 |
| **A100 SMX4 40GB (GA100, SM 8.0)** | cuBLAS FP32 参考 | 14.7 TFLOP/s | 100.0% | A100 标称 FP32 峰值 19.5 TFLOP/s |
