在 Kernel 4 中，我们通过一维分块（1D Blocktiling）让每个线程沿行方向计算 $TM = 8$ 个输出元素，性能一举跃升至 `8,474.7 GFLOP/s`（cuBLAS 的 `36.5%`）。然而，每个线程在计算这 8 个结果时仍需对共享内存进行大量重复读取。Kernel 5 将分块思路进一步拓展到二维（2D Blocktiling），令每个线程同时负责计算 $C$ 矩阵中一个 $8 \times 8$ 的结果子块（共 64 个输出元素），并将 `As` 与 `Bs` 切片缓存进线程私有寄存器后执行外积累加——最终在 RTX A6000（$4096^3$ FP32）上取得 **`15,971.7 GFLOP/s`（cuBLAS 的 `68.7%`）**，性能再次实现近 2 倍飞跃。

## Kernel 5：通过二维分块（2D Blocktiling）提升算术强度

Kernel 5 的核心思路是让**每个线程计算输出矩阵 $C$ 中一个 $8 \times 8$ 网格（共 64 个元素）**。在内核的第一阶段，Block 内的所有线程依然需要协同工作，将当前分块的数据从全局内存（GMEM）搬运至共享内存（SMEM）缓存。由于此时单个 Block 覆盖的 $C$ 矩阵分块扩大到了 $128 \times 128$，而 Block 内仅启动了 $(128 \times 128)/(8 \times 8) = 256$ 个线程，因此我们需要让**每个线程负责加载多个元素**。

下面这段代码展示了协作搬运逻辑，紧随其后的是全局内存加载过程的示意图：

![Kernel 5 全局内存（GMEM）协作加载至共享内存（SMEM）示意图](/assets/images/kernel_5_GMEM_loading.png)

```cpp
for (uint loadOffset = 0; loadOffset < BM; loadOffset += strideA) {
  As[(innerRowA + loadOffset) * BK + innerColA] =
      A[(innerRowA + loadOffset) * K + innerColA];
}
for (uint loadOffset = 0; loadOffset < BK; loadOffset += strideB) {
  Bs[(innerRowB + loadOffset) * BN + innerColB] =
      B[(innerRowB + loadOffset) * N + innerColB];
}
__syncthreads();
```

当共享内存缓存填充完毕后，每个线程读取其对应的 `As` 与 `Bs` 元素相乘，并将结果累加到线程私有的局部寄存器中。下图展示了（与之前相同的）沿输入矩阵 $K$ 维推进的外层循环，以及用于点积归约与 $TN$、$TM$ 维度的三层内循环：

![Kernel 5 二维分块（2D Blocktiling）外层分块循环与内层三维计算循环示意图](/assets/images/kernel_5_2D_blocktiling.png)

内核中最核心的计算循环如下所示<d-footnote>原文此处附有 <a href="https://godbolt.org" target="_blank" rel="noopener">Godbolt</a> 汇编对比链接，用于观察 NVCC 对内层三层循环的寄存器分配与展开行为。</d-footnote>：

```cpp
// 在寄存器文件中分配线程局部的结果累加缓存
float threadResults[TM * TN] = {0.0};
// 用于缓存 As 与 Bs 切片的寄存器数组
float regM[TM] = {0.0};
float regN[TN] = {0.0};

// 最外层循环：沿 K 维度遍历所有 Block Tile
for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {
  // 填充共享内存缓存 As 与 Bs
  for (uint loadOffset = 0; loadOffset < BM; loadOffset += strideA) {
    As[(innerRowA + loadOffset) * BK + innerColA] =
        A[(innerRowA + loadOffset) * K + innerColA];
  }
  for (uint loadOffset = 0; loadOffset < BK; loadOffset += strideB) {
    Bs[(innerRowB + loadOffset) * BN + innerColB] =
        B[(innerRowB + loadOffset) * N + innerColB];
  }
  __syncthreads();

  // 将指针推进至下一个 Block Tile
  A += BK;     // 向右移动 BK 列
  B += BK * N; // 向下移动 BK 行

  // 计算每个线程负责的 TM * TN 个结果
  for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
    // 将当前 dotIdx 对应的 As 与 Bs 元素加载到寄存器中
    for (uint i = 0; i < TM; ++i) {
      regM[i] = As[(threadRow * TM + i) * BK + dotIdx];
    }
    for (uint i = 0; i < TN; ++i) {
      regN[i] = Bs[dotIdx * BN + threadCol * TN + i];
    }
    // 在寄存器缓存上执行外积，并累加至 threadResults
    for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
      for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {
        threadResults[resIdxM * TN + resIdxN] +=
            regM[resIdxM] * regN[resIdxN];
      }
    }
  }
  __syncthreads();
}
```

在内层计算部分，我们通过将 `dotIdx` 设为三层内循环中的最外层，并显式地把内侧两层循环所需的操作数加载到寄存器数组 `regM` 与 `regN` 中，显著减少了共享内存（SMEM）的访问次数。

下图按时间步展示了 `dotIdx` 循环的推进过程，直观呈现了每一步有哪些共享内存元素被加载进线程局部寄存器中<d-footnote>为便于绘图展示，原图适当缩小了分块维度；在实际运行的 Kernel 5 中，模板参数取值为 <code>BM = BN = 128</code>、<code>BK = TM = TN = 8</code>。</d-footnote>：

![Kernel 5 寄存器分块（Register Blocking）：沿 dotIdx 时间轴的 SMEM 到寄存器外积加载轨迹（示意图中缩小了维度，实际内核中 BK=TM=TN=8）](/assets/images/kernel_5_reg_blocking.png)

### 性能表现与访存量核算

最终实测性能达到了约 **`16 TFLOP/s`**（在 $4096 \times 4096$ 基准测试中精确为 **`15,971.7 GFLOP/s`**，达到 cuBLAS 的 **`68.7%`**），相比 Kernel 4 再次实现了近 2 倍的加速。

让我们重复一遍单线程的访存次数核算。现在每个线程同时计算 $TM \times TN = 8 \times 8 = 64$ 个输出元素（默认配置下 $BM = BN = 128, BK = 8$，单 Block 共享内存为 `As` 1024 个 `float` + `Bs` 1024 个 `float`，线程数 `numThreads` = 256）：

- **GMEM 加载次数（每线程）**：$\dfrac{K}{8}$（外层 `bkIdx` 循环次数）$\times\ 2$（`A + B`）$\times\ \dfrac{1024}{256}$（`sizeSMEM / numThreads`，即每线程每次加载 4 个元素）$= K$ 次加载。
- **SMEM 加载次数（每线程）**：$\dfrac{K}{8}$（外层循环次数）$\times\ 8$（`dotIdx` 步数）$\times\ 2$（`A + B`）$\times\ 8$（每步加载 `regM[8]` 与 `regN[8]`）$= 16K$ 次加载。
- **均摊到每个输出元素的访存次数**：
  - 全局内存（GMEM）：$\dfrac{K}{64}$ 次加载（较 Kernel 4 的 $\dfrac{K}{32}$ 减半，较 Kernel 3 的 $\dfrac{K}{16}$ 降至 $1/4$）；
  - 共享内存（SMEM）：$\dfrac{K}{4}$ 次加载（较 Kernel 4 的 $\dfrac{9}{8}K$ 骤降 $4.5\times$，较 Kernel 3 的 $2K$ 骤降 $8\times$）。

内核的性能已经逐渐达到令人满意的水平，但通过 Profiler 观察可以发现，由**内存流水线拥塞（memory pipeline congestion）引起的 Warp Stall 依然过于频繁**。在下一章的 Kernel 6 中，我们将采取两项针对性优化措施来打破这一瓶颈：其一是对 `As` 在存入共享内存时执行**转置（Transpose）**，以解锁共享内存加载的自动向量化；其二是向编译器承诺全局内存访问的对齐属性，以生成 128-bit 宽度的向量化访存指令。

---

## 完整上游源码：`src/kernels/5_kernel_2D_blocktiling.cuh`

以下为上游仓库 `siboehm/SGEMM_CUDA` 中 Kernel 5 的完整内核定义：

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
__global__ void __launch_bounds__((BM * BN) / (TM * TN), 1)
    sgemm2DBlocktiling(int M, int N, int K, float alpha, const float *A,
                       const float *B, float beta, float *C) {
  const uint cRow = blockIdx.y;
  const uint cCol = blockIdx.x;

  const uint totalResultsBlocktile = BM * BN;
  // 每个线程负责计算 Block Tile 中的 TM*TN 个结果元素
  const uint numThreadsBlocktile = totalResultsBlocktile / (TM * TN);

  // ResultsPerBlock / ResultsPerThread == ThreadsPerBlock
  assert(numThreadsBlocktile == blockDim.x);

  // BN/TN 表示沿矩阵列方向（N 维）横向排布的线程数
  const int threadCol = threadIdx.x % (BN / TN);
  const int threadRow = threadIdx.x / (BN / TN);

  // 在共享内存中为当前 Block Tile 分配缓存空间
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  // 将指针移动至当前 Block 对应的 A 行起点、B 列起点与 C 子块起点
  A += cRow * BM * K;
  B += cCol * BN;
  C += cRow * BM * N + cCol * BN;

  // 计算当前线程负责加载到 SMEM 的行列索引
  const uint innerRowA = threadIdx.x / BK;
  const uint innerColA = threadIdx.x % BK;
  // 计算单个 Block 在一步加载中能够覆盖的 As 行数
  const uint strideA = numThreadsBlocktile / BK;
  const uint innerRowB = threadIdx.x / BN;
  const uint innerColB = threadIdx.x % BN;
  // 对于 As 和 Bs，我们都希望单次加载跨越完整的列宽以获得更好的 GMEM 合并访存
  // （而不是跨越完整行宽再沿列方向迭代）
  const uint strideB = numThreadsBlocktile / BN;

  // 在寄存器文件中分配线程局部的结果累加数组
  float threadResults[TM * TN] = {0.0};
  // 用于缓存 As 与 Bs 切片的寄存器数组
  float regM[TM] = {0.0};
  float regN[TN] = {0.0};

  // 最外层循环：沿 K 维度遍历所有 Block Tile
  for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {
    // 填充共享内存缓存 As 与 Bs
    for (uint loadOffset = 0; loadOffset < BM; loadOffset += strideA) {
      As[(innerRowA + loadOffset) * BK + innerColA] =
          A[(innerRowA + loadOffset) * K + innerColA];
    }
    for (uint loadOffset = 0; loadOffset < BK; loadOffset += strideB) {
      Bs[(innerRowB + loadOffset) * BN + innerColB] =
          B[(innerRowB + loadOffset) * N + innerColB];
    }
    __syncthreads();

    // 推进 Block Tile 指针
    A += BK;     // 向右移动 BK 列
    B += BK * N; // 向下移动 BK 行

    // 计算当前线程负责的 TM * TN 个输出元素
    for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
      // 将所需的 SMEM 数据显式缓存至寄存器
      for (uint i = 0; i < TM; ++i) {
        regM[i] = As[(threadRow * TM + i) * BK + dotIdx];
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

  // 将累加结果按 alpha * AB + beta * C 写回全局内存
  for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
    for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {
      C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN] =
          alpha * threadResults[resIdxM * TN + resIdxN] +
          beta * C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN];
    }
  }
}
```

### 上游启动配置（节选自 `src/runner.cu`）

在基准测试程序 `src/runner.cu` 中，Kernel 5 的模板参数与 Grid/Block 维度配置如下：

```cpp
void runSgemm2DBlocktiling(int M, int N, int K, float alpha, float *A, float *B,
                           float beta, float *C) {
  const uint BK = 8;
  const uint TM = 8;
  const uint TN = 8;
  if (M >= 128 and N >= 128) {
    const uint BM = 128;
    const uint BN = 128;
    dim3 gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
    dim3 blockDim((BM * BN) / (TM * TN)); // 256 线程/Block
    sgemm2DBlocktiling<BM, BN, BK, TM, TN>
        <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  } else {
    // 由于内核未做通用越界检查，小矩阵时退回到 64x64 的权宜分块
    const uint BM = 64;
    const uint BN = 64;
    dim3 gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
    dim3 blockDim((BM * BN) / (TM * TN)); // 64 线程/Block
    sgemm2DBlocktiling<BM, BN, BK, TM, TN>
        <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  }
}
```

---

## 源码逐段精析

1. **`__launch_bounds__((BM * BN) / (TM * TN), 1)`（第 13 行）**：
   Kernel 5 单线程需要维护 `threadResults[64]`、`regM[8]`、`regN[8]` 共 80 个数据寄存器，加上指针、循环变量与中间地址计算，总寄存器需求超过 96 个。通过将 `maxThreadsPerBlock` 指定为 `256`、`minBlocksPerMultiprocessor` 指定为 `1`，我们显式告知 NVCC：允许单个 SM 上只驻留少量 Block，从而给每个线程开放充足的寄存器预算（避免编译器为了强行凑高 Occupancy 而将 `threadResults` 溢出到本地内存 Local Memory）。
2. **线程二维输出坐标映射（第 27–28 行）**：
   默认 $BM = BN = 128, TM = TN = 8$ 时，Block 内的 256 个线程构成一个 $16 \times 16$ 的逻辑网格：`threadCol = threadIdx.x % 16`、`threadRow = threadIdx.x / 16`。同一线程负责计算输出块中行范围为 `[threadRow * 8, threadRow * 8 + 7]`、列范围为 `[threadCol * 8, threadCol * 8 + 7]` 的 64 个元素。
3. **跨行步长协作加载（第 40–50 行、第 60–68 行）**：
   - 加载 `As`（$128 \times 8 = 1024$ 个 `float`）：256 个线程排成 $32 \times 8$ 的形状（`strideA = 256 / 8 = 32`），每次迭代覆盖 32 行、完整 8 列，循环 4 次（`loadOffset = 0, 32, 64, 96`）填满 128 行。
   - 加载 `Bs`（$8 \times 128 = 1024$ 个 `float`）：256 个线程排成 $2 \times 128$ 的形状（`strideB = 256 / 128 = 2`），每次迭代覆盖 2 行、完整 128 列，循环 4 次（`loadOffset = 0, 2, 4, 6`）填满 8 行。
   - 这种“优先铺满列宽、再沿行跨步迭代”的排布确保相邻 `threadIdx.x` 始终访问行主序矩阵中地址连续的列元素，以最大化全局内存合并传输效率。
4. **双 `__syncthreads()` 同步屏障（第 68 行与第 90 行）**：
   - 第一个 `__syncthreads()` 消除 **写后读（RAW）冒险**：确保所有线程完成当前 `bkIdx` 切片的 `As`/`Bs` 填充后，才开始内层乘加。
   - 第二个 `__syncthreads()` 消除 **读后写（WAR）冒险**：确保所有线程都已用完本轮 `As`/`Bs` 数据后，下一轮外层循环才覆写共享内存。
5. **寄存器外积与结果写回（第 75–89 行、第 94–100 行）**：
   内层循环针对每个 `dotIdx` 加载一个长度为 8 的列向量 `regM` 与一个长度为 8 的行向量 `regN`，通过 $8 \times 8$ 双重循环计算它们的秩-1 外积并累加到 `threadResults[64]`。全部 $K$ 维归约完成后，再统一将 64 个寄存器累加值按 $\alpha \cdot \text{acc} + \beta \cdot C$ 写回全局内存。注意此处写回步长在相邻线程间跨度为 `TN = 8` 个 `float`（非连续 1-float 步长），不过写回仅在核函数末尾执行一次，占比极低。
