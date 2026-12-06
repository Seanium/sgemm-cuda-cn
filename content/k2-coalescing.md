在 [Kernel 1](../k1-naive/) 中，我们的朴素 CUDA SGEMM 在 RTX A6000 上仅跑出了 309.0 GFLOP/s（约为 cuBLAS 的 1.3%），Profiling 显示其全局显存（GMEM）吞吐量低至 15 GB/s。本章将从 GPU 硬件执行单元 **Warp** 的线程组织机制切入，通过修改短短两行线程索引映射代码，实现**全局内存合并访存（Global Memory Coalescing）**，一举将带宽利用率提升至 110 GB/s、算力拉升 6.4 倍至 1,986.5 GFLOP/s。

## Kernel 2：全局内存合并访存（Global Memory Coalescing）

在深入全局内存合并访存之前，我们首先需要理解 **Warp（线程束）** 的概念。

在执行阶段，一个线程块（Block）中的所有线程会被划分为若干个称为 **Warp** 的执行单元，每个 Warp 包含 32 个线程。随后，Warp 会被分配给 **Warp Scheduler（线程束调度器）**——也就是实际执行指令的物理核心<d-footnote>在 Volta 架构之前，同一个 Warp 中的所有线程总是共享同一条指令流。当遇到条件分支时，未进入该分支的线程会通过所谓的活跃掩码（active mask）被屏蔽。然而从 Volta 架构开始（引入独立线程调度 Independent Thread Scheduling），依赖这种“Warp 同步（warp-synchronous）”行为已不再安全，因为即便是在同一个 Warp 内部，来自不同分支的指令也可能交错执行。</d-footnote>。每个流式多处理器（SM，Streaming Multiprocessor）内部共有 4 个 Warp Scheduler。

线程向 Warp 的分组依据是**连续的线性 `threadId`**。如果我们将 `blockDim` 配置为多维结构，那么每个线程的线性 `threadId` 按如下公式计算：

```cpp
threadId = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)
```

随后，具有相邻 `threadId` 的线程会被划入同一个 Warp。下面我用缩小的“Warp 大小”= 8 个线程来示意这一映射关系（真实硬件中的 Warp 始终包含 32 个线程）<d-footnote>我习惯把 `threadId` 的三个维度 `(x, y, z)` 看作是“列主序（column-major）”排列的，因为第一维 `x` 才是在“Warp 空间”中连续变化的维度。我不知道其他人是否使用这个叫法，但这能让概念对我而言更加清晰。</d-footnote>：

![多维 blockDim 线程索引向线性 threadId 与 Warp 映射示意图（图中以 8 线程/Warp 示意，真实硬件为 32 线程/Warp）](/assets/images/threadId_to_warp_mapping.png)

Warp 的概念之所以对这第二个 Kernel 至关重要，是因为**属于同一个 Warp 的线程所发起的连续内存访问，可以被硬件合并（group）并作为单次内存事务来执行**。这种机制被称为**全局内存合并访存（Global Memory Coalescing）**。它是优化 Kernel 的 GMEM 访存以逼近峰值带宽时，最核心、最必须牢记在心的原则。

下面是一个示例：同一个 Warp 内的线程发起了连续的内存访问，硬件将它们合并，从而使每个 Warp 仅用 2 次 32B 加载事务就完成了 8 次内存访问：

![全局内存合并访存示例：同 Warp 内 8 个线程的连续 float 访问被合并为 2 次 32B 突发加载](/assets/images/GMEM_coalescing.png)

在真实硬件中，GPU 支持 **32B、64B 和 128B** 的内存访问事务。因此，如果 Warp 中的每个线程都从全局内存加载一个 32 位 `float`（4 字节），Warp 调度器（更准确地说是 MIO / 访存子系统）就可以将这 $32 \times 4\text{ B} = 128\text{ B}$ 的加载合并为**单次 128B 内存事务**。

但这只有在所加载的 `float` 在内存中**连续存放**且访问地址**对齐**时才成立<d-footnote>从这个角度看，在 GPU 上优化全局内存合并访存，与在 CPU 上优化缓存行（Cache Line）利用率有着诸多相似之处。</d-footnote>。有趣的是，为了触发合并访存，同一个 Warp 内的线程只需要整体上访问一段连续的内存地址，而**并不要求地址顺序与线程在 Warp 内的序号保持单调一致**，如下图所示：

![乱序但仍可合并的访存示意：只要同 Warp 内线程访问的目标地址落在同一连续对齐区间内，即便线程序号与地址顺序交错，硬件仍可合并为少量事务](/assets/images/random_access_coalescing.png)

反之，如果地址不连续，或由于其他原因无法合并，GPU 就不得不发出尽可能多的 32B 加载事务来取回所有 `float`，从而造成严重的带宽浪费。对我们的朴素 Kernel（Kernel 1）进行 Profiling 时，就能直观地看到非合并访存带来的灾难性后果——GMEM 吞吐量仅有 **15 GB/s**。

### 回顾 Kernel 1 的索引映射与非合并访存根因

回看上一个 Kernel，我们是这样将结果矩阵 $C$ 中的元素分配给线程的：

```cpp
const uint x = blockIdx.x * blockDim.x + threadIdx.x;
const uint y = blockIdx.y * blockDim.y + threadIdx.y;
```

由于 `threadIdx.x` 决定了行号 `x`，同一个 Warp 中的线程（即具有连续 `threadIdx.x`、相同 `threadIdx.y` 的线程）在读取矩阵 $A$ 时，访问的是**不同行**的同一列元素 `A[x * K + i]`，在行主序存储下这些地址彼此相隔 $K$ 个元素，完全不连续。朴素 Kernel 访问矩阵 $A$ 内存的模式如下所示：

![Kernel 1（朴素实现）的非合并访存模式：同 Warp 线程的连续 threadIdx.x 沿矩阵列方向跨行访问 A，导致每次访问跨度为 K 个元素，无法合并](/assets/images/Naive_kernel_mem_coalescing.png)

### 重排线程映射实现全局内存合并

为了启用合并访存，我们可以改变将结果矩阵 $C$ 的位置分配给线程的方式。改变之后的全局内存访问模式如下图所示：

![Kernel 2 改进后的合并访存模式：同 Warp 线程共享相同的行号（广播读取 A 的同一元素），同时沿列方向连续读取行主序存储的 B 与 C，触发 128B 合并事务](/assets/images/Naive_kernel_improved_access.png)

要实现这一优化，我们只需要修改 Kernel 开头的两行代码：

```cpp
const int x = blockIdx.x * BLOCKSIZE + (threadIdx.x / BLOCKSIZE);
const int y = blockIdx.y * BLOCKSIZE + (threadIdx.x % BLOCKSIZE);

if (x < M && y < N) {
  float tmp = 0.0;
  for (int i = 0; i < K; ++i) {
    tmp += A[x * K + i] * B[i * N + y];
  }
  C[x * N + y] = alpha * tmp + beta * C[x * N + y];
}
```

并在 Host 端按如下方式启动该 Kernel<d-footnote>这一点对我来说最初并不显而易见，但启用 GMEM 合并访存**并不会改变编译生成的底层汇编代码**（可对照 Godbolt 上的 SASS 输出验证）。访存合并是由 GPU 硬件在 Kernel **运行时（runtime）**动态完成的。仔细一想这完全合乎逻辑：合并访存需要地址对齐，而矩阵指针是作为函数参数在运行时传入的，编译器在编译期根本无法保证其对齐性。另外，从汇编中还可以看到，即便内层循环次数 `K` 在编译期未知，编译器依然对内层循环进行了部分循环展开（partial unrolling）——非常有意思！</d-footnote>：

```cpp
// gridDim 保持不变
dim3 gridDim(CEIL_DIV(M, 32), CEIL_DIV(N, 32));
// 将 blockDim 改为一维，但保持每个 Block 的线程总数（1024）不变
dim3 blockDim(32 * 32);
sgemm_coalescing<<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
```

### 性能结果

开启全局内存合并访存后，GMEM 有效吞吐量从 **15 GB/s** 飙升至 **110 GB/s**。在 $4096 \times 4096$ FP32 SGEMM 基准测试中，性能从第一个朴素 Kernel 的约 **300 GFLOP/s**（精确值 `309.0 GFLOP/s`，占 cuBLAS 的 1.3%）跃升至接近 **2,000 GFLOP/s**（精确值 `1,986.5 GFLOP/s`，占 cuBLAS 的 8.5%），仅靠两行索引映射修改就获得了 **6.4 倍**的巨大加速。

在下一个 Kernel 中，我们将利用 GPU 高速的片上存储——**共享内存（Shared Memory）**——来显式缓存会被重复读取的数据，进一步突破全局显存带宽与访存延迟瓶颈。

---

## 完整上游源码与逐行注解

### 源文件：`src/kernels/2_kernel_global_mem_coalesce.cuh`

以下为 `siboehm/SGEMM_CUDA` 仓库中 Kernel 2 的完整未删减 CUDA 源码：

```cpp
#pragma once

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_runtime.h>

template <const uint BLOCKSIZE>
__global__ void sgemm_global_mem_coalesce(int M, int N, int K, float alpha,
                                          const float *A, const float *B,
                                          float beta, float *C) {
  const int cRow = blockIdx.x * BLOCKSIZE + (threadIdx.x / BLOCKSIZE);
  const int cCol = blockIdx.y * BLOCKSIZE + (threadIdx.x % BLOCKSIZE);

  // if statement is necessary to make things work under tile quantization
  if (cRow < M && cCol < N) {
    float tmp = 0.0;
    for (int i = 0; i < K; ++i) {
      tmp += A[cRow * K + i] * B[i * N + cCol];
    }
    C[cRow * N + cCol] = alpha * tmp + beta * C[cRow * N + cCol];
  }
}
```

### 源码关键点逐行剖析

| 代码行 | 实现细节与工程考量 |
| :--- | :--- |
| `template <const uint BLOCKSIZE>` | 将分块边长 `BLOCKSIZE`（调用时设为 `32`）作为编译期模板常量传入。因为 `32` 是 2 的幂，NVCC 会把后续的 `/ BLOCKSIZE` 和 `% BLOCKSIZE` 分别编译为单周期的右移 `>> 5` 与按位与 `& 31`，彻底消除昂贵的整数除法/取模指令。 |
| `const int cRow = blockIdx.x * BLOCKSIZE + (threadIdx.x / BLOCKSIZE);` | 在一维 `blockDim(32 * 32)` 下，`threadIdx.x` 取值 `0..1023`。`threadIdx.x / 32` 恰好就是当前线程所属的 **Warp 编号（0..31）**！因此同一个 Warp 内的 32 个线程拥有**完全相同的 `cRow`**，负责计算结果矩阵 $C$ 同一行中连续的 32 个元素。 |
| `const int cCol = blockIdx.y * BLOCKSIZE + (threadIdx.x % BLOCKSIZE);` | `threadIdx.x % 32` 恰好是线程在 Warp 内的 **Lane 编号（0..31）**。同 Warp 内相邻线程的 `cCol` 严格递增 1，从而保证 `B[i * N + cCol]` 与 `C[cRow * N + cCol]` 在行主序内存中 100% 连续对齐。 |
| `if (cRow < M && cCol < N)` | 边界守卫，处理 **Tile Quantization（分块量化）**——当矩阵维度 $M$ 或 $N$ 不是 `BLOCKSIZE` 的整数倍时，阻止边缘 Block 中的多余线程越界读写全局内存。 |
| `tmp += A[cRow * K + i] * B[i * N + cCol];` | 内层点积累加循环：同 Warp 内 32 线程读取**完全相同的 `A[cRow * K + i]`**（触发 L1 广播，且随 `i` 递增顺序命中同一缓存行），同时读取**连续 32 个 `B[i * N + cCol]`**（触发 128B 合并加载事务）。 |
| `C[cRow * N + cCol] = alpha * tmp + beta * C[cRow * N + cCol];` | 写回阶段同样受益于合并访存：读取旧 `C` 值与写回新 `C` 值各仅需 1 次 128B 合并事务（对比 Kernel 1 需拆分为 32 次跨行 32B 事务）。 |
