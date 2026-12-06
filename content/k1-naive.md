本节从最直接的朴素 CUDA 矩阵乘法实现（Kernel 1）出发，介绍 CUDA 的三级线程执行层次、分块量化（Tile Quantization）现象，并以 RTX A6000 硬件参数为基准推导 FP32 SGEMM 的理论最短运行时间下界，最后剖析朴素 Kernel 仅有约 300 GFLOP/s 的访存根因。

## Kernel 1：朴素实现（Naive Implementation）

在 CUDA 编程模型中，计算被组织为一个三级层次结构。每次启动（invoke）一个 CUDA Kernel 都会创建一个新的 **Grid（网格）**，它由多个 **Block（线程块）** 组成；而每个 Block 最多包含 1024 个独立的 **Thread（线程）**<d-footnote>这些硬件上限常数均可在《CUDA Programming Guide》中查到。</d-footnote>。处于同一个 Block 内的线程可以访问同一块共享内存区域（Shared Memory，简称 **SMEM**）。

一个 Block 内的线程数量通过通常命名为 `blockDim` 的变量进行配置，它是一个由三个整数构成的向量。这三个分量分别指定了 `blockDim.x`、`blockDim.y` 与 `blockDim.z` 的尺寸，如下图所示：

![CUDA 线程层次结构：Grid、Block 与 Thread 三级组织](/assets/images/CUDA_thread_hierarchy.png)

类似地，一个 Grid 中的 Block 数量可以通过 `gridDim` 变量来配置。当我们从主机端（Host）<d-footnote>在加速器术语中，Host 指代 CPU，Device 指代加速器（在这里即 GPU）。</d-footnote>启动一个新的 Kernel 时，它会创建一个单独的 Grid，其中包含所指定数量的 Block 和 Thread<d-footnote>从这里开始，我将只讨论二维（2D）的 Grid 和 Block，一方面是因为三维结构在实际中很少用到，另一方面是因为在三维空间里画示意图实在太难了。</d-footnote>。需要牢记的是：我们刚刚讨论的线程层次结构主要关乎**程序的正确性**；而就**程序性能**而言（正如我们稍后会看到的），把同一个 Block 里的所有线程视作完全等价并不是个好主意。

对于我们的第一个 Kernel，我们将利用 Grid、Block 和 Thread 的层次结构，为每个线程分配结果矩阵 $C$ 中一个唯一的元素位置。随后，该线程会计算 $A$ 中对应行与 $B$ 中对应列的点积，并将结果写回 $C$。由于矩阵 $C$ 的每个位置都只会被唯一一个线程写入，因此这里不需要任何同步操作。我们按如下方式启动该 Kernel：

```cpp
// 创建足够多的 Block 以覆盖整个结果矩阵 C
dim3 gridDim(CEIL_DIV(M, 32), CEIL_DIV(N, 32), 1);
// 每个 Block 包含 32 * 32 = 1024 个线程
dim3 blockDim(32, 32, 1);
// 在设备端异步启动 Kernel 执行
// 该函数调用在主机端会立即返回
sgemm_naive<<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
```

CUDA 代码是从**单线程视角**编写的。在 Kernel 代码内部，我们通过内置变量 `blockIdx` 和 `threadIdx` 获取索引，不同线程访问这些变量时会返回各自对应的值<d-footnote>在我们的例子中，`threadIdx.x` 和 `threadIdx.y` 会根据线程在 Block 中的位置在 `0` 到 `31` 之间变化。`blockIdx.x` 和 `blockIdx.y` 同理，会根据该线程所在 Block 在 Grid 中的位置在 `0` 到 `CEIL_DIV(M, 32) - 1` 或 `CEIL_DIV(N, 32) - 1` 之间变化。后续我们将大量处理矩阵的跨步（strided）内存布局索引；Edward Yang 关于 PyTorch Internals 的文章对跨步张量（strided tensors）有非常清晰的讲解。</d-footnote>：

```cpp
__global__ void sgemm_naive(int M, int N, int K, float alpha, const float *A,
                            const float *B, float beta, float *C) {
  // 计算当前线程负责的输出矩阵 C 的坐标
  const uint x = blockIdx.x * blockDim.x + threadIdx.x;
  const uint y = blockIdx.y * blockDim.y + threadIdx.y;

  // 当 M 或 N 不是 32 的整数倍时，这个 `if` 边界判断是必需的
  if (x < M && y < N) {
    float tmp = 0.0;
    for (int i = 0; i < K; ++i) {
      tmp += A[x * K + i] * B[i * N + y];
    }
    // C = α*(A@B)+β*C
    C[x * N + y] = alpha * tmp + beta * C[x * N + y];
  }
}
```

下面通过两张图来直观理解这个朴素 Kernel<d-footnote>如果矩阵尺寸无法被 Block 尺寸整除，我们就必须额外启动边缘 Block 来处理余数部分。例如在下图中，我们创建了 9 个线程数相同的 Block，但其中只有 4 个 Block 充分利用了全部 1024 个线程。这种现象称为**分块量化（Tile Quantization）**，只要我们试图用固定大小的块去覆盖可变尺寸的输入，就会出现这种效应。</d-footnote>：

![Tile Quantization（分块量化）示意图：矩阵尺寸无法整除 Block 尺寸时边缘 Block 存在空闲线程](/assets/images/Tile_quantization.png)

![朴素 CUDA SGEMM Kernel 的计算映射：单线程计算 A 的一行与 B 的一列点积得到 C 的单个元素](/assets/images/naive-kernel.png)

在我的 RTX A6000 GPU 上，这个 Kernel 处理三个 $4092^2$ 的 FP32 矩阵大约耗时 **0.5 秒**。在深入分析原因之前，我们先做一些与具体实现无关的理论估算：

## 最快理论运行时间的下界估算

对于两个 $4092^2$ 矩阵相乘、再加上一个 $4092^2$ 矩阵（构成完整的 GEMM：$C = \alpha AB + \beta C$）：

- **总浮点运算量（Total FLOPs）**：<d-footnote>对于结果矩阵 $C$ 的全部 $4092^2$ 个元素中的每一个，我们都需要计算两个长度为 $4092$ 的向量的点积，每一步包含一次乘法和一次加法。“先乘后加”通常会被映射为一条名为 **FMA（Fused Multiply-Add，融合乘加）** 的单条汇编指令，但在算力计量上仍然计为 2 次 FLOP。</d-footnote>
  $$2 \times 4092^3 + 4092^2 = 137\text{ GFLOPs}$$
- **需读取的数据总量（绝对最小值！）**：
  $$3 \times 4092^2 \times 4\text{ B} = 201\text{ MB}$$
- **需写回的数据总量**：
  $$4092^2 \times 4\text{ B} = 67\text{ MB}$$

因此，假设拥有足够大的片上缓存，**268 MB** 是任何实现方案往返 GPU 全局内存（Global Memory）所必须传输的数据量绝对下限<d-footnote>全局内存（Global Memory，简称 GMEM）是 GPU 的主存区域。当 NVIDIA 宣传某款 GPU 配备 80 GB 显存和 1 TB/s 带宽时，指的就是全局内存的容量和带宽。后文我们还会讨论 GPU 上的其他存储区域（例如共享内存 SMEM），它们在物理上完全独立，具有截然不同的性能特征。</d-footnote><d-footnote>作为参考，cuBLAS 的 Kernel 在整个计算过程中总共只加载了约 500 MB 的全局内存数据。我们后面将会看到，提高算术强度（Arithmetic Intensity）是如何让我们把访存总量压低到这一水平的。</d-footnote>。

接下来，让我们估算一下 Kernel 性能的理论上限。RTX A6000 标称提供 **30 TFLOP/s** 的 FP32 计算吞吐量以及 **768 GB/s** 的全局内存带宽。如果我们能够跑满这两项指标<d-footnote>需要提醒的是，峰值 FLOPs 是一个高度简化的指标，它强烈依赖于指令组合（instruction mix）。如果你大量使用除法指令（DIV），是绝对不可能达到 30 TFLOP/s 的。不过，由于矩阵乘法主要使用 FMA 指令——而 FMA 往往是吞吐最高的浮点指令——我们确实有很大机会逼近该峰值算力。带宽也是同样的道理：只有当访存模式契合硬件特性时，才可能跑满峰值带宽。</d-footnote>，那么纯计算耗时只需 **4.5 ms**，而纯内存传输耗时只需 **0.34 ms**。

由此可见，在这份粗略估算中，计算耗时大约是访存耗时的 **10 倍**（精确比值约 13 倍）。这意味着，只要我们最终优化出的 Kernel 所传输的全局内存数据量低于绝对下限 268 MB<d-footnote>译注：原文此处写作 “278MB”，系对前文 201 MB + 67 MB = 268 MB 的轻微笔误。</d-footnote> 的 10 倍，它就必然是**算力受限（Compute-Bound）**的<d-footnote>RTX A6000 标称拥有 309 TFLOP/s 的 Tensor Core 算力。如果我们能用 Tensor Core 来执行 FP32 矩阵乘法，纯计算耗时将仅需 0.44 ms；此时即便是高度优化的 $4092^2$ 矩阵乘法 Kernel，也几乎肯定会重新落入内存带宽受限（Memory-Bound）区间。这一对比直观地展现了 Tensor Core 的恐怖速度。</d-footnote>。

既然我们已经算出了 FP32 GEMM 计算的理论时间下界，现在让我们回到手头这个朴素 Kernel，看看它为何比理论极限慢了这么多。

## 朴素 Kernel 的访存模式

在我们的朴素 Kernel 中，同一个 Block 内线程索引为 `(0, 0)` 和 `(0, 1)` 的两个线程会加载矩阵 $B$ 的**同一列**，但加载矩阵 $A$ 的**不同行**。如果假设完全没有缓存（zero caching）的最坏情况，那么每个线程都需要从全局内存中加载 $2 \times 4092 + 1$ 个 `float`（读取 $A$ 的一整行、$B$ 的一整列以及 $C$ 的原值）。由于总共有 $4092^2$ 个线程，这将产生高达 **548 GB** 的全局内存流量。

下图以两个线程 A（红色）与 B（绿色）为例，可视化展示了朴素 Kernel 的访存模式：

![朴素 Kernel 的全局内存访存模式：线程 A（红）与线程 B（绿）分别读取矩阵 A 的不同行与矩阵 B 的同一列](/assets/images/naive_kernel_mem_access.png)

总结一下：当我在 RTX A6000 GPU 上运行这个朴素 Kernel 执行两个 $4092 \times 4092$ 的 FP32 矩阵乘法时，它只达到了约 **300 GFLOP/s** 的性能。考虑到 A6000 标称拥有接近 30 TFLOP/s 的算力，这个表现可谓惨不忍睹<d-footnote>顺便做个对比：300 GFLOP/s 大致也就相当于我早先关于 CPU 矩阵乘法的文章里，那颗 2015 年 Haswell CPU 跑优化 BLAS 库所能达到的性能。</d-footnote>。

那么，我们该如何着手让它变快呢？首要切入点就是优化 Kernel 的内存访问模式，使全局内存访存能够被**合并（Coalesced）**为更少的内存事务。

## 完整上游源码：`src/kernels/1_naive.cuh`

以下为上游仓库 `siboehm/SGEMM_CUDA` 中 Kernel 1 的完整源文件（原文逐字收录）：

```cpp
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_runtime.h>

/*

Matrix sizes:
MxK * KxN = MxN

*/

__global__ void sgemm_naive(int M, int N, int K, float alpha, const float *A,
                            const float *B, float beta, float *C) {
  const uint x = blockIdx.x * blockDim.x + threadIdx.x;
  const uint y = blockIdx.y * blockDim.y + threadIdx.y;

  // if statement is necessary to make things work under tile quantization
  if (x < M && y < N) {
    float tmp = 0.0;
    for (int i = 0; i < K; ++i) {
      tmp += A[x * K + i] * B[i * N + y];
    }
    // C = α*(A@B)+β*C
    C[x * N + y] = alpha * tmp + beta * C[x * N + y];
  }
}
```

### 源码逐行工程注解

1. **主机端启动配置（`src/runner.cu`）**：
   上游评测框架中的 `run_sgemm_naive` 采用 `dim3 blockDim(32, 32)`（每 Block 1024 线程，即 32 个 Warp）以及 `dim3 gridDim(CEIL_DIV(M, 32), CEIL_DIV(N, 32))`。其中宏 `CEIL_DIV(M, N)` 定义为 `((M) + (N) - 1) / (N)`，用于向上取整分配覆盖全矩阵的线程块。
2. **行/列坐标映射（第 17–18 行）**：
   `x` 对应输出矩阵 $C$ 的**行索引**（范围 $[0, M-1]$），绑定到了 `threadIdx.x`；`y` 对应输出矩阵 $C$ 的**列索引**（范围 $[0, N-1]$），绑定到了 `threadIdx.y`。由于 CUDA 硬件按 `threadIdx.x` 优先变化的方式划分 Warp，这一看似无害的绑定实际上埋下了全局内存**跨步非合并访存**的性能隐患（详见下一章 Kernel 2）。
3. **分块量化越界保护（第 21 行）**：
   `if (x < M && y < N)` 防止在 $M$ 或 $N$ 不能被 32 整除时，边缘 Block 中的多余线程发生非法显存读写。
4. **内层点积累加循环（第 22–25 行）**：
   矩阵 $A$（$M \times K$）、$B$（$K \times N$）、$C$（$M \times N$）均按**行主序（Row-Major）**存储。局部变量 `tmp` 驻留在线程私有寄存器中，每次迭代执行一次 `A[x * K + i]` 与 `B[i * N + y]` 的全局内存读取和一次 FMA 累加；全程未利用任何共享内存（SMEM），也未进行任何跨输出元素的寄存器复用。
5. **结果缩放与回写（第 27 行）**：
   遵循标准 BLAS SGEMM 语义 $C \leftarrow \alpha (AB) + \beta C$，最后一次读取 `C[x * N + y]` 并将最终结果写回全局内存。
