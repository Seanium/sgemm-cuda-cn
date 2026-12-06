本节完整译自 Simon Boehm 原文 *Kernel 3: Shared Memory Cache-Blocking*，并收录上游仓库 `src/kernels/3_kernel_shared_mem_blocking.cuh` 完整源码、启动配置及逐行工程注释。通过将全局内存分块搬运至片上共享内存（Shared Memory, SMEM），我们把 Kernel 3 的算力提升至上一版本的 1.5 倍，并首次系统展开 SM 占用率（Occupancy）计算与 Nsight Compute 指令级停顿（Warp Stall）剖析。

## 共享内存（Shared Memory）与片上分块缓存

在容量庞大的全局内存（Global Memory, GMEM）之外，GPU 在芯片内部还配备了一块容量小得多、物理位置直接集成在片上的存储区域，称为**共享内存（Shared Memory，简称 SMEM）**。从物理结构上看，每个流多处理器（SM）都拥有一块独立的共享内存<d-footnote>下图展示了 NVIDIA A100 GPU 上清晰的内存层次结构（来源：<a href="https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/" target="_blank" rel="noopener">NVIDIA CUDA Refresher 博客</a>）。</d-footnote>：

![A100 GPU 内存层次结构示意图（来源：NVIDIA CUDA Refresher 博客）](/assets/images/memory-hierarchy-in-gpus.png)

从逻辑视角看，这块共享内存会被划分给运行在该 SM 上的各个线程块（Thread Block）。这意味着同一线程块内的线程可以通过这块共享内存彼此通信与共享数据。在我使用的 RTX A6000 GPU 上，每个线程块默认最多可访问 48 KB 的共享内存<d-footnote>共享内存的容量是可配置的——可以通过缩小 L1 缓存来换取更大的共享内存空间。具体规格可参阅 <a href="https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#compute-capability-8-x" target="_blank" rel="noopener">CUDA C Programming Guide: Compute Capability 8.x</a>。此外，借助动态共享内存（Dynamic Shared Memory）机制，单个线程块也可以使用超过 48 KB 的 SMEM。</d-footnote>。

由于共享内存位于芯片内部（on-chip），它的访问延迟远低于全局内存，带宽也高得多。我没能找到针对 Ampere 架构的权威实测数据，但就 2017 年发布的 Volta 架构而言，[这篇微架构剖析论文（Jia et al., 2018）](https://arxiv.org/abs/1804.06826)的基准测试报告显示：全局内存带宽为 `750 GiB/s`，而共享内存总带宽高达 `12,080 GiB/s`<d-footnote>自 Volta 架构以来，这些量级似乎没有太大变化。NVIDIA 官方公布我所使用的 RTX A6000（Ampere 架构）的最大全局内存带宽约为 750 GB/s（标称 768 GB/s）。</d-footnote>。

因此，在接下来的 Kernel 3 中，我们将先从全局内存加载矩阵 $A$ 的一个小分块（chunk）和矩阵 $B$ 的一个小分块到共享内存中，随后尽可能充分地复用这两个片上分块完成计算，而每个线程仍然负责计算输出矩阵 $C$ 中的 1 个元素。接着，我们将这两个分块分别沿 $A$ 的列方向和 $B$ 的行方向滑动，不断把局部点积结果累加到 $C$ 中，直至整条内积计算完成。

这一分块滑窗过程如下图所示：

![Shared Memory Cache-Blocking 分块滑窗计算示意图](/assets/images/cache-blocking.png)

以下是核心代码片段，其中变量命名与上图保持一一对应<d-footnote>总体而言，我没有把内核写成兼容任意 $M, N, K$ 维度的形式，因为大量边界条件判断会引入视觉杂音，本身也缺乏优化层面的趣味性。为确保核函数计算结果正确，我会在多种不同矩阵尺寸下使用随机数据测试，并与 cuBLAS 的输出逐项比对验证。</d-footnote>：

```cpp
// 将指针推进到当前线程块负责的起始位置
A += cRow * BLOCKSIZE * K;                    // row=cRow, col=0
B += cCol * BLOCKSIZE;                        // row=0, col=cCol
C += cRow * BLOCKSIZE * N + cCol * BLOCKSIZE; // row=cRow, col=cCol

float tmp = 0.0;
// 外层循环沿 A 的列方向与 B 的行方向推进分块，直至算完 C 的完整结果
for (int bkIdx = 0; bkIdx < K; bkIdx += BLOCKSIZE) {
  // 每个线程负责将 A 和 B 的各 1 个元素从全局内存搬运至共享内存
  // 令 threadCol (=threadIdx.x % BLOCKSIZE) 作为最内层连续索引，
  // 从而保证全局内存访存合并（Coalescing）
  As[threadRow * BLOCKSIZE + threadCol] = A[threadRow * K + threadCol];
  Bs[threadRow * BLOCKSIZE + threadCol] = B[threadRow * N + threadCol];

  // 阻塞当前线程块内所有线程，直到片上缓存分块全部加载完毕
  __syncthreads();

  // 将全局内存指针推进到下一个分块
  A += BLOCKSIZE;
  B += BLOCKSIZE * N;

  // 在当前已缓存的片上分块上执行局部点积
  for (int dotIdx = 0; dotIdx < BLOCKSIZE; ++dotIdx) {
    tmp += As[threadRow * BLOCKSIZE + dotIdx] *
           Bs[dotIdx * BLOCKSIZE + threadCol];
  }
  // 末尾必须再次同步，防止跑得快的线程提前把下一分块覆写进缓存，
  // 而慢线程尚未读取完当前分块的数据
  __syncthreads();
}
C[threadRow * N + threadCol] =
    alpha * tmp + beta * C[threadRow * N + threadCol];
```

这个内核达到了约 `2200 GFLOPS` 的性能，相比上一版本（Kernel 2）提升了 50%<d-footnote>之所以只提升了 50%，部分原因在于上一版内核（Kernel 2）实际上已经具备了相当可观的 L1 缓存命中率。注：在作者后续更新的仓库 README（CUDA 12 / RTX A6000, $4096^3$）基准测试中，Kernel 2 为 <code>1,986.5 GFLOP/s</code>，Kernel 3 为 <code>2,980.3 GFLOP/s</code>（占 cuBLAS 的 12.8%），相对提升幅度同样恰好为 50%。</d-footnote>。然而，距离这颗 GPU 约 `30 TFLOPs` 的理论算力峰值仍然相去甚远。这一点在下面的 Roofline 性能分析图中一目了然<d-footnote>请注意，我们这个内核实际达到的显存带宽甚至高于 cuBLAS。但由于我们每从显存加载 1 字节数据所执行的计算量少得多（即算术强度更低），最终整体算力表现仍然远远落后于 cuBLAS。</d-footnote>：

![Kernel 3 的 Roofline 性能分析图](/assets/images/roofline_kernel_3.png)

在 `CHUNKSIZE`（即 `BLOCKSIZE`）取 32 时，该内核每个线程块消耗的共享内存空间为 `2 * 32 * 32 * 4 B = 8 KB`<d-footnote>这一资源占用信息也可以通过在编译时添加 <code>--ptxas-options=-v</code> 选项直接获取，编译器输出为：<code>Used 37 registers, 8192 bytes smem, 400 bytes cmem[0]</code>。</d-footnote>。我的 RTX A6000 GPU 允许每个线程块最多使用 48 KB 共享内存，因此我们离这一单块上限还很远。

不过，没有用满 48 KB 未必是坏事，因为增大单线程块的共享内存占用存在明显的代价。每个流多处理器（SM）总共最多只有 100 KB 的共享内存可用。这意味着，如果我们把内核改成用满每个线程块 48 KB 的共享内存上限，那么每个 SM 同时最多只能常驻加载 2 个线程块。用 CUDA 术语来说，增大单线程块的共享内存用量会降低 **[占用率（Occupancy）](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy)**。占用率的定义是：**每个 SM 上当前活跃的 Warp 数量，与该 SM 硬件支持的最大活跃 Warp 数量之比**。

高占用率之所以重要，是因为它能为我们提供更大的“可发射指令池（pool of issue-able instructions）”，从而有效隐藏硬件操作的高延迟<d-footnote>在 GPU 上，像 FMA 这样的算术指令延迟为 4 个时钟周期，在 1.5 GHz 主频下约合 2.6 ns。作为对比，现代 x86 CPU 上的 FMA 延迟为 6 个时钟周期，但在 3.5 GHz 主频下仅为 1.8 ns。</d-footnote>。制约一个 SM 上能同时驻留多少活跃线程块的主要资源上限有三项：**寄存器数量（register count）**、**Warp 数量（warp count）**以及 **共享内存容量（SMEM capacity）**。下面我们就以当前的 Kernel 3 为例做一次完整的占用率计算。

## Kernel 3 的 Occupancy（占用率）计算

下表列出了通过 `cudaGetDeviceProperties` API 获取的本机 GPU 相关硬件规格（表中的 Multiprocessor 即前文提到的 SM）<d-footnote>共享内存容量可通过名为 <code>SharedMemoryCarveout</code> 的特性进行配置。Ampere 架构上的“统一数据缓存（Unified Data Cache）”会被切分为 L1 缓存和共享内存两部分，因此我们可以减少共享内存配额来换取更大的 L1 缓存，反之亦然。</d-footnote>：

| 硬件指标（Metric） | 数值（Value） |
| --- | --- |
| 型号（Name） | NVIDIA RTX A6000 |
| 计算能力（Compute Capability） | 8.6 |
| 单 Block 最大线程数（max threads per block） | 1024 |
| 单 SM 最大线程数（max threads per multiprocessor） | 1536 |
| 单 Warp 线程数（threads per warp） | 32 |
| Warp 分配粒度（warp allocation granularity） | 4 |
| 单 Block 最大寄存器数（max regs per block） | 65536 |
| 单 SM 最大寄存器数（max regs per multiprocessor） | 65536 |
| 寄存器分配单元大小（reg allocation unit size） | 256 |
| 寄存器分配粒度（reg allocation granularity） | warp |
| 全局显存总量（total global mem） | 48685 MB |
| 单 Block 最大共享内存（max shared mem per block） | 48 KB |
| CUDA 运行时单 Block 共享内存开销（CUDA runtime shared mem overhead per block） | 1024 B |
| 单 SM 最大共享内存（shared mem per multiprocessor） | 102400 B |
| SM 数量（multiprocessor count） | 84 |
| 单 SM 最大 Warp 数（max warps per multiprocessor） | 48 |

以下是 Kernel 3 本身的资源需求：

| 内核资源需求 | 数值 |
| --- | --- |
| 每线程寄存器数（Registers per Thread） | 37 |
| 每 Block 共享内存（SMEM per Block） | 8192 B |
| 每 Block 线程数（Threads per Block） | 1024 |

计算任务是以 **Block（线程块）** 为粒度调度到各个 SM 上的。只要 SM 剩余硬件资源足够容纳，它就会继续加载更多 Block。下面分三项资源逐一计算上限<d-footnote>我在网上找到了大量官方和非官方的占用率计算器，但并没有找到官方明文给出的完整计算公式。下面的结果是准确的（我已用 NVIDIA 官方工具核对一致），不过在诸如取整规则的应用细节上可能存在细微出入。</d-footnote>：

- **共享内存（Shared Memory）**：每个 Block 需占用 `8192 B` 用户共享内存 + `1024 B` CUDA 运行时开销 = `9216 B/Block`。按每 SM 共 `102400 B` 计算：$\frac{102400}{9216} = 11.11 \implies$ 上限为 **11 个 Block**。
- **线程数（Threads）**：每个 Block 包含 `1024` 个线程，而每个 SM 最多容纳 `1536` 个线程 $\implies$ 上限为 **1 个 Block**。
- **寄存器（Registers）**：每线程 37 个寄存器 $\times$ 每 Warp 32 线程 = `1184` 个寄存器/Warp。由于寄存器在 Warp 级别以 `256` 为分配粒度，因此必须向上取整至 `1280` 个寄存器/Warp。每个 Block 有 $1024 / 32 = 32$ 个 Warp，故单 Block 共消耗 $1280 \times 32 = 40960$ 个寄存器。单 SM 最大寄存器数为 `65536` $\implies$ 上限为 **1 个 Block**<d-footnote>令人颇感意外的是，寄存器文件（Register File）的容量竟然比共享内存还要大！每个 Block 最多能用 48 KB 共享内存，但寄存器空间高达 $65536 \times 4\text{ B} = 262\text{ KB}$（精确为 256 KiB）。</d-footnote>。

综上，Kernel 3 同时受限于**单 Block 线程数**和**每线程寄存器数**。每个 SM 最多只能加载 1 个 Block，最终得到的占用率为：

$$\text{Occupancy} = \frac{32\text{ active warps}}{48\text{ max active warps}} \approx 66\%\quad (66.7\%)$$

## Profiler 剖析：指令构成与 MIO Throttle 停顿

`66%` 的占用率其实并不算差，因此占用率不足并不能解释为何我们的内核运行得如此缓慢<d-footnote>从 cuBLAS 达到约 <code>245 FLOPs/Byte</code> 这一观测事实可知，我们的内核完全有潜力向高算术强度（AI）方向优化。而在极高算术强度和极低算术强度这两种区间内，都并不需要高占用率就能打满峰值吞吐。有关这一现象的详细理论分析，可参阅 <a href="https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/EECS-2016-143.pdf" target="_blank" rel="noopener">V. Volkov 的博士论文</a>中关于“尖点行为（cusp behaviour）”的论述。</d-footnote>：

![V. Volkov 博士论文中的算术强度与占用率“尖点行为（Cusp Behaviour）”曲线](/assets/images/Cusp_behaviour.png)

借助 Profiler（Nsight Compute）我们可以找到关键线索。首先观察内核实际执行的指令构成（Instruction Mix），可以看到绝大部分指令都是内存加载指令<d-footnote><code>LDS</code> 表示共享内存加载（Load from Shared Memory）指令；<code>FMA</code> 是融合乘加（Fused Multiply-Add）指令；<code>IADD3</code> 是“三输入整数加法（3-input integer addition）”指令，主要用于沿 $K$ 维度推进内存指针。</d-footnote>：

![Nsight Compute 采集的 Kernel 3 执行指令构成统计](/assets/images/kernel_3_profiler_instr_mix.png)

我们内层循环编译出的 PTX 汇编代码如下（参见作者原文的 Godbolt 汇编链接）：

```cpp
ld.shared.f32   %f91, [%r8+3456];
ld.shared.f32   %f92, [%r7+108];
fma.rn.f32      %f93, %f92, %f91, %f90;
```

这非常不理想：内存加载指令的延迟必然显著高于一条简单的 FMA 算术指令，更何况我们早就知道矩阵乘法理应是一个**计算受限（compute-bound）**的内核。当我们查看 Profiler 对 Warp 状态的采样统计时，这种负面影响立刻暴露无遗——下图量化了每执行一条指令时，Warp 在各种状态下平均耗费的时钟周期数<d-footnote><code>Stall Not Selected</code> 表示该 Warp 实际上已经处于就绪可调度状态，但调度器在该周期选择了另一个同样就绪的 Warp。这进一步印证了我们之前的判断：当前瓶颈并不在于占用率不足。</d-footnote>：

![Nsight Compute 采集的 Kernel 3 Warp 停顿状态采样分布](/assets/images/kernel_3_profiler_warp_stalls.png)

各项停顿状态的具体含义记录在 NVIDIA 官方的 [Kernel Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#metrics-reference) 中。针对排名第一的 `Stall MIO Throttle`，文档的解释如下：

> Warp 因等待 MIO（Memory Input/Output）指令队列出现空位而被停顿。当 MIO 流水线处于极高负载时，该项停顿指标会显著升高；MIO 流水线负责处理的指令包括特殊数学函数指令（SFU）、动态分支指令以及**共享内存指令**。

我们的内核既没有使用特殊数学指令，也没有使用动态分支，因此真相已经水落石出：**我们的线程束正大量停顿在等待共享内存（SMEM）访问队列消化与返回上**。

那么，怎样才能让内核发射更少的 SMEM 访问指令呢？一种直接而有效的方法是：**让每个线程不再只计算 1 个输出元素，而是同时计算多个输出元素**，从而把更多的数据复用与计算留在寄存器（Registers）中完成，减少对 SMEM 的依赖。这正是下一章 Kernel 4（1D Blocktiling）的核心思路。

## 完整源码参考：`src/kernels/3_kernel_shared_mem_blocking.cuh`

以下为上游仓库 `siboehm/SGEMM_CUDA` 中 Kernel 3 的完整核函数源码（原样收录）：

```cpp
#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#define CEIL_DIV(M, N) (((M) + (N)-1) / (N))

template <const int BLOCKSIZE>
__global__ void sgemm_shared_mem_block(int M, int N, int K, float alpha,
                                       const float *A, const float *B,
                                       float beta, float *C) {
  // the output block that we want to compute in this threadblock
  const uint cRow = blockIdx.x;
  const uint cCol = blockIdx.y;

  // allocate buffer for current block in fast shared mem
  // shared mem is shared between all threads in a block
  __shared__ float As[BLOCKSIZE * BLOCKSIZE];
  __shared__ float Bs[BLOCKSIZE * BLOCKSIZE];

  // the inner row & col that we're accessing in this thread
  const uint threadCol = threadIdx.x % BLOCKSIZE;
  const uint threadRow = threadIdx.x / BLOCKSIZE;

  // advance pointers to the starting positions
  A += cRow * BLOCKSIZE * K;                    // row=cRow, col=0
  B += cCol * BLOCKSIZE;                        // row=0, col=cCol
  C += cRow * BLOCKSIZE * N + cCol * BLOCKSIZE; // row=cRow, col=cCol

  float tmp = 0.0;
  for (int bkIdx = 0; bkIdx < K; bkIdx += BLOCKSIZE) {
    // Have each thread load one of the elements in A & B
    // Make the threadCol (=threadIdx.x) the consecutive index
    // to allow global memory access coalescing
    As[threadRow * BLOCKSIZE + threadCol] = A[threadRow * K + threadCol];
    Bs[threadRow * BLOCKSIZE + threadCol] = B[threadRow * N + threadCol];

    // block threads in this block until cache is fully populated
    __syncthreads();
    A += BLOCKSIZE;
    B += BLOCKSIZE * N;

    // execute the dotproduct on the currently cached block
    for (int dotIdx = 0; dotIdx < BLOCKSIZE; ++dotIdx) {
      tmp += As[threadRow * BLOCKSIZE + dotIdx] *
             Bs[dotIdx * BLOCKSIZE + threadCol];
    }
    // need to sync again at the end, to avoid faster threads
    // fetching the next block into the cache before slower threads are done
    __syncthreads();
  }
  C[threadRow * N + threadCol] =
      alpha * tmp + beta * C[threadRow * N + threadCol];
}
```

同时附上 `src/runner.cu` 中对应的 Host 端启动封装代码：

```cpp
void run_sgemm_shared_mem_block(int M, int N, int K, float alpha, float *A,
                                float *B, float beta, float *C) {
  dim3 gridDim(CEIL_DIV(M, 32), CEIL_DIV(N, 32));
  dim3 blockDim(32 * 32);
  // L1 cache becomes useless, since we access GMEM only via SMEM, so we carve
  // out all of L1 to SMEM. This doesn't currently make a difference, since
  // occupancy is limited by reg and thread count, but it's good to do anyway.
  cudaFuncSetAttribute(sgemm_shared_mem_block<32>,
                       cudaFuncAttributePreferredSharedMemoryCarveout,
                       cudaSharedmemCarveoutMaxShared);
  sgemm_shared_mem_block<32>
      <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}
```

### 源码逐段工程注释

1. **网格与一维线程块映射（第 15–26 行 & `runner.cu`）**：
   - `gridDim` 按 `(CEIL_DIV(M, 32), CEIL_DIV(N, 32))` 划分，`cRow = blockIdx.x` 对应输出分块的行索引，`cCol = blockIdx.y` 对应列索引。
   - `blockDim` 采用一维 `1024`（`32 * 32`）线程，在核函数内通过 `threadCol = threadIdx.x % 32`、`threadRow = threadIdx.x / 32` 映射回 $32 \times 32$ 逻辑二维坐标。当 `BLOCKSIZE = 32` 为编译期模板常量时，编译器会将 `% 32` 和 `/ 32` 自动优化为位与（`& 31`）与右移（`>> 5`），完全避免昂贵的整数除法。
2. **静态共享内存声明（第 20–21 行）**：
   - `__shared__ float As[BLOCKSIZE * BLOCKSIZE]` 与 `Bs[BLOCKSIZE * BLOCKSIZE]` 各自占据 $32 \times 32 \times 4 = 4096\text{ B}$，合计 `8192 B`，与 `--ptxas-options=-v` 报告完全一致。
3. **指针基址预偏移（第 29–31 行）**：
   - 提前将 `A`、`B`、`C` 指针移动到当前 Block 负责的起始切片坐标，既简化了循环体内的寻址表达式，也减少了循环内部的整数乘加指令。
4. **合并访存协同搬运（第 38–39 行）**：
   - 同一 Warp 的 32 个线程拥有相同的 `threadRow`，且 `threadCol` 从 `0` 连续递增到 `31`。因此 `A[threadRow * K + threadCol]` 与 `B[threadRow * N + threadCol]` 均沿行主序内存的连续地址访问，触发完美的 128 B 合并全局内存事务（Global Memory Coalescing）。
5. **双屏障同步（第 42 行与第 53 行）**：
   - 第 1 次 `__syncthreads()` 消除**写后读（RAW）**冒险，确保所有线程将当前 $32 \times 32$ 块写入 `As`/`Bs` 后，才进入点积读取循环。
   - 第 2 次 `__syncthreads()` 消除**读后写（WAR）**冒险，防止执行较快的 Warp 提前进入下一轮 `bkIdx` 迭代并覆写 `As`/`Bs`，污染慢速 Warp 仍在读取的数据。
6. **L1/SMEM 统一缓存配额设置（`runner.cu`）**：
   - `cudaFuncSetAttribute(..., cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared)` 将 GA102 的 128 KB 统一片上缓存尽可能划分给共享内存（最高 100 KB）。正如注释所述，由于当前占用率卡在线程数和寄存器数上，该设置对 K3 暂无直接提速，但属于编写 SMEM 密集型内核的良好习惯。
