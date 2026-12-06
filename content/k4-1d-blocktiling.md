在 Kernel 3 通过共享内存（SMEM）缓存分块缓解了全局内存（GMEM）瓶颈之后，性能分析显示 Warp 的主要停顿转移到了共享内存访存吞吐（MIO 队列拥塞）。Kernel 4 引入**一维块内分块（1D Blocktiling）**，让每个线程在寄存器中累加并计算结果矩阵 $C$ 的一整列共 $T_M = 8$ 个元素，从而大幅降低每次浮点乘加（FMA）对应的 SMEM 与 GMEM 访存比例，在 RTX A6000（$4096 \times 4096$ FP32）上将算力从 Kernel 3 的 `2,980.3 GFLOP/s` 跃升至 `8,474.7 GFLOP/s`（达到 cuBLAS 的 `36.5%`）。

## Kernel 4：使用 1D Blocktiling 让单线程计算多个结果

下一个内核的整体思路与上一个内核（Kernel 3）相同，但在内部新增了一层循环，使每个线程负责计算输出矩阵 $C$ 中的多个元素。此时我们在共享内存（SMEM）中分配的缓存大小为 `BM*BK + BN*BK = 64*8 + 64*8 = 1024` 个 `float`，即每个线程块（Block）总计占用 `4 KB` 共享内存。

下图展示了该内核的分块与索引映射机制。我在内层循环部分用**橙色**和**红色**分别高亮了两个相邻线程，以及它们在计算过程中访问的共享内存与结果矩阵区域。

![Kernel 4 的 1D Blocktiling 外层分块滑窗与内层单线程多输出计算示意图：橙色与红色分别高亮两个相邻线程在内层循环中共享 As 行并读取 Bs 相邻列、各自输出 C 中长度为 TM 的一列结果](/assets/images/kernel_4_1D_blocktiling.png)

这个内核所有关键的改动都集中在**内层计算循环**中，从全局内存（GMEM）搬运数据到共享内存（SMEM）的逻辑基本保持不变。我们来看核心代码：<d-footnote>原文此处提供了 <a href="https://godbolt.org/" target="_blank" rel="noopener">Godbolt Compiler Explorer 链接</a>，用于在线对比该内层循环编译出的 PTX 与 SASS 汇编指令。</d-footnote>

```cpp
// 在寄存器文件（register file）中为当前线程分配局部结果缓存
float threadResults[TM] = {0.0};

// 沿 K 维度的外层 Block Tile 滑动循环
for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {
  // 填充 SMEM 缓存（与 Kernel 3 思路相同）
  As[innerRowA * BK + innerColA] = A[innerRowA * K + innerColA];
  Bs[innerRowB * BN + innerColB] = B[innerRowB * N + innerColB];
  __syncthreads();

  // 将 A 和 B 的块指针推进到下一个外层分块
  A += BK;
  B += BK * N;

  // 计算当前线程负责的 TM 个结果
  for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
    // 将点积维度 dotIdx 放在外层循环，便于把 Bs 中的单个元素
    // 缓存到临时寄存器变量中，在 TM 次累加中复用
    float Btmp = Bs[dotIdx * BN + threadCol];
    for (uint resIdx = 0; resIdx < TM; ++resIdx) {
      threadResults[resIdx] +=
          As[(threadRow * TM + resIdx) * BK + dotIdx] * Btmp;
    }
  }
  __syncthreads();
}
```

该内核达到了约 `8600 GFLOPs` 的性能，比上一个内核快了 `2.2x`。<d-footnote>译注：在作者最终统一复测并汇总于仓库 README 与文章开头的基准测试表（RTX A6000，4096×4096×4096）中，Kernel 3 为 2,980.3 GFLOP/s（12.8% cuBLAS），Kernel 4 为 8,474.7 GFLOP/s（36.5% cuBLAS），实际相对加速比达到约 2.84 倍。</d-footnote>

我们来定量计算一下：在**上一个内核（Kernel 3，每线程计算 1 个结果）**中，每个线程执行了多少次内存访问：

- **GMEM 访存**：外层循环迭代 $K / 32$ 次 $\times$ 每次 2 次加载（`A` 和 `B` 各 1 次）
- **SMEM 访存**：外层循环迭代 $K / 32$ 次 $\times$ `BLOCKSIZE`（$= 32$）$\times$ 2 次加载
- **每个输出结果的平均访存次数**：$K / 16$ 次 GMEM 访问，$2K$ 次 SMEM 访问

而在**新内核（Kernel 4，每线程计算 $T_M = 8$ 个结果）**中：

- **GMEM 访存**：外层循环迭代 $K / 8$ 次 $\times$ 每次 2 次加载
- **SMEM 访存**：外层循环迭代 $K / 8$ 次 $\times$ `BK`（$= 8$）$\times$ $(1 + T_M)$（即每次 `dotIdx` 读取 1 次 `Bs` 与 8 次 `As`）
- **每个输出结果的平均访存次数**：$K / 32$ 次 GMEM 访问，$\frac{9}{8}K$ 次 SMEM 访问

正如预期，现在每条指令因内存压力而停顿的时钟周期数大幅下降：<d-footnote>注意：与上一个内核（Kernel 3）的 Profiler 停顿图相比，本图的横坐标量程已经大幅缩小（横轴最大值已降至 8.0 周期）。</d-footnote>

![Kernel 4 的 Nsight Compute Warp Stall 停顿周期分布图：Stall MIO Throttle 降至约 7.2 周期，Stall Long Scoreboard 约 4.65 周期，横轴量程相较 Kernel 3 显著缩小](/assets/images/Kernel_4_profiler_warp_stalls.png)

## 编译器优化旁注（Sidenote on Compiler Optimizations）

在上面的代码中，为了效率我们显式地把 `Bs` 的元素缓存进了 `Btmp`，并刻意重排了内层两重循环的顺序（将 `dotIdx` 放在外层、`resIdx` 放在内层）。如果不这样做，直接按直观的顺序来写，代码会长这样：

```cpp
for (uint resIdx = 0; resIdx < TM; ++resIdx) {
  for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
    threadResults[resIdx] +=
      As[(threadRow * TM + resIdx) * BK + dotIdx] * Bs[dotIdx * BN + threadCol];
  }
}
```

有意思的是，这种写法对最终性能**没有任何负面影响**。这初看令人意外，因为从字面代码上看，两重内层循环现在会产生 `BK (=8) * TM (=8) * 2 = 128` 次 SMEM 读取，而不是优化写法的 `72` 次。查看编译生成的汇编代码（Godbolt）就能找到答案：

```cpp
// first inner-most loop
ld.shared.f32   %f45, [%r9];
ld.shared.f32   %f46, [%r8];
fma.rn.f32      %f47, %f46, %f45, %f212;
ld.shared.f32   %f48, [%r9+256];
ld.shared.f32   %f49, [%r8+4];
fma.rn.f32      %f50, %f49, %f48, %f47;
ld.shared.f32   %f51, [%r9+512];
ld.shared.f32   %f52, [%r8+8];
fma.rn.f32      %f53, %f52, %f51, %f50;
ld.shared.f32   %f54, [%r9+768];
ld.shared.f32   %f55, [%r8+12];
fma.rn.f32      %f56, %f55, %f54, %f53;
ld.shared.f32   %f57, [%r9+1024];
ld.shared.f32   %f58, [%r8+16];
fma.rn.f32      %f59, %f58, %f57, %f56;
ld.shared.f32   %f60, [%r9+1280];
ld.shared.f32   %f61, [%r8+20];
fma.rn.f32      %f62, %f61, %f60, %f59;
ld.shared.f32   %f63, [%r9+1536];
ld.shared.f32   %f64, [%r8+24];
fma.rn.f32      %f65, %f64, %f63, %f62;
ld.shared.f32   %f66, [%r9+1792];
ld.shared.f32   %f67, [%r8+28];
fma.rn.f32      %f212, %f67, %f66, %f65;
// second inner-most loop
ld.shared.f32   %f68, [%r8+32];
fma.rn.f32      %f69, %f68, %f45, %f211;
ld.shared.f32   %f70, [%r8+36];
fma.rn.f32      %f71, %f70, %f48, %f69;
ld.shared.f32   %f72, [%r8+40];
fma.rn.f32      %f73, %f72, %f51, %f71;
ld.shared.f32   %f74, [%r8+44];
fma.rn.f32      %f75, %f74, %f54, %f73;
ld.shared.f32   %f76, [%r8+48];
fma.rn.f32      %f77, %f76, %f57, %f75;
ld.shared.f32   %f78, [%r8+52];
fma.rn.f32      %f79, %f78, %f60, %f77;
ld.shared.f32   %f80, [%r8+56];
fma.rn.f32      %f81, %f80, %f63, %f79;
ld.shared.f32   %f82, [%r8+60];
fma.rn.f32      %f211, %f82, %f66, %f81;
// ... continues like this for inner-loops 3-8 ...
```

编译器将这两重循环全部展开（unroll）了<d-footnote>由于循环上界 <code>TM</code> 和 <code>BK</code> 都是编译期已知的模板常量，编译器能够静态完成完全展开。</d-footnote>，随后自动消除了对 `Bs` 元素的重复 SMEM 加载（从第二轮最内层循环起，直接复用第一次循环加载到寄存器 `%f45, %f48, ..., %f66` 中的值），因此最终生成的 SMEM 访存次数与我们手动优化的 CUDA 代码完全一致。

进一步将 PTX 编译为底层机器码 SASS 时，部分 SMEM 加载指令还被自动向量化了：<d-footnote>这已经预示了我们稍后在 Kernel 6 中将要实施的一项核心优化：将 <code>As</code> 转置后再存入共享内存，从而令 2D 分块下另一侧的加载也能被向量化。译注：仔细核对下面 SASS 与上方 PTX 的字节步长可以发现，<code>+0x100</code>（256 字节 = <code>BN * 4</code>）实际对应按列跨行读取的 <code>Bs</code>（<code>[%r9+256]</code>），而 <code>+0x20</code>（32 字节 = <code>BK * 4</code>）对应按行连续读取 4 个 <code>float</code> 的 <code>As</code>（<code>[%r8+0..28]</code>）；原文此处注释将 <code>As</code> 与 <code>Bs</code> 写反了，但结论一致——只要访存地址沿连续 16 字节对齐，ptxas 就能将其合并为 <code>LDS.128</code>。</d-footnote>

```cpp
LDS     R26, [R35.X4+0x800] // a 32b load from As
LDS.128 R8,  [R2]           // a 128b load from Bs
LDS.128 R12, [R2+0x20]
LDS     R24, [R35.X4+0x900]
LDS.128 R20, [R2+0x60]
LDS     R36, [R35.X4+0xb00]
LDS.128 R16, [R2+0x40]
LDS.128 R4,  [R2+0x80]
LDS     R38, [R35.X4+0xd00]
```

## 改进空间：算术强度（Arithmetic Intensity）

当前的 Kernel 4 仍然面临与 Kernel 3 相同的“等待内存数据导致停顿”问题，只是严重程度有所减轻。因此，我们只需将同样的优化思路再向前推进一步：**让每个线程计算更多的输出结果**。

这种做法之所以能让内核跑得更快，核心原因在于它提高了**算术强度（Arithmetic Intensity）**。<d-footnote>算术强度定义为：在 GMEM 与 SMEM 之间每传输 1 字节数据（加载 + 存储！）所执行的浮点运算次数（FLOPs）。</d-footnote>

下面我尝试用更直观的图示说明为什么单线程计算更多结果能够拉升算术强度：<d-footnote>让每个线程计算一块<strong>正方形</strong>区域的结果比计算<strong>一列</strong>结果更高效，因为正方形块可以最大化地复用两个输入矩阵的数据。</d-footnote>

![1D 列状线程分块（每线程计算 4×1 共 4 个结果）的访存复用分析：需要从 A 加载 28 次、从 B 加载 7 次、对 C 读写各 4 次，折合每结果 9.75 次加载与 1 次存储](/assets/images/1d_warp_tiling.png)

![单线程 1×1 与 2D 2×2 线程分块的算术强度对比：1×1 需每结果 15 次加载与 1 次存储；2×2 仅需从 A、B 各加载 14 次，折合每结果 8 次加载与 1 次存储，优于同输出量的 4×1 一维列分块](/assets/images/raising_arith_inten.png)

归根结底，我们所有版本的 SGEMM 内核执行的浮点运算总量（FLOPs）是完全一样的，但通过让单个线程计算更多输出元素，我们能够持续压低对 GMEM（以及 SMEM）的访问次数。只要内核依然处于**访存受限（Memory-Bound）**状态，我们就应当继续提升算术强度。

## 完整上游源码：`src/kernels/4_kernel_1D_blocktiling.cuh`

以下为上游仓库 `siboehm/SGEMM_CUDA` 中 Kernel 4 的完整实现源码（`src/kernels/4_kernel_1D_blocktiling.cuh`），保留原文件全部内容：

```cpp
#pragma once

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#define CEIL_DIV(M, N) (((M) + (N)-1) / (N))

template <const int BM, const int BN, const int BK, const int TM>
__global__ void sgemm1DBlocktiling(int M, int N, int K, float alpha,
                                   const float *A, const float *B, float beta,
                                   float *C) {
  // If we flip x and y here we get ~30% less performance for large matrices.
  // The current, 30% faster configuration ensures that blocks with sequential
  // blockIDs access columns of B sequentially, while sharing the same row of A.
  // The slower configuration would share columns of A, but access into B would
  // be non-sequential. So the faster configuration has better spatial locality
  // and hence a greater L2 hit rate.
  const uint cRow = blockIdx.y;
  const uint cCol = blockIdx.x;

  // each warp will calculate 32*TM elements, with 32 being the columnar dim.
  const int threadCol = threadIdx.x % BN;
  const int threadRow = threadIdx.x / BN;

  // allocate space for the current blocktile in SMEM
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  // Move blocktile to beginning of A's row and B's column
  A += cRow * BM * K;
  B += cCol * BN;
  C += cRow * BM * N + cCol * BN;

  // todo: adjust this to each thread to load multiple entries and
  // better exploit the cache sizes
  assert(BM * BK == blockDim.x);
  assert(BN * BK == blockDim.x);
  const uint innerColA = threadIdx.x % BK; // warp-level GMEM coalescing
  const uint innerRowA = threadIdx.x / BK;
  const uint innerColB = threadIdx.x % BN; // warp-level GMEM coalescing
  const uint innerRowB = threadIdx.x / BN;

  // allocate thread-local cache for results in registerfile
  float threadResults[TM] = {0.0};

  // outer loop over block tiles
  for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {
    // populate the SMEM caches
    As[innerRowA * BK + innerColA] = A[innerRowA * K + innerColA];
    Bs[innerRowB * BN + innerColB] = B[innerRowB * N + innerColB];
    __syncthreads();

    // advance blocktile
    A += BK;
    B += BK * N;

    // calculate per-thread results
    for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
      // we make the dotproduct loop the outside loop, which facilitates
      // reuse of the Bs entry, which we can cache in a tmp var.
      float tmpB = Bs[dotIdx * BN + threadCol];
      for (uint resIdx = 0; resIdx < TM; ++resIdx) {
        threadResults[resIdx] +=
            As[(threadRow * TM + resIdx) * BK + dotIdx] * tmpB;
      }
    }
    __syncthreads();
  }

  // write out the results
  for (uint resIdx = 0; resIdx < TM; ++resIdx) {
    C[(threadRow * TM + resIdx) * N + threadCol] =
        alpha * threadResults[resIdx] +
        beta * C[(threadRow * TM + resIdx) * N + threadCol];
  }
}
```

### 主机端启动配置与源码逐段精注

在 `src/runner.cu` 中，`runSgemm1DBlocktiling` 以如下模板与网格参数启动 Kernel 4：

```cpp
void runSgemm1DBlocktiling(int M, int N, int K, float alpha, float *A, float *B,
                           float beta, float *C) {
  const uint BM = 64;
  const uint BN = 64;
  const uint BK = 8;
  const uint TM = 8;
  dim3 gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
  dim3 blockDim((BM * BN) / TM); // (64 * 64) / 8 = 512 线程/Block
  sgemm1DBlocktiling<BM, BN, BK, TM>
      <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}
```

结合上述启动配置，逐段拆解源码中的关键设计细节：

1. **Grid 维度映射与 L2 缓存局部性（第 18–20 行）**：
   - `cRow = blockIdx.y`、`cCol = blockIdx.x`，配合主机端 `gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM))`。
   - CUDA 硬件调度器按 `blockIdx.x` 优先顺序派发线程块，因此并发驻留的相邻线程块共享同一行带 `cRow`（复用同一块 `A` 的 L2 缓存行），同时沿 `B` 的行主序方向顺序扫过相邻的 `BN` 列。作者在注释中记录：如果将 `x` 和 `y` 翻转，在大矩阵上会损失约 **30%** 的性能。
2. **一维线程块到二维输出与共享内存的双重映射（第 23–43 行）**：
   - **计算视图（Output 映射）**：每个 Block 负责 $64 \times 64 = 4096$ 个 $C$ 元素，由于每线程计算 $T_M = 8$ 个纵向元素，只需 $4096 / 8 = 512$ 个线程（16 个 Warp）。`threadCol = threadIdx.x % 64`、`threadRow = threadIdx.x / 64`（取值 $0 \dots 7$），使得每个 Warp 的 32 个线程横向排布，共同计算 $C$ 中一块 $8 \times 32$ 的二维子块（Warptile）。
   - **搬运视图（GMEM $\to$ SMEM 映射）**：由于 `BM * BK = 64 * 8 = 512 == blockDim.x` 且 `BK * BN = 8 * 64 = 512 == blockDim.x`，两个 `assert` 保证了每个线程在每轮外层迭代中**恰好搬运 1 个 `As` 元素和 1 个 `Bs` 元素**，无需额外编写搬运循环。`innerColA = threadIdx.x % BK` 与 `innerColB = threadIdx.x % BN` 保证了 Warp 内连续线程在 `A`、`B` 上均沿行主序最内维访问，实现合并访存。
3. **寄存器累加数组与双层同步（第 46–69 行）**：
   - `float threadResults[TM] = {0.0}` 驻留在每线程私有的寄存器文件中（仅占用 8 个 32-bit 寄存器，因为索引 `resIdx` 在编译期静态展开，数组不会溢出到 Local Memory）。
   - 外层 `bkIdx` 循环内存在两次 `__syncthreads()`：第一次确保所有线程完成 `As`/`Bs` 填充后才开始乘加计算；第二次确保所有线程读完本轮 SMEM 数据后，下一轮外层迭代才覆写 `As`/`Bs`（防止 WAR 数据竞争）。
4. **合并写回结果矩阵 $C$（第 72–76 行）**：
   - 写回阶段循环 `resIdx = 0..7`，同一 Warp 的 32 个线程具有相同的 `threadRow` 与连续的 `threadCol`（步长为 1 个 `float`），因此每次读写 `C[(threadRow * TM + resIdx) * N + threadCol]` 均精确对齐到一个 128-byte 缓存行，实现 100% 合并写回。
