在不改动矩阵乘法算法、不引入共享内存、甚至**几乎不改变编译器生成的 SASS 访存指令类型**的前提下，仅仅将线程到结果矩阵 $C$ 的两行索引映射对调，Kernel 2 就将 RTX A6000 上的 SGEMM 性能从 **309.0 GFLOP/s** 拉升至 **1,986.5 GFLOP/s**（**6.4 倍加速**），全局显存有效吞吐量从 **15 GB/s** 跃升至 **110 GB/s**（**7.3 倍提升**）。本篇从 GPU 的 Warp 调度模型、32B Sector / 128B 缓存行突发传输以及逐线程地址步长推导出发，彻底拆解这一惊人跃迁背后的微架构机理。

## 1. 硬件执行模型：SM、Warp Scheduler 与线程线性化

在 [Kernel 1](../k1-naive/) 中我们看到了 CUDA 的逻辑三级线程层次（Grid → Block → Thread）。但在物理硅片上，SM（流式多处理器）并不是以单个线程为单位调度指令的，而是以 **Warp（线程束，固定 32 个线程）** 作为最基本的调度与执行粒度。

以本文基准平台 **NVIDIA RTX A6000（Ampere GA102，Compute Capability 8.6）** 为例：
- 整张 GPU 包含 **84 个 SM**；
- 每个 SM 内部划分为 **4 个 Processing Block（子分区，SMSP）**，每个子分区配备 **1 个 Warp Scheduler**（即每个 SM 共有 4 个物理 Warp Scheduler）、独立的寄存器文件分区与指令发射端口；
- 当一个 Block 被调度到某个 SM 上时，其所有线程首先按线性 `threadId` 切分为若干个 32 线程的 Warp，再静态轮转分配到这 4 个 Warp Scheduler 上驻留并交替发射指令。

<div class="callout" markdown="1">
**架构演进提示：Volta 之后的独立线程调度（ITS）**

在 Volta（SM_70）之前的架构中，一个 Warp 内的 32 个线程严格共享同一个程序计数器（PC）和调用栈，遇到分支时硬件通过 Active Mask 串行执行各分支，这导致老代码中常出现隐式依赖“Warp 同步锁步（warp-synchronous）”的写法。从 Volta 架构起，NVIDIA 引入了 **Independent Thread Scheduling（独立线程调度）**，为 Warp 内的每个线程维护独立的 PC 与调用栈，不同分支路径的指令甚至可以交错执行。因此现代 CUDA 代码绝不能隐式假定同 Warp 线程天然锁步，需要 Warp 级同步时必须显式调用 `__syncwarp()`。
</div>

### 多维 `blockDim` 到线性 `threadId` 与 Warp 的精确映射

无论你在启动 Kernel 时将 `blockDim` 设为 1D、2D 还是 3D，硬件都会按**`x` 维变化最快、`y` 维次之、`z` 维最慢**的规则将三维坐标展平为一维线性编号 `threadId`，并据此切分 Warp ID 与 Warp 内的 Lane ID：

$$
\text{threadId} = \text{threadIdx.x} + \text{blockDim.x} \cdot \left(\text{threadIdx.y} + \text{blockDim.y} \cdot \text{threadIdx.z}\right)
$$

$$
\text{warpId} = \left\lfloor \frac{\text{threadId}}{32} \right\rfloor, \qquad \text{laneId} = \text{threadId} \bmod 32
$$

Simon Boehm 在原文中形象地将这种三维展平顺序称为 Warp 空间中的“列主序（column-major）”——因为**第一维 `threadIdx.x` 才是沿着同一个 Warp 的 32 条 Lane 连续递增的维度**。下图以缩小的“8 线程/Warp”直观展示了 2D/3D Block 中的相邻 `threadIdx.x` 线程如何落入同一个 Warp：

![多维 blockDim 线程索引向线性 threadId 与 Warp 映射示意图（图中以 8 线程/Warp 示意，真实硬件为 32 线程/Warp）](/assets/images/threadId_to_warp_mapping.png)

对于 Kernel 1 使用的 `blockDim(32, 32, 1)`，每个 Block 共 1,024 个线程（32 个 Warp）：
- **Warp 0** 包含 `(threadIdx.x = 0..31, threadIdx.y = 0)`；
- **Warp 1** 包含 `(threadIdx.x = 0..31, threadIdx.y = 1)`；
- 依此类推，**固定 `threadIdx.y`、遍历 `threadIdx.x`** 才是同一个 Warp 的 32 个线程！

---

## 2. 全局内存合并机制：32B Sector、128B 缓存行与运行时合并

当一个 Warp 的 32 个线程共同执行一条全局内存加载指令（如 FP32 的 `LDG.E`）时，32 条 Lane 会各自算出一个 64 位虚拟地址并送入 SM 内的访存流水线（MIO 队列 → LSU 加载/存储单元 → L1TEX 合并单元）。

GPU 的片外显存（GDDR6 / HBM）与 L1/L2 缓存子系统并不会逐字节独立响应 32 次零散请求，而是以固定大小的内存块为单位执行突发传输：
- **最小 DRAM / L2 传输粒度（Sector）**：**32 B**（8 个 `float`）；
- **L1 / L2 缓存行大小（Cache Line）**：**128 B**（由 4 个连续的 32 B Sector 组成，对应 32 个 `float`）；
- **硬件支持的合并事务宽度**：**32 B、64 B、128 B**。

当同 Warp 内 32 个线程各自读取 1 个 4 字节 `float` 时，总有效数据量恰好为：

$$
32\text{ threads} \times 4\text{ B/float} = 128\text{ B} = 4 \times 32\text{ B Sector} = 1\text{ Cache Line}
$$

如果这 32 个地址在物理/虚拟地址空间中**连续且按 128 B 边界对齐**，LSU / L1TEX 合并单元就会将 32 次标量加载合并为**单次 128 B 缓存行请求（仅需 4 个 32 B Sector，有效字节利用率 100%）**。下图以 8 线程/Warp 为例展示了连续访存如何合并为 2 次 32 B 事务：

![全局内存合并访存示例：同 Warp 内 8 个线程的连续 float 访问被合并为 2 次 32B 突发加载](/assets/images/GMEM_coalescing.png)

### 为什么 Warp 内部地址“乱序置换”依然可以合并？

理解硬件合并单元工作方式的一个绝佳检验，就是考虑**同 Warp 内线程交叉访问同一连续区间的场景**：假设 Lane 0 读地址偏移 `+12B`，Lane 1 读 `+0B`，Lane 2 读 `+28B`……只要这 32 个地址构成的**集合**落在同一个 128 B 对齐缓存行内，硬件合并单元在运行时会按地址高位（Tag / Sector Index）进行去重归并，依然只发出那 4 个 32 B Sector 请求，数据返回后再通过交叉开关（Crossbar）分发到对应 Lane 的目标寄存器！

![乱序但仍可合并的访存示意：只要同 Warp 内线程访问的目标地址落在同一连续对齐区间内，即便线程序号与地址顺序交错，硬件仍可合并为少量事务](/assets/images/random_access_coalescing.png)

<div class="callout" markdown="1">
**触发最优 GMEM 合并访存的三条硬件铁律**

1. **同 Warp 协同**：只有**同一个 Warp** 内的 32 条 Lane 在同一条访存指令上生成的地址才会参与合并；跨 Warp 的地址不会合并为单条 LSU 事务。
2. **地址集合紧凑（Locality）**：合并事务数等于这 32 个地址所覆盖的**不同 32 B Sector 数量**；与 Lane 编号和地址是否严格单调递增无关。
3. **边界对齐（Alignment）**：若 128 B 连续区间跨过了 128 B / 32 B 边界（例如起始地址偏移 4 字节），硬件就会被迫多拉取 1 个额外的 32 B Sector（变为 5 个 Sector = 160 B，带宽利用率降至 80%）。
</div>

---

## 3. 逐地址解剖：为何交换 `x` / `y` 带来 6.4 倍暴涨？

现在把上述硬件规则直接套用到矩阵乘法 $C = \alpha A B + \beta C$（$M = N = K = 4096$，C/C++ 行主序存储）中。考察 **Block (0, 0) 的 Warp 0**（32 条 Lane 记为 $\ell = 0, 1, \dots, 31$）在内层点积循环第 $i$ 步的真实字节地址。

### 对比一：Kernel 1 的灾难性跨行访问

Kernel 1 使用 `blockDim(32, 32)` 且映射为：
```cpp
const uint x = blockIdx.x * blockDim.x + threadIdx.x; // cRow = ℓ (0..31)
const uint y = blockIdx.y * blockDim.y + threadIdx.y; // cCol = 0 (固定)
```
在 Block (0, 0) 的 Warp 0 中，32 条 Lane 的坐标为 `(cRow = ℓ, cCol = 0)`：
- **读取 $A$**：访问 `A[ℓ * K + i]`，字节地址为 $\text{addr}(A) + 4(\ell \cdot 4096 + i)$。相邻 Lane 之间的地址步长（Stride）高达 **$4096 \times 4\text{ B} = 16\text{ KB}$**！32 条 Lane 分别命中 **32 个完全不同的 32 B Sector**（拉取 $32 \times 32\text{ B} = 1024\text{ B}$，仅使用 $128\text{ B}$，**Sector 利用率仅 12.5%，8 倍带宽浪费**，同时瞬间冲刷 L1 缓存！）。
- **读取 $B$**：访问 `B[i * N + 0]`，所有 32 条 Lane 读取**完全相同的地址**，硬件仅发起 **1 个 32 B Sector** 请求并广播给所有 Lane。
- **读写 $C$**：访问 `C[ℓ * N + 0]`，相邻 Lane 步长同样为 $16\text{ KB}$，读旧 $C$ 与写新 $C$ 各消耗 **32 个 Sector**（共 64 个 Sector）。

![Kernel 1（朴素实现）的非合并访存模式：同 Warp 线程的连续 threadIdx.x 沿矩阵列方向跨行访问 A，导致每次访问跨度为 K 个元素，无法合并](/assets/images/Naive_kernel_mem_coalescing.png)

### 对比二：Kernel 2 的全合并 + 广播访问

Kernel 2 改用一维 `blockDim(32 * 32)` 并重排索引为：
```cpp
const int cRow = blockIdx.x * BLOCKSIZE + (threadIdx.x / BLOCKSIZE); // 0 (固定)
const int cCol = blockIdx.y * BLOCKSIZE + (threadIdx.x % BLOCKSIZE); // ℓ (0..31)
```
在 Block (0, 0) 的 Warp 0 中，32 条 Lane 的坐标翻转为 `(cRow = 0, cCol = ℓ)`：
- **读取 $A$**：访问 `A[0 * K + i]`，所有 32 条 Lane 读取**同一个标量 `float`**！只需 **1 个 32 B Sector** 并向全 Warp 广播；更妙的是，随着循环变量 $i$ 依次递增 $0, 1, \dots, 7$，这连续 8 次迭代全部命中刚才拉进 L1 的同一个 32 B Sector（连续 32 次迭代命中同一条 128 B L1 缓存行）！
- **读取 $B$**：访问 `B[i * N + ℓ]`，字节地址为 $\text{addr}(B) + 4(i \cdot 4096 + \ell)$。相邻 Lane 地址步长恰好为 **4 B**，32 个连续 `float`（128 B，且因 $N = 4096$ 是 32 的倍数而严格 128 B 对齐）被合并为 **1 次 128 B 请求（仅 4 个 32 B Sector，利用率 100%）**！
- **读写 $C$**：访问 `C[0 * N + ℓ]`，相邻 Lane 步长为 4 B，读旧 $C$ 与写新 $C$ 各仅需 **4 个 Sector（1 次 128 B 合并事务）**！

![Kernel 2 改进后的合并访存模式：同 Warp 线程共享相同的行号（广播读取 A 的同一元素），同时沿列方向连续读取行主序存储的 B 与 C，触发 128B 合并事务](/assets/images/Naive_kernel_improved_access.png)

### Kernel 1 vs Kernel 2 硬件指标全维度对比（RTX A6000, $4096^3$ FP32）

| 评估维度 | Kernel 1（朴素映射） | Kernel 2（GMEM 合并） | 变化倍率 / 改善 |
| :--- | :--- | :--- | :--- |
| **同 Warp 坐标 `(cRow, cCol)`** | `cRow = ℓ`（跨行），`cCol = const` | `cRow = const`，`cCol = ℓ`（同行连续） | 交换快变维 |
| **读 `A[cRow*K + i]` 步长 / Sector 数** | 步长 16 KB → **32 Sectors**（1,024 B） | 步长 0 B（广播）→ **1 Sector**（且 8 步复用） | 削减 32× |
| **读 `B[i*N + cCol]` 步长 / Sector 数** | 步长 0 B（广播）→ **1 Sector**（32 B） | 步长 4 B（128B 合并）→ **4 Sectors**（128 B） | 100% 满载合并 |
| **内层单步每 Warp Sector 总数** | **33 Sectors**（1,056 B） | **5 Sectors**（平摊 L1 后仅 **4.125 Sectors**） | **削减 6.6× ～ 7.8×** |
| **写回 `C[cRow*N + cCol]` 事务** | 32 + 32 = 64 Sectors（非合并） | 4 + 4 = 8 Sectors（全合并） | 削减 8× |
| **实测 GMEM 吞吐量** | 15 GB/s | **110 GB/s** | **7.33×** |
| **实测算力（$4096^3$ FP32）** | 309.0 GFLOP/s（1.3% cuBLAS） | **1,986.5 GFLOP/s（8.5% cuBLAS）** | **6.43×** |

{% details 自测推导：为什么 110 GB/s 的 DRAM 吞吐竟然支撑了 1,986.5 GFLOP/s？ %}
很多读者看到数据会产生一个极有价值的疑问：
> “在 Kernel 2 里，一个 Warp 每迭代一次做 32 次 FMA = **64 FLOPs**，同时要读 128 B 的 `B` 和 4 B 的 `A`（共 132 B）。这样算术强度只有 $64 / 132 \approx 0.485\text{ FLOP/B}$。既然实测 DRAM 吞吐只有 110 GB/s，那算力不应该是 $110 \times 0.485 \approx 53\text{ GFLOP/s}$ 吗？怎么能跑到 **1,986.5 GFLOP/s**？！”

答案在于 **L1 与 L2 缓存对 Block 内 32 个 Warp 的隐式复用**：
1. 一个 $32 \times 32$ 的 Block 包含 **32 个 Warp**（`cRow` 分别对应 0..31，但所有 32 个 Warp 的 `cCol` 都是完全相同的 `0..31`）。
2. 当这 32 个 Warp 推进到同一迭代步 $i$ 时，**所有 32 个 Warp 读取的是完全相同的 32 个 `B[i * N + 0..31]` 元素**！只有第一个到达的 Warp 会真正触发未命中并从 L2/DRAM 拉回这 128 B，其余 31 个 Warp 全部直接命中片上 L1 缓存！
3. 按一个完整 Block 统计单步迭代 $i$ 的**唯一数据量**：
   - 唯一读取的 $A$ 数据：32 行 × 1 列 = $32 \times 4\text{ B} = 128\text{ B}$；
   - 唯一读取的 $B$ 数据：1 行 × 32 列 = $32 \times 4\text{ B} = 128\text{ B}$；
   - 单步总唯一访存量 = $256\text{ B}$，总计算量 = $1024 \times 2 = 2048\text{ FLOPs}$；
   - **Block 级理想算术强度** = $2048 / 256 = 8\text{ FLOP/B}$。
4. 更进一步，同一时刻运行在 84 个 SM 上的多个 Block 之间还会通过 **6 MB L2 Cache** 共享相同的 $A$ 行块或 $B$ 列块，从而将最终落到片外 DRAM 的实际算术强度抬升至：
   $$\text{AI}_{\text{DRAM, eff}} = \frac{1986.5\text{ GFLOP/s}}{110\text{ GB/s}} \approx 18.06\text{ FLOP/B}$$
5. 而反观 Kernel 1，由于每个 Warp 在单步 $i$ 都要跨 16 KB 踩踏 32 条不同的缓存行，一个 Block 32 个 Warp 瞬间把整个 L1 缓存打穿并造成 8 倍 Sector 过取（Over-fetch），缓存命中率与有效带宽双双崩溃。
{% enddetails %}

---

## 4. 源码演进与 SASS 底层真相

### 完整源码：`src/kernels/2_kernel_global_mem_coalesce.cuh`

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

对应的 Host 启动配置为：

```cpp
// gridDim 保持二维不变，覆盖整个 M×N 输出矩阵
dim3 gridDim(CEIL_DIV(M, 32), CEIL_DIV(N, 32));
// blockDim 改为一维 1024 线程（仍为 32 个 Warp）
dim3 blockDim(32 * 32);
sgemm_global_mem_coalesce<32><<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
```

### 三个容易被忽略的编译器与底层 SASS 细节

1. **为什么硬件合并在 SASS 汇编中“隐形”？**
   如果你把 Kernel 1 和 Kernel 2 放进 Godbolt / `cuobjdump -sass` 对比，会惊讶地发现两者内层循环的访存指令完全相同——都是**标量 32-bit `LDG.E`**，而不是 128-bit 向量指令 `LDG.E.128`（后者要等到 [Kernel 6](../k6-vectorize/) 显式使用 `float4` 才会出现）。
   原因非常根本：**跨线程合并（Coalescing）是 GPU 硬件 LSU/L1TEX 在运行时（Runtime）动态完成的行为**。矩阵指针 `A, B, C` 以及步长 `K, N` 都是运行期传入的参数，编译器无法在编译期静态证明 32 条 Lane 的地址连续且 128B 对齐，因此汇编指令形态完全不变；改变的只是运行时送入 LSU 的 32 个有效地址集合。

2. **为什么将 `BLOCKSIZE` 设为模板常量？**
   当 `BLOCKSIZE = 32` 作为编译期常量传入时，NVCC 会把 `threadIdx.x / 32` 和 `threadIdx.x % 32` 直接降级为单周期的位运算指令（`SHR` 右移 5 位与 `LOP3`/按位与 `31`），完全避免了整数除法在 GPU 上展开为数十条指令的开销。

3. **动态循环边界 `K` 下的编译器部分循环展开（Partial Unrolling）**
   观察 SASS 输出还能发现一个有趣的现象：即便 `K` 是运行期变量，NVCC 依然会自动将 `for (int i = 0; i < K; ++i)` 拆解为按步长（例如 4 路）展开的主循环 + 尾部余数循环。这样做的目的是在一个循环迭代内**连续背靠背发射多条无依赖的 `LDG.E`**，在第一条 `FFMA` 因等待数据返回而触发 `Stall Long Scoreboard` 之前，利用指令级并行（ILP）提前把多组 `A`/`B` 加载请求塞进内存流水线，从而掩盖 L1/L2 延迟。

{% details 自测推导：如果保留 Kernel 1 的 2D blockDim(32, 32)，只交换 threadIdx.x 和 threadIdx.y，效果等价吗？ %}
假设保持 `dim3 blockDim(32, 32)`，并将索引写为：
```cpp
const uint cRow = blockIdx.x * blockDim.y + threadIdx.y;
const uint cCol = blockIdx.y * blockDim.x + threadIdx.x;
```
让我们检查同 Warp（固定 `threadIdx.y`，`threadIdx.x = 0..31`）的坐标：
- `cRow` 在同 Warp 内恒定；
- `cCol` 随 `threadIdx.x` 从 `0` 连续递增到 `31`。

这与 Kernel 2 使用一维 `blockDim(32 * 32)` 加 `/ 32`、`% 32` 产生的 `(cRow, cCol)` 映射**在数学上 100% 等价**，甚至省去了入口处的两次位运算指令（在 Kernel 开头只执行一次，耗时可忽略）。

Simon 之所以从 Kernel 2 开始特意改为一维 `blockDim(1024)`，是为了后续 [Kernel 3](../k3-smem-blocking/) ～ [Kernel 10](../k10-warptiling/) 铺路——当 Block 分块尺寸 `BM × BN`（如 `128 × 128`）与线程数（如 `256`）解耦，或者加载 `As`/`Bs` 时需要与计算阶段采用不同的二维重排形状时，使用一维 `threadIdx.x` 配合模板常量做显式整除与取模映射会清晰且灵活得多。
{% enddetails %}

---

## 5. 新瓶颈诊断：为何仍距 cuBLAS 差 11.7 倍？

尽管 Kernel 2 实现了 6.4 倍的飞跃，但 **1,986.5 GFLOP/s 依然只有 cuBLAS（23,249.6 GFLOP/s）的 8.5%**，且 110 GB/s 也远未触及 RTX A6000 的 768 GB/s 显存带宽上限。究竟是什么卡住了 Kernel 2 的咽喉？

从微架构指令流与存储层级看，Kernel 2 存在两大致命短板：

1. **计算/访存指令比严重失衡（2 `LDG.E` : 1 `FFMA`）**
   在内层循环的每一次迭代中，每个线程为了执行 **1 条 `FFMA`（2 FLOPs）**，都必须先发出 **2 条全局内存加载指令 `LDG.E`**（1 条读 `A`，1 条读 `B`）。即使这些请求大概率命中 L1 或 L2 缓存，每一条 `LDG.E` 依然要排队经过 SM 内的 MIO / LSU / L1TEX 管线，并承担 L1（约 28–33 周期）或 L2（约 200 周期）的访存延迟。结果就是 Warp Scheduler 绝大部分时间都卡在 **`Stall Long Scoreboard`**（等待 `LDG` 返回数据）或 **LSU / MIO 队列拥塞**上，FP32 计算单元（CUDA Core）利用率不到 7%！

2. **依赖隐式硬件缓存，缺乏确定性的片上分块复用**
   RTX A6000 每个 SM 的 L1 数据缓存与 Shared Memory 共享总计 128 KB 的片上 SRAM（默认未分配 Shared Memory 时全部给 L1）。但在 Kernel 2 中，每个 Block 高达 1,024 线程，全部依赖硬件 L1 自动替换策略来缓存 $A$ 和 $B$ 的片段：一方面不同 Warp 进度不同会导致缓存行被提前逐出（Thrashing），另一方面硬件依然不得不承受每次访存的地址计算、L1 Tag 比较以及向 L2 穿透的额外流量。

<div class="callout" markdown="1">
**迈向 Kernel 3 的核心洞察**

Kernel 2 证明了**“怎么读”**（让同 Warp 连续访存以触发 128 B 合并事务）可以瞬间带来 6.4 倍收益；但它没有解决**“读多少次”**的问题——同一个 $32 \times 32$ 矩阵块里的每个元素，仍然通过全局访存路径被重复发起加载请求 32 次。

在下一章 **[Kernel 3：Shared Memory Cache-Blocking](../k3-smem-blocking/)** 中，我们将把原本寄希望于硬件 L1/L2 隐式缓存的 $32 \times 32$ 子块，**显式搬运到由程序员精确掌控的片上共享内存（`__shared__` SRAM）中**，让整个 Block 协同加载一次、重复复用 32 次，迈出算术强度工程化跃迁的第一步。
</div>
