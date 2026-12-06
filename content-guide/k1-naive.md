Kernel 1 是整个 SGEMM 优化旅程的零号基准：它在 RTX A6000（$4096 \times 4096 \times 4096$ FP32）上仅跑出 **309.0 GFLOP/s**，不到 cuBLAS（**23,249.6 GFLOP/s**）的 **1.3%**，单次运行耗时约 **0.5 秒**。本章从 GPU 硬件执行层次、Roofline 理论极限建模，以及 Warp 级 32-Byte Sector 访存机制三个维度，完整拆解“为什么一个看似正确的朴素矩阵乘法会慢上 75 倍”。

<div class="callout" markdown="1">

**本章核心工程指标（RTX A6000 · GA102）**

- **基准实测**：Kernel 1 约 **309.0 GFLOP/s**（**1.3% cuBLAS**），耗时约 **0.5 s**；cuBLAS 实测 **23,249.6 GFLOP/s**，耗时约 **5.9 ms**。
- **理论下界**：按 RTX A6000 标称 **30 TFLOP/s** FP32 算力与 **768 GB/s** 显存带宽，$4092^2$ SGEMM 纯计算下界约 **4.5 ms**，纯访存下界仅 **0.34 ms**——高度优化的 FP32 SGEMM 本质是 **Compute-Bound（算力受限）**。
- **性能崩塌双根因**：① 零片上缓存复用导致总流量膨胀至 **548 GB**（理论下限的 **2,045×**），单线程算术强度仅 **0.25 FLOP/B**；② `x` 绑定到 `threadIdx.x` 导致同一 Warp 读取矩阵 $A$ 时跨步 **16 KB**，触发严重**非合并访存（Non-Coalesced Access）**与 8× 带宽放大。

</div>

## 1. CUDA 线程层次与 GA102 物理微架构映射

CUDA 向程序员暴露的是 **Grid → Thread Block（CTA）→ Thread** 的逻辑三级结构，但 GPU 硬件调度器并不是以单个线程、也不是以整个 Block 为原子单位来发射指令的。理解“逻辑编程模型”与“物理执行单元”之间的断层，是所有 CUDA 性能优化的起点。

![CUDA 线程层次结构：Grid、Block 与 Thread 三级逻辑组织](/assets/images/CUDA_thread_hierarchy.png)

### 逻辑索引如何折叠为物理 Warp

在 Kernel 1 中，我们以二维形态启动每个 Block：`dim3 blockDim(32, 32, 1)`，共 1024 个线程。当该 Block 被调度到某个 **SM（Streaming Multiprocessor，流多处理器）** 上执行时，硬件会先按 **`x` 最快变化、`y` 次之、`z` 最慢** 的规则将三维坐标线性化为 1D 线程号：

$$\text{tid} = \text{threadIdx.z} \cdot (\text{blockDim.y} \cdot \text{blockDim.x}) + \text{threadIdx.y} \cdot \text{blockDim.x} + \text{threadIdx.x}$$

随后，硬件每连续 32 个线性线程打包为一个 **Warp（线程束）**：

- **Warp 0**：`threadIdx.y == 0`，`threadIdx.x = 0, 1, ..., 31`
- **Warp 1**：`threadIdx.y == 1`，`threadIdx.x = 0, 1, ..., 31`
- ……
- **Warp 31**：`threadIdx.y == 31`，`threadIdx.x = 0, 1, ..., 31`

Warp 才是 SM 上 **SIMT（Single Instruction, Multiple Threads）** 发射、寄存器读取与全局内存事务合并的真实基本单元。这正是原著强调“把同一 Block 里的所有线程视作完全等价对性能而言不是好主意”的硬件原因：**同一个 Warp 内的 32 个线程在时钟周期上步调一致，它们的内存地址距离决定了全局内存带宽的生死。**

### 本系列基准测试硬件：NVIDIA RTX A6000（GA102）关键微架构参数

后续所有章节的 Roofline 分析、Occupancy（占用率）计算与寄存器边界推导，均锚定在以下 GA102 硬件常数上：

| 硬件微架构参数 | RTX A6000（Ampere GA102, CC 8.6） | 对 SGEMM 优化的直接含义 |
| --- | --- | --- |
| **SM 数量** | 84 SMs | 决定并行 Block 容量与 Wave Quantization 粒度 |
| **每 SM Warp Scheduler** | 4 个 / SM | 每周期每 SM 最多发射 4 条 Warp 指令（每调度器 1 条） |
| **每 SM FP32 CUDA Cores** | 128 个 / SM（全卡 10,752 核） | 每周期每 SM 最多执行 128 次 FP32 FMA（256 FLOP/cycle） |
| **FP32 算力参考值** | 约 30 TFLOP/s（Boost 标称 38.7 TFLOP/s） | 决定 Compute-Bound 理论天花板 |
| **全局显存（GMEM）规格** | 48 GB GDDR6，384-bit 位宽，**768 GB/s** | 决定 Memory-Bound 天花板与 Roofline 拐点 |
| **片上 L2 缓存** | 6 MB（全 SM 共享，最小传输粒度 **32 B Sector**） | 远小于 $4096^2 \times 4\text{ B} = 67\text{ MB}$ 单矩阵体积 |
| **每 SM L1 / SMEM 统一 SRAM** | 128 KB / SM（SMEM 最高可配至 100 KB） | 决定 Blocktiling 缓存上限（Kernel 3+ 的核心舞台） |
| **每 SM 寄存器文件** | 65,536 个 32-bit 寄存器（256 KB） | 单线程上限 255 寄存器，直接制约 Occupancy |
| **每 Block / 每 SM 最大线程数** | 1,024 线程 / Block；1,536 线程（48 Warps）/ SM | 决定 1024 线程 Block 每 SM 最多仅能驻留 1 个 Block |

## 2. 朴素映射逻辑与分块量化（Tile Quantization）

Kernel 1 的思路最为直白：输出矩阵 $C \in \mathbb{R}^{M \times N}$ 有 $M \times N$ 个元素，就启动至少 $M \times N$ 个线程，令**每个线程独占计算一个元素 $C_{x, y}$**：

```cpp
// Host 侧启动配置（runner.cu）
dim3 gridDim(CEIL_DIV(M, 32), CEIL_DIV(N, 32), 1);
dim3 blockDim(32, 32, 1);
sgemm_naive<<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
```

```cpp
// Device 侧核心循环（src/kernels/1_naive.cuh）
const uint x = blockIdx.x * blockDim.x + threadIdx.x;
const uint y = blockIdx.y * blockDim.y + threadIdx.y;

if (x < M && y < N) {
  float tmp = 0.0;
  for (int i = 0; i < K; ++i) {
    tmp += A[x * K + i] * B[i * N + y];
  }
  C[x * N + y] = alpha * tmp + beta * C[x * N + y];
}
```

![朴素 CUDA SGEMM Kernel 映射：单线程独立计算 A 的第 x 行与 B 的第 y 列点积](/assets/images/naive-kernel.png)

由于每个输出位置 $(x, y)$ 只归唯一线程写入，Kernel 1 天然不存在写冲突（Write Hazard），无需 `__syncthreads()` 或原子操作。

### 固定 Block 尺寸碰上任意矩阵尺寸：Tile Quantization

当矩阵尺寸 $M$ 或 $N$ 不能被 Block 边长（32）整除时，`CEIL_DIV(M, 32)` 会多启动一行或一列边缘 Block。下图直观展示了这一现象——即 **Tile Quantization（分块量化）**：

![Tile Quantization（分块量化）示意图：9 个等尺寸 Block 中仅有 4 个满载有效线程](/assets/images/Tile_quantization.png)

从硬件执行角度看，Tile Quantization 会在两个层级造成吞吐折损：

1. **Warp 内无效通道（Masked-off SIMT Lanes）**：处于右边缘与下边缘的 Warp 内部，部分线程满足 `x < M && y < N`，其余线程不满足。SIMT 硬件仍须为整个 32 线程 Warp 发射全部 $K$ 轮循环指令，只是通过执行掩码（Active Mask / Predication）屏蔽掉越界通道的写回，等价于白白消耗了 FMA 发射槽与访存带宽。
2. **SM 级波次量化（Wave Quantization，延伸概念）**：即使矩阵维度恰好整除 Block 尺寸，若 Grid 的总 Block 数不能被“全卡单波次并行 Block 容量”（$\text{Active Blocks/SM} \times 84\text{ SMs}$）整除，最后一波执行时部分 SM 将处于完全空转状态。

{% details 自测推导：当矩阵为 4092 × 4092（如原著博客示例）且 blockDim = (32, 32) 时，Tile Quantization 浪费了多少线程？ %}

计算步骤如下：

1. 每个维度启动的 Block 数：
   $$\lceil 4092 / 32 \rceil = \lceil 127.875 \rceil = 128\text{ 个 Block}$$
2. 全 Grid 启动的总线程数：
   $$(128 \times 32) \times (128 \times 32) = 4096 \times 4096 = 16,777,216\text{ 线程}$$
3. 实际有效输出元素数：
   $$4092 \times 4092 = 16,744,464\text{ 线程}$$
4. 闲置线程数与占比：
   $$\text{闲置线程} = 16,777,216 - 16,744,464 = 32,752\text{ 线程} \approx 0.195\%$$

可见在 $4092^2$ 这种大矩阵上，Tile Quantization 的开销不到 0.2%，绝不是 Kernel 1 慢了 75 倍的元凶；但在小矩阵或大 Tile（例如 `BM = BN = 128` 面对 $M = 130$）场景下，Tile Quantization 浪费率可瞬间飙升至 50% 以上。

{% enddetails %}

## 3. RTX A6000 Roofline 模型与理论最短耗时推导

在着手优化任何 GPU Kernel 之前，必须先建立**与具体实现无关的物理性能下界**，明确算子在目标硬件上究竟受限于**算力（Compute-Bound）**还是**显存带宽（Memory-Bound）**。

请先使用下方交互实验室，调整矩阵尺寸、GPU FP32 峰值算力与显存带宽，观察算术强度与 Roofline 拐点的变化：

<div data-widget="sgemm-roofline"></div>

### 逐步数学推导（以原著 $N = 4092$ 与基准 $N = 4096$ 为例）

#### 第一步：计算总浮点运算量（FLOPs）

对于标准 SGEMM 运算 $C = \alpha (A B) + \beta C$，其中 $A \in \mathbb{R}^{M \times K}$、$B \in \mathbb{R}^{K \times N}$、$C \in \mathbb{R}^{M \times N}$：

- 每个 $C_{x, y}$ 的点积需要 $K$ 次乘法与 $K$ 次加法（映射为 $K$ 条 `FFMA` 指令，每条计 2 FLOP），共 $2K$ FLOP；
- 最终的缩放累加 $\alpha \cdot \text{tmp} + \beta \cdot C_{x,y}$ 约引入 $O(MN)$ 次操作（原著简化计入 $+MN$）。

因此总计算量为：

$$\text{FLOPs}(N) = 2 N^3 + N^2$$

代入 $N = 4092$（与 $N = 4096$ 对照）：

- $N = 4092$：$2 \times 4092^3 + 4092^2 = 137,041,389,552\text{ FLOP} \approx \mathbf{137.04\text{ GFLOP}}$
- $N = 4096$：$2 \times 4096^3 + 4096^2 = 137,455,730,688\text{ FLOP} \approx \mathbf{137.46\text{ GFLOP}}$

#### 第二步：计算全局显存绝对最小数据搬运量

假设片上缓存无限大，输入矩阵的每个 FP32（4 Bytes）元素只需从 GMEM 读取一次、输出矩阵写回一次：

- **$\beta \neq 0$（完整 GEMM：读 $A, B, C$，写 $C$）**：
  - 最小读取量：$3 \times 4092^2 \times 4\text{ B} = 200.93\text{ MB} \approx \mathbf{201\text{ MB}}$
  - 最小写入量：$1 \times 4092^2 \times 4\text{ B} = 66.98\text{ MB} \approx \mathbf{67\text{ MB}}$
  - 绝对最小总流量：$4 \times 4092^2 \times 4\text{ B} = 267.91\text{ MB} \approx \mathbf{268\text{ MB}}$（$N = 4096$ 时为 $268.44\text{ MB}$）
- **$\beta = 0$（纯矩阵乘：读 $A, B$，写 $C$，交互计算器默认口径）**：
  - 绝对最小总流量：$3 \times 4096^2 \times 4\text{ B} = 201.33\text{ MB}$

#### 第三步：Roofline 拐点与纯计算 / 纯访存时间下界

GPU 的 **Roofline 拐点（Ridge Point，亦称机器平衡点）** 定义为峰值算力与峰值显存带宽之比：

$$I_{\text{ridge}} = \frac{P_{\text{peak}}}{B_{\text{peak}}}$$

以原著采用的 RTX A6000 参考参数（$P_{\text{peak}} = 30\text{ TFLOP/s}$，$B_{\text{peak}} = 768\text{ GB/s}$）计算：

$$I_{\text{ridge}} = \frac{30 \times 10^{12}\text{ FLOP/s}}{768 \times 10^{9}\text{ Byte/s}} \approx \mathbf{39.06\text{ FLOP/Byte}}$$

而 $4092^2$ SGEMM 算法的**理想算术强度（Algorithmic Arithmetic Intensity）**高达：

$$I_{\text{ideal}} = \frac{2 N^3 + N^2}{4 N^2 \cdot 4\text{ B}} \approx \frac{N}{8}\text{ FLOP/Byte} = \frac{4092}{8} \approx \mathbf{511.5\text{ FLOP/Byte}}$$

（若 $\beta = 0$，则 $I_{\text{ideal}} \approx \frac{N}{6} \approx 682.7\text{ FLOP/Byte}$。）

将总工作量分别除以硬件峰值算力与峰值带宽，立得两项物理时间下界：

$$t_{\text{compute}} = \frac{137.04\text{ GFLOP}}{30\text{ TFLOP/s}} \approx \mathbf{4.57\text{ ms}} \qquad (\text{原文写作 } 4.5\text{ ms})$$

$$t_{\text{mem}} = \frac{267.91\text{ MB}}{768\text{ GB/s}} \approx \mathbf{0.349\text{ ms}} \qquad (\text{原文写作 } 0.34\text{ ms})$$

由于 $I_{\text{ideal}} \approx 511.5\text{ FLOP/B}$ 远超硬件拐点 $39.1\text{ FLOP/B}$（高出约 **13 倍**），只要优化后的实现能让实际 GMEM 流量控制在绝对下限（268 MB）的 10–13 倍以内（即 $< 2.7\text{ GB}$，而 cuBLAS 实际仅加载了约 **500 MB**），整个内核就稳稳落在 **Compute-Bound** 区域。

<div class="callout" markdown="1">

**为什么换用 Tensor Core 后，$4092^2$ 矩阵乘法反而会变成 Memory-Bound？**

RTX A6000 的 Tensor Core 标称算力高达 **309 TFLOP/s**（提升 10 倍），但显存带宽依然是 **768 GB/s**。此时：

- 硬件拐点飙升至 $I_{\text{ridge, TC}} = 309,000 / 768 \approx \mathbf{402.3\text{ FLOP/Byte}}$；
- 纯计算时间骤降至 $t_{\text{compute, TC}} = 137\text{ GFLOP} / 309\text{ TFLOP/s} \approx \mathbf{0.44\text{ ms}}$，几乎与理想访存下界 $0.35\text{ ms}$ 持平；
- 一旦实际访存存在 2× 的数据重读开销（约 500 MB，耗时 $0.65\text{ ms}$），算子便立刻被显存带宽卡死。这解释了为何现代 Hopper/Blackwell 架构疯狂堆叠 HBM3e 带宽与 TMA 异步流水线。

</div>

### 理论极限 vs cuBLAS vs Kernel 1 全景对照

| 方案 / 参考线 | 实际 / 理论耗时（$4096^2$） | 有效算力 | GMEM 总流量 | 有效算术强度 | 瓶颈性质 |
| --- | --- | --- | --- | --- | --- |
| **理论物理下界（30 TFLOP/s, 768 GB/s）** | **4.57 ms**（计算）/ **0.35 ms**（访存） | 30,000 GFLOP/s | 268 MB（理想最小） | 511.5 FLOP/B | Compute-Bound |
| **cuBLAS FP32（实测基线）** | **5.91 ms** | **23,249.6 GFLOP/s**（100%） | ~500 MB | ~275 FLOP/B | Compute-Bound（逼近指令/功耗墙） |
| **Kernel 1：朴素实现（实测）** | **~445–500 ms** | **309.0 GFLOP/s**（1.3%） | 理论零缓存 **548 GB** | 零缓存 **0.25 FLOP/B** | **极端 Memory-Bound + 非合并访存** |

## 4. 硬件级剖析：为何 Kernel 1 暴跌至 309 GFLOP/s？

理论告诉我们 $4092^2$ SGEMM 应该只需约 5 ms，而 Kernel 1 跑了近 **500 ms**——足足慢了两个数量级。根本原因并不在浮点计算本身，而是由**数据复用缺失**与**Warp 非合并访存**叠加制造的显存灾难。

![朴素 Kernel 的全局内存访存模式：线程 A（红）与线程 B（绿）读取 A 的不同行与 B 的同一列](/assets/images/naive_kernel_mem_access.png)

### 根因一：零缓存复用导致 2,045 倍显存流量爆炸

在 Kernel 1 的内层循环中：

```cpp
for (int i = 0; i < K; ++i) {
  tmp += A[x * K + i] * B[i * N + y];
}
```

每执行 1 次 FMA（2 FLOP），线程就发出 2 条 `LDG.E` 指令从全局内存加载 2 个 `float`（共 8 Bytes）。在没有片上缓存命中的最坏假设下：

- **单线程访存量**：读取 $A$ 的一整行（$K$ 个 float）+ $B$ 的一整列（$K$ 个 float）+ $C$ 的原值（1 个 float）= $2K + 1$ 个 float；
- **全矩阵总访存量**（$N = 4092$）：
  $$4092^2 \times (2 \times 4092 + 1) \times 4\text{ B} = 548,148,808,960\text{ B} \approx \mathbf{548\text{ GB}}$$
  这是理论绝对下限 268 MB 的 **2,045 倍**！
- **单线程算术强度**：
  $$I_{\text{K1, no-cache}} = \frac{2\text{ FLOP}}{2 \times 4\text{ B}} = \mathbf{0.25\text{ FLOP/Byte}}$$

把 $I = 0.25\text{ FLOP/B}$ 代入 Roofline 模型：哪怕我们奇迹般地跑满 RTX A6000 全部 768 GB/s 带宽，理论算力天花板也被死死锁死在 $0.25 \times 768 = \mathbf{192\text{ GFLOP/s}}$！（Kernel 1 实测能跑到 309 GFLOP/s，全靠 L1/L2 缓存捕获了一部分跨线程重复读取的 $B$ 列数据与部分行局部性。）

### 根因二：Warp 级跨步非合并访存（8× Sector 带宽放大）

比“流量大”更致命的，是 Kernel 1 的索引写法直接撞上了 GPU **Global Memory Coalescing（全局内存合并）** 的枪口。

回顾第 1 节：在 `blockDim(32, 32)` 下，**Warp 0 由 `threadIdx.y == 0` 且 `threadIdx.x = 0, 1, ..., 31` 的 32 个线程组成**。现在把它们代入 `1_naive.cuh` 的坐标公式：

```cpp
const uint x = blockIdx.x * blockDim.x + threadIdx.x; // 在同一 Warp 内从 0 变到 31！
const uint y = blockIdx.y * blockDim.y + threadIdx.y; // 在同一 Warp 内恒定不变！
```

当 Warp 0 执行到内层循环第 `i` 步时，32 个线程同时发出的内存地址分布如下：

| 访存表达式 | Warp 0 内第 $t$ 号通道（$t \in [0, 31]$）的地址 | 相邻通道地址步长（Stride） | GPU 内存控制器硬件行为 | 有效带宽利用率 |
| --- | --- | --- | --- | --- |
| **`B[i * N + y]`** | `B + i * N + y_0`（32 线程完全相同） | **0 Bytes** | 触发硬件**广播（Broadcast）**：仅取 1 个 32 B Sector 分发给全 Warp | 仅用 4 B/32 B（但 32 线程共享同一标量，无额外事务放大） |
| **`A[x * K + i]`** | `A + (x_0 + t) * K + i` | **$K \times 4\text{ B} = 16,384\text{ B}$（16 KB！）** | **完全非合并！** 32 个地址落在 32 个互不相邻的 32 B Sector 中，必须发起 **32 次独立 Sector 事务（1,024 B）** | **$128\text{ B} / 1024\text{ B} = 12.5\%$（8× 带宽浪费！）** |
| **`C[x * N + y]`** | `C + (x_0 + t) * N + y_0` | **$N \times 4\text{ B} = 16,384\text{ B}$（16 KB！）** | 同上，最终读改写 $C$ 同样跨步 16 KB，触发 32 个独立写回 Sector | **12.5%** |

> **排雷提示（原著符号说明）**：原著正文用矩阵坐标 `(row, col)` 举了 `(0, 0)` 与 `(0, 1)` 两个线程“读同一列 $B$、不同行 $A$”的例子。对应到代码中的 `x = row, y = col`（即 `x` 绑定 `threadIdx.x`，`y` 绑定 `threadIdx.y`），这两个处于同一 Warp 内相邻的线程正是 `(threadIdx.x=0, threadIdx.y=0)` 和 `(threadIdx.x=1, threadIdx.y=0)`——它们的 `x`（行号）不同而 `y`（列号）相同。

从 L2/GDDR6 硬件视角看，一个 Warp 读取 `A[x * K + i]` 原本只需要 **128 Bytes**（$32 \times 4\text{ B}$，理想情况下只需 4 个连续的 32-Byte Sector，即 1 条完整 128-Byte L1 缓存行）。但由于相邻通道的步长高达 16 KB，内存控制器不得不搬运 **32 个独立的 32-Byte Sector = 1,024 Bytes**，其中高达 **87.5%（896 Bytes）** 的数据在当前周期根本用不上！虽然这些被顺带拉进 L1/L2 缓存的同行后续元素 `A[x * K + i + 1 .. i + 7]` 在接下来的 7 次循环中会被 L1/L2 命中（这也是 K1 实际能达到 309 GFLOP/s 而非更低的原因），但大量并发 Warp 同时跨步冲刷 L1/L2 缓存，会导致严重的 **Cache Thrashing（缓存抖动）** 与极高的 **Long Scoreboard Stall（长记分板访存停顿）**。

{% details 自测推导：如果 L1/L2 缓存完全失效且受 8× 非合并放大拖累，Kernel 1 的极限吞吐会跌到多少？ %}

让我们逐项核算单次 Warp 迭代（执行 32 次 FMA = 64 FLOP）在零缓存时的真实 GMEM 字节传输量：

1. **读取 `A[x * K + i]`**：32 个线程跨步 16 KB，触发 32 个 32-Byte Sector：
   $$\text{Bytes}_A = 32 \times 32\text{ B} = 1,024\text{ B}$$
2. **读取 `B[i * N + y]`**：32 个线程读取同一地址，触发 1 个 32-Byte Sector 并广播：
   $$\text{Bytes}_B = 1 \times 32\text{ B} = 32\text{ B}$$
3. **有效 Warp 级算术强度（按真实显存 Sector 流量计）**：
   $$I_{\text{K1, real-sector}} = \frac{64\text{ FLOP}}{1,024\text{ B} + 32\text{ B}} = \frac{64}{1,056} \approx \mathbf{0.0606\text{ FLOP/Byte}}$$
4. **零缓存 Roofline 上限**：
   $$P_{\text{K1, no-cache}} = 0.0606\text{ FLOP/B} \times 768\text{ GB/s} \approx \mathbf{46.5\text{ GFLOP/s}}$$

实测值（309 GFLOP/s）之所以比 46.5 GFLOP/s 高出约 6.6 倍，恰恰证明了 L1/L2 缓存默默帮 `A[x*K+i..i+7]` 的顺序读取与 `B` 的跨 Warp 复用兜住了底——但即便有 L1/L2 救火，离 23,250 GFLOP/s 的 cuBLAS 依然相差 75 倍！

{% enddetails %}

## 5. 优化路线图预告：从 Kernel 1 迈向 Kernel 2

既然已经精准定位了第一道物理瓶颈，我们的第一刀就能切在最痛的位置：

| 对比维度 | Kernel 1（当前：`x ← threadIdx.x`, `y ← threadIdx.y`） | Kernel 2（下一章：交换 `x`/`y` 映射） |
| --- | --- | --- |
| **同 Warp 32 线程访问 $A$** | 跨步 $K \times 4\text{ B}$（16 KB），32 次 Sector 事务 | 32 线程读**同一标量**，1 次 Sector 广播 |
| **同 Warp 32 线程访问 $B$** | 32 线程读同一标量，1 次 Sector 广播 | **连续 128 B 合并读取**，仅 4 次连续 Sector 事务 |
| **同 Warp 32 线程写回 $C$** | 跨步 $N \times 4\text{ B}$（16 KB），32 次 Sector 事务 | **连续 128 B 合并写回**，仅 4 次连续 Sector 事务 |
| **RTX A6000 实测性能** | **309.0 GFLOP/s**（1.3% cuBLAS） | **1,986.5 GFLOP/s**（8.5% cuBLAS，**+6.4× 暴涨**） |

仅仅交换两行索引映射，让同一个 Warp 内的相邻线程去负责矩阵 $C$ 的**同一行、连续 32 列**，我们将在下一章见证零算法改动下的 **6.4 倍性能飞跃**。
