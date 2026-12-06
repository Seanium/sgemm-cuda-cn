Kernel 4 是整个 SGEMM 优化路线中的第一次**架构级范式跃迁**：Kernel 1–3 的核心矛盾都在 Global Memory 与 Shared Memory 之间，而从 Kernel 4 起，优化的主战场正式推进到了 **Shared Memory $\to$ Register File（寄存器文件）** 这一级片上存储层次。通过让每个线程沿 $M$ 维度连续计算 $T_M = 8$ 个输出元素（**1D Blocktiling**），并在寄存器中复用从 `Bs` 读出的标量值，我们在 RTX A6000（$4096^3$ FP32）上将算力从 Kernel 3 的 `2,980.3 GFLOP/s`（cuBLAS 的 `12.8%`）直接拉升至 `8,474.7 GFLOP/s`（cuBLAS 的 `36.5%`），单步取得 **2.84×** 加速。

## 1. 硬件瓶颈回溯：为什么启用了 SMEM 的 Kernel 3 仍被锁死在 12.8%？

在进入 Kernel 4 的代码前，必须从 **NVIDIA Ampere（GA102，RTX A6000）SM 微架构**的指令吞吐比例出发，理解为什么 Kernel 3 即使把全部输入都放进了高速片上共享内存，性能依然只有理论峰值的零头：

- **FP32 算术吞吐上限**：GA102 单个 SM 包含 4 个处理分区（Sub-partition / Warp Scheduler），每周期可发射并完成 $128$ 次 FP32 `FFMA` 运算（即每周期 $256\ \text{FLOPs}$，对应 4 个 Warp $\times$ 32 条通道）。
- **Shared Memory 带宽与指令吞吐上限**：单个 SM 的 Shared Memory 由 **32 个 4-byte 宽度的 Bank** 构成，每周期最多提供 $32 \times 4 = 128\ \text{bytes}$ 的数据——也就是说，全 SM 每周期最多服务 **1 条无冲突的 32-bit `LDS` Warp 指令**（为 32 个线程各提供 1 个 `float`）。
- **Kernel 3 的供需剪刀差**：在 Kernel 3 中，每个线程只算 1 个输出元素，内层循环每执行 **1 次 `FFMA`**，就必须从 SMEM 读取 **2 个 `float`**（`As` 和 `Bs` 各一次，即 `2.0 LDS / FFMA`）。

将 SM 的算力与 SMEM 吞吐做一次硬核比值即可看到触目惊心的上限：

$$\text{SMEM 带宽决定的算力上限占比} = \frac{32\ \text{floats/cycle (SMEM)}}{2\ \text{floats/FMA} \times 128\ \text{FMA/cycle (FP32)}} = \frac{32}{256} = 12.5\%$$

回看 Kernel 3 在 RTX A6000 上的实测成绩：**`2,980.3 GFLOP/s`，恰好是 cuBLAS 的 `12.8%`**！这绝非巧合——Kernel 3 已经把 SMEM 的每周期访存通道打满了，所有 Warp 都在 **MIO（Memory Input/Output）指令队列**前排长队等待 `LDS` 发射。

<div markdown="1" class="callout takeaway">
**核心硬件洞察**：Shared Memory 虽比 Global Memory 快一个数量级，但它的带宽依然远低于寄存器文件（Register File 每周期可同时喂饱 4 个 Warp 的全部 3 个 `FFMA` 源操作数）。要想突破 `12.5%` 的 SMEM 带宽天花板，唯一出路是**把数据读入寄存器后，在同一线程内反复用于多次 FMA 运算**——也就是提高每线程的输出数量（Thread-level Tiling）。
</div>

## 2. 1D Blocktiling 架构与三重坐标映射剖析

Kernel 4 将一个 Block 负责的输出分块从 $32 \times 32$ 扩大到 $B_M \times B_N = 64 \times 64$，沿 $K$ 维的滑窗厚度设为 $B_K = 8$，同时令每个线程沿列方向负责计算 $T_M = 8$ 个连续结果元素：

- **模板与启动参数**：`BM = 64`, `BN = 64`, `BK = 8`, `TM = 8`
- **每 Block 线程数**：`blockDim.x = (BM * BN) / TM = (64 * 64) / 8 = 512`（即 **16 个 Warp**）
- **每 Block SMEM 占用**：`(BM * BK + BK * BN) * 4 = (64*8 + 8*64) * 4 = 4,096 B = 4 KB`（反而只有 Kernel 3 的一半！）

![Kernel 4 的 1D Blocktiling 分块层次与双线程访存示意图：上部分为沿 K 维度滑动的外层 Block Tile，下部分用橙色与红色高亮相邻线程在内层循环中共享 As 行、读取 Bs 相邻列、并在寄存器中累加 TM=8 个结果](/assets/images/kernel_4_1D_blocktiling.png)

细看图中下半部分的橙色线程 `(threadRow=1, threadCol=0)` 与红色线程 `(threadRow=1, threadCol=1)`，Kernel 4 最精妙之处在于**同一组 512 个线程在三个执行阶段采用了两套不同的二维坐标视图**：

| 执行阶段 | 线程坐标映射公式 | 单线程任务量 | 硬件访存特性（单 Warp = 32 线程） |
| :--- | :--- | :--- | :--- |
| **1. 加载 `A` $\to$ `As`** | `innerRowA = tid / 8` (`0..63`)<br>`innerColA = tid % 8` (`0..7`) | 搬运 **1 个 `float`**<br>(`BM*BK == 512`) | GMEM 侧每 8 线程连续读 32B（命中 1 个 L2 sector，1 Warp 触发 4 个 32B sector，L2 零浪费）；SMEM 侧 `tid` 线性写入 Banks `0..31`（**0 Bank Conflict**） |
| **2. 加载 `B` $\to$ `Bs`** | `innerRowB = tid / 64` (`0..7`)<br>`innerColB = tid % 64` (`0..63`) | 搬运 **1 个 `float`**<br>(`BK*BN == 512`) | GMEM 侧 32 线程连续读 **128B**（1 条完整 L1 Cache Line / 4 个连续 L2 sector，100% 合并）；SMEM 侧线性写入 Banks `0..31`（**0 Bank Conflict**） |
| **3. 内层计算 `As × Bs`** | `threadRow = tid / 64` (`0..7`)<br>`threadCol = tid % 64` (`0..63`) | 每个 `dotIdx` 读 **1 个 `Bs` + 8 个 `As`**，执行 **8 次 FMA** | 同一 Warp 内 32 线程 `threadRow` 相同、`threadCol` 连续：<br>• 读 `Bs[dotIdx*64 + threadCol]`：Bank 编号 `(dotIdx*64 + lane) % 32 = lane`，**32 路无冲突**<br>• 读 `As[(threadRow*8 + resIdx)*8 + dotIdx]`：32 线程访问**同一地址**，触发硬件 **32-way Broadcast，0 冲突** |
| **4. 写回 `C`** | 同阶段 3 (`threadRow`, `threadCol`) | 读写并更新 **8 个 `float`** | 每次 `resIdx` 迭代，32 线程写入 `C` 同一行连续 32 个 `float`（**128B 100% 合并写回**） |

### 隐藏的 30% 性能彩蛋：Grid 坐标与 L2 缓存空间局部性

源码 `4_kernel_1D_blocktiling.cuh` 开头有一段极易被忽略的工程注释：

```cpp
const uint cRow = blockIdx.y;
const uint cCol = blockIdx.x;
```

配合 `runner.cu` 中的 `dim3 gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM))`，为什么将 `cRow` 绑定到 `blockIdx.y`、`cCol` 绑定到 `blockIdx.x` 比反过来快 **~30%**？

- CUDA 的 GigaThread 引擎按 **`blockIdx.x` 最快变化**的线性顺序（`blockIdx.x + blockIdx.y * gridDim.x`）向各个 SM 派发线程块。
- 当 `cCol = blockIdx.x` 时，同一时刻并发执行的一波线程块具有**相同的 `cRow`** 与**连续的 `cCol = 0, 1, 2, ...`**：
  1. 它们在每一轮 `bkIdx` 中读取的都是 `A` 矩阵的**同一块 `BM × BK` 数据**，首次加载进 L2 后其余并发 Block 全部 L2 命中；
  2. 它们在 `B` 矩阵中读取的是同一批行上相邻的列块 `cCol * BN`，在行主序内存中地址紧邻，拥有极佳的 L2 缓存行空间局部性与 DRAM Row Buffer 命中率。
- 反之若把 `x` 与 `y` 对调，连续调度的 Block 在 `A` 中以大跨距 `BM * K * 4` 字节跳跃，且虽然共享 `B` 的列带，但 `B` 每行宽度为 `N`，跨度远不如连续扫 `B` 行与共享 `A` 块友好，实测大矩阵性能直接掉三成。

{% details 自测推导：如果将 BK 从 8 改为 16（保持 BM=BN=64, TM=8），代码哪里会失败？应如何修改？ %}
在 `4_kernel_1D_blocktiling.cuh` 中：
- `blockDim.x = (BM * BN) / TM = (64 * 64) / 8 = 512`。
- 若 `BK = 16`，则 `BM * BK = 64 * 16 = 1024 != 512`，`BN * BK = 64 * 16 = 1024 != 512`，代码中的 `assert(BM * BK == blockDim.x)` 与 `assert(BN * BK == blockDim.x)` 会立刻触发断言失败。
- **修复方式**：需要让每个线程在 GMEM $\to$ SMEM 搬运阶段增加一个步长循环（`strideA = blockDim.x / BK`, `strideB = blockDim.x / BN`），每线程搬运 `(BM * BK) / blockDim.x = 2` 个元素——这正是源码中 `// todo: adjust this to each thread to load multiple entries` 所指的改动，并将在 Kernel 5 中正式落地。
{% enddetails %}

## 3. 完整数学推导：访存比、算术强度与 GA102 占用率

### 3.1 逐结果访存量与两级算术强度（Kernel 3 vs Kernel 4）

设矩阵内维为 $K$，每个 `float` 占 $4\ \text{bytes}$，一次 FMA 计 $2\ \text{FLOPs}$：

1. **GMEM 级算术强度（以单个 Block Tile 滑过 $B_K$ 步为单元）**：
   - 单步外层迭代的总浮点运算量：$2 \cdot B_M \cdot B_N \cdot B_K\ \text{FLOPs}$。
   - 单步外层迭代从 GMEM 搬入 SMEM 的字节数：$4 \cdot (B_M B_K + B_N B_K)\ \text{Bytes}$。
   - 两者相除，$B_K$ 精确约掉：
     $$\text{AI}_{\text{GMEM}} = \frac{2 B_M B_N B_K}{4(B_M + B_N) B_K} = \frac{B_M B_N}{2(B_M + B_N)}\ \text{FLOP/Byte}$$
   - 代入 Kernel 3（$B_M = B_N = 32$）：$\text{AI}_{\text{GMEM}} = \frac{1024}{128} = \mathbf{8.0\ \text{FLOP/Byte}}$（每结果 $K/16$ 次 GMEM 读）。
   - 代入 Kernel 4（$B_M = B_N = 64$）：$\text{AI}_{\text{GMEM}} = \frac{4096}{256} = \mathbf{16.0\ \text{FLOP/Byte}}$（每结果 $K/32$ 次 GMEM 读，**翻倍**）。

2. **SMEM 级算术强度（以单个线程完成一个 `dotIdx` 为单元）**：
   - 每个线程计算 $T_M$ 个结果，在每个 `dotIdx` 步执行 $T_M$ 次 FMA（$2 T_M\ \text{FLOPs}$），仅需读取 **1 次 `Bs` + $T_M$ 次 `As`**，共 $4(T_M + 1)\ \text{Bytes}$：
     $$\text{AI}_{\text{SMEM}} = \frac{2 T_M}{4(T_M + 1)} = \frac{T_M}{2(T_M + 1)}\ \text{FLOP/Byte}, \qquad \frac{\text{SMEM Loads}}{\text{FMA}} = \frac{T_M + 1}{T_M} = 1 + \frac{1}{T_M}$$
   - 代入 Kernel 3（$T_M = 1$）：$\text{AI}_{\text{SMEM}} = \mathbf{0.25\ \text{FLOP/Byte}}$，每次 FMA 需要 **$2.00$** 次 SMEM 读（每结果 $2K$ 次）。
   - 代入 Kernel 4（$T_M = 8$）：$\text{AI}_{\text{SMEM}} = \frac{8}{18} \approx \mathbf{0.444\ \text{FLOP/Byte}}$，每次 FMA 降至 **$\frac{9}{8} = 1.125$** 次 SMEM 读（每结果 $\frac{9}{8}K$ 次），SMEM 访存压力直降 **43.75%**！

| 关键指标（RTX A6000, $4096^3$ FP32） | Kernel 3（SMEM Blocking） | Kernel 4（1D Blocktiling） | 变化幅度 |
| :--- | :---: | :---: | :---: |
| Block 输出分块 $B_M \times B_N$ | $32 \times 32$ | $64 \times 64$ | **4.0×** 面积 |
| $K$ 维分块 $B_K$ / 线程分块 $T_M$ | $B_K = 32,\ T_M = 1$ | $B_K = 8,\ T_M = 8$ | 每线程 8× 输出 |
| 每 Block 线程数 / Warp 数 | `1024`（32 Warps） | `512`（16 Warps） | 减半（提升块级调度弹性） |
| 每 Block SMEM 占用 | `8 KB` | `4 KB` | **减半** |
| 每结果 GMEM 读取次数 | $K / 16$ | $K / 32$ | **-50.0%** |
| 每结果 SMEM 读取次数 | $2K$ | $1.125K$ | **-43.8%** |
| GMEM 算术强度（FLOP/Byte） | `8.0` | `16.0` | **2.00×** |
| SMEM 算术强度（FLOP/Byte） | `0.250` | `0.444` | **1.78×** |
| 实测算力（README 统一基准） | `2,980.3 GFLOP/s` | `8,474.7 GFLOP/s` | **2.84×** |
| 相对 cuBLAS 性能占比 | `12.8%` | `36.5%` | **+23.7 pp** |

> 细心的读者可能注意到：SMEM 访存减少 1.78×，为什么实测性能却暴涨了 **2.84×**（原文早期测量为 2.2×）？除了 SMEM 访存比下降，还有三大叠加红利：（1）**Grid 映射调整带来约 30% 的 L2 局部性红利**；（2）**GMEM 读取量减半**，大幅削减了 `Stall Long Scoreboard`；（3）**每 Block 线程数从 1024 降到 512**，在 GA102（每 SM 上限 1,536 线程）上可以同时驻留多个 Block，消除单 Block 同步屏障时的整 SM 空转！

### 3.2 RTX A6000（GA102, sm_86）SM 占用率（Occupancy）精确核算

在 GA102 上，每个 SM 的硬性资源上限为：**1,536 线程（48 Warps）**、**16 个活跃 Block**、**65,536 个 32-bit 寄存器**、**最高 100 KB SMEM**。对 Kernel 4（`blockDim.x = 512`, `SMEM = 4 KB`）逐项核算：

1. **线程数上限**：$\lfloor 1536 / 512 \rfloor = \mathbf{3\ \text{Blocks/SM}}$（$1536 / 1536 = \mathbf{100\%}$ 理论占用率；对比 Kernel 3 的 `1024` 线程/Block 最多只能放 1 个 Block，占用率被硬锁在 $1024/1536 = 66.7\%$！）。
2. **SMEM 上限**：$\lfloor 100\,\text{KB} / 4\,\text{KB} \rfloor = 25 \to$ 不构成瓶颈。
3. **寄存器上限**：每线程需要 8 个寄存器存 `threadResults[8]`，加上 `tmpB`、全局/共享指针、坐标变量以及循环展开后的临时寄存器，通常落在 **32–44 寄存器/线程** 区间：
   - 若编译后为 **$\le 40$ 寄存器/线程**（按 Warp 粒度对齐）：每 Block 占用 $\le 20,480$ 寄存器，$\lfloor 65536 / 20480 \rfloor = \mathbf{3\ \text{Blocks/SM}}$（**100% Occupancy**）；
   - 若展开后达到 **44–64 寄存器/线程**：降为 **2 Blocks/SM**（1,024 线程，**66.7% Occupancy**），且即便在 2 Blocks/SM 下，两个独立 Block 交错执行也能完全消除 Kernel 3 中单个 1024 线程 Block 撞上 `__syncthreads()` 时的流水线气泡！

## 4. Nsight Compute Profiler 停顿剖析

来看看 Kernel 4 在 Nsight Compute 中的 Warp Stall 统计图——**务必注意横轴量程已经缩至 `0.0–8.0` 周期**，相比 Kernel 3 的几十个周期已大幅收敛：

![Kernel 4 的 Nsight Compute Warp 状态统计：Stall MIO Throttle 约为 7.2 周期仍居首位，其次为 Stall Long Scoreboard 约 4.65 周期、Stall Barrier 约 2.65 周期、Stall Not Selected 约 2.3 周期](/assets/images/Kernel_4_profiler_warp_stalls.png)

逐条解码这份硬件诊断报告：

- **`Stall MIO Throttle`（~7.2 周期，仍排第 1）**：虽然每 FMA 的 SMEM 读取已从 `2.0` 压低到 `1.125`，但请看绝对比例——**`LDS` 指令条数仍然多于 `FFMA` 指令条数**！更关键的是，尽管读取 `As` 时同 Warp 32 线程命中硬件 Broadcast（不争抢多个 Bank），它仍然会向 MIO 管道发射一条完整的 `LDS` 指令并占满 MIO 请求队列。
- **`Stall Long Scoreboard`（~4.65 周期，排第 2）**：这是线程在等待 GMEM $\to$ 寄存器的 `LDG` 数据返回（以便写入 `As`/`Bs`）的停顿。由于 `BK = 8` 较薄，每轮搬运后的计算时间短，且没有双缓冲（Double Buffering）隐藏外层访存延迟，这部分停顿立刻浮出水面。
- **`Stall Barrier`（~2.65 周期，排第 3）**：外层 `K / 8` 次迭代中每次有 2 个 `__syncthreads()`，总计 `K / 4` 次块内同步（是 Kernel 3 的 4 倍频次），不过由于多 Block 驻留同一个 SM，一个 Block 等屏障时调度器可以切换到另一个 Block，所以均摊停顿并不算致命。
- **`Stall Not Selected`（~2.3 周期）与 `Selected`（1.0 周期）**：这是一个非常积极的信号——说明每个周期都有多个 Warp 处于就绪状态竞争 Warp Scheduler，证明延迟隐藏能力较 Kernel 3 已大幅改善。

## 5. 编译器优化透视：循环展开、冗余消除与 SASS 向量化真相

原文的“编译器优化旁注”抛出了一个非常经典的反直觉实验：如果我们**不手动把 `dotIdx` 放到外层，也不显式声明 `Btmp`**，而是写成下面这样朴素的嵌套循环：

```cpp
for (uint resIdx = 0; resIdx < TM; ++resIdx) {
  for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
    threadResults[resIdx] +=
      As[(threadRow * TM + resIdx) * BK + dotIdx] * Bs[dotIdx * BN + threadCol];
  }
}
```

字面上这会产生 $8 \times 8 \times 2 = 128$ 次 SMEM 加载（而非优化版的 $8 \times (1 + 8) = 72$ 次），但实测性能纹丝不动。为什么？

### 5.1 PTX 级：静态完全展开 + 公共子表达式消除（CSE）

因为 `TM = 8` 和 `BK = 8` 都是编译期模板常量，`nvcc` 前端将两重循环全部展开（Full Unroll），把所有动态索引折叠成相对于基址寄存器 `%r8` 和 `%r9` 的**静态字节偏移**。随后优化器识别出内层循环间不存在对 `Bs` 的写操作，直接把第一轮加载到浮点寄存器 `%f45, %f48, %f51, ..., %f66` 的 8 个 `Bs` 元素在后 7 轮（`resIdx = 1..7`）中全部复用，硬生生把 128 次 `ld.shared.f32` 删减回了 **72 次**！

### 5.2 SASS 级：精确核对字节偏移与 `LDS.128` 向量化方向

让我们把原文中 PTX 与 SASS 的字节偏移放在一起做一次严谨的底层地址核算（这也是许多读者容易看混的地方）：

| 汇编基址 | 字节偏移序列 | 偏移步长 | 对应的共享内存数组与访存模式 | SASS 指令 |
| :--- | :--- | :--- | :--- | :--- |
| PTX `[%r9]`<br>SASS `[R35.X4+...]` | `0, +256, +512, ..., +1792`<br>`+0x800, +0x900, +0xb00, +0xd00` | **`256 B = 0x100`**<br>(`BN * 4 = 64 * 4`) | **`Bs[dotIdx * BN + threadCol]`**<br>沿 `dotIdx` 跨行读取同一列，地址间隔 256 字节，**不连续** | 只能发射 32-bit 标量 **`LDS`** |
| PTX `[%r8]`<br>SASS `[R2+...]` | 行内：`0, +4, +8, +12, +16, +20, +24, +28`<br>行间：`+0x20, +0x40, +0x60, +0x80` | 行内 **`4 B`**（连续！）<br>行间 **`32 B = 0x20`** (`BK * 4 = 8 * 4`) | **`As[(threadRow*TM + resIdx)*BK + dotIdx]`**<br>同一行内 `dotIdx=0..7` 连续存放，满足 16 字节对齐 | `ptxas` 自动合并为 128-bit **`LDS.128`**！ |

<div markdown="1" class="callout algorithm">
**硬件级纠偏与架构前瞻**：仔细核对步长即可看出，原文在 SASS 代码片段末尾的注释把 `As` 和 `Bs` 写反了——偏移步长为 `0x20`（`32 B = BK * 4`）的 `LDS.128` 实际上是在向量化读取 **`As` 每一行里连续的 4 个 `dotIdx` 元素**，而步长为 `0x100`（`256 B = BN * 4`）的标量 `LDS` 是在跨行读取 **`Bs`**。更重要的是，理解了这个对齐规律后，你就能瞬间明白后面 **Kernel 6** 的核心思想：当进入 2D Blocktiling（`dotIdx` 在外、`resIdxM`/`resIdxN` 在内）后，`Bs` 沿 `resIdxN` 变连续了（可发 `LDS.128`），反而是 `As` 沿 `resIdxM` 变成了跨行步长 `BK`——因此 Kernel 6 才必须把 `As` **转置**存入共享内存，从而让 `As` 和 `Bs` 两侧同时享受 `LDS.128`！
</div>

{% details 自测推导：既然编译器会自动展开并消除冗余 SMEM 读取，为什么在工程实践中仍推荐把 dotIdx 放外层、显式复用 Btmp？ %}
有两个关键的微架构原因：
1. **寄存器峰值寿命（Register Live Range）更短**：
   - 在 `resIdx`-外层写法中，编译器必须同时把一整列 `BK = 8` 个 `Bs` 元素全部存活在 8 个寄存器（`%f45..%f66`）里，直到第 8 轮 `resIdx` 全部算完才能释放；如果将来把 `BK` 调大到 `16` 或 `32`，寄存器压力会随 `BK` 线性暴涨，极易触发 **Register Spilling（溢出到本地内存）**！
   - 在 `dotIdx`-外层写法中，每次外层迭代只需在 `tmpB` 里存活 **1 个** `Bs` 寄存器，用完即弃，寄存器占用与 `BK` 完全无关！
2. **代码结构直接对接 2D 外积（Outer Product）**：将 `dotIdx` 放在外层正是 Kernel 5（2D Blocktiling）中“每个 `k` 步加载一条 `regM[TM]` 与一条 `regN[TN]` 并做外积累加”的标准范式。
{% enddetails %}

## 6. 走向 2D Blocktiling：为什么正方形线程块严格优于 1D 列块？

既然 `Stall MIO Throttle` 依然是头号瓶颈，我们能否继续把 1D Blocktiling 的 $T_M$ 拉大（例如 $T_M = 16, 32, 64$）来彻底消灭 SMEM 瓶颈？

**数学给出了一条冷酷的下界**：在 1D Blocktiling（线程块形状 $T_M \times 1$）中，每次 FMA 所需的 SMEM 读取次数为：

$$\frac{\text{SMEM Loads}}{\text{FMA}} = \frac{T_M + 1}{T_M} = 1 + \frac{1}{T_M} > 1 \quad (\forall\, T_M \ge 1)$$

也就是说，**无论你把 $T_M$ 扩大到多大（哪怕把寄存器全耗光），1D Blocktiling 的 SMEM 访存/FMA 比永远不可能低于 `1.0`**！因为 `As` 的每一个元素读进来后只乘了 1 个 `Bs` 元素就被丢弃，完全没有在 $N$ 维度上复用。

要突破 `1.0` 的数学屏障，就必须同时在 $M$ 和 $N$ 两个维度上扩展线程块至 **$T_M \times T_N$**（2D Thread Tile）。下面两张图用 $7 \times 7$ 矩阵直观对比了每线程算 4 个结果时 **1D 列状（$4 \times 1$）** 与 **2D 正方形（$2 \times 2$）** 的访存差异：

![1D 列状线程分块（4×1）在 7×7 矩阵中的访存量：需从 A 读 28 次、从 B 读 7 次、对 C 读写各 4 次，折合每个结果 9.75 次加载与 1 次存储](/assets/images/1d_warp_tiling.png)

![1×1 单结果与 2×2 正方形线程分块在 7×7 矩阵中的访存对比：1×1 需每结果 15 次加载与 1 次存储；2×2 仅需从 A、B 各读 14 次，折合每结果 8 次加载与 1 次存储](/assets/images/raising_arith_inten.png)

### 均值不等式（AM-GM）最优形状证明

设单个线程在寄存器中维护 $S = T_M \times T_N$ 个累加器（固定寄存器输出面积 $S$），则在每个 $k$ 步中，读取 $T_M$ 个 `As` 元素与 $T_N$ 个 `Bs` 元素即可完成 $T_M T_N$ 次 FMA。每 FMA 所需的 SMEM 读取次数为：

$$R(T_M, T_N) = \frac{T_M + T_N}{T_M T_N} = \frac{1}{T_N} + \frac{1}{T_M} \ge \frac{2}{\sqrt{T_M T_N}} = \frac{2}{\sqrt{S}}$$

由 **AM-GM 不等式**，当且仅当 **$T_M = T_N = \sqrt{S}$（正方形分块）** 时取到全局最小值！下表直观展示了同样寄存器代价下 1D 与 2D 的悬殊差距：

| 线程分块形状 $T_M \times T_N$ | 所属版本 / 图示 | 累加器寄存器 $S$ | 每 FMA 的 SMEM 读取 $R$ | SMEM 算术强度（FLOP/B） | 相比 Kernel 3 的 SMEM 减负倍数 |
| :---: | :--- | :---: | :---: | :---: | :---: |
| $1 \times 1$ | Kernel 3（上图上） | 1 | `2.000` | `0.250` | `1.00×`（基线） |
| $4 \times 1$ | 1D 列块（`1d_warp_tiling`） | 4 | `1.250` | `0.400` | `1.60×` |
| $2 \times 2$ | 2D 方块（`raising_arith_inten`） | 4 | `1.000` | `0.500` | `2.00×` |
| **$8 \times 1$** | **Kernel 4（本章）** | **8** | **`1.125`** | **`0.444`** | **`1.78×`** |
| $64 \times 1$ | 极端 1D（反例） | 64 | `1.016` | `0.492` | `1.97×`（几乎触顶！） |
| **$8 \times 8$** | **Kernel 5（下一章预告）** | **64** | **`0.250`** | **`2.000`** | **`8.00×`（彻底击穿瓶颈！）** |

{% details 自测推导：核对两张示例图（7×7 矩阵）中 15、9.75、8 次加载的精确算法 %}
设矩阵尺寸为 $M = N = K = 7$（考虑完整 SGEMM $C = \alpha AB + \beta C$，每个输出元素还需对 $C$ 做 **1 次读取 + 1 次写回**）：
1. **$1 \times 1$（算 1 个结果）**：读 `A` 一行（$7$ 次）+ 读 `B` 一列（$7$ 次）+ 读 `C`（$1$ 次）= **$15$ 次加载**，加 **$1$ 次写回**。
2. **$4 \times 1$（算 4 个列结果）**：读 `A` 四行（$4 \times 7 = 28$ 次）+ 读 `B` 一列（$1 \times 7 = 7$ 次）+ 读 `C`（$4$ 次）= $39$ 次加载，均摊到 $4$ 个结果为 $39 / 4 = \mathbf{9.75}$ 次加载，加 **$1$ 次写回**。
3. **$2 \times 2$（算 4 个方块结果）**：读 `A` 两行（$2 \times 7 = 14$ 次）+ 读 `B` 两列（$2 \times 7 = 14$ 次）+ 读 `C`（$4$ 次）= $32$ 次加载，均摊到 $4$ 个结果为 $32 / 4 = \mathbf{8.0}$ 次加载，加 **$1$ 次写回**。
{% enddetails %}

<div markdown="1" class="callout takeaway">
**承上启下**：Kernel 4 用 `8` 个寄存器将性能从 `2.98` TFLOP/s 推到 `8.47` TFLOP/s，但也暴露了 1D Blocktiling 的数学硬天花板（`LDS/FFMA > 1.0`）。在下一章 **Kernel 5（2D Blocktiling）** 中，我们将把单线程输出扩展为 $8 \times 8 = 64$ 个元素的正方形矩阵块，用外积计算把 `LDS/FFMA` 一举压低到 `0.25`（SMEM 带宽压力再降 **4.5 倍**），直接冲上 `15.97 TFLOP/s`（cuBLAS 的 `68.7%`）。
</div>
