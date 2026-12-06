经过前九个版本的迭代，Kernel 9（Autotuned 2D Blocktiling）在 RTX A6000 上已经达到 `19,721.0 GFLOP/s`（cuBLAS 的 84.8%）。然而距离 cuBLAS 的 `23,249.6 GFLOP/s` 仍有约 **15%** 的吞吐鸿沟。本章将从 Ampere（GA102 / GA100）SM 的四分区子核微架构出发，系统拆解 **Kernel 10（Warptiling）** 如何通过插入 Warp 级分块将软件循环与 GPU 硬件三级并行层次对齐，最终将性能推进至 **`21,779.3 GFLOP/s`（21.78 TFLOP/s，93.7% cuBLAS）**；同时深入剖析小矩阵下波次量化（Wave Quantization）、cuBLAS 多内核分发与 Split-K 的底层机理，以及 Threadblock Swizzling 在本内核中失效的定量原因。

## 1. 微架构视角：为什么两级分块会遇到天花板？

在 Kernel 5–9 中，代码只显式建模了 **Block（线程块）** 与 **Thread（线程）** 两级分块，循环结构如下：

![引入 Warptiling 前的两级循环结构：外层遍历 K 维 Block Tile，内层直接落入单线程的 2D 寄存器外积](/assets/images/Loop_structure.png)

从 CUDA 编程模型看，这种两级结构似乎已经足够；但从 **NVIDIA Ampere SM 硬件微架构**看，它在 Block 与 Thread 之间漏掉了最关键的硬件执行实体——**Warp（32 线程锁步执行单元）**。

以实验所用的 **RTX A6000（GA102，Compute Capability 8.6）** 为例，单个 SM 内部并非一块铁板，而是严格划分为 **4 个对称的子核（Processing Blocks / Sub-core Partitions）**：

- 每个子核拥有独立的一套：**1 个 Warp 调度器（Warp Scheduler）**、**1 个指令发射单元（Dispatch Unit）**、**16,384 个 32-bit 寄存器（64 KB Register File，全 SM 共 256 KB）**、**32 个 FP32 CUDA Core（全 SM 共 128 个）**，以及独立的 L0 指令缓存与**寄存器文件缓存（Register File Cache, RFC）**。
- 当一个 Threadblock 被分配到某 SM 后，其内部的各个 Warp 会以轮询（Round-Robin）方式静态绑定到这 4 个 Warp 调度器上：

![SM 内部 4 个 Warp 调度器并发调度多个常驻 Warp 的硬件抽象结构](/assets/images/WarpSchedulers.png)

如果代码只写两级分块（Block → Thread），而不约束**同一个 Warp 内 32 个线程在输出块 $B_M \times B_N$ 中的几何排布**，硬件执行层面会出现三个隐性损耗：

1. **Warp 内 SMEM 访存模式退化**：在 Kernel 9 中，Block 内的 256 个线程直接按 `threadCol = threadIdx.x % (BN/TN)` 铺满整个 $128 \times 128$ 的块（每行 16 个线程、共 16 行）。此时一个 32 线程 Warp 会横跨输出块的**两整行**，读取 `As` 时虽然有行内复用，但跨行与跨列排布无法独立调节，难以同时最大化 `As` 与 `Bs` 的硬件多播（Broadcast）并抑制 32-Bank 冲突。
2. **SMEM 算术强度与寄存器配比受限**：若想让每个线程算更多输出（比如从 $8\times 8=64$ 提升到 $8\times 16=128$ 以压低 `LDS` 指令占比），在没有 Warptiling 的 2D 分块里只能直接把 `TN` 翻倍到 `16`，这会迫使线程块水平方向线程数减半、破坏 Warp 级访存规整度或引发更严重的 `LDS` Bank Conflict。
3. **寄存器文件缓存（RFC）局部性不足**：现代 GPU 的 Register File 是多 Bank SRAM，为缓解单周期读操作数端口冲突，硬件在执行单元前设置了小容量 Register File Cache。紧凑且有规律的 Warp 子块外积遍历顺序（`WMITER × WNITER` 外循环套 `TM × TN` 内循环）能够让 `regM`、`regN` 在 RFC 中高频命中，减少寄存器 Bank Conflict（`stall_lg_throttle` / `stall_short_scoreboard`）。

<div class="callout" markdown="1">
**三级分块与硬件并行层次的严格 1:1 映射**

引入 Warptiling 后，SGEMM 的三级分块与 GPU 硬件并行维度完全对齐：
- **Blocktiling（$B_M \times B_N \times B_K$）** $\longleftrightarrow$ **SM 级并行**：不同 Threadblock 并行运行在 84 个（A6000）或 108 个（A100）SM 上，共享同一份 L2 缓存。
- **Warptiling（$W_M \times W_N$，拆分为 $W_{\text{MITER}} \times W_{\text{NITER}}$ 个子块）** $\longleftrightarrow$ **Warp Scheduler 级并行与 SMEM 协同**：同一 Block 内不同 Warp 在 4 个 Warp 调度器上真正并行，同一调度器上的多个 Warp 零开销切换以隐藏访存/流水线延迟；同时将 SMEM 广播与 Bank 布局约束在单个 Warp 内闭环优化。
- **Threadtiling（$T_M \times T_N$）** $\longleftrightarrow$ **CUDA Core 级 ILP 与 RFC 局部性**：单线程内的独立 `FFMA` 指令流在单个子核的 FP32 流水线上形成指令级并行，并最大化复用 Register File Cache。

*勘误提示*：原文正文写有 `warpId = threadIdx.x % warpSize`，实为笔误。正确索引关系为：`warpIdx = threadIdx.x / 32`（Warp 编号），`threadIdxInWarp = threadIdx.x % 32`（Warp 内 Lane 编号，范围 `[0, 31]`）。
</div>

---

## 2. 三级分块几何方程与坐标映射推导

Kernel 10 引入了 9 个编译期模板参数：`(BM, BN, BK, WM, WN, WNITER, TM, TN, NUM_THREADS)`。下面完整展示整个三级几何体系的结构图与数学守恒方程：

![Kernel 10 Warptiling 完整三级分块几何映射：从 Block Tile 到 Warp Tile、Warp Subtile 再到 Thread Tile](/assets/images/kernel_10_warp_tiling.png)

### 2.1 三级守恒方程推导

设线程块总线程数为 $N_{\text{threads}} = \text{NUM\_THREADS}$，则每个线程块包含的 Warp 数为：

$$N_{\text{warps}} = \frac{N_{\text{threads}}}{32}$$

**第一级（Block → Warp）**：Block 输出块 $B_M \times B_N$ 被精确切分为 $(B_M / W_M) \times (B_N / W_N)$ 个连续的 **Warp Tile**，每个 Warp 负责一个 $W_M \times W_N$ 区域：

$$\frac{B_M}{W_M} \cdot \frac{B_N}{W_N} = N_{\text{warps}}$$

当前线程所属 Warp 在 Block 内的二维坐标为：

$$\text{warpIdx} = \left\lfloor \frac{\text{threadIdx.x}}{32} \right\rfloor, \quad \text{warpRow} = \left\lfloor \frac{\text{warpIdx}}{B_N / W_N} \right\rfloor, \quad \text{warpCol} = \text{warpIdx} \bmod \left(\frac{B_N}{W_N}\right)$$

**第二级（Warp → Warp Subtile）**：一个 $W_M \times W_N$ 的 Warp Tile 并**不是**被 32 个线程各算一块连续大矩形直接铺满，而是进一步划分为 $W_{\text{MITER}} \times W_{\text{NITER}}$ 个 **Warp Subtile**（子块），每个子块尺寸为 $W_{\text{SUBM}} \times W_{\text{SUBN}}$。

由于 32 个线程在**单次子块迭代**中每人负责一个 $T_M \times T_N$ 的小矩形，一个 Warp Subtile 的总面积必然等于 $32 \cdot T_M \cdot T_N$。因此给定 $W_{\text{NITER}}$ 后，$W_{\text{MITER}}$ 唯一确定：

$$W_{\text{MITER}} = \frac{W_M \cdot W_N}{32 \cdot T_M \cdot T_N \cdot W_{\text{NITER}}}$$

$$W_{\text{SUBM}} = \frac{W_M}{W_{\text{MITER}}}, \quad W_{\text{SUBN}} = \frac{W_N}{W_{\text{NITER}}}$$

校验单个 Warp Subtile 内的线程网格维度：

$$\left(\frac{W_{\text{SUBM}}}{T_M}\right) \times \left(\frac{W_{\text{SUBN}}}{T_N}\right) = \frac{W_M W_N}{W_{\text{MITER}} W_{\text{NITER}} T_M T_N} = 32$$

**第三级（Warp Subtile → Thread）**：Warp 内 32 个线程（`lane = threadIdx.x % 32`）按行主序排布在一个 Warp Subtile 内：

$$\text{threadRowInWarp} = \left\lfloor \frac{\text{lane}}{W_{\text{SUBN}} / T_N} \right\rfloor, \quad \text{threadColInWarp} = \text{lane} \bmod \left(\frac{W_{\text{SUBN}}}{T_N}\right)$$

最终，单个线程跨越全部 $W_{\text{MITER}} \times W_{\text{NITER}}$ 个子块，共维护：
- 累加器寄存器数组 `threadResults`：$(W_{\text{MITER}} \cdot T_M) \times (W_{\text{NITER}} \cdot T_N)$ 个 `float`
- $A$ 切片寄存器缓存 `regM`：$W_{\text{MITER}} \cdot T_M$ 个 `float`
- $B$ 切片寄存器缓存 `regN`：$W_{\text{NITER}} \cdot T_N$ 个 `float`

### 2.2 两组最优超参的实战几何推演（A6000 vs A100）

将上游 `src/runner.cu` 中针对两代 Ampere GPU 自动调优出的最优配置代入上述方程，可以直观看到硬件差异如何塑造分块几何：

| 几何与微架构指标 | RTX A6000（GA102）最优配置 | NVIDIA A100（GA100）最优配置 |
|---|---|---|
| `NUM_THREADS` / `NUM_WARPS` | `128` 线程 / **4 Warps** | `128` 线程 / **4 Warps** |
| Block Tile（`BM × BN × BK`） | `128 × 128 × 16` | `64 × 128 × 16` |
| Warp Tile（`WM × WN`） | `64 × 64`（2×2 Warp 网格） | `32 × 64`（2×2 Warp 网格） |
| Subtile 迭代数（`WMITER × WNITER`） | **`1 × 4`**（沿 $N$ 方向步进 4 次） | **`4 × 1`**（沿 $M$ 方向步进 4 次） |
| Warp Subtile（`WSUBM × WSUBN`） | `64 × 16` | `8 × 64` |
| Thread Tile（`TM × TN`） | `8 × 4` | `4 × 4` |
| Subtile 内 32 线程排布（行 × 列） | **`8 × 4`**（8 行 × 4 列） | **`2 × 16`**（2 行 × 16 列） |
| 单线程结果寄存器 `threadResults` | $8 \times 16 = \mathbf{128}$ floats | $16 \times 4 = \mathbf{64}$ floats |
| 单线程操作数寄存器 `regM + regN` | $8 + 16 = \mathbf{24}$ floats | $16 + 4 = \mathbf{20}$ floats |
| 单次 `dotIdx` 单线程 FMA 数 | **128 次 FFMA**（256 FLOPs） | **64 次 FFMA**（128 FLOPs） |

{% details 自测推导：为什么要有 `WMITER / WNITER` 子块步进，而不是直接让单线程算一个连续的 $8 \times 16$ 大块？ %}
对比 RTX A6000 上的两种方案（总产出完全相同，都是单个 Warp 负责 $64 \times 64$，每个线程算 128 个元素）：
- **方案 A（无子块步进，`WNITER=1, TM=8, TN=16`）**：32 个线程在 $64\times 64$ 内排布为 `8 × 4` 网格，每个线程连续负责 16 列。此时在写回矩阵 $C$ 时，相邻线程（`lane 0` 与 `lane 1`）写入的 `float4` 地址相隔 `16` 个 float（**64 字节**），导致同一 Warp 的 4 个连续线程跨越 256 字节，**写回合并度变差**；同时在 SMEM 中，4 个列线程读取 `Bs` 时每个步进跨度为 16 个 float，4 个线程仅覆盖半行（64 字节）。
- **方案 B（Kernel 10 实际采用的 `WNITER=4, TM=8, TN=4`）**：单个 Warp Subtile 为 `64 × 16`，32 线程同样是 `8 × 4` 排布，但相邻列线程的步距仅为 `TN = 4` floats（16 字节）！
  1. **读取 `Bs`**：4 个列线程正好连续读满 `4 × 4 = 16` 个 float（64 字节），且同一列的 **8 个行线程（`threadRowInWarp = 0..7`）读取完全相同的地址**，直接触发硬件 **8-way SMEM 广播（Broadcast）**，**零 Bank Conflict**！
  2. **写回 `C`**：每个子块内 4 个列线程以 `float4` 紧密相邻写入 `64` 字节连续内存（2 个 L2 32B Sector 完美合并，无间隙）；
  3. **兼顾大寄存器阵列**：通过 `WNITER = 4` 把 `regN` 扩展到 16 个 float，在不破坏 Warp 内相邻线程紧密度（`TN = 4`）的前提下，将单线程累加器从 64 个翻倍到 128 个，把 SMEM 访存算术强度推高了 33.3%！
{% enddetails %}

---

## 3. 算术强度、SMEM Bank 广播与 Occupancy 量化推导

为什么 Kernel 10 在 RTX A6000 上能比已经自动调优过的 Kernel 9 再多榨出 **+2.06 TFLOP/s（+10.4%）**？我们把 GMEM 算术强度、SMEM 算术强度、Bank 行为和 SM 占用率逐项算清。

### 3.1 两级存储墙的算术强度（Arithmetic Intensity）

**1. GMEM → SMEM 层级**：
每个 Threadblock 读取 $B_M \cdot B_K$ 个 $A$ 元素与 $B_K \cdot B_N$ 个 $B$ 元素（均为 4-byte `float`），完成 $2 \cdot B_M \cdot B_N \cdot B_K$ 次浮点运算：

$$\text{AI}_{\text{GMEM}} = \frac{2 B_M B_N B_K}{4(B_M B_K + B_N B_K)} = \frac{B_M B_N}{2(B_M + B_N)} \;\text{FLOP/Byte}$$

对于 A6000 最优配置（`BM = BN = 128`），$\text{AI}_{\text{GMEM}} = \frac{128 \times 128}{2 \times 256} = \mathbf{32\;\text{FLOP/Byte}}$。RTX A6000 GDDR6 标称带宽约 `768 GB/s`，仅按纯 DRAM 带宽算理论上限已达 $32 \times 768 = 24.58\;\text{TFLOP/s}$；叠加约 **80% 的 L2 命中率** 后，GMEM 早就不是瓶颈。真正的战场在 **SMEM → Register File** 这一级！

**2. SMEM → Register File 层级**：
在 `processFromSmem` 的每一步 `dotIdx` 中，每个线程从 `As` 读入 $W_{\text{MITER}} T_M$ 个 `float`，从 `Bs` 读入 $W_{\text{NITER}} T_N$ 个 `float`，随后在寄存器中执行 $(W_{\text{MITER}} T_M)(W_{\text{NITER}} T_N)$ 次 FMA（即 $2 (W_{\text{MITER}} T_M)(W_{\text{NITER}} T_N)$ 次 FLOPs）：

$$\text{AI}_{\text{SMEM}} = \frac{2 \cdot (W_{\text{MITER}} T_M)(W_{\text{NITER}} T_N)}{4 \cdot (W_{\text{MITER}} T_M + W_{\text{NITER}} T_N)} \;\text{FLOP/Byte}$$

- **Kernel 9（A6000：`TM = 8, TN = 8`）**：每步读 $8 + 8 = 16$ floats（64 B），做 $128$ FLOPs：
  $$\text{AI}_{\text{SMEM}}^{\text{K9}} = \frac{128}{64} = \mathbf{2.00\;\text{FLOP/Byte}} \quad (\text{1 次 LDS.128 对应 16 次 FFMA})$$
- **Kernel 10（A6000：`WMITER·TM = 8, WNITER·TN = 16`）**：每步读 $8 + 16 = 24$ floats（96 B），做 $256$ FLOPs：
  $$\text{AI}_{\text{SMEM}}^{\text{K10}} = \frac{256}{96} = \mathbf{2.67\;\text{FLOP/Byte}} \quad (\text{1 次 LDS.128 对应 21.3 次 FFMA})$$

**SMEM → 寄存器层级的算术强度净提升 +33.3%**，同等 FLOPs 下发往 MIO（Memory Input/Output）队列的 `LDS` 指令数直接减少 **25%**，极大缓解了 `stall_mio_throttle`！

### 3.2 Warp 内 SMEM 32-Bank 广播与访存分析

取 A6000 配置（`WSUBM=64, WSUBN=16, TM=8, TN=4`，Warp 内 32 线程呈 `8 × 4` 排布）：
- **读取 `Bs`（无冲突 + 8-way 广播）**：对于任意固定的 `wSubColIdx` 与 `i`，地址为 `dotIdx * 128 + warpCol * 64 + wSubColIdx * 16 + threadColInWarp * 4 + i`。同一 Warp 中 `threadColInWarp` 只取 `{0, 1, 2, 3}` 四个值，每个值被 8 个不同 `threadRowInWarp` 的线程共享。硬件 SMEM 交叉开关将其合并为仅 **4 个不同的 Bank 访问 + 8-way 广播**。若编译器合并为 `LDS.128`，4 个线程分别访问连续的 `Bank 0..3`, `4..7`, `8..11`, `12..15`，总共仅占 16 个 Bank，**完全零 Bank Conflict**！
- **读取 `As`（4-way 广播 + 向量化连续）**：由于 `As` 已在 `loadFromGmem` 阶段按列主序转置，地址为 `dotIdx * 128 + warpRow * 64 + threadRowInWarp * 8 + i`。同一 Warp 中 `threadRowInWarp` 取 `{0..7}`，每组 4 个 `threadColInWarp` 线程读同一地址，触发 **4-way 广播**；而同一线程内 `i = 0..7` 严格连续，编译器可直接合并成两条 `LDS.128` 指令。

### 3.3 GA102（RTX A6000）SM 占用率（Occupancy）精确核算

RTX A6000（GA102，SM 8.6）单 SM 硬件资源上限：最大 1,536 线程（48 Warps）、最大 16 Blocks、65,536 个 32-bit 寄存器（单线程上限 255）、默认 48 KB 静态 SMEM（最高可配至 100 KB）。

代入 Kernel 10 的 A6000 最优参数（`BM=128, BN=128, BK=16, NUM_THREADS=128`）：

1. **线程数约束**：$\lfloor 1536 / 128 \rfloor = 12$ Blocks/SM。
2. **SMEM 容量约束**：每 Block 需 $(128 \times 16 + 16 \times 128) \times 4\;\text{B} = \mathbf{16\;\text{KB}}$，默认 48 KB 下允许 $\lfloor 48 / 16 \rfloor = 3$ Blocks/SM。
3. **寄存器文件约束（真正瓶颈）**：
   - 仅核心数组就需要 `threadResults[128] + regM[8] + regN[16] = 152` 个寄存器，加上指针、步长与循环临时变量，单线程总需求约 `184–208` 个寄存器（远低于 255 上限，**不会发生 Local Memory 溢出**）。
   - 按 Ampere 寄存器分配粒度（每 Warp 向上对齐到 256 的倍数，即单线程 8 寄存器粒度），即使按最保守的 255 寄存器上限折算：每 Block 消耗 $128 \times 256 = 32,768$ 寄存器 $\implies \lfloor 65,536 / 32,768 \rfloor = \mathbf{2\;\text{Blocks/SM}}$。

**最终驻留状态**：每个 SM 常驻 **2 Blocks = 256 线程 = 8 Warps**，理论占用率仅为 $256 / 1536 = \mathbf{16.7\%}$！

<div class="callout" markdown="1">
**低 Occupancy（16.7%）为何反而跑出 93.7% cuBLAS 峰值？**

在高性能 SGEMM 中，**高算术强度 + 高 ILP 可以完全替代高 Occupancy**：
1. 8 Warps 均分到 SM 的 4 个 Warp Scheduler 上，**每个调度器恰有 2 个常驻 Warp**，已经足以在两个 Warp 之间乒乓掩盖 4 周期的 `FFMA` 流水线延迟；
2. 每个 Warp 单步 `dotIdx` 拥有 **128 条相互独立的 `FFMA` 指令**（指令级并行 ILP 极高），即使只靠单 Warp 自身也能把 FP32 发射管线喂满；
3. 反观 Kernel 9（256 线程/Block，若每线程用 128+ 寄存器就会撞破 32K 寄存器/Block 甚至掉到 1 Block/SM 或触发 Register Spilling），Kernel 10 将 `NUM_THREADS` 降至 `128` 并配合 `__launch_bounds__(128)`，恰好把寄存器预算全部兑现为单线程 `8×16` 累加阵列，同时稳稳守住 2 Blocks/SM、零溢出！
</div>

### Kernel 9 vs Kernel 10 vs cuBLAS 全维度对比（RTX A6000，4096×4096）

| 对比维度 | Kernel 9（Autotuned 2D） | Kernel 10（Warptiling） | cuBLAS（基准） |
|---|---:|---:|---:|
| 分块层次 | 2 级（Block → Thread） | **3 级（Block → Warp → Thread）** | 多级特化 + 双缓冲流水 |
| 最优配置（A6000） | `BM=128, BN=128, BK=16, TM=8, TN=8, 256T` | `BM=128, BN=128, BK=16, WM=64, WN=64, WNITER=4, TM=8, TN=4, 128T` | `ampere_sgemm_128x64_nn` 等 |
| 单线程累加器数量 | 64 (`8×8`) | **128 (`8×16`)** | 64–128（含双缓冲寄存器） |
| GMEM 算术强度 | 32.0 FLOP/Byte | 32.0 FLOP/Byte | — |
| SMEM→Reg 算术强度 | 2.00 FLOP/Byte | **2.67 FLOP/Byte（+33.3%）** | ~2.67+ FLOP/Byte |
| 实测算力（4096 方阵） | `19,721.0 GFLOP/s` | **`21,779.3 GFLOP/s`** | `23,249.6 GFLOP/s` |
| 相对 cuBLAS 性能 | 84.8% | **93.7%（+8.9 pp）** | 100.0% |

---

## 4. GMEM 向量化搬运、写回合并与 Autotuner 约束解析

### 4.1 `wt::loadFromGmem` 的 128-bit 合并访存校验

代入 A6000 参数 `NUM_THREADS=128, BM=128, BN=128, BK=16`：

- **加载 $A$（$128 \times 16$）并转置写入 `As`**：
  - `innerRowA = threadIdx.x / (16 / 4) = threadIdx.x / 4`（范围 `0..31`），`innerColA = threadIdx.x % 4`（范围 `0..3`）。
  - 连续 4 个线程以 `float4`（16 B）读满 $A$ 的一整行（$16 \times 4 = 64\;\text{B}$，正好 2 个 32B L2 Sector）。
  - `rowStrideA = (128 * 4) / 16 = 32`：128 个线程一次迭代搬运 32 行，循环 `128 / 32 = 4` 次搬完整个 $128 \times 16$ 切片，每线程发射 4 条 `LDG.E.128` 与 16 条转置标量 `STS.32`。
- **加载 $B$（$16 \times 128$）直接写入 `Bs`**：
  - `innerRowB = threadIdx.x / (128 / 4) = threadIdx.x / 32`（即 `warpIdx`！），`innerColB = threadIdx.x % 32`（即 `lane`！）。
  - **极其优雅的对齐**：恰好 **1 个完整 Warp（32 线程）** 并行执行 `LDG.E.128`，单条指令读取连续的 $32 \times 16\;\text{B} = 512\;\text{B}$（**4 条完美的 128-byte L1 缓存行**），随后以 `STS.128` 零冲突写入 `Bs`！
  - `rowStrideB = 128 / 32 = 4`：4 个 Warp 每次搬运 4 行，循环 `16 / 4 = 4` 次完成。

{% details 源码细节：为什么 `loadFromGmem` 中注释掉了内联 PTX `ld.global.nc.v4.f32`？ %}
源码第 147–150 行和第 162–167 行保留了被注释掉的内联 PTX 指令：
```cpp
// asm("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];" ...);
```
1. `.nc` 修饰符代表 **Non-Coherent Read-Only Cache**（对应 `LDG` 只读纹理缓存路径）。在旧架构（Kepler/Maxwell/Pascal）上，显式 `.nc`（或 `__ldg()`）可以绕过普通 L1 走独立的 Texture Cache；但在 Volta/Turing/Ampere 架构中，L1 数据缓存与 Texture Cache 已经**物理统一**，NVCC 对 `const float4*` 强转解引用默认就会生成最优的 128-bit 向量加载指令 `LDG.E.128`。
2. 强行写内联 `asm` 反而可能妨碍 PTXAS 后端编译器对寄存器生命周期和指令重排（Instruction Scheduling）做全局优化，因此作者实验后将其注释，保留了更简洁的 `reinterpret_cast<const float4 *>` 写法。
{% enddetails %}

### 4.2 Epilogue 写回与 `kernel_10_autotuner.sh` 的 10 条约束方程

在写回阶段（第 286–311 行），内层循环以步长 `resIdxN += 4` 对 `C_interim` 做 `float4` 向量化读写（生成 `LDG.E.128` + 4×`FFMA` + `STG.E.128`），因此要求 `TN` 必须为 4 的倍数。

而自动调优脚本 `scripts/kernel_10_autotuner.sh` 面对 9 个参数共 $73,728$ 种笛卡尔积组合，在编译前执行了 10 条前置检查（与 `src/runner.cu` 的 `static_assert` 严格同步），归纳为三类硬件约束：
1. **三级几何整除守恒**（前 4 条）：`BN % WN == 0 && BM % WM == 0`、`(BN/WN)*(BM/WM) == NUM_WARPS`、`(WM*WN) % (32*TM*TN*WN_ITER) == 0`、`WM % WM_ITER == 0 && WN % WN_ITER == 0`。
2. **GMEM→SMEM 向量化无碎片加载**（第 5、6、9、10 条）：`(NUM_THREADS*4) % BK == 0`、`(NUM_THREADS*4) % BN == 0`、`(BM*BK) % (4*NUM_THREADS) == 0`、`(BN*BK) % (4*NUM_THREADS) == 0`，确保每次迭代都加载整行且总元素数能被单步吞吐量整除，无需在热循环内插入分支判断（避免 Warp Divergence）。
3. **消除块内量化效应**（第 7、8 条）：`BN % (16*TN) == 0` 与 `BM % (16*TM) == 0`，保证输出块维度与线程网格对齐。

---

## 5. 多尺寸矩阵性能鸿沟：波次量化、多内核分发与 Split-K

当我们把 Kernel 10 放到不同尺寸的方阵上与 cuBLAS 同台竞技（NVIDIA A100 实测）时，会看到一条极具启发性的分化曲线：

![Kernel 10 Warptiling 与 cuBLAS 在不同矩阵尺寸下的实测 GFLOP/s 对比（NVIDIA A100）](/assets/images/cublas_vs_kernel_10_sizes.png)

在 2048 和 4096 尺寸下，Kernel 10 几乎紧贴 cuBLAS；但在 128、256、512、1024 这些中小尺寸上，Kernel 10 出现了断崖式落后。根本原因不是单核效率低，而是 **Grid 规模过小引发的 SM 闲置与波次量化（Wave Quantization）**！

### 5.1 小矩阵 SM 利用率定量计算（以 A100 108 SMs 为例）

采用 Kernel 10 的固定大块配置（例如 A100 上的 `BM=64, BN=128` 或 A6000 上的 `BM=128, BN=128`）：

| 矩阵尺寸 $M=N=K$ | Grid 线程块数（按 `64×128`） | Grid 线程块数（按 `128×128`） | A100（108 SM）理论 SM 利用率（按 `64×128`） | 瓶颈本质 |
|---:|---:|---:|---:|---|
| 128 | $2 \times 1 = \mathbf{2}$ Blocks | $1 \times 1 = \mathbf{1}$ Block | **1.9%**（106 个 SM 彻底空转） | 严重饥饿 |
| 256 | $4 \times 2 = \mathbf{8}$ Blocks | $2 \times 2 = \mathbf{4}$ Blocks | **7.4%**（100 个 SM 彻底空转） | 严重饥饿 |
| 512 | $8 \times 4 = \mathbf{32}$ Blocks | $4 \times 4 = \mathbf{16}$ Blocks | **29.6%**（76 个 SM 彻底空转） | 严重饥饿 |
| 1024 | $16 \times 8 = \mathbf{128}$ Blocks | $8 \times 8 = \mathbf{64}$ Blocks | 1.19 波次（第 2 波仅 20 SM 工作！） | **波次尾效应（Tail Effect）** |
| 2048 | $32 \times 16 = \mathbf{512}$ Blocks | $16 \times 16 = \mathbf{256}$ Blocks | 4.74 波次（94.8% 满载） | 趋近饱和 |
| 4096 | $64 \times 32 = \mathbf{2048}$ Blocks | $32 \times 32 = \mathbf{1024}$ Blocks | 18.96 波次（99.8% 满载） | 完全饱和 |

### 5.2 解码 cuBLAS 的运行时策略：小分块、Sliced-K 与 Split-K

Nsight Systems 对 cuBLAS 的追踪表揭示了工业级数学库（包含数百个预编译内核，总体积 ~500 MB）如何逐一击破上述瓶颈：

| 矩阵尺寸 | cuBLAS 实际调用的内核 | 执行耗时 | 核心策略解读 |
|---:|---|---:|---|
| 128 | `ampere_sgemm_32x32_sliced1x4_nn` | 15.295 μs | **小 Tile（32×32）+ 块内 Sliced-K（1×4）**：Grid 扩至 16 Blocks，同时块内将 $K$ 切 4 份增加 Warp 并行度 |
| 256 | `ampere_sgemm_64x32_sliced1x4_nn` + `splitKreduce_kernel` | 12.416 + 6.912 μs | **小 Tile（64×32）+ 跨块 Split-K**：Grid 沿 $M,N$ 有 32 Blocks，再沿 $K$ 拆分给更多 SM，最后归约 |
| 512 | `ampere_sgemm_32x32_sliced1x4_nn` | 41.728 μs | **小 Tile（32×32）**：Grid 达 $16\times 16=256$ Blocks，直接喂饱 108 个 SM |
| 1024–4096 | `ampere_sgemm_128x64_nn` | 166 μs – 9.29 ms | **大 Tile（128×64）**：SM 已饱和，转而追求最高 GMEM/SMEM 算术强度 |

当输出维度 $M, N$ 较小（或者遇到瘦高/矮胖矩阵，如 LLM 推理中的 Decode 阶段 $M \ll K$）时，仅靠缩小 $B_M, B_N$ 仍不足以填满上百个 SM，因为缩得太小会急剧拉低算术强度。此时 **Split-K** 是最有效的并行化维度：

![Split-K 并行计算与归约机制：将 K 维度切分到多个 Threadblock 上并行累加，写出中间结果后再由 Reduce 内核汇总](/assets/images/split_k.png)

**Split-K 的数学本质与访存代价权衡**：
将归约维度 $K$ 均匀切分为 $S$ 份（`split_k_slices = S`），Grid 维度从 2D 扩展为 3D：

$$\text{GridDim} = \left(\left\lceil \frac{N}{B_N} \right\rceil,\; \left\lceil \frac{M}{B_M} \right\rceil,\; S\right)$$

- **收益**：总 Threadblock 数直接放大 $S$ 倍，将原本空转的 SM 全部动员起来并行计算不同 $K$ 区间的部分和；
- **代价**：这 $S$ 个线程块无法直接无锁写入同一份 $C$，必须把各自的部分和写入显存中的临时缓冲区（Workspace，大小 $S \cdot M \cdot N \cdot 4\;\text{B}$），随后再启动 `splitKreduce_kernel` 读出这 $S$ 份部分和并相加写回 $C$（额外增加约 $2 \cdot S \cdot M \cdot N \cdot 4\;\text{B}$ 的 GMEM 流量和一次内核启动开销，在 256×256 下约 `6.912 μs`）。
- **临界条件**：只要 $M \cdot N$ 足够小而 $K$ 足够大，释放闲置 SM 带来的计算加速远超那点额外的归约显存流量，总耗时便显著下降（例如在 256×256 下，$12.4 + 6.9 = 19.3\,\mu\text{s}$ 远快于只开 8 个 SM 的无 Split-K 实现）。

---

## 6. 负结果复盘：为什么 Threadblock Swizzling 在本内核中无效？

为了进一步提升 L2 缓存局部性，Simon 在 Kernel 10 中还尝试了经典的 **Threadblock Swizzling（CTA 坐标重排）**，但实测没有性能增益并最终回滚。我们可以用 L2 容量与工作集大小做一次定量复盘：

1. **Swizzling 的设计意图**：按默认行主序启动 Block 时，一个波次内同时在各 SM 上运行的 Block 会先横向铺满整行 $C$（复用同一条 $A$ 的行带，但扫描整个 $B$ 的所有列）。如果一个波次的 $B$ 切片装不下 L2，下一行 Block 执行时就得重新从 DRAM 读取 $B$。Swizzling 通过将连续发射的 Block 打包成 $G \times G$ 的近正方形簇（如 `GROUP_SIZE_M = 8`），使同时驻留的 SM 共享较窄的 $A$ 条带和较窄的 $B$ 条带，从而压低 L2 Miss。
2. **定量检验 RTX A6000（6 MB L2）在 4096×4096 下的工作集**：
   - 单个 Block 沿 $K$ 维度推进 `BK = 16` 时，所需的 $A$ 切片为 $128 \times 16 \times 4\;\text{B} = 8\;\text{KB}$，所需的 $B$ 切片为 $16 \times 128 \times 4\;\text{B} = 8\;\text{KB}$。
   - 整张矩阵 $B$ 在同一 `bkIdx` 切片下、跨越全部 $N = 4096$ 列的完整行带大小为：
     $$16 \times 4096 \times 4\;\text{B} = \mathbf{256\;\text{KB}}$$
   - 即使考虑 RTX A6000 上 84 个 SM（168 个常驻 Block）横跨 $\approx 5.25$ 个 Block 行（$5.25 \times 32$），它们在同一 `bkIdx` 处共同访问的 $A$ 与 $B$ 瞬时工作集总计只有：
     $$6 \times 8\;\text{KB} \;(\text{6 条 }A\text{ 切片}) + 256\;\text{KB} \;(\text{整条 }B\text{ 切片}) \approx \mathbf{304\;\text{KB}} \ll 6\;\text{MB (L2)}$$
   - 哪怕算上不同 SM 执行进度略微错位（跨越十几个 `bkIdx`），工作集也完全舒适地落在 6 MB L2（以及 A100 的 40 MB L2）之内！
3. **结论**：这就是为何 Profiler 显示当前内核的 **L2 命中率本身就已高达 ~80%**。在 L2 并未成为瓶颈的尺寸与硬件上，Swizzling 无法换来 DRAM 带宽节省，反而引入了额外的整数除法/取模坐标重映射开销，因此不升反降。通常只有在超大矩阵（如 $N \ge 16384$，单条 `BK` 切片的 $B$ 逼近或超出 L2 容量）或 L2 极小的架构上，Swizzling 才会兑现显著收益。

---

## 7. 承上启下：为什么将 `BK` 循环外置为双缓冲铺平道路？

观察 `wt::processFromSmem` 的循环嵌套顺序：最外层是 `dotIdx ∈ [0, BK)`，内层先一次性加载 `regM[WMITER*TM]` 与 `regN[WNITER*TN]`，再执行 `WMITER × WNITER × TM × TN` 的纯寄存器外积。

这种结构带来了两重架构红利：
1. **最大化指令级并行（ILP）**：在固定 `dotIdx` 内，所有 $128$ 次（A6000）`FFMA` 写入的是 `threadResults` 中互不重叠的 128 个独立寄存器，彼此之间**零 RAW/WAW 数据依赖**，编译器和 Warp Scheduler 可以自由乱序交错以打满 FP32 流水线。
2. **天然适配两级双缓冲（Double Buffering）流水线**：目前 Kernel 10 的主循环仍然是同步串行的：
   ```
   [loadFromGmem (等待 GMEM 300~500 cycles)] → __syncthreads() → [processFromSmem (FFMA 满载)] → __syncthreads()
   ```
   在 `loadFromGmem` 期间 FP32 单元完全闲置，在 `processFromSmem` 期间 LSU（加载存储单元）又完全闲置——这正是距离 cuBLAS 最后 **6.3%** 差距的核心来源！只要把 SMEM 扩为双份缓冲区（`As[2][...]`, `Bs[2][...]`），并在寄存器层也引入双缓冲（`regM[2][...]`, `regN[2][...]`），就能在计算第 `k` 块的同时异步预取第 `k+1` 块，实现计算与访存的完全重叠。

<div class="callout" markdown="1">
**本章核心收获与下一章预告**

- Kernel 10 通过 **Block → Warp → Thread** 三级分块与自动调优，将 SMEM→Register 算术强度从 `2.00` 推高至 `2.67 FLOP/Byte`，并以 `128` 线程/Block、`16.7%` 占用率实现 **零寄存器溢出 + 每 Warp 调度器 2 个高 ILP Warp**，在 RTX A6000 上达到 **`21.78 TFLOP/s`（93.7% cuBLAS）**。
- 面对多尺寸矩阵，单一分块必然受制于小矩阵 SM 闲置与波次量化；工业级库（cuBLAS / CUTLASS）必须结合 **小 Tile、Sliced-K 与 Split-K** 动态分发。
- 下一章（Kernel 11 & 12）我们将直面最后的 6.3% 鸿沟：深入剖析双缓冲软件流水线（Software Pipelining）、Ampere `cp.async` 异步拷贝、以及迈向 Tensor Core MMA 与 Hopper/Blackwell 时代的前沿 SGEMM 演进。
</div>
