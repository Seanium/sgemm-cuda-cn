Kernel 5（2D Blocktiling）是整条 CUDA SGEMM 优化路线中**性能跨越幅度最关键的分水岭**：在 RTX A6000（$4096^3$ FP32）上，算力从 Kernel 4 的 `8,474.7 GFLOP/s`（cuBLAS 的 `36.5%`）一举拉升至 **`15,971.7 GFLOP/s`（cuBLAS 的 `68.7%`）**。它并没有引入任何新奇的硬件指令，仅仅是通过**在寄存器层级引入二维外积（$8 \times 8$ Register Outer Product）**，将共享内存的访存压力硬生生压低了 $4.5\times$，首次让 FP32 FMA 流水线真正“吃饱”。

## 一、从 1D 条状分块到 2D 方形分块：结构跃迁全景

回顾 Kernel 4（1D Blocktiling），每个线程只沿 $M$ 维展开（$TM = 8, TN = 1$）：每次 `dotIdx` 步只需从 `Bs` 读 1 个元素并复用 8 次，但仍必须从 `As` 读满 8 个元素，且每个 `As` 元素**只参与 1 次 FMA**。换言之，Kernel 4 只消除了 `Bs` 一侧的重复读取，`As` 一侧的 SMEM 带宽依然是瓶颈（每完成 8 次 FMA 需要发起 $8 + 1 = 9$ 次 `LDS` 指令，计算访存比不足 $1:1$）。

Kernel 5 将线程级分块拓展至**二维平面**（$TM = 8, TN = 8$），并同步将 Block Tile 扩大到 $BM = BN = 128$：

| 对比维度（$4096^3$ FP32, A6000） | Kernel 3（SMEM Blocking） | Kernel 4（1D Blocktiling） | Kernel 5（2D Blocktiling） | 变化倍比（K5 vs K4） |
| :--- | :---: | :---: | :---: | :---: |
| Block Tile（$BM \times BN \times BK$） | $32 \times 32 \times 32$ | $64 \times 64 \times 8$ | **$128 \times 128 \times 8$** | 输出面积 **$4.0\times$** |
| Thread Tile（$TM \times TN$） | $1 \times 1$ | $8 \times 1$ | **$8 \times 8$（64 元素）** | 单线程产出 **$8.0\times$** |
| 线程数 / Block（Warp 数） | 1024（32 Warps） | 512（16 Warps） | **256（8 Warps）** | 线程数减半 |
| SMEM 占用 / Block | 8.0 KB | 4.0 KB | **8.0 KB**（`As` 4KB + `Bs` 4KB） | $2.0\times$ |
| GMEM 加载次数 / 输出元素 | $K / 16$ | $K / 32$ | **$K / 64$** | 带宽需求 **$0.5\times$** |
| SMEM 加载次数 / 输出元素 | $2K$ | $9K / 8 = 1.125K$ | **$K / 4 = 0.25K$** | SMEM 访存 **$4.5\times$ 缩减** |
| 算力访存指令比（FMA / `LDS`） | $0.50$ | $0.89$ | **$4.00$** | 计算密度 **$4.5\times$ 提升** |
| 单线程寄存器估算 | ~32 regs | ~40 regs | **~96–112 regs** | 显著上升（接近占用率拐点） |
| 实测吞吐 / cuBLAS 占比 | `2,980.3`（12.8%） | `8,474.7`（36.5%） | **`15,971.7`（68.7%）** | **+1.88× 实测加速** |

<div markdown="1" class="callout">
**核心硬件洞见：面积与周长定律（Surface-to-Volume Law）**

对于矩阵乘法，二维输出分块的**计算量正比于面积**（$TM \times TN$），而输入访存量**正比于半周长**（$TM + TN$）。在 Kernel 4 中，条状分块 $8 \times 1$ 的周长与面积几乎相等；进入 Kernel 5 后，方形分块 $8 \times 8$ 让 `regM[8]` 中的每个元素被复用 **8 次**、`regN[8]` 中的每个元素同样被复用 **8 次**，从而将 SMEM 到寄存器的算术强度从 $0.44\text{ FLOP/B}$ 一举推高到 **$2.00\text{ FLOP/B}$**。
</div>

---

## 二、多元素协作加载：GMEM → SMEM 访存拓扑剖析

在 Kernel 3 和 Kernel 4 中，每个 Block 的线程数恰好等于单个 SMEM 缓冲区（`As` 或 `Bs`）的元素总数，因此每个线程只需搬运 1 个 `As` 元素和 1 个 `Bs` 元素。但到了 Kernel 5，单个 Block 仅有 **256 个线程**，而 `As`（$128 \times 8$）和 `Bs`（$8 \times 128$）各有 **1,024 个 `float`**，因此必须引入跨步循环，让每个线程各搬运 $1024 / 256 = 4$ 个元素。

![Kernel 5 全局内存（GMEM）协作加载至共享内存（SMEM）示意图](/assets/images/kernel_5_GMEM_loading.png)

源码中的索引计算决定了每个 Warp 在全局内存中的合并访存（Coalescing）效率：

```cpp
// As 形状为 [BM=128, BK=8]：将 256 个线程排成 32 行 × 8 列
const uint innerRowA = threadIdx.x / BK;          // 0..31
const uint innerColA = threadIdx.x % BK;          // 0..7
const uint strideA   = numThreadsBlocktile / BK;  // 256 / 8 = 32 行/步

// Bs 形状为 [BK=8, BN=128]：将 256 个线程排成 2 行 × 128 列
const uint innerRowB = threadIdx.x / BN;          // 0..1
const uint innerColB = threadIdx.x % BN;          // 0..127
const uint strideB   = numThreadsBlocktile / BN;  // 256 / 128 = 2 行/步
```

从硬件内存事务（L1 128B Cache Line / L2 32B Sector）视角逐一检验这两个循环：

1. **搬运 `Bs`（满分 100% 合并）**：
   一个 Warp 的 32 个连续线程拥有相同的 `innerRowB`，且 `innerColB` 覆盖同一行内连续 32 个 `float`（$32 \times 4\text{ B} = 128\text{ B}$）。在行主序存储的矩阵 $B$ 中，这精确对应 **1 条完整的 128B L1 缓存行**（即 L2 的 4 个连续 32B Sector），无任何字节浪费。4 次迭代依次覆盖行 `[0..1] → [2..3] → [4..5] → [6..7]`。
2. **搬运 `As`（Sector 级 100% 有效，跨 4 行）**：
   由于 $BK = 8$，一个 Warp 的 32 个线程被折叠成 **4 行 × 8 列**（每 8 个连续线程读同一行的 8 个连续 `float` = $32\text{ B}$）。
   - 在 L2 粒度（32B Sector）下，每组 8 线程刚好对齐并完整消费 **1 个 32B Sector**，整个 Warp 触发 4 个离散行上的 4 个 Sector（共 $128\text{ B}$），有效数据利用率仍为 **100%**；
   - 但在 L1 粒度（128B Cache Line）下，由于不同行间隔 $K \times 4\text{ B} = 16\text{ KB}$，单个 Warp 的一次 `LDG.E` 需要拆分为 4 次跨行地址事务（4 个不同的 Cache Line Tag），这解释了为何源码注释强调“**必须优先铺满列宽再跨行迭代**”——若反过来按列跨步，相邻线程的访问地址将相隔 $K$ 个 `float`，直接退化为 32 次离散事务！

{% details 自测推导：为什么 strideA = numThreads / BK 且要求整除？ %}
在 Kernel 5 中，没有对 `loadOffset + innerRowA < BM` 做额外的越界 `if` 判断（因为分支发散和标量边界检查会破坏编译器的循环展开与指令调度）。这就隐含了两个编译期整除约束：

1. `numThreadsBlocktile` 必须能被 `BK` 整除（$256 \bmod 8 = 0$），否则最后一排线程会出现参差不齐的行尾，导致 `As` 填充遗漏或越界；同理必须能被 `BN` 整除（$256 \bmod 128 = 0$）。
2. `BM` 必须能被 `strideA` 整除（$128 \bmod 32 = 0$），`BK` 必须能被 `strideB` 整除（$8 \bmod 2 = 0$）。

这也是为何 `runner.cu` 在 $M < 128$ 或 $N < 128$ 时，临时切换到 $BM = BN = 64$（此时 `numThreads = 64`，需注意 $64 / 128 = 0$ 若 $BN$ 不缩小会导致死循环；缩小到 $BN = 64$ 后 `strideB = 64 / 64 = 1`，依然精确整除）。
{% enddetails %}

---

## 三、三维计算循环与 8×8 寄存器外积（Register Outer Product）

共享内存填充并执行第一个 `__syncthreads()` 之后，计算核心进入三层嵌套循环：`dotIdx`（外层，范围 `0..BK-1`）包裹 `resIdxM`（`0..TM-1`）与 `resIdxN`（`0..TN-1`）。

![Kernel 5 二维分块（2D Blocktiling）外层分块循环与内层三维计算循环示意图](/assets/images/kernel_5_2D_blocktiling.png)

如果把 `dotIdx` 放在最内层（直觉上的点积写法），每算一个 `threadResults[m][n]` 都需要重读一次 `As` 和 `Bs`；而将 `dotIdx` 提到外层，就等价于把矩阵乘法 $C_{8\times 8} += A_{8\times 8} B_{8\times 8}$ 改写为 **8 个秩-1 外积（Rank-1 Outer Product）之和**：

$$
C_{\text{tile}} \mathrel{+}= \sum_{k=0}^{BK-1} \underbrace{\mathbf{a}_{:,k}}_{\text{regM[8]}} \otimes \underbrace{\mathbf{b}_{k,:}}_{\text{regN[8]}}
$$

下图直观刻画了随 `dotIdx` 递增，单个线程如何在每个时间步从 `As` 取出一条竖列存入 `regM`、从 `Bs` 取出一条横行存入 `regN`，再完全在**片上寄存器文件（Register File）**内完成所有乘加：

![Kernel 5 寄存器分块（Register Blocking）：沿 dotIdx 时间轴的 SMEM 到寄存器外积加载轨迹（示意图中缩小了维度，实际内核中 BK=TM=TN=8）](/assets/images/kernel_5_reg_blocking.png)

这一结构在微架构层面同时释放了两项红利：

1. **SMEM 访问量断崖式下跌**：
   每个 `dotIdx` 步只需执行 $8 + 8 = 16$ 次共享内存读取（`LDS`），却能驱动 $8 \times 8 = 64$ 条 FP32 融合乘加指令（`FFMA`）。平均每读 1 个 `float` 就执行 **4 条 `FFMA`**（即 8 次浮点运算）。
2. **极高的指令级并行度（ILP）隐藏 FMA 流水线延迟**：
   在 Ampere（GA102）架构中，单条 FP32 `FFMA` 指令的流水线延迟约为 **4 个时钟周期**。如果在同一个累加器上连续累加（如朴素点积），下一条 `FFMA` 必须等待上一条写回寄存器（RAW 数据依赖），迫使硬件依赖更多活跃 Warp 来切换掩盖延迟。而在 Kernel 5 的外积双层循环中，64 条 `FFMA` 依次写入 **64 个彼此完全独立的寄存器** `threadResults[0..63]`，彻底消除了相邻 `FFMA` 之间的 RAW 依赖！单个 Warp 自身就能向 FMA 单元连续背靠背（back-to-back）发射指令，大幅降低了对高 Occupancy（高活跃 Warp 数）的依赖。

<div markdown="1" class="callout">
**为何外层循环必须有两个 `__syncthreads()`？**

- **第一个 `__syncthreads()`（GMEM→SMEM 之后）**：防止 **RAW（写后读）竞争**——保证快速 Warp 不会读到慢速 Warp 尚未写入的 `As`/`Bs` 脏数据。
- **第二个 `__syncthreads()`（`dotIdx` 算完之后）**：防止 **WAR（读后写）竞争**——保证率先算完本轮 `dotIdx` 的 Warp 不会提前冲进下一轮 `bkIdx` 并覆写 `As`/`Bs`，导致尚未算完的慢速 Warp 读到下一轮的错位数据。
</div>

---

## 四、算术强度严格推导、寄存器预算与 GA102 占用率边界

下面可以通过交互实验室实时调节 $BM=BN$、$BK$ 与 $TM=TN$，观察 GMEM/SMEM 算术强度、单线程寄存器占用与共享内存消耗之间的此消彼长：

<div data-widget="sgemm-tiling-ai"></div>

### 1. 两级存储的算术强度（Arithmetic Intensity）推导

设每个 Block 计算 $BM \times BN$ 个输出元素，每次外层循环推进 $BK$ 步：

- **GMEM 层级算术强度**：
  每次 `bkIdx` 迭代，整个 Block 从全局内存共读取 $(BM \cdot BK + BK \cdot BN)$ 个 `float`（每个 4 字节），并完成 $BM \cdot BN \cdot BK$ 次 FMA（每次 2 FLOPs）：

$$
\text{AI}_{\text{GMEM}} = \frac{2 \cdot BM \cdot BN \cdot BK}{4 \cdot (BM \cdot BK + BK \cdot BN)} = \frac{BM \cdot BN}{2(BM + BN)} \quad [\text{FLOP/Byte}]
$$

  可见 $\text{AI}_{\text{GMEM}}$ 与 $BK$ 无关，仅由 $BM, BN$ 决定！当 $BM = BN = 128$ 时：

$$
\text{AI}_{\text{GMEM}} = \frac{128 \times 128}{2 \times 256} = 32.0\text{ FLOP/Byte}
$$

  对比 Kernel 4（$BM=BN=64$，$\text{AI}_{\text{GMEM}} = 16.0\text{ FLOP/B}$）直接翻倍。RTX A6000 显存带宽为 $768\text{ GB/s}$、FP32 实测峰值约 $30.9\text{ TFLOP/s}$（拐点约 $40.2\text{ FLOP/B}$）；考虑到相邻 Block 在 L2 Cache（6 MB）中对相同行/列切片的二次命中，**GMEM 带宽在 Kernel 5 中已不再是主要瓶颈**。

- **SMEM 层级算术强度与“方形最优定理”**：
  在每个 `dotIdx` 步，单线程从共享内存读取 $(TM + TN)$ 个 `float`（$4(TM+TN)$ 字节），执行 $TM \cdot TN$ 次 FMA（$2 \cdot TM \cdot TN$ FLOPs）：

$$
\text{AI}_{\text{SMEM}} = \frac{2 \cdot TM \cdot TN}{4(TM + TN)} = \frac{TM \cdot TN}{2(TM + TN)} \quad [\text{FLOP/Byte}]
$$

  如果固定单线程寄存器累加器总数 $P = TM \cdot TN = 64$，由均值不等式 $TM + TN \ge 2\sqrt{TM \cdot TN} = 16$，**当且仅当 $TM = TN = 8$（正方形分块）时分母最小、算术强度达到全局极大值**：
  - $64 \times 1$ 条状分块：$\text{AI}_{\text{SMEM}} = \frac{64}{130} \approx 0.49\text{ FLOP/B}$（每条 `LDS` 仅换来 $0.98$ 次 FMA）；
  - $16 \times 4$ 矩形分块：$\text{AI}_{\text{SMEM}} = \frac{64}{40} = 1.60\text{ FLOP/B}$（每条 `LDS` 换来 $3.20$ 次 FMA）；
  - **$8 \times 8$ 方形分块**：$\text{AI}_{\text{SMEM}} = \frac{64}{32} = \mathbf{2.00\text{ FLOP/B}}$（每条 `LDS` 换来 **$4.00$ 次 FMA**）。

### 2. RTX A6000（GA102, CC 8.6）寄存器账单与 Occupancy 计算

既然 $TM, TN$ 越大越好，为什么不能无限放大到 $16 \times 16$？答案受限于 SM 上的 **65,536 个 32-bit 物理寄存器**以及**单线程 255 寄存器的架构硬上限**。

逐项核对 Kernel 5（$BM=BN=128, BK=8, TM=TN=8$）在 GA102 上的硬件资源占用：

1. **单线程寄存器需求**：
   - `threadResults[64]`：64 个 FP32 寄存器；
   - `regM[8]` + `regN[8]`：16 个 FP32 寄存器（编译器调度流水时可能再多占若干双缓冲临时寄存器）；
   - 全局内存 64-bit 指针（`A`, `B`, `C` 共占 6 寄存器）+ 循环计数、步长与地址偏移：约 16–32 个寄存器；
   - **合计约 96–112 寄存器/线程**（按 GA102 的 Warp 寄存器分配粒度向上对齐后，实际按 **128 寄存器/线程**计入 Block 分配槽位）。
2. **GA102 单 SM 驻留 Block 数上界（三项约束取最小值）**：
   - **线程上限**：GA102 每 SM 最多 1,536 线程（48 Warps）$\implies \lfloor 1536 / 256 \rfloor = 6\text{ Blocks/SM}$；
   - **共享内存上限**：GA102 每 SM 最高可配置 100 KB SMEM $\implies \lfloor 100 / 8 \rfloor = 12\text{ Blocks/SM}$；
   - **寄存器文件上限**：GA102 每 SM 共 65,536 个寄存器；单 Block 消耗 $256 \times 128 = 32,768$ 个寄存器 $\implies \lfloor 65536 / 32768 \rfloor = \mathbf{2\text{ Blocks/SM}}$！

因此，Kernel 5 的理论占用率（Occupancy）由**寄存器文件唯一决定**：

$$
\text{Active Warps / SM} = 2 \text{ Blocks} \times 8 \text{ Warps/Block} = 16 \text{ Warps/SM} \implies \text{Occupancy} = \frac{16}{48} = 33.3\%
$$

这正是源码第 13 行写下 `__launch_bounds__((BM * BN) / (TM * TN), 1)` 的深意：如果不加限制或强行要求每 SM 驻留 4 个 Block（要求单线程 $\le 64$ 寄存器），NVCC 就不得不把 `threadResults[64]` 中的一半以上**溢出（Spill）到 Local Memory**（产生海量 `STL`/`LDL` 访存指令，性能暴跌）。而通过允许 `minBlocksPerMultiprocessor = 1`，我们用较低的 33.3% 占用率换取了 **0 寄存器溢出** + **64 路独立 FMA 的极高 ILP**——这印证了 CUDA 性能工程中的经典规律：**在算力密集型内核中，高寄存器复用与高 ILP 远比单纯堆高 Occupancy 更有效**。

{% details 自测推导：如果强行把 Thread Tile 扩大到 TM = TN = 16 会发生什么？ %}
若取 $TM = TN = 16$，单线程仅结果累加器 `threadResults[256]` 就需要 **256 个 FP32 寄存器**，加上 `regM[16]`、`regN[16]` 与控制变量至少需要 **300+ 个寄存器**。

但 NVIDIA GPU（包括 Ampere/Hopper/Blackwell）的 ISA 指令编码限制了**单个线程最多只能寻址 255 个 32-bit 寄存器**！无论 `__launch_bounds__` 如何设置，超出的部分都会被强制溢出（Spill）到片外/L1 支持的 Local Memory 中，在内层每一步 `dotIdx` 里引发数百条 `LDL`/`STL` 指令，算术强度优势会瞬间化为乌有。
{% enddetails %}

---

## 五、为何停在 68.7% cuBLAS？透视残留的内存流水线瓶颈

尽管算术强度已经大幅跃升，Kernel 5 距离 cuBLAS（`23,249.6 GFLOP/s`）仍有约 31% 的差距。Nsight Compute 的 Warp Stall 分析揭示，此时性能主要受制于**内存流水线拥塞（Memory Pipeline Congestion / MIO Throttle）**，背后藏着两个具体的微架构痛点：

### 1. 标量 32-bit 访存指令淹没 MIO 发射队列，且 `As` 排布阻断了向量化

在 Kernel 5 中，无论是 GMEM→SMEM 还是 SMEM→寄存器，发出的全都是 **32-bit 标量加载指令**（`LDG.E` 与 `LDS`）：
- 每轮外层 `bkIdx` 迭代，每个线程要发射 8 条标量 `LDG.E`、8 条标量 `STS`；
- 每个 `dotIdx` 步，每个线程要发射 16 条标量 `LDS`（共 $8 \times 16 = 128$ 条 `LDS` / 轮）。

Ampere SM 中每个 Sub-partition 的 LSU/MIO 指令队列吞吐远低于 FP32 FMA 发射速率，大量窄宽度（32-bit）访存指令不断塞满 MIO 队列，造成 `Stall MIO Throttle`。更棘手的是，即便编译器想把 `regM` 的 4 次连续加载自动合并为一条 128-bit 的 `LDS.128` 指令，它也**无能为力**：

```cpp
// regM[i] 沿 i 递增时，地址跨度为 BK = 8 个 float（32 字节），完全不连续！
regM[i] = As[(threadRow * TM + i) * BK + dotIdx];
```

因为 `As` 是按行主序 `[BM][BK]` 存放在共享内存中的，固定 `dotIdx` 沿 `i = 0..7` 读取属于**跨行（列方向）访存**，地址间隔 32 字节，从物理上彻底堵死了 `LDS.128` 向量化加载的可能。

### 2. 隐藏在 2D 映射中的 Shared Memory Bank Conflict（为 K7/K8 埋下伏笔）

Shared Memory 由 **32 个宽度为 4 字节（1 个 `float`）的独立 Bank** 交错组成，地址为 `idx` 的 `float` 落在 `Bank = idx % 32`。我们来用精确的取模运算检查 Kernel 5 同一 Warp 内（32 个线程，`threadCol = tid % 16`，`threadRow = tid / 16`）读取 `As` 和 `Bs` 时的 Bank 冲突：

- **读 `As`（2-way Bank Conflict）**：
  同一 Warp 中，前 16 线程（`lane 0..15`）具有相同行号 `r0`，全部读取同一地址 $a_0 = (8r_0 + i)\cdot 8 + \text{dotIdx}$，触发硬件广播（Broadcast，无冲突）；后 16 线程（`lane 16..31`）行号为 `r0 + 1`，全部读取同一地址 $a_1 = (8(r_0+1) + i)\cdot 8 + \text{dotIdx}$。两者的地址差为：

$$
a_1 - a_0 = 8 \times 8 = 64 \equiv 0 \pmod{32}
$$

  $a_0$ 与 $a_1$ 落在**同一个 Bank 的不同字地址**，因此每次 `regM[i]` 读取都会触发一次 **2-way Bank Conflict**！

- **读 `Bs`（4-way Bank Conflict）**：
  同一 Warp 内，`lane t` 与 `lane t+16` 具有相同的 `threadCol`，二者读取完全相同的 `Bs` 地址（硬件广播）。但观察 `threadCol = 0..15` 读取 `Bs[dotIdx * 128 + threadCol * 8 + i]` 时的 Bank 号：

$$
\text{Bank}(\text{threadCol}) = (\text{base} + 8 \cdot \text{threadCol}) \bmod 32
$$

  由于 $\gcd(8, 32) = 8$，这 16 个不同地址全部撞向仅有的 **4 个 Bank**（`base+0, base+8, base+16, base+24`）：例如 `threadCol = 0, 4, 8, 12` 四个不同地址同时争抢同一个 Bank，造成严重的 **4-way Bank Conflict**，令单条 `LDS` 必须被硬件重放（Replay）4 次！

<div markdown="1" class="callout">
**通向 Kernel 6 的两把手术刀**

为了彻底释放被内存发射队列卡住的算力，下一章（Kernel 6）将精准解决上述瓶颈中的第一项：
1. **在 GMEM → SMEM 写入 `As` 时顺手完成转置（存为 `[BK][BM]` 布局）**，使内层 `regM[i]` 沿 `i` 方向变成绝对连续地址，解锁 **`LDS.128`**（单指令连读 4 个 `float`）；
2. **使用 `float4`（128-bit）显式向量化全局内存加载与写回**，生成 **`LDG.E.128`** 指令，将 GMEM 与 SMEM 的指令发射条数直接砍至 **$1/4$**，把性能推向 `18,237.3 GFLOP/s`（`78.4%` cuBLAS）！至于上述 Bank Conflict 消除究竟收益几何，我们将在 Kernel 7 & 8 中用实测数据揭晓出人意料的真相。
</div>
