在 Kernel 1–6 中，每一次性能跃迁都来自引入新的硬件级优化机制；而 Kernel 9 揭示了 GPU 高性能算子开发的另一条核心规律：**同一套微架构代码骨架，在不同分块几何尺寸下，会在 L1/L2 合并效率、SM 占用率（Occupancy）、寄存器溢出（Register Spilling）与同步开销之间呈现高度非线性的权衡曲线**。通过将分块参数全面模板化并自动化搜索，Kernel 9 在未改动核心算法思路的前提下，将 RTX A6000 的 FP32 SGEMM 性能从 **18.24 TFLOP/s（78.4% cuBLAS）** 推升至 **19.72 TFLOP/s（84.8% cuBLAS）**。

## 1. 架构重构：为何必须把线程数与分块尺寸解耦？

在 Kernel 5 和 Kernel 6 中，每个 Thread Block 的线程总数由分块参数硬性决定：

$$
N_{\text{threads}}^{\text{K6}} = \frac{BM \times BN}{TM \times TN}
$$

当参数固定在 `BM=BN=128, TM=TN=8` 时，该公式恰好给出 $(128 \times 128) / (8 \times 8) = 256$ 个线程（8 个 Warp）。但一旦打开模板搜索空间，这种强耦合会立刻触发两类硬件失效边界：

| 参数场景 | K6 耦合线程数 $\frac{BM \cdot BN}{TM \cdot TN}$ | 触发的硬件失效问题 |
| :--- | :---: | :--- |
| `BM=BN=256, TM=TN=4` | **4,096 线程** | 超过 CUDA 单 Block 最大 **1,024 线程** 硬件上限，Kernel 启动直接报错 `cudaErrorInvalidConfiguration` |
| `BM=BN=128, TM=TN=4` | **1,024 线程** | 单 SM 在 GA102 上限为 1,536 线程，导致仅能驻留 1 个 Block/SM，且单线程可用寄存器上限被硬压至 $65536 / 1024 = 64$ 个 |
| `BM=BN=64, TM=TN=8` | **64 线程（2 Warps）** | GA102 每个 SM 有 **4 个 Warp Scheduler**，单个 Block 仅 2 个 Warp 会导致一半发射槽空转 |

### K9 的解耦方案：固定 `K9_NUM_THREADS = 256` + 子块迭代（`WMITER × WNITER`）

Kernel 9 在 `9_kernel_autotuned.cuh` 中将每个 Block 的线程数固定为 `K9_NUM_THREADS = 256`（8 个 Warp），并将其组织为一个恒定的 **$16 \times 16$ 二维线程阵列**：

```cpp
constexpr int WM = TM * 16;          // 单轮子块覆盖的行数
constexpr int WN = TN * 16;          // 单轮子块覆盖的列数
constexpr int WMITER = CEIL_DIV(BM, WM); // 行方向需要迭代的子块轮数
constexpr int WNITER = CEIL_DIV(BN, WN); // 列方向需要迭代的子块轮数

const int threadCol = threadIdx.x % (WN / TN); // 恒等于 threadIdx.x % 16
const int threadRow = threadIdx.x / (WN / TN); // 恒等于 threadIdx.x / 16
```

<div class="callout" markdown="1">
<strong>关键源码辨析：K9 中的 <code>WM / WN</code> 并非真正的 Warp Tiling</strong>

虽然上游源码注释把 `WM`、`WN` 称作 “size of warptile”，但请仔细核对几何映射：`WM × WN = (16 · TM) × (16 · TN)` 是由 **全部 256 个线程（8 个 Warp）** 协同计算的一个 Block 子块（Sub-Block Pass），而不是单个 32 线程 Warp 的私有分块。由于 `threadCol = threadIdx.x % 16`，每个 32 线程 Warp 横跨了 2 整行 × 16 列线程（覆盖宽度为整个 `WN`）。真正将 32 线程 Warp 映射为紧凑二维局部块以压缩 SMEM 读取与指令发射压力的 **Warptiling** 将在下一章 Kernel 10 中实现。
</div>

### K6 与 K9 结构对比

| 维度 | Kernel 6（固定向量化） | Kernel 9（参数化自动调优） |
| :--- | :--- | :--- |
| **每 Block 线程数** | 耦合公式 $(BM \cdot BN) / (TM \cdot TN)$ | 解耦固定 `K9_NUM_THREADS = 256`（8 Warps） |
| **编译器寄存器提示** | 无 `__launch_bounds__` | `__launch_bounds__(K9_NUM_THREADS)` |
| **GMEM → SMEM 搬运** | 默认单次加载（`BM*BK == 4*threads`） | 基于 `rowStrideA` / `rowStrideB` 的多轮 `float4` 循环 |
| **输出累加阵列尺寸** | `threadResults[TM * TN]` | `threadResults[WMITER * WNITER * TM * TN]` |
| **RTX A6000 最优配置** | `BM=BN=128, BK=8, TM=TN=8` | `BM=BN=128, BK=16, TM=TN=8` |
| **RTX A6000 实测性能** | 18,237.3 GFLOP/s（78.4% cuBLAS） | **19,721.0 GFLOP/s（84.8% cuBLAS，+8.1%）** |

## 2. 六维参数搜索空间与 6 条剪枝约束推导

`scripts/kernel_9_autotuner.sh` 定义的 6 维搜索网格为：

- `BM ∈ {64, 128, 256}`、`BN ∈ {64, 128, 256}`：决定从 GMEM 缓存到 SMEM 的输出块面积，直接控制 **GMEM 算术强度**。
- `BK ∈ {8, 16, 32, 64}`：决定沿归约维 $K$ 每次搬运的面板厚度，影响 SMEM 容量、`LDG.E.128` 行合并粒度以及 `__syncthreads()` 同步频次。
- `TM ∈ {4, 8, 16, 32}`、`TN ∈ {4, 8, 16, 32}`：决定单次外积子块在寄存器中的暂存向量宽度 `regM[TM]` 与 `regN[TN]`。
- `K9_NUM_THREADS ∈ {256}`：固定 Block 并发度为 8 个 Warp。

原始笛卡尔积共有 $3 \times 3 \times 4 \times 4 \times 4 \times 1 = 576$ 种组合。但内核代码为了**零分支（无边界 `if` 判断）+ 100% 128-bit `float4` 向量化搬运**，在 `runner.cu`（`static_assert`）与 `kernel_9_autotuner.sh` 中施加了 **6 条数学前置约束**：

| 约束编号 | 约束表达式 | 类别 | 硬件与代码根因 |
| :---: | :--- | :---: | :--- |
| ① | $(N_T \times 4) \bmod BK = 0$ | `VECTORIZE` | `rowStrideA = (N_T * 4) / BK` 必须为整数，保证 `As` 加载循环每轮搬运完整整数行，不在行中截断 |
| ② | $(N_T \times 4) \bmod BN = 0$ | `VECTORIZE` | `rowStrideB = (N_T * 4) / BN` 必须为整数，保证 `Bs` 加载循环每轮搬运完整整数行 |
| ③ | $BN \bmod (16 \cdot TN) = 0$ | `QUANTIZATION` | 保证 `WNITER = BN / WN` 无余数，避免末轮子块越界写 `C` 或浪费线程 |
| ④ | $BM \bmod (16 \cdot TM) = 0$ | `QUANTIZATION` | 保证 `WMITER = BM / WM` 无余数，避免行方向尾部量化空转 |
| ⑤ | $(BM \cdot BK) \bmod (4 \cdot N_T) = 0$ | `VECTORIZE` | 保证 `BM` 是 `rowStrideA` 的整数倍；若 $BM \cdot BK < 1024$（如 `BM=64, BK=8`），循环条件 `offset + rowStrideA <= BM` 甚至一次都不执行！ |
| ⑥ | $(BN \cdot BK) \bmod (4 \cdot N_T) = 0$ | `VECTORIZE` | 对称要求 `BN * BK` 是单轮 256 线程 `float4` 总搬运量（1,024 floats）的整数倍 |

{% details 自测推导：手算 576 → 133 组有效配置的精确剪枝过程 %}
已知 $N_T = 256$，故 $4 \cdot N_T = 1024$：

1. **检查约束 ① 与 ②**：由于 $BK \in \{8, 16, 32, 64\}$ 与 $BN \in \{64, 128, 256\}$ 全部是 $1024$ 的约数，约束 ①、② 对当前网格 100% 满足。
2. **检查约束 ③（`BN % (16 * TN) == 0`）**：
   - `BN = 64`：$16 \cdot TN \mid 64 \implies TN \in \{4\}$（1 种）
   - `BN = 128`：$16 \cdot TN \mid 128 \implies TN \in \{4, 8\}$（2 种）
   - `BN = 256`：$16 \cdot TN \mid 256 \implies TN \in \{4, 8, 16\}$（3 种）
   - 注意 `TN = 32` 对应 $16 \times 32 = 512 > 256$，在全部配置中被淘汰。合法 `(BN, TN)` 对共计 $1 + 2 + 3 = 6$ 组。
3. **检查约束 ④（`BM % (16 * TM) == 0`）**：完全对称，合法 `(BM, TM)` 对同样为 $6$ 组。因此合法的 `(BM, TM, BN, TN)` 组合共有 $6 \times 6 = 36$ 组。
4. **检查约束 ⑤、⑥（`BM * BK % 1024 == 0` 且 `BN * BK % 1024 == 0`）**：
   - 当 `BK = 8` 时，要求 $BM \ge 128$ 且 $BN \ge 128$（因为 $64 \times 8 = 512 < 1024$）。淘汰 `BM = 64` 后，合法 `(BM, TM)` 剩 $2 + 3 = 5$ 组；对称地合法 `(BN, TN)` 剩 $5$ 组，合计 $5 \times 5 = 25$ 组。
   - 当 `BK ∈ {16, 32, 64}`（3 种取值）时，$64 \times 16 = 1024$ 已满足整除，全部 $36$ 组 `(BM, TM, BN, TN)` 均通过，合计 $3 \times 36 = 108$ 组。
5. **总计**：最终通过 6 条脚本过滤、真正进入 `make` 编译并执行 Benchmark 的有效配置数为：
   $$25 + 108 = \mathbf{133\text{ 组}}$$
   （作者在博客中提到的“约 400 组”，是早期脚本同时扫描多种 `NUM_THREADS` 候选值时的规模。）
{% enddetails %}

使用下面的交互实验室，你可以手动拨动 `BM=BN`、`BK` 与 `TM=TN`，实时观察 GMEM 算术强度、SMEM 算术强度、每线程寄存器压力与 SMEM 占用如何随参数同步联动：

<div data-widget="sgemm-tiling-ai"></div>

## 3. `__launch_bounds__`、寄存器溢出悬崖与 SMEM 硬上限

通过上述 6 条语法约束的 133 组配置，并不意味着它们都能在物理 GPU 上高速运行——大量配置会撞上 **寄存器文件（Register File）容量悬崖** 或 **48 KB 静态共享内存硬上限**。

### 3.1 累加器寄存器的隐藏守恒律

观察 `9_kernel_autotuned.cuh` 中的线程私有寄存器数组声明：

```cpp
float threadResults[WMITER * WNITER * TM * TN] = {0.0};
float regM[TM] = {0.0};
float regN[TN] = {0.0};
```

由于 $WMITER \cdot TM = \frac{BM}{16}$ 且 $WNITER \cdot TN = \frac{BN}{16}$，代入后立即得到一个非常反直觉的恒等式：

$$
N_{\text{acc}} = WMITER \cdot WNITER \cdot TM \cdot TN = \frac{BM \times BN}{16 \times 16} = \frac{BM \times BN}{256}
$$

**也就是说，只要 `K9_NUM_THREADS = 256` 固定，每个线程必须持有的累加器寄存器数量完全由 `BM × BN` 唯一决定，与如何拆分 `TM`/`TN` 无关！** 调小 `TM` 与 `TN` 只能略微减少暂存数组 `regM[TM]` + `regN[TN]` 的寄存器开销，同时还会增加 `WMITER × WNITER` 循环次数并导致 SMEM 重复读取。

每线程总 32-bit 寄存器需求的估算模型为：

$$
N_{\text{reg}} \approx \underbrace{\frac{BM \cdot BN}{256}}_{\text{threadResults}} + \underbrace{(TM + TN)}_{\text{regM + regN}} + \underbrace{N_{\text{misc}}}_{\text{地址指针 / float4 临时量 / 循环计数器，约 } 20\text{–}32}
$$

### 3.2 Ampere 寄存器悬崖与 `__launch_bounds__(256)` 的底层作用

在 Ampere 架构（GA102 RTX A6000 / GA100 A100）上，每个 SM 的寄存器资源遵循两条铁律：
1. **单 SM 寄存器总量**：65,536 个 32-bit 寄存器（按 4 个 Sub-partition 均分，每个 Warp Scheduler 管理 16,384 个寄存器，分配粒度为 256 regs/Warp）。
2. **单线程硬件天花板**：**255 个 32-bit 寄存器**（硬件指令编码上限，任何线程绝对无法超过 255）。

结合单 Block 256 线程（8 Warps），下表精确量化了不同 `(BM, BN)` 档位下的 **Occupancy 悬崖** 与 **Register Spilling 悬崖**：

| Block Tile `(BM × BN)` | 累加器 $N_{\text{acc}}$ | 估算总寄存器 $N_{\text{reg}}$ | GA102 活跃 Block / SM | GA102 理论占用率（上限 1536 线程） | 寄存器溢出（Spilling）风险 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **`64 × 64`** (`TM=TN=4`) | 16 | ~44–56 | **4–5 Blocks**（1024–1280 线程） | **66.7%–83.3%** | 零溢出；A100 上可达 50%–62.5% 占用率 |
| **`128 × 128`** (`TM=TN=8`) | 64 | ~108–126 | **2 Blocks**（512 线程 = 16 Warps） | **33.3%** | 安全处于 128 regs/thread 阈值内，每 Scheduler 驻留 4 个 Warp |
| **`128 × 128`**（越过 128 阈值） | 64 | > 128（如 130） | **骤降至 1 Block**（256 线程） | **16.7%（腰斩！）** | **Occupancy 悬崖**：多用 2 个寄存器导致活跃 Warp 直接减半 |
| **`256 × 128`** | 128 | ~172–192 | **1 Block**（256 线程） | **16.7%** | 极易触碰指令级延迟隐藏不足 |
| **`256 × 256`** | **256** | **> 288 >> 255** | 1 Block（严重退化） | 16.7%（无效占用） | **灾难性 Register Spilling**：编译器被迫生成大量 `STL` / `LDL` 指令将累加器溢出到 Local Memory（经由 L1/L2/GMEM），吞吐暴跌数倍，触发 `timeout -v 4` 被强杀！ |

**那么 `__launch_bounds__(K9_NUM_THREADS)` 在其中扮演什么角色？**

CUDA 的 `__launch_bounds__(maxThreadsPerBlock, minBlocksPerMultiprocessor)` 允许只传第一参数（Kernel 9 写法：`__launch_bounds__(256)`）：
- **显式告知 `ptxas` 最大块尺寸为 256**：若不标注，编译器必须兼容调用方以最大 1024 线程/Block 启动的可能性，在部分情况下会对寄存器使用采取偏保守策略；标注 `256` 后，编译器确知 $65536 / 256 = 256$（大于硬件单线程上限 255），从而放开寄存器分配优化空间（如激进循环展开与指令重排）而不必过早溢出到 Local Memory。
- **未指定第二参数 `minBlocksPerMultiprocessor` 的权衡**：当省略第二参数时，默认约束为至少 1 个 Block/SM。如果你想强迫 `ptxas` 把寄存器死死压在 $\le 128$ 个以内以保证 **2 Blocks/SM**（防止出现 130 寄存器导致占用率腰斩的惨剧），则必须写成两参数形式 `__launch_bounds__(256, 2)`——但强压寄存器上限本身也有反噬风险：若活跃变量确实需要 132 个寄存器，硬压到 128 会逼迫编译器插入 `STL`/`LDL` 溢出指令，反而比 1 Block/SM 更慢。这正是 autotuning 需要实测验证的原因。

### 3.3 48 KB 静态共享内存悬崖

除了寄存器，静态声明的共享内存数组：

```cpp
__shared__ float As[BM * BK];
__shared__ float Bs[BK * BN];
```

占用字节数为：

$$
S_{\text{SMEM}} = (BM + BN) \times BK \times 4\text{ Bytes}
$$

在未调用 `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)` 申请动态扩展共享内存的情况下，CUDA 对单个 Block 的**静态共享内存硬上限为 48 KB（49,152 Bytes）**：

- `BM=BN=128, BK=16`：$(128 + 128) \times 16 \times 4 = \mathbf{16\text{ KB}}$（2 Blocks/SM 共 32 KB $\ll$ GA102 的 100 KB/SM 上限，毫无压力）。
- `BM=BN=128, BK=32`：$(128 + 128) \times 32 \times 4 = \mathbf{32\text{ KB}}$（2 Blocks/SM 共 64 KB，仍可容纳）。
- `BM=BN=256, BK=32`：$(256 + 256) \times 32 \times 4 = \mathbf{64\text{ KB} > 48\text{ KB}}$（静态 SMEM 超限，编译/启动直接失败）。
- `BM=BN=256, BK=64`：$(256 + 256) \times 64 \times 4 = \mathbf{128\text{ KB}}$（甚至超出 GA102 整个 SM 的 100 KB 物理 SRAM 总量）。

## 4. 拆解黑盒：为什么 A6000 与 A100 的最优参数截然不同？

作者在原文中谦虚地表示暂时无法解释为什么恰恰是这两组参数胜出，但留下了“计算机归根结底是可以被理解的”这句工程格言。借助 Roofline 模型与 GA102 / GA100 微架构参数，我们完全可以从第一性原理定量拆解这两个核心现象。

### 4.1 现象一：在 RTX A6000 上，为何仅将 `BK` 从 `8` 翻倍至 `16` 就让性能从 18.24 跃升至 19.72 TFLOP/s（+8.1%）？

对比 `BM=BN=128, TM=TN=8` 下的 `BK=8`（K6）与 `BK=16`（K9）：

1. **`As` 的 GMEM `LDG.E.128` 访存行聚集度翻倍，L2 Sector 碎片减半**：
   - 观察搬运 `A` 矩阵的索引公式：`innerColA = threadIdx.x % (BK / 4)`，`innerRowA = threadIdx.x / (BK / 4)`。
   - 当 **`BK = 8`** 时：`BK / 4 = 2`，意味着每行只有 **2 个相邻线程** 连续读取 $2 \times 16\text{ B} = 32\text{ B}$，而同一个 Warp 的 32 个线程被强行分散到了 **16 个相距 `K × 4 = 16 KB` 的不同行**！单条 Warp 级 `LDG.E.128` 指令会向内存系统发射 16 个离散地址的 32-byte L2 Sector 请求，L1 缓存行（128 B）利用率极低。
   - 当 **`BK = 16`** 时：`BK / 4 = 4`，每行由 **4 个相邻线程** 连续读取 $4 \times 16\text{ B} = 64\text{ B}$，同一个 Warp 仅跨越 **8 行**——离散行跨度直接减半，L1/L2 合并度显著改善！
2. **外层循环与 `__syncthreads()` 同步栅栏次数减半**：
   - 对于 $K = 4096$，外层 `bkIdx` 迭代次数从 $4096 / 8 = 512$ 降至 $4096 / 16 = 256$。
   - 每轮外循环包含 **2 次 `__syncthreads()`**（一次等待 SMEM 写完，一次等待 SMEM 读完），因此每个 Block 的全块同步栅栏总数从 **1,024 次锐减至 512 次**！由于 `__syncthreads()` 会强制所有 8 个 Warp 在 `BAR.SYNC` 处等待最慢的那个 Warp（特别是 GMEM 读延迟抖动带来的尾部延迟），将同步频次减半直接释放了大量被屏障吞噬的周期。
3. **零 Occupancy 代价**：
   - `BK=8 -> 16` 使每 Block SMEM 从 8 KB 增至 16 KB，2 Blocks/SM 合计 32 KB，远未触及 GA102 的 100 KB SMEM/SM 上限；同时每线程累加器仍为 64 个，活跃 Warp 数维持不变。
4. **为何继续增大 `BK` 到 `32` 或 `64` 反而变慢？**
   - `BK = 32` 时，单次搬运 `As` 与 `Bs` 所需的 `offset` 循环次数翻倍（`rowStrideA = 32` 需要 4 轮 GMEM 加载才能开始计算），增加了进入计算前的突发访存排队延迟；同时更长的 `dotIdx` 内层循环在 `ptxas` 展开时增加了活跃寄存器生命周期与指令缓存（I-Cache）压力，导致寄存器触碰 128 阈值或引发发射停顿。

### 4.2 现象二：为何 RTX A6000 最优是 `128/128/16/8/8`，而 A100 SMX4 最优却是 `64/64/16/4/4`？

将两张同属 Ampere 世代、却面向截然不同定位的 GPU 微架构指标并排对比，答案一目了然：

| 硬件微架构指标 | RTX A6000 (GA102, SM 8.6) | A100 SMX4 40GB (GA100, SM 8.0) | 架构差异对分块策略的影响 |
| :--- | :---: | :---: | :--- |
| **每 SM FP32 CUDA Core 数** | **128**（64 专用 + 64 FP32/INT32 双发射） | **64**（FP32 单元仅为 GA102 一半） | A6000 单 SM FP32 算力极度充沛，极度饥渴高算术强度 |
| **SM 数量** | 84 SMs | **108 SMs** | A100 需要更多 Thread Blocks 才能填满 108 个 SM 避免 Wave 量化浪费 |
| **FP32 实测/标称峰值** | ~30.9 TFLOP/s 持续（38.7 标称） | **19.5 TFLOP/s** | A100 专长在 Tensor Core，纯 FP32 峰值约为 A6000 一半 |
| **显存带宽** | 768 GB/s（GDDR6） | **1,555 GB/s（HBM2e，2× 带宽）** | A100 显存供给能力翻倍 |
| **FP32 Roofline 拐点（Ridge Point）** | **~40.2 FLOP/Byte**（标称 50.4） | **~12.5 FLOP/Byte** | **决定性分水岭：A6000 算力/带宽比是 A100 的 3.2 倍！** |
| **单 SM 最大常驻线程数** | 1,536（48 Warps） | **2,048（64 Warps）** | A100 允许通过低寄存器实现更高并发隐藏延迟 |

现在把 `BM=BN=128` 与 `BM=BN=64` 的 **GMEM 算术强度** 代入两张卡的 Roofline 拐点进行定量比对：

$$
\text{AI}_{\text{GMEM}}(BM, BN) = \frac{2 \cdot BM \cdot BN \cdot BK}{(BM \cdot BK + BN \cdot BK) \cdot 4\text{ B}} = \frac{BM \cdot BN}{2(BM + BN)}\text{ FLOP/Byte}
$$

- 当 **`BM = BN = 64`** 时：$\text{AI}_{\text{GMEM}} = \frac{64 \times 64}{2 \times 128} = \mathbf{16.0\text{ FLOP/Byte}}$。
- 当 **`BM = BN = 128`** 时：$\text{AI}_{\text{GMEM}} = \frac{128 \times 128}{2 \times 256} = \mathbf{32.0\text{ FLOP/Byte}}$。

<div class="callout" markdown="1">
<strong>跨架构分化机制定量结论</strong>

1. **在 RTX A6000 上（拐点 40.2 FLOP/B）**：`64×64` 分块的 GMEM 算术强度（16 FLOP/B）远低于拐点，会直接跌回 **Memory-Bound**；同时 `TM=TN=4` 的 SMEM 算术强度仅 $1.0\text{ FLOP/B}$（每次 `dotIdx` 仅做 16 次 FMA 却要读 8 个 SMEM float），无法喂饱 GA102 每 SM 128 个 FP32 Core。因此 A6000 必须押注 `128×128 / TM=TN=8`（GMEM AI = 32 FLOP/B，SMEM AI = 2.0 FLOP/B），用寄存器空间换极致数据复用。
2. **在 A100 SMX4 上（拐点仅 12.5 FLOP/B）**：`64×64` 分块的 GMEM 算术强度（**16.0 FLOP/B**）已经**超过** 12.5 FLOP/B 拐点！继续把分块扩大到 `128×128` 并不会带来显存带宽收益，反而产生两大负效应：
   - **Occupancy 骤降**：`128×128` 需要 ~120 regs/thread，在 A100 上仅能跑 2 Blocks/SM（512/2048 = **25% 占用率**）；而 `64×64, TM=TN=4` 仅需 ~48 regs/thread，可跑 **4–5 Blocks/SM（50%–62.5% 占用率）**，延迟隐藏能力翻倍。
   - **Tail Wave 量化损耗**：对 $4096 \times 4096$ 矩阵，`128×128` 仅产生 $(4096/128)^2 = 1024$ 个 Block。分摊到 A100 的 108 个 SM 上（2 Blocks/SM $\implies$ 每波 216 Blocks），$1024 = 4 \times 216 + 160$，最后 1 波有近 26% 的 SM 处于空载尾波；而 `64×64` 产生 **4,096 个 Block**（约 8–10 个完整波次），尾部量化损耗被摊薄 4 倍！
</div>

{% details 自测推导：计算 A6000 与 A100 上两种配置的 SMEM 算术强度与 Wave 数量 %}
1. **SMEM 算术强度公式**：单线程在每步 `dotIdx` 从 SMEM 读取 `TM + TN` 个 `float`（共 $4(TM + TN)$ 字节），执行 $TM \times TN$ 次 FMA（共 $2 \cdot TM \cdot TN$ FLOP）：
   $$\text{AI}_{\text{SMEM}}(TM, TN) = \frac{2 \cdot TM \cdot TN}{4(TM + TN)} = \frac{TM \cdot TN}{2(TM + TN)}\text{ FLOP/Byte}$$
   - `TM = TN = 4`：$\text{AI}_{\text{SMEM}} = \frac{16}{16} = 1.0\text{ FLOP/Byte}$（2 次 FMA / 每次标量 SMEM Load）。
   - `TM = TN = 8`：$\text{AI}_{\text{SMEM}} = \frac{64}{32} = 2.0\text{ FLOP/Byte}$（4 次 FMA / 每次标量 SMEM Load）。
2. **4096×4096 矩阵的 Block 总数与波次（Waves）估算**：
   - `BM = BN = 128`：总 Block 数 $= 32 \times 32 = 1024$。
     - A6000（84 SM × 2 Blocks/SM = 168 Blocks/Wave）：$1024 / 168 \approx 6.10$ Waves。
     - A100（108 SM × 2 Blocks/SM = 216 Blocks/Wave）：$1024 / 216 \approx 4.74$ Waves（尾波利用率偏低）。
   - `BM = BN = 64`：总 Block 数 $= 64 \times 64 = 4096$。
     - A100（108 SM × 4 Blocks/SM = 432 Blocks/Wave）：$4096 / 432 \approx 9.48$ Waves（几乎无尾波损耗，且并发 Warp 数翻倍）。
{% enddetails %}

## 5. K9 遗留的三个微架构天花板（通向 Kernel 10 Warptiling）

即使经过自动调优，Kernel 9 仍停留在 **84.8% cuBLAS**（19.72 vs 23.25 TFLOP/s），距离最后 15% 的差距来自 `9_kernel_autotuned.cuh` 中三个尚未解决的结构性缺陷：

1. **子块迭代循环位序倒置导致 SMEM 重复读取**：
   - 查看 K9 内层计算循环：`wmIdx` → `wnIdx` → `dotIdx`。当 `WMITER > 1` 或 `WNITER > 1` 时（例如 `BM=BN=128, TM=TN=4`），`As` 与 `Bs` 会在不同 `(wmIdx, wnIdx)` 之间被反复重新加载到 `regM`/`regN`，而不是在固定 `dotIdx` 下把 `regM[WMITER * TM]` 与 `regN[WNITER * TN]` 一次加载后共享做跨子块外积。
2. **缺乏真正的 Warp 级二维局部性映射**：
   - K9 的 256 个线程沿 `16 × 16` 排布，导致单个 32 线程 Warp 横跨了 2 行 × 16 列线程（覆盖宽度横贯整个 `WN`），Warp 内部线程读取 `Bs` 时跨度大，难以最大化共享内存广播（Broadcast）与 128-bit `LDS.128` 吞吐。
3. **`NUM_THREADS` 被锁死在 256，错失 128 线程/Block 的高弹性区间**：
   - GA102 每个 SM 恰好有 **4 个 Warp Scheduler**，而 128 线程/Block 恰好是 **4 个 Warp**。采用 128 线程/Block 后，每个 Block 的总寄存器需求减半，SM 可以更灵活地调度 2–4 个独立 Block（减少单个大 Block 内 `__syncthreads()` 的相互等待）。

在下一章 **Kernel 10：Warptiling** 中，我们将正式引入 **Block → Warp → Thread** 三级层次分块、把 `NUM_THREADS` 降至 128，并将性能一举推上 **21,779.3 GFLOP/s（93.7% cuBLAS）**。
