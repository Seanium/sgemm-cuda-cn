如果像 Kernel 7 那样重排共享内存布局会丢掉单线程 `float4` 连续性，那么直接在每行末尾增加无用填充列（Extra-Col Padding）——像经典矩阵转置教材里做的那样——能保住 128-bit 向量化访存吗？**Kernel 8（`8_kernel_bank_extra_col.cuh`）** 在 RTX A6000 上实测跑出了 **16,459.2 GFLOP/s（-9.7% vs Kernel 6）**，再次给出了否定的工程答案。

本章配备交互式 32-Bank 模拟器，以严格的数论推导证明 **“奇偶对齐互斥定理”**，剖析 Kernel 8 `extraCols = 5` 触发的三重微架构陷阱，并引出现代 CUTLASS 在不牺牲 `LDS.128` 的前提下实现零冲突的工业级解法。

---

## 1. 交互实验：32-Bank 模映射与 Padding 对齐的根本矛盾

在剖析 Kernel 7 与 Kernel 8 的具体代码前，先用下面的交互模拟器动手测试经典 **Extra-Col Padding** 在 32-Bank 硬件上的数论制约：

<div data-widget="sgemm-bank-sim"></div>

建议在上方模拟器中依次验证以下三组参数，观察“冲突路数”与“128-bit 向量化对齐”两个 KPI 指标之间的互斥关系：

1. **基线（Stride = `32` 或 `128`，Padding = `+0`）**：有效跨度满足 `eff % 4 == 0`（`float4` 对齐 ✓），但 $\gcd(128, 32) = 32$，跨行访问全部撞进 Bank 0（**32-way 冲突**）。
2. **奇数填充（Stride = `128`，Padding = `+1` 或 `+3`）**：有效跨度为 `129` 或 `131`，与 32 互质（$\gcd = 1$），跨行冲突立刻降至 **1-way（零冲突，命中 32/32 Bank）**——但注意右侧 KPI 立刻标红：**破坏 `float4` 128-bit 对齐 ✗**！
3. **4 倍数填充（Stride = `128`，Padding = `+4`）**：有效跨度为 `132`，保持了 `132 % 4 == 0`（`float4` 对齐 ✓），但因为 132 仍是 4 的倍数，最大公约数 $\gcd(132, 32) = 4$，全 32 行跨行访问仍残留 4-way 冲突（不过对仅需错开奇偶 2 路的 `As` 转置写已足够完美，后文详述）。

<div markdown="1" class="callout takeaway">
**奇偶互斥定理（Padding vs `float4` Alignment）**

若要求任意行首地址均满足 128-bit（16 字节）对齐，有效行跨度 $S_{\text{eff}} = \text{Stride} + \text{Pad}$ 必须是 4 的倍数（$4 \mid S_{\text{eff}}$）；但若要求跨步 1 的 32 路列访问完全无冲突，则必须满足 $\gcd(S_{\text{eff}}, 32) = 1$（即 $S_{\text{eff}}$ 必须为奇数）。**$4 \mid S_{\text{eff}}$ 与 $2 \nmid S_{\text{eff}}$ 在整数域中不可兼得**——这就是朴素奇数 Padding（如 K8 的 `extraCols = 5`）必然破坏向量化访存的数学根源。
</div>

---

## 2. Kernel 8 深度剖析：`extraCols = 5` 的三重微架构陷阱

Kernel 8（`8_kernel_bank_extra_col.cuh`）在 `Bs` 每行末尾填充了 `extraCols = 5` 个无用 `float`，行宽变为 $BN + 5 = 133$：

```cpp
const int extraCols = 5;
__shared__ float Bs[BK * (BN + extraCols)];
// 写入
Bs[innerRowB * (BN + extraCols) + innerColB * 4 + j] = tmp.{x,y,z,w};
// 读取
regN[i] = Bs[dotIdx * (BN + extraCols) + threadCol * TN + i];
```

这一改动同时踩中了三个微架构陷阱：

### 陷阱一：全 Warp 公共常数无法消除行内冲突
观察读取端的模 32 映射：

$$\text{bank}(\text{threadCol}) = \big(\underbrace{\text{dotIdx} \cdot 133}_{\text{Warp Uniform 常数}} + \text{threadCol} \cdot 8 + i\big) \bmod 32$$

在执行内层循环的第 `dotIdx` 步时，同一 Warp 的 32 个线程读取的是 `Bs` 的**同一行**，因此 `dotIdx * 133` 对 32 个线程来说是同一个常数 $C$。将所有线程的 Bank 编号统一加上常数 $C \pmod{32}$，并不会改变 `threadCol = k` 与 `threadCol = k + 4` 之间的相对差值：

$$(C + 8(k+4) + i) - (C + 8k + i) = 32 \equiv 0 \pmod{32}$$

**结论：`extraCols = 5` 对 `Bs` 读取的 Bank Conflict 消除效果为零！**

### 陷阱二：133 不是 4 的倍数，击碎 16 字节对齐并诱发 4-way 写冲突
- **写入端灾难**：因 $133 \bmod 4 = 1$，非 4 倍数行无法 16 字节对齐，只能手写 4 条标量 `STS`：`Bs[w * 133 + 4l + j]`。此时 32 个线程以步长 $s = 4$ 写入标量 `float`，由数论公式 $\text{冲突路数}=\gcd(s, 32)$：
  $$\text{冲突路数} = \gcd(4, 32) = \mathbf{4\text{-way}}$$
  Kernel 6 中原本 0 冲突的 1 条 `STS.128`，在 Kernel 8 里直接退化为 **4 条各带 4-way 冲突的标量 `STS`**！
- **读取端部分退化**：当 NVCC 展开 `for (dotIdx = 0; dotIdx < 8; ++dotIdx)` 后，行首偏移对 4 取模的结果周期性变化：
  - `dotIdx = 0, 4`：偏移 $0, 532 \equiv 0 \pmod 4$（16 字节对齐 $\to$ 仍可生成 **2 条 `LDS.128`**，2-way 冲突）；
  - `dotIdx = 2, 6`：偏移 $266, 798 \equiv 2 \pmod 4$（仅 8 字节对齐 $\to$ 退化为 **4 条 `LDS.64`**）；
  - `dotIdx = 1, 3, 5, 7`：偏移 $\equiv 1, 3 \pmod 4$（4 字节对齐 $\to$ 彻底退化为 **8 条标量 `LDS`**，且冲突恶化为 **4-way**！）。

### 陷阱三：与 `scripts/bank_calc.py` 的建模错配
上游仓库的 `scripts/bank_calc.py` 测试的是 `row = (i * 8) // 16 = i // 2`、`col = (i * 8) % 16` 的**跨行访问模型**（同一 Warp 内 32 个线程跨越 16 个不同行）。在该模型下，行宽从 32 改为 33（`+1` Padding）确实能把 16-way 冲突压降到 2-way（命中 `24/32` 个 Bank）。但 Kernel 8 的 `Bs` 内层读取是**同行跨步访问**（`row = dotIdx` 恒定），模型前提不成立。

至于为何 Kernel 8（`16,459.2 GFLOP/s`）仍比 Kernel 7（`16,213.4 GFLOP/s`）略快 246 GFLOP/s：正是因为 Kernel 8 在 `dotIdx = 0, 2, 4, 6` 尚能保住部分 `LDS.128` / `LDS.64`（平均每步 5.5 条加载指令，少于 K7 的 8 条），且省去了 K7 写入端的位运算和乘除寻址开销。

{% details 延伸推导：如何在「保留 LDS.128」的前提下真正消除共享内存 Bank Conflict？ %}
既然奇数 Padding 会毁掉 `float4` 对齐、线性化又会毁掉单线程连续访问，工业级 CUDA SGEMM（以及后续的 Kernel 10 与 CUTLASS）是如何解决这个两难问题的？核心有三种硬件级方案：

1. **对齐友好的 `+4` Padding（针对 `As` 的 2-way 写冲突）**：
   回到 Part 7 审计过的 `As` 写冲突：偶 Lane (`innerColA = 0`) 与奇 Lane (`innerColA = 1`) 的地址差为 $4 \times BM$。若把 `As` 的行宽从 `BM = 128` 改为 **`BM + 4 = 132`**：
   - `dotIdx * 132` 恒为 4 的倍数 $\implies$ 读取 `As` 的 **`LDS.128` 100% 保留**！
   - 写入 `As` 时，奇偶 Lane 的 Bank 差变为 $4 \times 132 = 528 \equiv \mathbf{16} \pmod{32}$！偶 Lane 落入 Bank `0..15` 时奇 Lane 精确落入 Bank `16..31`，**彻底实现 0-way 写冲突**！

2. **Warp 级分块重组（Warptiling，见 Part 10: Kernel 10）**：
   在 Kernel 10 中，单个 Warp 负责的输出子块（Warp Tile）在 $M$ 和 $N$ 两个方向上重新排布线程网格（例如 `WN = 64` 划分为 4 列或 8 列并配合 `WNITER` 迭代），使 Warp 内的 `LDS.128` 跨度与广播模式重新对齐，并大幅提高寄存器复用率与 FMA/LDS 比例，让少量残留的 SMEM 冲突被庞大的 FFMA 流水线完全隐藏。

3. **128-bit 粒度 XOR Swizzling（cuBLAS / CUTLASS 标准解法）**：
   不增加任何填充列（零额外 SMEM 容量占用），而是将每行按 16 字节（1 个 `float4` = 4 个 Bank）分块，在存储与读取时对 `float4` 块编号做异或置换：
   $$\text{phys\_vec\_col} = \text{vec\_col} \oplus (\text{row} \bmod 8)$$
   因为异或操作在 **128-bit (`float4`) 边界上** 进行，每个 `float4` 内部 4 个连续 `float` 依然保持 16 字节严格对齐（**100% 保留 `LDS.128` 与 `STS.128`**），同时跨行与跨列访问都能双射打散到全部 32 个 Bank，达到理论上的 **0-way Conflict + 128 B/cycle 满载**！
{% enddetails %}


---

## 3. Kernel 6 / 7 / 8 微架构指标全景对比与工程启示

| 微架构指标（RTX A6000, $4096^2$） | Kernel 6（Vectorize） | Kernel 7（Linearize） | Kernel 8（Extra-Col = 5） |
| :--- | :---: | :---: | :---: |
| `Bs` 写指令（GMEM $\to$ SMEM） | **1 × `STS.128`** | 4 × 标量 `STS` | 4 × 标量 `STS` |
| `Bs` 写冲突路数 | **0-way** | 2-way | 4-way |
| `Bs` 读指令（每 `dotIdx` 步） | **2 × `LDS.128`** | 8 × 标量 `LDS` | 平均 5.5 条（混合 `128`/`64`/`32`） |
| `Bs` 读冲突路数 | 2-way | **0-way** | 2-way / 4-way（未消除） |
| `Bs` 读有效活跃 Bank 数 | 16 / 32（64 B/cycle） | 16 / 32（64 B/cycle） | 4~16 / 32（16~64 B/cycle） |
| 地址算术额外开销 | 低 | **高**（`%2`, `/2`, `*4`, `*16`） | 中（`*133` 非 2 次幂乘加） |
| A6000 实测性能（GFLOP/s） | **`18,237.3`** | `16,213.4`（-11.1%） | `16,459.2`（-9.7%） |

<div markdown="1" class="callout takeaway">
**本章核心工程法则**

1. **绝不孤立优化单个 Profiler 计数器**：Nsight Compute 的 “Shared Memory Bank Conflicts” 警告只反映局部微架构事件。当消除 2-way 冲突的代价是将 `LDS.128` / `STS.128` 拆散为 4 倍数量的标量指令时，MIO 队列发射瓶颈会远超冲突本身的周期损失。
2. **用“活跃 Bank 数 × 指令数”双指标评估 SMEM 布局**：衡量 SMEM 优化是否有效，不仅要看冲突路数是否归零，更要算清**每周期活跃 Bank 是否真的增加**以及**是否维持了 128-bit 向量化对齐**。
3. **下一步方向**：保留 Kernel 6 的 128-bit 向量化骨架，先通过 **Kernel 9（模板参数自动调优）** 寻找 GA102 上最优的 `(BM, BN, BK, TM, TN)` 组合，再通过 **Kernel 10（Warptiling）** 从 Warp 调度层次彻底重构寄存器与共享内存的数据流。
</div>
