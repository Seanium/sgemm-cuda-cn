在 CUDA 性能调优教材中，“消除 Shared Memory Bank Conflict”常被视为一条无条件正确的铁律。然而，`SGEMM_CUDA` 仓库中被 Simon Boehm 在博客正文略过的 **Kernel 7（Linearize）** 与 **Kernel 8（Extra-Col Padding）** 给出了一个极具教学价值的硬件反例：在 RTX A6000（GA102）上，强行消除 Bank Conflict 后，性能反而从 Kernel 6 的 **18,237.3 GFLOP/s** 暴跌至 **16,213.4 GFLOP/s（-11.1%）** 与 **16,459.2 GFLOP/s（-9.7%）**。

本章将从 GA102 的 **32-Bank 交叉开关（Crossbar）**、**128-bit 事务四相拆分（Quarter-Warp Wavefront）** 以及 **MIO（Memory I/O）指令发射队列** 三个微架构维度，严格推导 Kernel 6 的冲突根源，并用精确的模 32 代数证明为什么 K7 与 K8 均落入了“丢掉 `LDS.128` / `STS.128` 换来负收益”的微架构陷阱。

---

## 1. 硬件基石：32-Bank 共享内存与 128-bit 事务拆分

在 NVIDIA Ampere（GA102 / RTX A6000）架构中，每个 SM 的片上 Shared Memory / L1 统一数据缓存被组织为 **32 个独立的 32-bit（4 字节）宽 SRAM 存储体（Bank）**，按连续 4 字节字（Word）循环交错映射：

$$\text{bank}(\text{idx}_{\text{float}}) = \left\lfloor \frac{\text{addr}_{\text{byte}}}{4} \right\rfloor \bmod 32 = \text{idx}_{\text{float}} \bmod 32$$

片上 Crossbar 每时钟周期可从 32 个 Bank 中各服务 1 个 32-bit 读写请求，因此单个 SM 的共享内存理论峰值带宽为：

$$\text{BW}_{\text{SMEM/SM}} = 32\text{ banks} \times 4\text{ B/bank} = 128\text{ B/cycle}$$

理解 Bank Conflict 必须同时把握以下三条硬件规则：

1. **广播与多播免费（Broadcast / Multicast）**：同一 Warp 内多个 Lane 访问**完全相同的字节地址**时，硬件只从对应 Bank 读取一次并广播给所有请求线程，产生 **0-way 冲突**。
2. **同 Bank 异址串行化（$k$-way Conflict）**：若同一时钟周期内有 $k$ 个不同地址落入同一个 Bank，Crossbar 无法同时驱动该 Bank 的读/写端口，必须将一次事务串行拆分为 **$k$ 个周期**完成，有效带宽衰减为峰值的 $1/k$。
3. **128-bit 指令的四相拆分（`LDS.128` / `STS.128`）**：当 32 线程的 Warp 发射一条 128-bit 向量访存指令（每线程 16 字节，全 Warp 共 $32 \times 16 = 512$ 字节）时，硬件自动将其切分为 **4 个 8 线程子事务（Quarter-Warp Wavefront：Lanes `0..7`、`8..15`、`16..23`、`24..31`）**，每个子事务恰好请求 $8 \times 16 = 128$ 字节，在无冲突时每个子事务耗时 1 周期（4 周期完成整条 Warp 指令，且仅占用 **1 个 MIO 指令槽位**）。

对于全 Warp 32 个线程按步长 $s$（单位：`float`）访问互异地址 $a_l = a_0 + s \cdot l$ 的标量 32-bit 指令，由初等数论可知：

$$\text{命中独立 Bank 数} = \frac{32}{\gcd(s, 32)}, \qquad \text{冲突路数} = \gcd(s, 32)$$

只有当 $\gcd(s, 32) = 1$（即 $s$ 为奇数）时，32-bit 标量跨步访问才能在 32 个线程间做到 1-way 零冲突。

---

## 2. 全面审计 Kernel 6：冲突到底发生在哪一条指令？

在默认的 $BM = BN = 128,\; BK = 8,\; TM = TN = 8$ 配置下，每个 Thread Block 包含 $(128 \times 128)/(8 \times 8) = 256$ 个线程（8 个 Warp），线程坐标映射为：

- `threadCol = threadIdx.x % 16`（范围 $0\dots 15$）
- `threadRow = threadIdx.x / 16`（范围 $0\dots 15$）
- 因此任意一个 Warp（例如 Warp 0，Lanes `0..31`）内部：Lanes `0..15` 拥有 `threadRow = 0, threadCol = 0..15`；Lanes `16..31` 拥有 `threadRow = 1, threadCol = 0..15`。

我们对 Kernel 6 的全部 4 个共享内存访存阶段逐一做 Bank 映射审计：

### 阶段 A：写入 `As`（GMEM $\to$ SMEM 并转置）
```cpp
As[(innerColA * 4 + j) * BM + innerRowA] = tmp.{x,y,z,w}; // j = 0..3
```
在 Warp $w$ 中，`innerRowA = 16w + \lfloor l/2 \rfloor`，`innerColA = l \bmod 2`。由于 $BM = 128$ 是 32 的整数倍，$(4 \cdot \text{innerColA} + j) \cdot 128 \equiv 0 \pmod{32}$，因此：

$$\text{bank}(l) = (16w + \lfloor l/2 \rfloor) \bmod 32$$

偶数 Lane $2k$（`innerColA = 0`）与奇数 Lane $2k+1$（`innerColA = 1`）拥有相同的 `innerRowA`，映射到**同一个 Bank**，但地址相差 $4 \times 128 = 512$ 个 `float` $\implies$ **4 条标量 `STS`，每条带 2-way 写冲突**。（注意：K7 与 K8 均未修改 `As`。）

### 阶段 B：写入 `Bs`（GMEM $\to$ SMEM）
```cpp
reinterpret_cast<float4 *>(&Bs[innerRowB * BN + innerColB * 4])[0] = ...;
```
在 Warp $w$ 中，`innerRowB = w`（固定），`innerColB = l`（$0\dots 31$）。编译器发射 **1 条 `STS.128`**，四相拆分后 Lanes `0..7` 访问 `float 0..31`（Bank `0..31`），Lanes `8..15` 访问 `32..63`（Bank `0..31`）……每一相都双射覆盖全部 32 个 Bank $\implies$ **0-way 冲突，满载 128 B/cycle**！

### 阶段 C：内层循环读取 `As`（SMEM $\to$ Register）
```cpp
for (uint i = 0; i < TM; ++i) regM[i] = As[dotIdx * BM + threadRow * TM + i];
```
编译器生成 **2 条 `LDS.128`**（`i = 0..3` 与 `i = 4..7`）。Warp 内 Lanes `0..15` 全员读取同一地址（`threadRow = 0`），Lanes `16..31` 全员读取同一地址（`threadRow = 1`），且两组 Bank（`0..3` 与 `8..11`）完全不重叠 $\implies$ 硬件广播直接服务，**0-way 冲突**！

### 阶段 D：内层循环读取 `Bs`（SMEM $\to$ Register）——核心冲突源！
```cpp
for (uint i = 0; i < TN; ++i) regN[i] = Bs[dotIdx * BN + threadCol * TN + i];
```
编译器将其向量化为 **2 条 `LDS.128`**（`i = 0..3` 与 `i = 4..7`）。考察第一条 `LDS.128`（`i = 0..3`）的第一个 8 线程子事务（Lanes `0..7`，`threadCol = 0..7`，步长 `TN = 8`）：

| Warp Lane（`threadCol`） | 访问 `Bs` 行内下标（`i = 0..3`） | 命中 Bank 编号（$\bmod 32$） | 冲突状态 |
| :---: | :---: | :---: | :--- |
| Lane 0 (`0`) | `0, 1, 2, 3` | **`0, 1, 2, 3`** | 与 Lane 4 碰撞 |
| Lane 1 (`1`) | `8, 9, 10, 11` | **`8, 9, 10, 11`** | 与 Lane 5 碰撞 |
| Lane 2 (`2`) | `16, 17, 18, 19` | **`16, 17, 18, 19`** | 与 Lane 6 碰撞 |
| Lane 3 (`3`) | `24, 25, 26, 27` | **`24, 25, 26, 27`** | 与 Lane 7 碰撞 |
| Lane 4 (`4`) | `32, 33, 34, 35` | **`0, 1, 2, 3`** | **2-way Conflict!** |
| Lane 5 (`5`) | `40, 41, 42, 43` | **`8, 9, 10, 11`** | **2-way Conflict!** |
| Lane 6 (`6`) | `48, 49, 50, 51` | **`16, 17, 18, 19`** | **2-way Conflict!** |
| Lane 7 (`7`) | `56, 57, 58, 59` | **`24, 25, 26, 27`** | **2-way Conflict!** |

原因一目了然：因为 `TN = 8`，`i = 4..7` 占据了 Bank `4..7, 12..15, 20..23, 28..31`，在第一条 `LDS.128` 中完全闲置；而 Lanes `4..7` 绕回模 32 后直接撞上 Lanes `0..3` 占用的 16 个 Bank！于是每个 8 线程子事务只用到 **16/32 个 Bank（有效带宽 64 B/cycle）**，产生 **2-way Bank Conflict**。

{% details 自测推导：如果 K6 的 `Bs` 读取没有向量化为 `LDS.128`，而是退化为标量 32-bit `LDS`，会是几路冲突？ %}
当执行标量 32-bit `LDS` 读取 `Bs[dotIdx * 128 + threadCol * 8 + i]`（固定 `dotIdx` 与 `i`）时：
- Lanes `0..15` 与 Lanes `16..31` 拥有完全相同的 `threadCol = 0..15`，因此后半 Warp 与前半 Warp 触发**广播**，全 Warp 共有 **16 个互异地址**。
- 这 16 个互异地址的 Bank 编号为 $(8 \cdot \text{threadCol} + i) \bmod 32$。
- 由于 $\gcd(8, 32) = 8$，这 16 个地址仅落入 $32 / 8 = 4$ 个 Bank（例如 `i = 0` 时仅落入 Bank `{0, 8, 16, 24}`）。
- 每个 Bank 被 $16 / 4 = \mathbf{4}$ 个互异地址命中 $\implies$ **4-way Bank Conflict**！每周期仅传输 $4 \times 4 = 16$ 字节。

这也解释了为什么在 Kernel 8 中，一旦 `LDS.128` 因地址不对齐退化为标量 `LDS`，冲突路数反而会从 2-way 恶化为 4-way！
{% enddetails %}

---

## 3. 交互实验：32-Bank 模映射与 Padding 对齐的根本矛盾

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

## 4. Kernel 7 深度剖析：为什么「0 冲突」反而慢了 11.1%？

Kernel 7（`7_kernel_resolve_bank_conflicts.cuh`）选择绕开 Padding，直接改变 `Bs` 的数据排布——把原本形状为 `[BK][BN]` = `[8][128]` 的 `Bs` 线性化转置成三维张量 `[BK][TN][BN/TN]` = `[8][8][16]`：

```cpp
// GMEM -> SMEM 写入时重排 Bs
Bs[((innerColB % 2) * 4 + innerRowB * 8 + j) * 16 + innerColB / 2] = tmp.{x,y,z,w};

// SMEM -> Reg 读取 Bs
for (uint i = 0; i < TN; ++i) {
  regN[i] = Bs[(dotIdx * 8 + i) * 16 + threadCol];
}
```

直觉上，读取端 `Bs[(dotIdx * 8 + i) * 16 + threadCol]` 让 Lanes `0..15` 访问 16 个连续 Bank、Lanes `16..31` 触发硬件广播，确实把 `Bs` 读取的 Bank Conflict 降到了 **0-way**。那为什么 A6000 实测吞吐量却从 `18,237.3` 掉到了 `16,213.4 GFLOP/s`？

我们可以用严格的**周期与指令账本**把真相算得一清二楚：

### 账本一：有效 SMEM 读取带宽竟然「原地踏步」！
- 在一个 32 线程的 Warp 中，`threadCol = threadIdx.x % 16` 只有 **16 个互异值**，每个 `dotIdx` 步全 Warp 总计需要从 `Bs` 读取 $16 \times 8 = 128$ 个不同 `float`（**512 字节**）。
- **Kernel 6（2 条 `LDS.128`，2-way 冲突）**：每条 `LDS.128` 读取 64 个互异 `float`（256 字节）。虽存在 2-way 冲突导致每周期仅激活 16/32 个 Bank（**64 B/cycle**），但读取 512 字节所需的 Bank 服务时间约为 $512 / 64 = \mathbf{8}$ **个 Bank 周期**，且只发射了 **2 条 `LDS.128` 指令**。
- **Kernel 7（8 条标量 `LDS`，0-way 冲突）**：每条标量 `LDS` 只有 16 个互异地址（Lanes `16..31` 广播复用），因此每周期**同样只激活了 16/32 个 Bank（64 B/cycle）**！读完 512 字节仍然需要 **8 个 Bank 周期**，却足足发射了 **8 条标量 `LDS` 指令**！

**结论令人震撼：Kernel 7 的「0-way 冲突」根本没有把活跃 Bank 数从 16 提升到 32，有效 SMEM 读带宽依然卡在 64 B/cycle，却白白把 `Bs` 的加载指令数翻了 4 倍！**

### 账本二：MIO 指令队列拥塞（`Stall MIO Throttle`）与写端倒退
在 Ampere SM 中，所有共享内存访存指令（`LDS` / `STS`）都必须经过容量有限的 **MIO（Memory Input/Output）指令队列**。对照每个 `bkIdx` 迭代（$BK = 8$）：

| 指标（每 Warp / 每 K-Tile 迭代） | Kernel 6 | Kernel 7 | 恶化幅度 |
| :--- | :---: | :---: | :---: |
| `Bs` 读取指令数（内层 $8$ 步合计） | **16 条 `LDS.128`** | **64 条标量 `LDS`** | **4.0× 指令发射与 MIO 压力** |
| `Bs` 写入指令数 | **1 条 `STS.128`** | **4 条标量 `STS`** | **4.0× 写指令 + 整数算术开销** |
| `Bs` 写入 Bank Conflict | **0-way** | **2-way** | 反而引入新的写冲突！ |

注意最后一行——我们来验证 Kernel 7 写入 `Bs` 时新引入的 2-way 写冲突！对 Warp $w$（固定 `innerRowB = w`，`innerColB = l` $\in [0, 31]$），写入 `tmp.x` 的下标为：

$$\text{idx}(l) = \big((l \bmod 2) \cdot 4 + 8w\big) \cdot 16 + \lfloor l / 2 \rfloor = 128w + 64(l \bmod 2) + \lfloor l / 2 \rfloor$$

对 32 取模，由于 $128w \equiv 0 \pmod{32}$ 且 $64(l \bmod 2) \equiv 0 \pmod{32}$：

$$\text{bank}(l) = \lfloor l / 2 \rfloor \in [0, 15]$$

偶数 Lane $2k$ 与奇数 Lane $2k+1$ 全部撞在同一 Bank $k$ 上（地址相差 64 个 `float`），造成 **2-way 写冲突**！也就是说，Kernel 7 不仅让读取端的 MIO 发射量暴涨 4 倍（且带宽没涨），还把原本无冲突的 `STS.128` 毁成了带 2-way 冲突的 4 条标量 `STS`，吞吐量下跌 11.1% 完全在微架构预测之中。

---

## 5. Kernel 8 深度剖析：`extraCols = 5` 的三重微架构陷阱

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
- **写入端灾难**：因 $133 \bmod 4 = 1$，非 4 倍数行无法 16 字节对齐，只能手写 4 条标量 `STS`：`Bs[w * 133 + 4l + j]`。此时 32 个线程以步长 $s = 4$ 写入标量 `float`，由第 1 节公式：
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
   回到第 2 节发现的 `As` 写冲突：偶 Lane (`innerColA = 0`) 与奇 Lane (`innerColA = 1`) 的地址差为 $4 \times BM$。若把 `As` 的行宽从 `BM = 128` 改为 **`BM + 4 = 132`**：
   - `dotIdx * 132` 恒为 4 的倍数 $\implies$ 读取 `As` 的 **`LDS.128` 100% 保留**！
   - 写入 `As` 时，奇偶 Lane 的 Bank 差变为 $4 \times 132 = 528 \equiv \mathbf{16} \pmod{32}$！偶 Lane 落入 Bank `0..15` 时奇 Lane 精确落入 Bank `16..31`，**彻底实现 0-way 写冲突**！

2. **Warp 级分块重组（Warptiling，见第 9 章 Kernel 10）**：
   在 Kernel 10 中，单个 Warp 负责的输出子块（Warp Tile）在 $M$ 和 $N$ 两个方向上重新排布线程网格（例如 `WN = 64` 划分为 4 列或 8 列并配合 `WNITER` 迭代），使 Warp 内的 `LDS.128` 跨度与广播模式重新对齐，并大幅提高寄存器复用率与 FMA/LDS 比例，让少量残留的 SMEM 冲突被庞大的 FFMA 流水线完全隐藏。

3. **128-bit 粒度 XOR Swizzling（cuBLAS / CUTLASS 标准解法）**：
   不增加任何填充列（零额外 SMEM 容量占用），而是将每行按 16 字节（1 个 `float4` = 4 个 Bank）分块，在存储与读取时对 `float4` 块编号做异或置换：
   $$\text{phys\_vec\_col} = \text{vec\_col} \oplus (\text{row} \bmod 8)$$
   因为异或操作在 **128-bit (`float4`) 边界上** 进行，每个 `float4` 内部 4 个连续 `float` 依然保持 16 字节严格对齐（**100% 保留 `LDS.128` 与 `STS.128`**），同时跨行与跨列访问都能双射打散到全部 32 个 Bank，达到理论上的 **0-way Conflict + 128 B/cycle 满载**！
{% enddetails %}

---

## 6. Kernel 6 / 7 / 8 微架构指标全景对比与工程启示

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
