在 Kernel 5 中，二维块分块（2D Blocktiling）已经把每个线程的全局访存次数压到了 $K/64$ 次/元素、共享内存访存压到了 $K/4$ 次/元素，算力飙升至 `15,971.7 GFLOP/s`（68.7% cuBLAS）。然而一个反直觉的事实出现了：**Kernel 6 完全没有减少任何一字节的 GMEM 或 SMEM 数据搬运总量**，却将 RTX A6000 上的实测性能进一步拉升至 **`18,237.3 GFLOP/s`（18.24 TFLOP/s，达到 cuBLAS 的 78.4%，+14.2%）**。

为什么搬运的总字节数一分未少，吞吐量却暴涨了超过 `2.26 TFLOP/s`？答案不在内存带宽上限，而在 **SM 内部的指令发射宽度（Instruction Issue Width）、MIO/LSU 访存流水线队列深度，以及 128-bit 宽向量指令（`LDS.128` / `LDG.E.128` / `STG.E.128`）对微架构资源的释放**。

---

## 一、核心瓶颈诊断：为何字节数相同，指令数却决定生死？

在 NVIDIA Ampere（GA102，RTX A6000）架构中，每个 SM 被划分为 4 个处理子分区（Sub-partition / Processing Block），每个子分区拥有 1 个 Warp Scheduler，每周期最多发射 1 条指令。所有的全局内存加载/存储（`LDG` / `STG`）和共享内存加载/存储（`LDS` / `STS`）指令，都必须经过 SM 内共享的 **MIO（Memory Input/Output）指令队列** 并派发给 **LSU（Load/Store Unit）** 执行。

当内层循环每执行 64 次 `FFMA`（$TM \times TN = 8 \times 8$）都要夹杂大量 32-bit 标量访存指令时，硬件会出现两重开销：
1. **Warp Scheduler 发射槽被抢占**：发射 4 条 32-bit 访存指令需要占用 4 个发射周期，而发射 1 条 128-bit 向量访存指令只需 **1 个发射周期**，多出的 3 个槽位可以直接用来发射 `FFMA`。
2. **MIO 队列背压（MIO Throttle Stall）**：LSU 单元每条 128-bit 指令吞吐的数据量是 32-bit 指令的 **4 倍**。使用 32-bit 细碎指令会让 MIO 队列迅速塞满，导致后续 Warp 被迫停顿等待队列释放，即便片上 SRAM 带宽远未打满。

<div markdown="1" class="callout">
**核心微架构直觉**：Kernel 1–5 优化的核心是**减少总访存字节数（提升算术强度 FLOP/Byte）**；而 Kernel 6 优化的核心是**在总字节数不变的前提下，将单条指令的位宽从 32-bit 扩大到 128-bit（提升单指令吞吐 Bytes/Instruction，压缩 MIO/LSU 指令发射占比）**。
</div>

---

## 二、优化一：在 SMEM 中转置 `As`，解锁 `LDS.128`（+500 GFLOP/s）

### 1. Kernel 5 为何只有 `Bs` 触发了 `LDS.128`，`As` 却退化为 8 条 `LDS`？

回顾 Kernel 5（参数 $BM = BN = 128, BK = 8, TM = TN = 8$）的内层 `dotIdx` 循环：

```cpp
// Kernel 5：As 按 [BM][BK] 存放，Bs 按 [BK][BN] 存放
for (uint i = 0; i < TM; ++i) {
  regM[i] = As[(threadRow * TM + i) * BK + dotIdx]; // 相邻 i 步长 = BK = 8 floats = 32 B（不连续！）
}
for (uint i = 0; i < TN; ++i) {
  regN[i] = Bs[dotIdx * BN + threadCol * TN + i];   // 相邻 i 步长 = 1 float = 4 B（连续！）
}
```

- **读取 `Bs` 时**：当 `i` 从 `0` 递增到 `7`，访问的是同一行内连续的 8 个 `float`（32 字节），且起始偏移 `dotIdx * 128 + threadCol * 8` 是编译期常量 8 的倍数（必然 16 字节对齐）。因此 `ptxas` 自动将 8 次标量读取合并为 **2 条 `LDS.128`** 指令。
- **读取 `As` 时**：当 `i` 每加 1，内存地址跳过整整 `BK = 8` 个 `float`（32 字节），属于**跨步访存（Strided Access）**。单条 `LDS.128` 只能读取地址严格连续的 4 个 `float`，因此编译器无能为力，只能为 `regM[0..7]` 发射 **8 条独立的 32-bit `LDS` 指令**。

### 2. 转置 `As` 后的内存布局与图解

Kernel 6 在将 `A` 从 GMEM 搬入 SMEM 时顺手完成转置，使 `As` 的逻辑形状从 `[BM][BK]`（$128 \times 8$）变为 **`[BK][BM]`（$8 \times 128$）**。下图展示了转置后的内层三循环与 `dotIdx` 展开视图：

![Kernel 6 中 As 在共享内存内转置后的三层内循环与 dotIdx 展开示意图：As 变为 BK×BM 排布后，regM 与 regN 均沿连续行切片加载，双侧均由编译器自动生成 LDS.128](/assets/images/kernel_6_As_transpose.png)

**读图要点（对照上方插图）**：
- **上半图**：`As` 原本竖立在左侧（高 $BM$、宽 $BK$），转置后平躺为高 $BK$、宽 $BM$；`dotIdx` 从上到下沿 $BK$ 维推进，与 `Bs` 完全对称。
- **下半图（Unrolled `dotIdx` loop）**：在每一个固定的 `dotIdx`（0, 1, 2, 3...）步进中，当前线程所需的 `regM`（长度为 $TM$ 的蓝色横向切片）和 `regN`（长度为 $TN$ 的青色横向切片）在各自的共享内存块中都是**物理地址连续的水平向量**。

此时，Kernel 6 中读取 `As` 的代码变为：

```cpp
// Kernel 6：As 已转置为 [BK][BM]
for (uint i = 0; i < TM; ++i) {
  regM[i] = As[dotIdx * BM + threadRow * TM + i]; // 步长 = 1 float = 4 B，且基址 16B 对齐！
}
```

### 3. SASS 指令数收益核算

单步 `dotIdx` 循环内（每线程执行 $8 \times 8 = 64$ 次 `FFMA`，即 128 FLOPs）：

| 访存目标 | Kernel 5 SASS 指令 | Kernel 6 SASS 指令 | 指令数降幅 |
| :--- | :--- | :--- | :--- |
| 加载 `regM[0..7]`（32 B） | `8 × LDS`（32-bit） | **`2 × LDS.128`**（128-bit） | **-75%**（8 → 2） |
| 加载 `regN[0..7]`（32 B） | `2 × LDS.128`（128-bit） | `2 × LDS.128`（128-bit） | 0%（2 → 2） |
| **每 `dotIdx` 合计 SMEM 加载指令** | **10 条** | **4 条** | **-60%**（10 → 4） |
| **每 `FFMA` 伴随的 SMEM 加载指令比** | $10 / 64 = 0.156$ | **$4 / 64 = 0.0625$** | 计算/访存指令比提升 **2.5×** |

仅这一项改动（甚至还没动 GMEM 代码），就带来了约 **+500 GFLOP/s（约 +3%）** 的实测加速。

---

## 三、优化二：`float4` 向量化 GMEM 与对齐契约（再提速 ~1.76 TFLOP/s）

### 1. 为什么编译器能自动向量化 SMEM，却拒绝自动向量化 GMEM？

这是 CUDA 工程中极易踩坑的经典问题。对比下面两段语义看似完全等价的 GMEM 拷贝代码：

```cpp
// 写法 A：4 次连续标量拷贝（NVCC 生成 4×LDG.E + 4×STS）
Bs[innerRowB * BN + innerColB * 4 + 0] = B[innerRowB * N + innerColB * 4 + 0];
Bs[innerRowB * BN + innerColB * 4 + 1] = B[innerRowB * N + innerColB * 4 + 1];
Bs[innerRowB * BN + innerColB * 4 + 2] = B[innerRowB * N + innerColB * 4 + 2];
Bs[innerRowB * BN + innerColB * 4 + 3] = B[innerRowB * N + innerColB * 4 + 3];

// 写法 B：float4 强转拷贝（NVCC 生成 1×LDG.E.128 + 1×STS.128）
reinterpret_cast<float4 *>(&Bs[innerRowB * BN + innerColB * 4])[0] =
    reinterpret_cast<float4 *>(&B[innerRowB * N + innerColB * 4])[0];
```

为何编译器在 SMEM 里能把 `for (i = 0..7)` 自动合并成 `LDS.128`，但在 GMEM 里即使手动展开 4 句也绝不生成 `LDG.E.128`？核心原因有两条：

1. **硬件自然对齐约束（Natural Alignment Trap）**：NVIDIA GPU 的 `LDG.E.128` / `STG.E.128` 指令在硬件层强制要求访存地址满足 **16 字节对齐**（`addr % 16 == 0`），否则会直接触发不可恢复的硬件异常 `CUDA_ERROR_MISALIGNED_ADDRESS`。
2. **静态信息缺失 vs 显式对齐契约**：
   - 对于 `__shared__ float As[BM * BK]` 和 `Bs[BK * BN]`，内存由编译器自身静态布局（保证至少 16 字节对齐），且行步长 `BM = 128`、`BN = 128` 及线程偏移步长 `TM = 8`、`TN = 8` 全部是**编译期模板常量**（均为 4 的倍数）。编译器能够数学证明地址必定 16 字节对齐，因此放心自动向量化。
   - 对于函数实参 `float *A, float *B, float *C` 以及运行期整数参数 `int K, int N`，编译器只知道基址至少 4 字节对齐（`alignof(float) == 4`），且无法假设 `K` 或 `N` 是 4 的倍数。如果擅自合成 `LDG.E.128`，一旦调用方传入 `N = 1026` 或非 16B 对齐的子矩阵指针，程序就会当场崩溃。
   - CUDA 内置向量类型 `float4` 在头文件中带有 `__align__(16)` 属性。写下 `reinterpret_cast<float4 *>(ptr)`，本质上是程序员向 NVCC 签下一份**契约**：*"我保证运行时该地址严格 16 字节对齐（`cudaMalloc` 默认 256 字节对齐，且矩阵维度 $M, N, K$ 均为 4 的倍数），请直接发射 128-bit 指令。"*

### 2. GMEM 搬运循环消除与 Cache Sector / Cache Line 几何分析

在标准参数 $BM = BN = 128, BK = 8, TM = TN = 8$ 下：
- 每个线程块拥有 `numThreads` $= (128 \times 128) / (8 \times 8) = 256$ 个线程（8 个 Warp）。
- `As` 块大小 $= 128 \times 8 = 1024$ 个 `float` $= 256$ 个 `float4`。
- `Bs` 块大小 $= 8 \times 128 = 1024$ 个 `float` $= 256$ 个 `float4`。

**每位线程恰好只需读取 1 个 `float4` 的 `A` 和 1 个 `float4` 的 `B`**，256 个线程一轮即搬完整个分块，Kernel 5 中原本迭代 4 次的 `for (loadOffset ...)` 循环开销彻底消失！

让我们进一步核对 `A` 与 `B` 在 Warp 粒度上的 GMEM 硬件事务（128B L1 Cache Line / 32B L2 Sector）：

- **加载 `A`（`innerRowA = tid / 2`, `innerColA = tid % 2`）**：
  - 同一 Warp 的 32 个线程覆盖 `A` 的 16 行（每行由 2 个相邻线程负责）。
  - 同一行的 2 个线程分别读取 `col 0..3`（16 B）与 `col 4..7`（16 B），合计 **32 字节连续数据**——恰好严丝合缝地填满 **1 个完整的 32B L2 Sector**！
  - 整个 Warp 一次 `LDG.E.128` 产生 16 个 32B L2 扇区事务（512 B），**Sector 有效载荷利用率 100%**（无任何带宽浪费）。
- **加载 `B`（`innerRowB = tid / 32`, `innerColB = tid % 32`）**：
  - 同一 Warp 的 32 个线程拥有相同的 `innerRowB`，`innerColB` 覆盖 `0..31`，一次性读取一整行 128 个连续 `float` = **512 字节**。
  - 恰好精确映射为 **4 条完整的 128B L1 Cache Line**（16 个 32B L2 Sector），**100% 合并访存**。

### 3. Epilogue（结果写回 `C`）的同步向量化

Kernel 6 同样用 `float4` 改写了最后的写回循环（第 143–158 行）：

```cpp
for (uint resIdxM = 0; resIdxM < TM; resIdxM += 1) {
  for (uint resIdxN = 0; resIdxN < TN; resIdxN += 4) {
    float4 tmp = reinterpret_cast<float4 *>(
        &C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN])[0];
    tmp.x = alpha * threadResults[resIdxM * TN + resIdxN] + beta * tmp.x;
    tmp.y = alpha * threadResults[resIdxM * TN + resIdxN + 1] + beta * tmp.y;
    tmp.z = alpha * threadResults[resIdxM * TN + resIdxN + 2] + beta * tmp.z;
    tmp.w = alpha * threadResults[resIdxM * TN + resIdxN + 3] + beta * tmp.w;
    reinterpret_cast<float4 *>(
        &C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN])[0] = tmp;
  }
}
```

每线程写回 64 个输出元素所需的 GMEM 指令数从 `64 LDG + 64 STG = 128` 条骤降至 `16 LDG.E.128 + 16 STG.E.128 = 32` 条（减少 75%），进一步缩短收尾阶段延迟。

---

## 四、数学推导：SMEM 32-Bank 冲突全量审计

在 Kernel 6 末尾，Simon Boehm 提到 Profiler 仍然显示存在**共享内存 Bank Conflict**。我们不靠猜测，直接对 Kernel 6 的**全部 4 类 SMEM 操作**做精确的模 32（32 个 4-byte Bank）数学推导！

NVIDIA GPU 共享内存被划分为 **32 个 Bank**，每个 Bank 宽 4 字节（1 个 `float`），因此第 $x$ 个 `float` 位于：

$$\text{Bank}(x) = x \bmod 32$$

对于 128-bit 宽共享内存指令（`LDS.128` / `STS.128`），由于 32 个 Bank 每周期最高总带宽为 $32 \times 4\text{ B} = 128\text{ B}$，而 1 个线程请求 16 B，因此硬件会自动将 32 线程的 Warp 拆分为 **4 个 Phase（每 Phase 8 个线程：Lane `0..7`、`8..15`、`16..23`、`24..31`）** 分拍服务，每个 Phase 内部 8 个线程共请求 $8 \times 16\text{ B} = 128\text{ B}$。只要**同一 Phase 内的 8 个线程**访问不同的 Bank（或访问完全相同的地址触发 Broadcast），就零冲突。

下面逐项审计 Kernel 6（$BM = BN = 128, BK = 8, TM = TN = 8$）：

### 1. 写入 `Bs`（`STS.128`）—— 0 冲突
同一 Warp 中 `innerRowB = w` 恒定，Lane $l \in [0, 31]$ 写入 `Bs[w * 128 + 4l .. 4l + 3]`。
- Phase 0（Lane `0..7`）：访问偏移 `0..31` $\implies$ Bank `0..31` 一一对应，**0 冲突**。
- Phase 1/2/3 同理，全部 **0 冲突**。

### 2. 读取 `As`（`2 × LDS.128`）—— 0 冲突（硬件广播）
回忆计算线程坐标：`threadCol = tid % 16`，`threadRow = tid / 16`。
在 Warp 0（`tid = 0..31`）内：
- Lane `0..15` 的 `threadRow` 全部为 `0`；
- Lane `16..31` 的 `threadRow` 全部为 `1`。

在读取 `regM[0..3]` 时，地址为 `As[dotIdx * 128 + threadRow * 8 + (0..3)]`：
- Phase 0（Lane `0..7`）与 Phase 1（Lane `8..15`）全部读取**完全相同的地址** `dotIdx * 128 + 0..3`，硬件触发 **Broadcast（广播）**，**0 冲突**！
- Phase 2/3（Lane `16..31`）全部读取 `dotIdx * 128 + 8..11`，同样触发广播，**0 冲突**！

### 3. 转置写入 `As`（`4 × STS`）—— 2-Way Bank Conflict！
写 `As` 时无法使用 `STS.128`，拆分为 4 条 32-bit `STS`：
$$\text{idx}(\text{tid}, c) = \bigl((\text{tid} \bmod 2)\cdot 4 + c\bigr)\cdot 128 + \lfloor \text{tid}/2 \rfloor, \quad c \in \{0,1,2,3\}$$

由于 $BM = 128 \equiv 0 \pmod{32}$，对 32 取模后第一项完全归零：

$$\text{Bank}(\text{tid}, c) = \lfloor \text{tid}/2 \rfloor \bmod 32$$

观察 Warp 0（`tid = 0..31`）：
- `tid = 0`（写地址 `c * 128 + 0`）与 `tid = 1`（写地址 `(4 + c) * 128 + 0`）**地址不同，但 Bank 均为 0**！
- `tid = 2r` 与 `tid = 2r+1` 两两撞在同一个 Bank `r` 上（$r = 0..15$），而 Bank `16..31` 完全闲置。
- 结论：**每一条转置写入 `As` 的 `STS` 指令都会发生 2-Way Bank Conflict**。

### 4. 读取 `Bs`（`2 × LDS.128`）—— 2-Way Bank Conflict！
这是内层最热循环（每 K-Tile 执行 16 次）中的核心冲突！在 Warp 0 中，Phase 0 包含 Lane `l = 0..7`，此时 `threadCol = l`。读取 `regN[0..3]` 时，Lane $l$ 访问偏移：

$$\text{offset}(l) = \text{dotIdx} \cdot 128 + 8l + \{0, 1, 2, 3\}$$

对 32 取模（$128 \equiv 0 \pmod{32}$）：

| Phase 0 线程 | 访问 `Bs` 行内偏移 | 命中 Bank 编号 | 冲突判定 |
| :--- | :--- | :--- | :--- |
| Lane 0 | `0, 1, 2, 3` | **Bank `0, 1, 2, 3`** | — |
| Lane 1 | `8, 9, 10, 11` | **Bank `8, 9, 10, 11`** | — |
| Lane 2 | `16, 17, 18, 19` | **Bank `16, 17, 18, 19`** | — |
| Lane 3 | `24, 25, 26, 27` | **Bank `24, 25, 26, 27`** | — |
| Lane 4 | `32, 33, 34, 35` | **Bank `0, 1, 2, 3`** | 与 Lane 0 发生 **2-Way 冲突** |
| Lane 5 | `40, 41, 42, 43` | **Bank `8, 9, 10, 11`** | 与 Lane 1 发生 **2-Way 冲突** |
| Lane 6 | `48, 49, 50, 51` | **Bank `16, 17, 18, 19`** | 与 Lane 2 发生 **2-Way 冲突** |
| Lane 7 | `56, 57, 58, 59` | **Bank `24, 25, 26, 27`** | 与 Lane 3 发生 **2-Way 冲突** |

因为相邻 Lane 之间的步长 $TN = 8$ 满足 $4 \times 8 = 32$，导致 Lane $l$ 与 Lane $l+4$ 恰好撞在同一组 4 个 Bank 上，而另一半 Bank（`4..7, 12..15, 20..23, 28..31`）在同一拍内完全空转！这正是下一章 **Kernel 7 & Kernel 8** 试图通过重排 `Bs`（Linearize）或加列填充（Extra-Col Padding）去解决的直接对象。

---

## 五、Kernel 5 vs Kernel 6 全维度对比

| 维度 | Kernel 5（2D Blocktiling） | Kernel 6（Vectorize + `As` Transpose） | 变化与工程意义 |
| :--- | :--- | :--- | :--- |
| 分块参数 $(BM, BN, BK, TM, TN)$ | $(128, 128, 8, 8, 8)$ | $(128, 128, 8, 8, 8)$ | 保持不变，纯访存指令优化 |
| `As` SMEM 布局 | `[BM][BK]`（$128 \times 8$） | **`[BK][BM]`（$8 \times 128$）** | 就地转置，使 `regM` 加载连续化 |
| 每 Block-Tile GMEM→SMEM 指令/线程 | `8 × LDG.E` + `8 × STS`（含 2 个循环） | **`2 × LDG.E.128` + `1 × STS.128` + `4 × STS`**（无循环） | GMEM 加载指令减少 **75%**，消除搬运循环开销 |
| 每 `dotIdx` SMEM→Reg 指令/线程 | `8 × LDS` + `2 × LDS.128` = **10 条** | **`4 × LDS.128`** = **4 条** | SMEM 加载指令减少 **60%**，显著缓解 MIO Throttle |
| Epilogue `C` 写回指令/线程 | `64 × LDG.E` + `64 × STG.E` = 128 条 | **`16 × LDG.E.128` + `16 × STG.E.128`** = 32 条 | 写回访存指令减少 **75%** |
| 总 GMEM / SMEM 搬运字节数 | $K/64$ GMEM，$K/4$ SMEM（每输出元素） | 完全不变 | 证明收益全部来自**指令宽化与发射效率** |
| SMEM Bank Conflict | `As` 加载无冲突（跨步但广播）；`Bs` 2-Way | `As` 转置写 2-Way；`Bs` `LDS.128` 2-Way | 成为 Kernel 7/8 与 Kernel 10 的后续靶点 |
| **RTX A6000 实测算力（4096³ FP32）** | `15,971.7 GFLOP/s`（68.7% cuBLAS） | **`18,237.3 GFLOP/s`（78.4% cuBLAS）** | **+2,265.6 GFLOP/s（+14.2%）** |

---

## 六、自测推导与源码细节核查

{% details 自测推导 1：为什么 Kernel 6 的源码里隐藏了一条严苛的分块约束？ %}
观察 `6_kernel_vectorize.cuh` 中移除 `for (loadOffset ...)` 循环后的搬运代码：每个线程只从 `A` 读取 1 个 `float4`、从 `B` 读取 1 个 `float4`。这意味着必须严格满足：

$$\text{numThreads} \times 4 = BM \times BK = BK \times BN$$

将 $\text{numThreads} = \frac{BM \cdot BN}{TM \cdot TN}$ 代入，立刻得出两条硬性约束：
1. $BM = BN$（必须为正方形块）；
2. $BM = BN = \frac{1}{4} \cdot BK \cdot TM \cdot TN$。

验证默认配置：$\frac{1}{4} \times 8 \times 8 \times 8 = 128 = BM = BN$，刚好严丝合缝！

**源码隐藏陷阱**：查看 `src/runner.cu` 中 `runSgemmVectorize` 的 `else` 分支（当 $M < 128$ 或 $N < 128$ 时回退到 $BM = 64, BN = 64, BK = 8, TM = 8, TN = 8$）：此时 `numThreads` $= (64 \times 64)/(8 \times 8) = 64$，每轮只能搬运 $64 \times 4 = 256$ 个 `float`，但 `As` 和 `Bs` 却各有 $64 \times 8 = 512$ 个 `float`，只搬运了一半！之所以 benchmark 没报错，是因为测试集合 `SIZE = {128, 256, 512, 1024, 2048, 4096}` 全部满足 $M, N \ge 128$，从未进入该分支。这也是为什么在 **Kernel 9（Autotuning）** 中，作者重新引入了 `rowStrideA` / `rowStrideB` 搬运循环以支持任意 $(BM, BN, BK, TM, TN)$ 参数组合。
{% enddetails %}

{% details 自测推导 2：Kernel 6 的寄存器占用与 SM Occupancy 上界估算（RTX A6000 / GA102） %}
在 $BM = BN = 128, BK = 8, TM = TN = 8$、每 Block 256 线程的配置下：
- 静态数组寄存器需求：
  - `threadResults[64]`：64 个 32-bit 寄存器；
  - `regM[8]` + `regN[8]`：16 个寄存器；
  - 指针、循环计数、`float4 tmp` 及地址中间变量：约 20–30 个寄存器；
  - 单线程总计约 **100–115 个寄存器**（远低于单线程 255 寄存器硬件上限，无 Register Spill）。
- 按 RTX A6000（GA102，每 SM 65,536 个 32-bit 寄存器、最大 1,536 驻留线程、最大 100 KiB SMEM）：
  - **寄存器限制**：$\lfloor 65536 / (256 \times 112) \rfloor = 2$ 个 Block/SM（即 512 线程/SM，Occupancy = $512 / 1536 = 33.3\%$，恰好每个 Sub-partition 常驻 4 个 Warp）。
  - **SMEM 限制**：每 Block 仅占 $(1024 + 1024) \times 4\text{ B} = 8\text{ KiB}$，最多可驻留 12 个 Block/SM，完全不是瓶颈。
- 注意：虽然 33.3% Occupancy 听起来不高，但每个 Sub-partition 已有 4 个 Warp 轮流发射高算术强度的 `FFMA`，已足以隐藏大部分 FMA 流水线延迟（4 周期）和大部分 SMEM 延迟；这也是为何作者在文末指出，后续还可以探索更大分块、降低冗余占用率或引入双缓冲来进一步压榨算力。
{% enddetails %}

<div markdown="1" class="callout">
**本章工程结论**：Kernel 6 通过**共享内存就地转置 `As`**（触发 `LDS.128`）与 **`reinterpret_cast<float4 *>` 对齐承诺**（触发 `LDG.E.128` / `STG.E.128`），在搬运字节数完全不变的前提下，将内层 SMEM 加载指令压缩 60%、GMEM 访存指令压缩 75%，把性能从 **68.7% cuBLAS** 推进至 **78.4% cuBLAS（18.24 TFLOP/s）**。同时，我们在模 32 审计中精确定位了 `Bs` 的 2-Way `LDS.128` 冲突与 `As` 转置写的 2-Way `STS` 冲突——下一章将直面这两处冲突，看看消除 Bank Conflict 的尝试（Kernel 7 & 8）为何在实测中演变成一次发人深省的“负优化”复盘。
</div>
