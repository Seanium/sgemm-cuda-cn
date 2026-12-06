从 **309.0 GFLOP/s**（1.3% cuBLAS）到 **21,779.3 GFLOP/s**（93.7% cuBLAS），Simon Boehm 在 NVIDIA RTX A6000 上用 12 个递进演化的 CUDA Kernel，完整拆解了 FP32 广义矩阵乘法（SGEMM：$C = \alpha A B + \beta C$）如何逐层击穿全局显存合并瓶颈、带宽墙、共享内存指令吞吐墙与寄存器调度瓶颈（原著工作日志见 [siboehm.com/CUDA-MMM](https://siboehm.com/articles/22/CUDA-MMM)）。本总览先通过交互天梯与 4096³ 实测全景定位各阶段的硬件瓶颈，再集中推导贯穿全书的算术强度、Bank Conflict 模运算与列主序零拷贝索引，最后给出基准框架拆解与本地编译剖析指南。

## 性能跃迁全景：12 个 Kernel 如何逼近 cuBLAS

**交互导览**：点击下方天梯中的任意 Kernel 条目，对比关键转折点的性能跃迁与停滞原因——重点观察 **K1 → K2**（仅交换线程索引带来 6.4× 跃升）、**K4 → K5**（二维寄存器外积翻倍至 68.7%）、**K6 vs K7/K8**（消除 Bank Conflict 反降的负优化对照）以及 **K10 vs K11**（半块双缓冲回落 20.7%），点击右侧链接可直接进入对应章节。

<div data-widget="sgemm-ladder"></div>

![RTX A6000 4096×4096 FP32 SGEMM 全系列 Kernel 与 cuBLAS 性能对比](/assets/images/benchmark_results.png)

在 NVIDIA RTX A6000（Ampere 架构）上测试 $M = N = K = 4096$ FP32 SGEMM 时，全部 Kernel 的优化严格遵循“**定位当前主导硬件瓶颈 → 消除该瓶颈 → 暴露下一级瓶颈**”的迭代路径。上游 `README.md` 基准表按 4096³ 实测 GFLOP/s 升序排列（因此 K7、K8、K11 排在 K6 之前）；下表按架构演进阶段重排，保留全部实测数值与相对 cuBLAS 百分比，并附上各章精读入口：

| 演进阶段 | Kernel 与精读入口 | 4096³ 算力 (GFLOP/s) | 相对 cuBLAS | 本步核心硬件动作 | 击穿的瓶颈 → 新暴露的瓶颈 |
| :--- | :--- | ---: | ---: | :--- | :--- |
| 基线 | [K1: Naive](k1-naive/) | `309.0` | 1.3% | 每线程算 1 个 $C_{ij}$，`threadIdx.x` 沿行跨步 | 基线 → 非合并 GMEM 访问（32× 扇区带宽浪费） |
| 访存合并 | [K2: GMEM Coalescing](k2-coalescing/) | `1986.5` | 8.5% | 重排 `x/y` 映射，同 Warp 连续读取 $B$ 行 | 非合并访存（+6.4×）→ 无片上复用的 GMEM 带宽墙 |
| 片上缓存 | [K3: SMEM Caching](k3-smem-blocking/) | `2980.3` | 12.8% | $32 \times 32$ 瓦片搬入 SMEM，块内复用 32× | GMEM 重复加载（+1.5×）→ SMEM 读指令吞吐与 MIO 队列阻塞 |
| 寄存器复用 | [K4: 1D Blocktiling](k4-1d-blocktiling/) | `8474.7` | 36.5% | 每线程沿 $M$ 维算 `TM=8` 输出，寄存器复用 $B_s$ | $B_s$ 读压力降 8×（+2.8×）→ $A_s$ 读压力与偏低算术强度 |
| 外积最大化 | [K5: 2D Blocktiling](k5-2d-blocktiling/) | `15971.7` | 68.7% | 每线程算 `TM×TN=8×8` 外积块，双端寄存器复用 | SMEM 读次数降 8×（+1.9×）→ 32-bit 标量访存指令数过多 |
| 向量化 | [K6: Vectorized Mem Access](k6-vectorize/) | `18237.3` | 78.4% | `float4` 128-bit 访存 + $A_s$ 共享内存转置 | `LDG.32/LDS.32` 指令发射墙 → 固定超参与 SMEM Bank Conflict |
| 负优化对照 | [K7: Avoid Bank Conflicts (Linearize)](k7-bank-conflicts/) | `16213.4` | 69.7% | 线性重排 $B_s$ 布局消除读侧 Bank Conflict | 消除读冲突，但破坏 `LDS.128` 并引入写冲突（反降 11.1%） |
| 负优化对照 | [K8: Avoid Bank Conflicts (Offset)](k8-bank-extra-col/) | `16459.2` | 70.8% | $B_s$ 增设 `extraCols=5` 填充列错开 Bank 模 32 | 破坏 16B 对齐退化为标量加载，引入 4-way 写冲突（反降 9.7%） |
| 架构适配 | [K9: Autotuning](k9-autotuning/) | `19721.0` | 84.8% | 模板化 `BM/BN/BK/TM/TN` + 网格搜索最优超参 | 手工分块次优（+8.1%）→ 缺少 Warp 级局部性与寄存器调度 |
| 三级分块 | [K10: Warptiling](k10-warptiling/) | `21779.3` | 93.7% | Block → Warp → Thread 三级分块映射 | Warp 级数据局部性与指令并行度逼近硬件极限 |
| 流水探索 | [K11: Double Buffering](k11-double-buffering/) | `17278.3` | 74.3% | 半块 Warp 错相分工双 SMEM 缓冲 | 三阶段屏障墙 + 寄存器并集膨胀压垮调度器（回落 20.7%） |
| 异步原型 | [K12: `cp.async` Pipeline](k12-double-buffering-async/) | `—` | `—` | Ampere `cuda::memcpy_async` + 双 `cuda::barrier` | 仓库未入榜实验分支，揭示向 CUTLASS / Tensor Core 的演进 |
| 闭源上限 | **K0: cuBLAS FP32** | `23249.6` | 100.0% | NVIDIA SASS 级指令调度与多级预取流水 | 全精度 IEEE-754 FP32 CUDA Core 工程参考上限 |

<div class="intuition-box">

<div class="box-label">第一性原理 · 为何理论上极度 Compute-Bound 的算法会卡死在 1.3%？</div>

矩阵乘法的浮点计算量按 $O(N^3)$ 增长，而最小必需显存读写量仅按 $O(N^2)$ 增长。对 $4096^3$ FP32 SGEMM，理论算术强度高达 **512 FLOP/Byte**，是 RTX A6000 Roofline 拐点（约 39.1 FLOP/Byte）的 **13 倍**。但 GPU 硬件不会自动把 $O(N^3)$ 次访问压缩成 $O(N^2)$ 次显存事务——若不在软件层显式构建 `GMEM → L2 → SMEM → Register File` 四级存储层次并满足合并与向量化约束，实际算术强度会暴跌至不足 `0.25 FLOP/Byte`，全卡 98% 以上周期都在等待显存返回。

</div>

---

## 核心微架构与数学框架：Roofline、分块算术强度与 Bank 模运算

全书 12 个 Kernel 的一切设计决策都受控于两个底层模型：**GA102 单 SM 物理配额**，以及**跨存储层级的算术强度与地址映射数学**。先在本章把这三组公式一次推透，后续每章只需直接代入参数即可预判性能走向。

### 1. RTX A6000（GA102, CC 8.6）vs A100（GA100, CC 8.0）物理配额

上游 `src/runner.cu` 在 K9、K10 中同时注释保留了 A100 与 A6000 两套截然不同的最优超参，其根源在于两颗 Ampere 芯片在 **FP32 算力/带宽比** 与 **SM 驻留上限** 上的结构差异：

| 微架构资源维度 | RTX A6000（GA102, CC 8.6） | A100（GA100, CC 8.0）对照 | 对 SGEMM 分块设计的硬约束 |
| :--- | :--- | :--- | :--- |
| SM 数量 | 84 SMs | 108 SMs | $4096^2$ 配 $128 \times 128$ 瓦片共 1,024 Blocks，在 84 SM 上约 12.2 波（Wave） |
| 每 SM FP32 单元 | 128（4 Sub-partitions × 32） | 64（4 Sub-partitions × 16） | GA102 单 SM 的 FP32 算力密度是 GA100 的 **2 倍** |
| FP32 算力参考 | 30.0–30.9 TFLOP/s（Boost 38.7） | 19.5 TFLOP/s | 原文下界取持续 30 TFLOP/s；决定 Roofline 水平顶线 |
| 全局显存带宽 | 768 GB/s（GDDR6, 384-bit） | 1,555–2,039 GB/s（HBM2e） | A6000 算力/带宽比约为 A100 的 **3–4 倍**，因此更依赖大瓦片抬高算术强度 |
| 每 SM 寄存器堆 | 65,536 × 32-bit（256 KB） | 65,536 × 32-bit（256 KB） | 单线程上限 255；每线程占 128 寄存器时单 SM 最多驻留 512 线程 |
| 每 SM 共享内存上限 | 100 KB（128 KB 统一 L1/SMEM） | 164 KB（192 KB 统一 L1/SMEM） | 制约双缓冲（K11/K12）时的并发 Block 数与单块静态 48 KB 上限 |
| SMEM Bank 结构 | 32 Banks × 4 Bytes / Bank | 32 Banks × 4 Bytes / Bank | 单周期最大 128 B/SM 吞吐，冲突度由跨度与 32 的最大公约数决定 |
| 每 SM 最大驻留线程数 | **1,536 线程**（48 Warps） | **2,048 线程**（64 Warps） | 决定单 SM 理论 Occupancy 的分母上限 |
| 每 SM 最大驻留 Block 数 | 16 Blocks | 32 Blocks | 防止过小线程块无法填满 SM 调度槽 |
| Roofline 拐点（FP32） | **39.1–40.2 FLOP/Byte** | **9.6–12.5 FLOP/Byte** | 有效算术强度低于拐点必落入 Memory-Bound 区 |

### 2. 三级算术强度公式：为什么必须做 Blocktiling + Threadtiling？

<div class="formula-card">

<div class="box-label">核心公式组 · 从问题上界到两级分块的算术强度演化</div>

设每个线程块计算 $B_M \times B_N$ 的 $C$ 瓦片（每次沿 $K$ 步进 $B_K$），每个线程在寄存器内累加 $T_M \times T_N$ 的子瓦片，FP32 元素占 4 Bytes：

$$
I_{\text{problem}} = \frac{2MNK}{4(MK + KN + 2MN)}, \qquad
I_{\text{GMEM}}(B_M, B_N) = \frac{B_M B_N}{2(B_M + B_N)}, \qquad
I_{\text{SMEM}}(T_M, T_N) = \frac{T_M T_N}{2(T_M + T_N)}
$$

- **GMEM 算术强度**与 $B_K$ 无关，仅由输出块尺寸 $(B_M, B_N)$ 决定；取 $B_M = B_N = 128$ 时，$I_{\text{GMEM}} = 32\text{ FLOP/B}$（逼近 A6000 拐点）。
- **SMEM 算术强度**完全由单线程寄存器瓦片 $(T_M, T_N)$ 决定：
  - K3（$T_M=1, T_N=1$）：$I_{\text{SMEM}} = 0.25\text{ FLOP/B}$（每 1 次 FMA 需 2 次 32-bit SMEM 读，彻底堵死 MIO 队列）。
  - K4（$T_M=8, T_N=1$）：$I_{\text{SMEM}} = 0.44\text{ FLOP/B}$（单侧复用提升 1.78×，总 SMEM 读减少至 9/16）。
  - K5（$T_M=8, T_N=8$）：$I_{\text{SMEM}} = 2.00\text{ FLOP/B}$（外积复用将 FMA / SMEM Load 推高至 **4.0 次 FMA/Load**，释放 15.97 TFLOP/s）。

</div>

{% details 完整代数推导：4096³ Roofline 拐点、理论耗时下界与分块算术强度化简 %}

**1. $M = N = K = 4096$ FP32 SGEMM 的问题上界与理论耗时**

- **总浮点运算量**：每个输出元素执行 $K$ 次 FMA（每次 2 FLOPs），外加 $\alpha \cdot \text{acc} + \beta \cdot C_{ij}$ 共 2–3 FLOPs：
  $$\text{FLOPs}_{\text{exact}} = 2MNK + 2MN \approx 2 \times 4096^3 = 137.439 \times 10^9\text{ FLOP} \approx 137.4\text{ GFLOP}$$
  （`sgemm.cu` 第 143 行采用行业标准近似 `2 * m * n * k`，与精确值偏差仅 $2MN / (2MNK) = 1/K = 0.024\%$。）
- **理论最小全局显存流量**（理想无限缓存，每元素仅搬运一次：读 $A$、读 $B$、读旧 $C$、写新 $C$）：
  $$\text{Bytes}_{\min} = 4 \times (MK + KN + 2MN) = 4 \times 4 \times 4096^2 = 268{,}435{,}456\text{ B} \approx 268.4\text{ MB}$$
- **问题固有最大算术强度**（方阵 $M = N = K$）：
  $$I_{\text{problem}} = \frac{2N^3}{4 \cdot 4N^2} = \frac{N}{8} = \frac{4096}{8} = 512\text{ FLOP/Byte}$$
- **RTX A6000 Roofline 拐点与耗时下界**（按持续 30 TFLOP/s 与 768 GB/s）：
  $$I_{\text{ridge}} = \frac{30 \times 10^{12}\text{ FLOP/s}}{768 \times 10^9\text{ B/s}} = 39.06\text{ FLOP/Byte}$$
  $$T_{\text{compute}} = \frac{137.44\text{ GFLOP}}{30{,}000\text{ GFLOP/s}} \approx 4.58\text{ ms}, \qquad T_{\text{memory}} = \frac{268.4\text{ MB}}{768\text{ GB/s}} \approx 0.35\text{ ms}$$
  对照实测：cuBLAS 跑出 `23,249.6 GFLOP/s`，耗时约 **5.91 ms**（已逼近持续算力上限，受指令流水与功耗频率墙约束）；而 K1 Naive 仅 `309.0 GFLOP/s`，耗时高达 **444.8 ms**。

**2. 为什么 GMEM 块级算术强度消去了 $B_K$？**

每沿 $K$ 维前进一步（步长 $B_K$），单个 Block 完成的计算量与从 GMEM 搬入 SMEM 的字节数分别为：
$$\text{FLOPs}_{\text{step}} = 2 B_M B_N B_K, \qquad \text{Bytes}_{\text{GMEM,step}} = 4 (B_M B_K + B_K B_N) = 4 B_K (B_M + B_N)$$
两者相除，公因子 $B_K$ 精确抵消：
$$I_{\text{GMEM}}(B_M, B_N) = \frac{2 B_M B_N B_K}{4 B_K (B_M + B_N)} = \frac{B_M B_N}{2(B_M + B_N)}$$
（注意 $B_K$ 虽不改变 GMEM 总流量，但增大 $B_K$ 可成比例减少循环次数与 `__syncthreads()` 同步开销，这正是 K9 将 `BK` 从 8 扩至 16 的原因。）

**3. 为什么 SMEM 算术强度由外积尺寸 $(T_M, T_N)$ 唯一决定？**

在单次内层 `dotIdx` 步（$k \in [0, B_K)$）中，单个线程需从 $A_s$ 读入长度为 $T_M$ 的列片段、从 $B_s$ 读入长度为 $T_N$ 的行片段，再执行 $T_M \times T_N$ 次 FMA 外积更新：
$$\text{FLOPs}_{\text{dot}} = 2 T_M T_N, \qquad \text{Bytes}_{\text{SMEM,dot}} = 4(T_M + T_N)$$
$$\implies I_{\text{SMEM}}(T_M, T_N) = \frac{2 T_M T_N}{4(T_M + T_N)} = \frac{T_M T_N}{2(T_M + T_N)}$$
当固定单线程输出预算 $T_M \cdot T_N = P$ 时，由均值不等式 $T_M + T_N \ge 2\sqrt{P}$，当且仅当 $T_M = T_N = \sqrt{P}$ 时分母最小、SMEM 算术强度达到极大值 $\frac{\sqrt{P}}{4}$——这正是 2D 方块分块（$8 \times 8$）远胜 1D 条状分块（$64 \times 1$）的几何本质。

{% enddetails %}

### 3. Shared Memory 32-Bank 模运算与 128-bit 对齐张力

在 K6–K8 的探索中，最反直觉的现象莫过于“**消除 Bank Conflict 后反而掉速 10%**”。用模 32 算术与 16 字节对齐条件可以一句话提前看穿本质：

<div class="formula-card">

<div class="box-label">核心公式组 · Bank 编号、冲突路数与向量化对齐判据</div>

Shared Memory 按 4 Bytes（1 个 `float`）轮询切分为 32 个独立 Bank，元素线性下标 $i$ 映射到的 Bank 编号为：

$$
\text{bank}(i) = i \bmod 32
$$

若同一 Warp 内 32 个线程（$\text{lane} \in \{0, 1, \dots, 31\}$）以恒定元素跨度 $S$ 访问 $\text{addr}(\text{lane}) = i_0 + \text{lane} \cdot S$，则同余方程 $\text{lane}_1 \cdot S \equiv \text{lane}_2 \cdot S \pmod{32}$ 在模 32 下的解数为 $\gcd(S, 32)$，因此该次访问的 **冲突路数**（Bank Conflict Degree）精确等于：

$$
\text{way}(S) = \gcd(S, 32), \qquad \text{独立命中 Bank 数} = \frac{32}{\gcd(S, 32)}
$$

与此同时，发射 128-bit 向量化访存指令（`LDS.128` / `STS.128`，一次传输 4 个 `float` = 16 Bytes）要求每次访问的首元素地址满足 **4-float 对齐**：

$$
S \equiv 0 \pmod{4}
$$

</div>

将这两条约束并列，立即暴露出 K8（Extra-Col Padding）的结构性死结：

| 行跨度 $S$（`float` 数） | 冲突路数 $\gcd(S, 32)$ | 命中独立 Bank 数 | `float4` 16B 对齐 ($S \bmod 4 = 0$) | 硬件后果 |
| :---: | :---: | :---: | :---: | :--- |
| `32` | **32-way** | 1 / 32 | 对齐 ✓ | 列访问完全串行化（32 拍完成） |
| `33`（`+1` Padding） | **1-way（无冲突）** | 32 / 32 | 破坏 ✗ | 标量 `LDS.32` 零冲突，但无法发射 `LDS.128` |
| `36`（`+4` Padding） | **4-way** | 8 / 32 | 对齐 ✓ | 满足 16B 对齐，但 $\gcd(36, 32) = 4$ 仍存在 4 路冲突 |
| `128`（K6 默认 `BN`） | **32-way**（按列） | 1 / 32 | 对齐 ✓ | 保持 `LDS.128`，且同 Warp 实际按行广播/分块访问可部分规避 |
| `133`（K8 `128 + 5`） | **1-way**（按列） | 32 / 32 | **破坏 ✗** | 奇数步长彻底破坏 16B 对齐，写回退化为标量并触发 4-way 写冲突 |

数学上，**任意满足 $S \equiv 0 \pmod 4$ 的跨度必有 $4 \mid \gcd(S, 32)$**，因此单纯依赖“加常量列宽 Padding”**不可能**同时实现全列无冲突与全局 16 字节对齐——真正兼顾两者的方案需要 XOR Swizzling（现代 CUTLASS / FlashAttention 的标准解法）或让 Warp 沿行方向连续向量加载（K6 / K10 的路径）。

---

## 基准测试框架深度剖析：`sgemm.cu`、`cuBLAS_sgemm.cu` 与 `src/runner.cu`

在逐个拆解 Kernel 源码之前，先核对仓库的测试与调度底座，确保后续所有性能曲线和正确性结论都有可信的测量前提。

### 1. 行主序与列主序的零拷贝恒等式（`src/runner.cu` & `cuBLAS_sgemm.cu`）

C/C++ 与本项目所有手写 Kernel 均采用**行主序（Row-Major）**存储，而 cuBLAS 沿袭 Fortran BLAS 约定采用**列主序（Column-Major）**。为避免每次对比前显式转置矩阵（既损耗带宽又破坏公平性），`src/runner.cu`（第 124–132 行）通过交换操作数顺序实现零拷贝调用：

```cpp
// src/runner.cu (Lines 124-132)
void runCublasFP32(cublasHandle_t handle, int M, int N, int K, float alpha,
                   float *A, float *B, float beta, float *C) {
  // cuBLAS uses column-major order. So we change the order of our row-major A &
  // B, since (B^T*A^T)^T = (A*B)
  // This runs cuBLAS in full fp32 mode
  cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_32F,
               N, A, CUDA_R_32F, K, &beta, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
               CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
```

{% details 严密索引证明：交换 (B, A) 为何零拷贝等价，以及 CUBLAS_COMPUTE_32F 的公平性保障 %}

设行主序存储的矩阵 $A \in \mathbb{R}^{M \times K}$ 在线性显存数组 `ptrA` 中的地址映射为：
$$\text{ptrA}[r \cdot K + c] = A_{r, c}, \quad 0 \le r < M,\; 0 \le c < K$$

当 cuBLAS 以列主序、Leading Dimension $= K$ 解读同一段连续内存 `ptrA` 时，它看到的矩阵 $\tilde{A} \in \mathbb{R}^{K \times M}$ 在第 $c$ 行、第 $r$ 列处取出的元素为：
$$\tilde{A}_{c, r} = \text{ptrA}[c + r \cdot K] = A_{r, c} \implies \tilde{A} = A^T$$

同理，对于行主序的 $B \in \mathbb{R}^{K \times N}$（`ld = N`）与 $C \in \mathbb{R}^{M \times N}$（`ld = N`），列主序视角下分别看到：
$$\tilde{B} = B^T \in \mathbb{R}^{N \times K}, \qquad \tilde{C} = C^T \in \mathbb{R}^{N \times M}$$

调用 `cublasGemmEx(..., m_col=N, n_col=M, k_col=K, ..., B, ld=N, A, ld=K, ..., C, ld=N)` 执行的矩阵运算为：
$$\tilde{C}_{\text{new}} = \alpha \tilde{B} \tilde{A} + \beta \tilde{C} = \alpha B^T A^T + \beta C^T = (\alpha A B + \beta C)^T$$

由于 $\tilde{C}_{\text{new}}$ 以列主序写回 `ptrC`，C++ 主机端按行主序解读 `ptrC` 时再次隐式转置，恰好恢复：
$$C_{\text{new}} = \left((\alpha A B + \beta C)^T\right)^T = \alpha A B + \beta C$$

**关于精度与硬件单元的公平性**：`src/runner.cu` 还提供了 `runCublasBF16`（`CUBLAS_COMPUTE_32F_FAST_16BF`）与 `runCublasTF32`（`CUBLAS_COMPUTE_32F_FAST_TF32`），启用 Tensor Core 可提速约 2.5×–4×。主基准 `runCublasFP32` 显式锁定 `CUBLAS_COMPUTE_32F`——即便算法提示写了 `CUBLAS_GEMM_DEFAULT_TENSOR_OP`，在 `CUBLAS_COMPUTE_32F` 约束下 cuBLAS 仍严格执行全精度 IEEE-754 FP32 FFMA（使用 FP32 CUDA Core），与手写 Kernel 站在完全一致的硬件起跑线上。

{% enddetails %}

### 2. GPU 精确计时、预热与数值验证闭环（`sgemm.cu`）

CUDA Kernel 启动默认异步返回，若直接用 CPU 墙钟时间包裹 `kernel<<<...>>>()` 而不做设备同步，测到的仅是微秒级入队延迟。`sgemm.cu` 在 168 行内构建了一套严密的基准测试闭环：

| 机制 | `sgemm.cu` 中的具体实现 | 解决的工程隐患 |
| :--- | :--- | :--- |
| **一次性显存池** | 直接按 `max_size = 4096` 分配 4 块 64 MB 缓冲区，循环测试 `{128, 256, 512, 1024, 2048, 4096}` | 消除反复 `cudaMalloc` 的分配抖动与冷页开销 |
| **GPU 流内事件计时** | `cudaEventRecord(beg)` → 50 次循环 → `cudaEventRecord(end)` → `cudaEventSynchronize(end)` | 在 GPU 命令队列硬件时间戳层计时，剔除 Host 调度与驱动延迟噪声 |
| **预热兼正确性校验** | 计时前先运行 1 次 cuBLAS + 1 次目标 Kernel，以 `verify_matrix`（容差 `0.01`）逐元素核对 | 既完成上下文与指令缓存预热，又第一时间拦截越界、屏障缺失或索引偏差 |
| **非平凡标量系数** | `alpha = 0.5f, beta = 3.0f` | 避免 `alpha=1, beta=0` 掩盖写回阶段遗漏缩放或覆盖旧 $C$ 的 Bug |
| **免重置 50 轮连跑** | 计时循环内连续更新 `dC`，测完当前 `size` 后以 `cudaMemcpyDeviceToDevice` 从 `dC_ref` 复原 | 省去 50 次清零开销；50 轮后幅值放大约 $3^{50} \approx 7.18 \times 10^{23} \ll 3.4 \times 10^{38}$（无 FP32 溢出） |
| **小矩阵错误转储** | 校验失败且 $m \le 128$ 时将 $A, B, C, C_{\text{ref}}$ 写入 `matrixValidationFailure.txt` | 方便直接定位某行、某列或 Tile 边界的索引错位 |
| **FLOPs 统计口径** | 第 143 行：`long flops = 2 * m * n * k` | 与 cuBLAS / 行业基准口径一致，在 $4096^3$ 时相对精确值误差仅 0.024% |

> **上游源码核查注记**：独立小示例 `cuBLAS_sgemm.cu` 第 64 行打印 $m \times k$ 矩阵 $A$（$m=2, k=3$）时写作 `a[i * m + j]`（正确行步长应为 `a[i * k + j]`）。该笔误仅影响调试打印输出，不影响传入 `cublasSgemm` 的显存数据，主基准 `sgemm.cu` 与 `src/runner.cu` 无此问题。

### 3. 启动几何演进与编译期 `static_assert` 量化守卫（`src/runner.cu`）

横向浏览 `src/runner.cu` 中全部 12 个 Kernel 的 Launch Configuration，可以直接追踪 CUDA SGEMM 线程映射范式的完整迁移：

| Kernel 组 | `blockDim`（每 Block 线程数） | `gridDim` 轴序 | 核心配置演化与硬件意图 |
| :--- | :--- | :--- | :--- |
| **K1** | `(32, 32)` = 1,024 | `(M/32, N/32)` | 二维 Block；`threadIdx.x` 错绑到行维度导致非合并访存 |
| **K2–K3** | `1024`（一维） | `(M/32, N/32)` | 展平为一维线程号精确控制行/列切分；K3 通过 `cudaFuncSetAttribute` 设置 `cudaSharedmemCarveoutMaxShared` |
| **K4** | `(64×64)/8 = 512` | **`(N/BN, M/BM)`** | `gridDim.x` 改沿 $N$ 维展开，提升行主序写回与 L2 缓存局部性；每线程算 8 输出 |
| **K5–K8** | `(128×128)/(8×8) = 256` | `(N/BN, M/BM)` | 每线程算 64 输出；$M < 128$ 或 $N < 128$ 时动态回退 `BM=BN=64` 规避无边界检查越界 |
| **K9** | `256`（`K9_NUM_THREADS`） | `(N/128, M/128)` | `BK` 由 8 扩至 16 降低同步频率；引入 6 条 `static_assert` 消除 Tile 量化与非对齐加载 |
| **K10** | **`128`**（4 Warps） | `(N/128, M/128)` | 缩减为 128 线程、每 Warp 负责 `WM×WN = 64×64`，换取充裕单线程寄存器额度 |
| **K11** | `256`（128 搬运 + 128 计算） | `(N/256, M/128)` | 线程块对半拆分尝试双缓冲，所有加载守卫改以 `NUM_THREADS / 2` 校验 |
| **K12** | `128`（4 Warps） | `(N/128, M/128)` | 沿用 K10 最优 Warptiling 几何参数叠加 `cp.async` 异步双缓冲原型 |

{% details 源码深读：K9–K12 中编译期 static_assert 守卫的三类硬件不变量 %}

在 `runSgemmWarptiling`（K10）及 K9/K11/K12 中，`src/runner.cu` 在编译期强制锁定三类整除约束，每一条都对应消除运行时分支或保障 128-bit 向量化访存的硬前提：

1. **Block → Warp 无缝划界**（保证没有半个 Warp 跨过 Block 边界）：
   $$\text{BN} \bmod \text{WN} = 0,\quad \text{BM} \bmod \text{WM} = 0,\quad \frac{\text{BN}}{\text{WN}} \cdot \frac{\text{BM}}{\text{WM}} = \frac{\text{NUM\_THREADS}}{32}$$
2. **Warp → Warp-Subtile → Thread 无重叠铺满**（每 Warp 32 线程经 `WMITER × WNITER` 次迭代精确覆盖 `WM × WN`）：
   $$\text{WMITER} = \frac{\text{WM} \cdot \text{WN}}{32 \cdot \text{TM} \cdot \text{TN} \cdot \text{WNITER}} \in \mathbb{Z}^+,\quad \text{WM} \bmod \text{WMITER} = 0,\quad \text{WN} \bmod \text{WNITER} = 0$$
3. **128-bit (`float4`) 向量搬运零尾行碎片**：
   - 每个线程单条 `LDG.E.128` 读入 4 个 `float`（16 Bytes），全 Block 一轮搬运 $4 \cdot \text{NUM\_THREADS}$ 个元素：
   $$(\text{NUM\_THREADS} \times 4) \bmod \text{BK} = 0,\qquad (\text{NUM\_THREADS} \times 4) \bmod \text{BN} = 0$$
   $$(\text{BM} \cdot \text{BK}) \bmod (4 \cdot \text{NUM\_THREADS}) = 0,\qquad (\text{BN} \cdot \text{BK}) \bmod (4 \cdot \text{NUM\_THREADS}) = 0$$
   满足这些整除条件后，GMEM → SMEM 搬运循环彻底消除 `if (row < BM)` 尾行分支，编译器可直接展开为紧凑无分支的 `LDG.E.128` + `STS` 指令序列。

{% enddetails %}

---

## 本地编译、运行与 Nsight Compute 性能剖析（上游 `README.md` 复现指南）

若希望在自己的 NVIDIA GPU 上复现基准测试或采集 Nsight Compute（`ncu`）硬件计数器，按上游 `README.md` 与 `Makefile` 流程执行以下 5 步：

1. **安装环境依赖**：需要 **CUDA Toolkit 12**、**Python**（配合 `matplotlib`、`seaborn`、`tabulate`、`black` 绘图与制表，详见仓库 `environment.yml`）、**CMake**（$\ge 3.19$）与 **Ninja**（或 Make）。
2. **配置目标 GPU Compute Capability**：前往 [NVIDIA CUDA GPUs](https://developer.nvidia.com/cuda-gpus) 查询本机架构代号，修改 `CMakeLists.txt` 中的目标算力参数（例如 A100 设为 `80`，RTX A6000 仓库默认值为 `86`）：
   ```cmake
   set(CUDA_COMPUTE_CAPABILITY 80)
   ```
3. **Release 模式构建**：
   ```bash
   mkdir build && cd build && cmake .. && cmake --build .
   ```
   （也可在仓库根目录运行 `make build`；切勿使用 `make debug` 测性能——`CMakeLists.txt` 在 Debug 模式下会追加 `-G;-src-in-ptx`，关闭绝大多数 NVCC 优化并摧毁吞吐。）
4. **运行指定 Kernel（编号 0–12，其中 0 为 cuBLAS FP32）**：
   ```bash
   DEVICE=<device_id> ./sgemm <kernel number>
   ```
5. **使用 [NVIDIA Nsight Compute](https://developer.nvidia.com/nsight-compute) (`ncu`) 采集全量微架构报告**（底层执行 `ncu --set full --export benchmark_results/kernel_<N>`）：
   ```bash
   make profile KERNEL=<kernel number>
   ```
   需要检查底层 PTX / SASS 汇编（如验证 `LDG.E.128`、`LDS.128` 与寄存器溢出）时，可直接使用 `Makefile` 内置的 `make cuobjdump` 导出 `build/cuobjdump.ptx` 与 `build/cuobjdump.sass`。

> 基准测试框架致谢：[wangzyon/NVIDIA_SGEMM_PRACTICE](https://github.com/wangzyon/NVIDIA_SGEMM_PRACTICE)。

---

## 开篇微架构自检与章节路线

{% details 工程自检 Q&A：进入 Kernel 1 前核对这 3 个核心判断 %}

**Q1：为何 `src/runner.cu` 中 A6000 选用 `BM=BN=128, TM=TN=8`，而 A100 的注释配置倾向更小的 `BM=64` 或 `TM=TN=4`？**  
A：RTX A6000（GA102）的 FP32 算力/带宽比约为 `39–40 FLOP/B`，是 A100（GA100，HBM2e 带宽高 2× 以上、单 SM FP32 核数减半，拐点仅 `10–12.5 FLOP/B`）的 **3–4 倍**。A6000 必须使用更大的 `BM×BN` 压低 GMEM 流量、并用更大的 `TM×TN` 喂饱单 SM 翻倍的 FP32 ALU；而 A100 带宽充裕且每 SM 支持 2,048 线程，较小分块即可跨过拐点并换取更高的 SM 占用率来隐藏指令延迟。

**Q2：K3（$32 \times 32$ SMEM 分块）已经把 GMEM 访问量降低了 32 倍，为何实测仍只有 2,980.3 GFLOP/s（12.8% cuBLAS）？**  
A：代入前文公式：K3 的 GMEM 算术强度升至 $I_{\text{GMEM}}(32, 32) = 8\text{ FLOP/B}$（仍低于 A6000 拐点 39.1），更重要的是每个线程只算 $T_M = T_N = 1$ 个输出，SMEM 算术强度仅 $I_{\text{SMEM}}(1, 1) = 0.25\text{ FLOP/B}$——每做 1 次 FMA 就发射 2 条 `LDS.32` 指令，迅速打满 SM 的 MIO 访存指令队列并产生大量 `Stall MIO Throttle`。这正是 K4/K5 必须引入线程级寄存器外积复用的直接原因。

**Q3：既然 `extraCols = 1` 能让 $\gcd(33, 32) = 1$ 彻底消除按列 Bank Conflict，为什么不能靠单纯列填充同时保留 `LDS.128`？**  
A：`LDS.128` 要求目标地址 16 字节对齐（即元素跨度 $S \equiv 0 \pmod 4$）。只要 $4 \mid S$，就有 $4 \mid \gcd(S, 32)$，按列跨步至少产生 4-way 冲突；反之，只要把 $S$ 调成奇数消除冲突，就必然破坏 4-float 对齐，迫使硬件或编译器退化为 4 条标量 32-bit 指令。

{% enddetails %}

<div class="takeaway">

**全书优化主线（三条正交轴）**：
1. **存储层次复用**（[K1](k1-naive/) → [K5](k5-2d-blocktiling/)）：合并 GMEM 事务 → 瓦片缓存至 SMEM → 寄存器二维外积，将瓶颈从显存带宽逐级推进到计算指令发射。
2. **指令宽度与对齐**（[K6](k6-vectorize/) → [K8](k8-bank-extra-col/)）：通过 `float4` 向量化与 $A_s$ 转置压低访存指令数，并用 K7/K8 两个负优化对照厘清 Bank Conflict 与 16B 对齐的真实权衡。
3. **三级分块与异步流水**（[K9](k9-autotuning/) → [K12](k12-double-buffering-async/)）：模板化自动调优 → Block/Warp/Thread 三级局部性映射（93.7% cuBLAS）→ 软件双缓冲与 `cp.async` 异步流水边界剖析。

需要核对 Simon Boehm 原文逐段表述或查阅完整 `.cuh` 源码时，可随时通过页面顶栏切换至 **完整译文版**。现在进入 **[Part 1：Kernel 1（Naive）](k1-naive/)**，从最朴素的 15 行 CUDA 矩阵乘法出发，定量剖析它为何只跑出硬件峰值的 1.3%。

</div>
