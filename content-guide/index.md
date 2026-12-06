从 **309 GFLOP/s（1.3% cuBLAS）** 到 **21,779 GFLOP/s（93.7% cuBLAS）**——Simon Boehm 在 NVIDIA RTX A6000 上用 12 个递增演化的 CUDA Kernel，完整揭示了现代 GPU 上 FP32 矩阵乘法（SGEMM：$C = \alpha A B + \beta C$）如何逐层击穿全局显存带宽墙、片上共享内存吞吐墙、指令发射延迟墙与寄存器分配瓶颈。本精学版以 GPU 微架构为第一视角，先给出全系列性能跃迁天梯与硬件基准，再彻底拆解基准测试框架（`sgemm.cu`、`cuBLAS_sgemm.cu`、`src/runner.cu`）背后的计时严谨性、列主序零拷贝恒等式与编译期分块约束。

<div data-widget="sgemm-ladder"></div>

## 性能全景：12 个 Kernel 如何逐层逼近 cuBLAS

![RTX A6000 4096×4096 FP32 SGEMM 12 个 Kernel 与 cuBLAS 性能对比](/assets/images/benchmark_results.png)

在 $M = N = K = 4096$ 的 FP32 SGEMM 基准测试中，不同优化并非线性叠加，而是严格遵循**“识别当前主导瓶颈 → 消除它 → 暴露下一层级硬件瓶颈”**的迭代路径。下表将全部 12 个 Kernel 与 cuBLAS 按演进阶段归类，标出每一步被击穿的瓶颈与新暴露的瓶颈：

| 阶段 | Kernel | 4096³ 算力 (GFLOP/s) | 相对 cuBLAS | 本步核心硬件动作 | 击穿的瓶颈 → 新暴露的瓶颈 |
| :--- | :--- | ---: | ---: | :--- | :--- |
| 基线 | **K1: Naive** | `309.0` | 1.3% | 每线程算 1 个 $C_{ij}$，`threadIdx.x` 沿行跨步 | 基准线 → **非合并 GMEM 访问**（32× 有效带宽浪费） |
| 访存合并 | **K2: GMEM Coalescing** | `1986.5` | 8.5% | 交换 `x/y` 映射，令同 Warp 连续读 $B$ 行 | 非合并访存（+6.4×） → **无数据复用的 GMEM 带宽墙** |
| 片上缓存 | **K3: SMEM Caching** | `2980.3` | 12.8% | $32 \times 32$ 瓦片搬入 SMEM，块内复用 32× | GMEM 重复加载（+1.5×） → **SMEM 指令吞吐 / MIO 队列阻塞** |
| 寄存器复用 | **K4: 1D Blocktiling** | `8474.7` | 36.5% | 每线程沿 $M$ 维算 `TM=8` 个输出，复用 $B_s$ | $B_s$ 读压力降 8×（+2.8×） → **$A_s$ 读压力与低算术强度** |
| 外积最大化 | **K5: 2D Blocktiling** | `15971.7` | 68.7% | 每线程算 `TM×TN=8×8` 外积块，双端寄存器复用 | SMEM 读次数降 8×（+1.9×） → **标量 32-bit 访存指令数过多** |
| 向量化 | **K6: Vectorized Mem** | `18237.3` | 78.4% | `float4`（128-bit）访存 + $A_s$ 共享内存转置 | `LDG.32/LDS.32` 指令发射墙 → **固定超参与 Bank Conflict** |
| 负优化对照 | **K7: Linearize** | `16213.4` | 69.7% | 重排映射尝试消除 SMEM Bank Conflict | 消除冲突，但**破坏 `LDS.128` 与增加地址算术开销**（反降） |
| 负优化对照 | **K8: Extra-Col Offset** | `16459.2` | 70.8% | $B_s$ 增设 Padding 列错开 Bank 模 32 | 消除冲突，但**打破 16B 对齐退化为标量加载**（反降） |
| 架构适配 | **K9: Autotuning** | `19721.0` | 84.8% | 模板化 `BM/BN/BK/TM/TN` + 网格搜索 | 手拍超参次优（+8.1%） → **缺乏 Warp 级局部性与寄存器调度** |
| 三级分块 | **K10: Warptiling** | `21779.3` | 93.7% | Block → Warp → Thread 三级分块映射 | Warp 级数据局部性与指令并行度逼近硬件极限 |
| 流水探索 | **K11: Double Buffering** | `17278.3` | 74.3% | 半块 Warp 分工双 SMEM 缓冲（`11_kernel`） | 同步双缓冲三阶段屏障墙 + 寄存器膨胀导致回落 |
| 异步原型 | **K12: `cp.async` Pipeline** | `—` | `—` | Ampere `cuda::memcpy_async` + 双 `cuda::barrier` | 矩阵 A 标量 `cp.async.ca` 与双同步墙揭示 CUTLASS 演进 |
| 闭源上限 | **K0: cuBLAS FP32** | `23249.6` | 100.0% | NVIDIA 汇编级调优（SASS 调度 + 预取流水） | 全精度 FP32 CUDA Core 工程参考极限 |

<div markdown="1" class="callout">

**为什么 FP32 矩阵乘法理论上极度 Compute-Bound，朴素实现却卡死在 1.3%？**  
矩阵乘法的计算量按 $O(N^3)$ 增长，而最小必需访存量仅按 $O(N^2)$ 增长。对 $4096^3$ FP32 SGEMM 而言，理论算术强度高达 **512 FLOP/Byte**，是 RTX A6000 Roofline 拐点（~40 FLOP/Byte）的 **12 倍以上**。但在 GPU 执行模型中，**硬件不会自动替你实现 $O(N)$ 级别的数据复用**——如果不在编程层面显式构建 `GMEM → L2 → SMEM → Register File` 四级存储层次并满足 Warp 合并与向量化约束，实际有效算术强度会暴跌至不足 `0.25 FLOP/Byte`，整张 GPU 98% 以上的周期都在空等显存事务返回。

</div>

---

## RTX A6000（Ampere GA102）微架构约束与 Roofline 推导

整个优化工作流建立在 **NVIDIA RTX A6000（GA102，Compute Capability 8.6）** 的物理边界之上。理解下表中的每一项硬件配额，尤其是 **GA102（CC 8.6）与数据中心 A100（GA100，CC 8.0）之间的关键差异**，才能理解 `src/runner.cu` 中为何两张卡需要截然不同的分块参数：

| 微架构资源维度 | RTX A6000（GA102, CC 8.6） | A100（GA100, CC 8.0）对照 | 对 SGEMM Kernel 设计的硬约束 |
| :--- | :--- | :--- | :--- |
| SM 数量 | 84 SMs | 108 SMs | $4096^2$ 配 $128 \times 128$ 瓦片共 $1024$ Blocks，在 84 SM 上约 12.2 波（Wave） |
| 每 SM FP32 单元 | 128（4 Sub-partitions × 32） | 64（4 Sub-partitions × 16） | GA102 单 SM 的 FP32 算力密度是 GA100 的 **2 倍** |
| FP32 算力参考 | 30.0–30.9 TFLOP/s（Boost 38.7） | 19.5 TFLOP/s | 决定纯计算下界与 Roofline 水平顶线 |
| 全局显存带宽 | 768 GB/s（GDDR6, 384-bit） | 1,555–2,039 GB/s（HBM2e） | **A6000 的算力/带宽比是 A100 的 ~4 倍**，因此 A6000 更渴求大瓦片高算术强度 |
| 每 SM 寄存器堆 | 65,536 × 32-bit（256 KB） | 65,536 × 32-bit（256 KB） | 单线程上限 255 寄存器；若每线程用 128 寄存器，每 SM 最多驻留 512 线程 |
| 每 SM 共享内存上限 | 100 KB（128 KB 统一 L1/SMEM） | 164 KB（192 KB 统一 L1/SMEM） | 制约双缓冲（K11/K12）时的并发 Block 数 |
| 每 SM 最大线程数 | **1,536 线程（48 Warps）** | **2,048 线程（64 Warps）** | 决定每 SM 理论最大 Occupancy 基准分母 |
| 每 SM 最大 Block 数 | 16 Blocks | 32 Blocks | 防止过小 Block 无法填满 SM |
| Roofline 拐点（FP32） | **~39.1–40.2 FLOP/Byte** | **~10–12.5 FLOP/Byte** | 算术强度低于拐点必受 GMEM 带宽限制（Memory-Bound） |

{% details 完整推导：4096 × 4096 FP32 SGEMM 的 Roofline 拐点与理论时间下界 %}

对于矩阵乘法 $C = \alpha A B + \beta C$，设 $M = N = K = 4096$，数据类型为 FP32（4 Bytes/元素）：

1. **总浮点运算量（FLOPs）**：
   - 每个输出元素 $C_{ij}$ 需执行 $K$ 次乘加（FMA，每次计 2 FLOPs），外加 $\alpha \cdot \text{acc} + \beta \cdot C_{ij}$ 约 2–3 FLOPs：
   $$\text{FLOPs}_{\text{exact}} = 2MNK + 2MN \approx 2 \times 4096^3 = 137.439 \times 10^9\text{ FLOP} \approx 137.4\text{ GFLOP}$$
   （注意 `sgemm.cu` 第 241 行采用行业标准近似 `2 * m * n * k`，与精确值相差仅 $2MN / (2MNK) = 1/K = 0.024\%$。）

2. **理论最小全局显存传输量（假设片上缓存无限大、每个元素仅搬运一次）**：
   - 读入 $A$（$MK$）、读入 $B$（$KN$）、读入原始 $C$（当 $\beta \neq 0$ 时为 $MN$）、写回结果 $C$（$MN$）：
   $$\text{Bytes}_{\min} = 4 \times (MK + KN + 2MN) = 4 \times 4 \times 4096^2 = 268{,}435{,}456\text{ B} \approx 268.4\text{ MB}$$

3. **问题固有的最大理论算术强度（Arithmetic Intensity）**：
   $$I_{\text{problem}} = \frac{2MNK}{4(MK + KN + 2MN)} = \frac{N}{8} = \frac{4096}{8} = 512\text{ FLOP/Byte}$$

4. **RTX A6000 硬件 Roofline 拐点（Ridge Point）与理想时间下界**：
   - 按原文引用的 30 TFLOP/s 持续算力与 768 GB/s 带宽计算：
   $$I_{\text{ridge}} = \frac{30 \times 10^{12}\text{ FLOP/s}}{768 \times 10^9\text{ B/s}} = 39.06\text{ FLOP/Byte}$$
   - 纯计算最短耗时：$T_{\text{compute}} = \frac{137.44\text{ GFLOP}}{30{,}000\text{ GFLOP/s}} \approx 4.58\text{ ms}$
   - 纯访存最短耗时：$T_{\text{memory}} = \frac{268.4\text{ MB}}{768\text{ GB/s}} \approx 0.35\text{ ms}$
   - 实测对照：cuBLAS 在该矩阵上跑出 `23,249.6 GFLOP/s`，耗时约 **$5.91\text{ ms}$**，整卡读入约 500 MB GMEM（复用效率已接近理论极限，性能受限于指令级流水与功耗频率墙）；而 K1 Naive 仅 `309 GFLOP/s`，耗时高达 **$445\text{ ms}$**！

{% enddetails %}

---

## 基准测试框架深度剖析：`sgemm.cu`、`cuBLAS_sgemm.cu` 与 `src/runner.cu`

在写第一行 Kernel 之前，基准测试框架本身的设计质量直接决定我们能否测出真实硬件性能、避免伪优化与隐藏 Bug。以下从三个硬件工程维度拆解仓库的测试底座。

### 1. Row-Major 与 Column-Major 的零拷贝恒等式（`cuBLAS_sgemm.cu` & `runCublasFP32`）

C/C++ 与本项目所有手写 Kernel 均采用**行主序（Row-Major）**布局，而 `cublasSgemm` / `cublasGemmEx` 默认采用 Fortran 风格的**列主序（Column-Major）**布局。如果每次调用 cuBLAS 前都显式转置矩阵，既破坏对比公平性又平白浪费显存带宽。

`src/runner.cu` 的 `runCublasFP32` 与独立测试 `cuBLAS_sgemm.cu` 采用了经典的**操作数交换恒等式**：

```cpp
// src/runner.cu (Lines 508-516)
void runCublasFP32(cublasHandle_t handle, int M, int N, int K, float alpha,
                   float *A, float *B, float beta, float *C) {
  // 行主序 A(M×K) 在列主序眼中即 A^T(K×M, ld=K)
  // 行主序 B(K×N) 在列主序眼中即 B^T(N×K, ld=N)
  // 计算 C^T = α * B^T * A^T + β * C^T，落盘后按行主序解读恰好为 C = α * A * B + β * C
  cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_32F,
               N, A, CUDA_R_32F, K, &beta, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
               CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
```

{% details 严密索引证明：为何交换 (B, A) 参数顺序无需任何物理转置？ %}

设行主序存储的矩阵 $A \in \mathbb{R}^{M \times K}$ 在线性内存数组 `ptrA` 中的偏移规则为：
$$\text{ptrA}[r \cdot K + c] = A_{r, c}, \quad 0 \le r < M,\; 0 \le c < K$$

当 cuBLAS 以列主序、Leading Dimension $= K$ 解读同一块内存 `ptrA` 时，它看到的矩阵 $\tilde{A} \in \mathbb{R}^{K \times M}$ 满足：
$$\tilde{A}_{c, r} = \text{ptrA}[c + r \cdot K] = A_{r, c} \implies \tilde{A} = A^T$$

同理，对于行主序的 $B \in \mathbb{R}^{K \times N}$（`ld = N`）和 $C \in \mathbb{R}^{M \times N}$（`ld = N`），列主序视角下分别看到：
$$\tilde{B} = B^T \in \mathbb{R}^{N \times K}, \qquad \tilde{C} = C^T \in \mathbb{R}^{N \times M}$$

因此调用 `cublasGemmEx(..., m_col=N, n_col=M, k_col=K, ..., B, ld=N, A, ld=K, ..., C, ld=N)` 执行的数学运算是：
$$\tilde{C}_{\text{new}} = \alpha \tilde{B} \tilde{A} + \beta \tilde{C} = \alpha B^T A^T + \beta C^T = (\alpha A B + \beta C)^T$$

由于 $\tilde{C}_{\text{new}}$ 以列主序写入 `ptrC`，C++ 代码再按行主序读取 `ptrC` 时再次等价转置一次，恰好得到：
$$C_{\text{new}} = \left((\alpha A B + \beta C)^T\right)^T = \alpha A B + \beta C$$

**额外注意计算模式标志**：`runCublasFP32` 显式传入 `CUBLAS_COMPUTE_32F`（而非 `FAST_TF32` 或 `FAST_16BF`），即使算法标志位写了 `CUBLAS_GEMM_DEFAULT_TENSOR_OP`，在 `CUBLAS_COMPUTE_32F` 约束下 cuBLAS 仍严格执行全精度 IEEE-754 FP32 FFMA（使用 FP32 CUDA Core 而非 Tensor Core），从而与手写 FP32 Kernel 保持绝对公平的算力基线。

{% enddetails %}

---

### 2. GPU 精确计时、预热与数值验证陷阱（`sgemm.cu`）

GPU Kernel 启动是**异步（Asynchronous）**的，用 CPU `gettimeofday` 包裹 `kernel<<<...>>>()` 而不做同步只会测出微秒级的 API 入队时间。`sgemm.cu` 构建了一套工业级最小测试闭环：

| 机制 | `sgemm.cu` 中的实现方式 | 解决的工程隐患 |
| :--- | :--- | :--- |
| **GPU 流内事件计时** | `cudaEventRecord(beg)` → 50 次循环 → `cudaEventRecord(end)` → `cudaEventSynchronize(end)` | 在 GPU 命令队列硬件时间戳层计时，剔除 Host 侧调度与驱动延迟噪声 |
| **预热兼正确性校验** | 计时前先跑 1 次 cuBLAS + 1 次目标 Kernel，调用 `verify_matrix(C_ref, C, m*n)`（容差 `0.01`） | 既避免首次启动冷缓存/JIT 加载污染计时，又在第一时间拦截越界、同步缺失或索引错误 |
| **非零非一标量系数** | `alpha = 0.5f, beta = 3.0f` | 避免 `alpha=1, beta=0` 掩盖写回阶段遗漏 `beta * C[...]` 或标量缩放错误 |
| **免重置 50 次连跑** | 循环内连续更新 `dC`，测完当前 `size` 后再以 `cudaMemcpyDeviceToDevice` 恢复 `dC = dC_ref` | 消除 50 次显存清零开销；50 轮后最大幅值约 $3^{50} \approx 7.2 \times 10^{23} \ll 3.4 \times 10^{38}$（无 FP32 溢出风险） |
| **小矩阵失败转储** | 校验失败且 $m \le 128$ 时，将 $A, B, C, C_{\text{ref}}$ 写入 `matrixValidationFailure.txt` | 方便肉眼定位某一行/列或某个 Tile 边界的索引偏差 |

> **上游代码巡检注记**：在独立小示例 `cuBLAS_sgemm.cu` 第 335 行打印 $m \times k$ 矩阵 $A$ 时，源码写作 `a[i * m + j]`（应为 `a[i * k + j]`）；这仅影响该独立示例的终端打印，主基准框架 `sgemm.cu` 与 `src/runner.cu` 无此问题。

---

### 3. `src/runner.cu` 的启动几何演进与编译期量化守卫

横向对比 `src/runner.cu` 中全部 12 个 Kernel 的 Launch Configuration，可以直接看到 CUDA SGEMM 线程映射思想的完整演进：

| Kernel 组 | `blockDim`（每 Block 线程数） | `gridDim` 轴序 | 关键配置演进与设计意图 |
| :--- | :--- | :--- | :--- |
| **K1** | `(32, 32)` = 1024 | `(M/32, N/32)` | 二维 Block；`threadIdx.x` 错绑到行导致非合并访存 |
| **K2–K3** | `1024`（一维） | `(M/32, N/32)` | 展平为一维线程号便于精确掌控 Warp 内行/列切分；K3 调用 `cudaFuncSetAttribute` 请求最大 SMEM 切分（`cudaSharedmemCarveoutMaxShared`） |
| **K4** | `(64×64)/8 = 512` | **`(N/BN, M/BM)`** | `gridDim.x` 改为沿 $N$ 维分布，提升行主序写回与 L2 局部性；每线程负责 8 个输出 |
| **K5–K8** | `(128×128)/(8×8) = 256` | `(N/BN, M/BM)` | 每线程负责 64 个输出；当 $M < 128$ 或 $N < 128$ 时动态回退到 `BM=BN=64` 规避无边界检查的越界 |
| **K9** | `256`（`K9_NUM_THREADS`） | `(N/128, M/128)` | `BK` 从 8 扩至 16 提升单轮计算/同步比；引入 6 条 `static_assert` 消除 Tile 量化与非对齐向量加载 |
| **K10** | **`128`**（4 Warps） | `(N/128, M/128)` | 降为 128 线程、每 Warp 负责 `WM×WN = 64×64`，换取充裕的每线程寄存器额度（最高支持多子瓦片迭代） |
| **K11** | `256`（128 搬运 + 128 计算） | `(N/256, M/128)` | 线程块按职责对半拆分（Warp Specialization 雏形），所有加载约束改以 `NUM_THREADS / 2` 校验 |
| **K12** | `128`（4 Warps） | `(N/128, M/128)` | 沿用 K10 最优 Warptiling 几何参数叠加双缓冲探索 |

{% details 源码深读：K9–K12 中 9 条 static_assert 的硬件对齐含义 %}

在 `runSgemmWarptiling`（K10）及 K9/K11/K12 中，`src/runner.cu` 在编译期强制校验了以下三类不变量——每一条都对应一条具体的硬件对齐或零分支条件：

1. **Block → Warp 整除划界**（保证没有半个 Warp 跨出 Block 边界）：
   $$\text{BN} \bmod \text{WN} = 0,\quad \text{BM} \bmod \text{WM} = 0,\quad \frac{\text{BN}}{\text{WN}} \cdot \frac{\text{BM}}{\text{WM}} = \frac{\text{NUM\_THREADS}}{32}$$
2. **Warp → Warp-Subtile → Thread 整除划界**（每 Warp 32 线程经 `WMITER × WNITER` 次迭代无重叠铺满 `WM × WN`）：
   $$\text{WMITER} = \frac{\text{WM} \cdot \text{WN}}{32 \cdot \text{TM} \cdot \text{TN} \cdot \text{WNITER}} \in \mathbb{Z}^+,\quad \text{WM} \bmod \text{WMITER} = 0,\quad \text{WN} \bmod \text{WNITER} = 0$$
3. **128-bit (`float4`) 向量化 GMEM → SMEM 搬运无尾行碎片**：
   - 每个线程单条 `LDG.E.128` 加载 4 个 `float`（16 Bytes），全 Block 一轮搬运 `NUM_THREADS × 4` 个 `float`：
   $$(\text{NUM\_THREADS} \times 4) \bmod \text{BK} = 0,\qquad (\text{NUM\_THREADS} \times 4) \bmod \text{BN} = 0$$
   $$(\text{BM} \cdot \text{BK}) \bmod (4 \cdot \text{NUM\_THREADS}) = 0,\qquad (\text{BN} \cdot \text{BK}) \bmod (4 \cdot \text{NUM\_THREADS}) = 0$$
   一旦满足这些整除关系，搬运循环内部彻底消灭 `if (row < BM)` 之类的尾行判断分支，编译器得以直接发射紧凑无分支的 `LDG.E.128` 与 `STS` 指令序列。

{% enddetails %}

---

## 本站阅读路线建议

- **追求直观硬件洞察**：直接留在当前 **交互精学版**，按 `Part 1 (K1)` → `Part 12 (K12)` 顺序推进，每章配齐微架构推导、Roofline / Bank Conflict / Warp 映射交互实验与源码 diff 拆解。
- **需要核对原著表述或查阅完整可编译源码**：随时点击右上角 **完整译文版**，无缝切换至对应章节的 Simon Boehm 原文逐段精译与完整上游 `.cuh` 源码清单。

接下来，让我们进入 **Part 1：Kernel 1（Naive）**，从最直观的 15 行 CUDA 矩阵乘法出发，亲眼看看为什么它只跑出了理论峰值的 1%。
