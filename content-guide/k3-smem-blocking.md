在 Kernel 2 中，我们通过一行线程索引重排修正了 Warp 内的内存访问模式，令全局内存（GMEM）读取实现 128 B 缓存行合并，吞吐暴涨 $6.4\times$。然而即便完全合并，每个线程仍在内层循环里反复直接向 GMEM 发起 $2K$ 次 `float` 读取。Kernel 3 引入 **Shared Memory Cache-Blocking（片上共享内存分块缓存）**，把一个 $32 \times 32$ 线程块所需的数据显式驻留在 SM 片上 SRAM 中复用 $32\times$，使 RTX A6000（$4096^3$）性能从 `1,986.5 GFLOP/s` 提升至 `2,980.3 GFLOP/s`（约占 cuBLAS 的 `12.8%`，原文早期测试为 `~2200 GFLOPS`，相对 K2 均为 `+50%`）。更关键的是，这一章揭示了一个反直觉的微架构真相：**消除 GMEM 重复访问后，真正的瓶颈转移到了片上共享内存的 MIO 指令发射队列上**。

## 1. GPU 存储层次与片上 SMEM 的硬件优势

在 NVIDIA Ampere（GA102，RTX A6000，Compute Capability 8.6）架构中，存储系统呈现严格的金字塔式层级分化——距离计算单元（CUDA Core）越近，容量越小，但带宽呈数量级攀升、访问延迟呈数量级下降：

![A100 GPU 内存层次结构示意图（来源：NVIDIA CUDA Refresher 博客）](/assets/images/memory-hierarchy-in-gpus.png)

将 RTX A6000（GA102, 84 SMs）各级存储的物理特征对照如下：

| 存储层级 | 物理位置与作用域 | RTX A6000 容量规格 | 典型访问延迟 | 聚合带宽量级 | 编程控制权 |
| --- | --- | --- | --- | --- | --- |
| **Register File（寄存器文件）** | SM 片上，线程私有 | `256 KB / SM`（`65,536 × 32-bit`） | ~1–4 cycles | `~100+ TB/s` | 编译器隐式分配 |
| **Shared Memory（SMEM）** | SM 片上，Block 内共享 | 与 L1 共享 `128 KB / SM`，SMEM 最高配至 `100 KB / SM`（单 Block 静态上限 `48 KB`） | ~20–30 cycles | `~12–16 TB/s`（Volta 实测 `12,080 GiB/s`） | **程序员显式管理（软件缓存）** |
| **L1 Data Cache** | SM 片上，SM 内共享 | 统一缓存中扣除 SMEM 后的剩余部分 | ~30 cycles | 与 SMEM 共享片上 SRAM 通道 | 硬件 LRU 自动替换 |
| **L2 Cache** | 芯片级共享，所有 SM 共享 | `6 MB` | ~200 cycles | `~2–3 TB/s` | 硬件自动管理 |
| **Global Memory（GDDR6）** | 片外显存，全 GPU 共享 | `48 GB` | ~400–600 cycles | `768 GB/s`（Volta 实测 `750 GiB/s`） | 程序员显式搬运 |

<div class="callout" markdown="1">
**核心洞察：为什么 K3 引入 SMEM 后只比 K2 快了 50%，而不是 32 倍？**

理论上，将 $32 \times 32$ 分块缓存在 SMEM 中可以把 GMEM 流量削减 $32\times$。但 K2 在实测中**已经受益于硬件 L1/L2 缓存的隐式复用**——同一 Block 内相邻 Warp 读取 $A$ 的同一行、$B$ 的同一列时，不少访存请求在 L1/L2 中直接命中。然而，硬件 L1 缓存存在缓存行驱逐（Cache Thrashing）与标签查找（Tag Lookup）开销，且无法保证跨 Warp 的确定性驻留；使用 SMEM 作为**软件可控片上缓存**后，我们可以严格锁定当前工作集，并消除冗余的 GMEM/L2 事务。至于为何加速仍止步于 `+50%`、算力停留在 `2.98 TFLOP/s`（远低于 `30.9 TFLOP/s` 峰值），答案藏在第 3 节的 SMEM 算术强度与第 5 节的 MIO 流水线停顿中。
</div>

### K1 → K2 → K3 关键硬件指标演进对照

| 演化维度 | Kernel 1（Naive） | Kernel 2（GMEM Coalescing） | Kernel 3（SMEM Blocking, $B=32$） |
| --- | --- | --- | --- |
| **Warp 内 GMEM 访问模式** | `A` 跨行广播、`B` 按列跨步（非合并） | `A` 同地址广播、`B` 连续行读取（合并） | 加载 `As`/`Bs` 均为连续 128 B 合并读取 |
| **每计算 1 个 $C$ 元素的 GMEM 加载次数** | $2K$ 次 `float` | $2K$ 次 `float`（依赖 L1 命中） | $\frac{2K}{32}$ 次 `float`（确定性缩减 $32\times$） |
| **GMEM 理论算术强度（$\text{AI}_{\text{GMEM}}$）** | $0.25\text{ FLOP/B}$ | $0.25\text{ FLOP/B}$（无缓存下界） | **$8.0\text{ FLOP/B}$** |
| **SMEM 理论算术强度（$\text{AI}_{\text{SMEM}}$）** | — | — | **$0.25\text{ FLOP/B}$（新瓶颈！）** |
| **实测性能（RTX A6000, $4096^3$）** | `309.0 GFLOP/s`（`1.3%`） | `1,986.5 GFLOP/s`（`8.5%`） | `2,980.3 GFLOP/s`（`12.8%`；原文早期测试 `~2200 GFLOPS`） |

## 2. 分块滑窗机制、双屏障同步与 Bank 访问分析

Kernel 3 将输出矩阵 $C$ 划分为若干 $32 \times 32$ 的子块（Tile），每个线程块（1024 线程 = 32 Warps）负责其中 1 个子块，每个线程仍只计算 $C$ 中的 1 个元素。沿归约维 $K$ 以步长 `BLOCKSIZE = 32` 滑动窗口：

![Shared Memory Cache-Blocking 分块滑窗计算示意图](/assets/images/cache-blocking.png)

### 完整核函数源码与 Host 启动配置

```cpp
template <const int BLOCKSIZE>
__global__ void sgemm_shared_mem_block(int M, int N, int K, float alpha,
                                       const float *A, const float *B,
                                       float beta, float *C) {
  const uint cRow = blockIdx.x;
  const uint cCol = blockIdx.y;

  __shared__ float As[BLOCKSIZE * BLOCKSIZE];
  __shared__ float Bs[BLOCKSIZE * BLOCKSIZE];

  const uint threadCol = threadIdx.x % BLOCKSIZE;
  const uint threadRow = threadIdx.x / BLOCKSIZE;

  A += cRow * BLOCKSIZE * K;                    // row=cRow, col=0
  B += cCol * BLOCKSIZE;                        // row=0, col=cCol
  C += cRow * BLOCKSIZE * N + cCol * BLOCKSIZE; // row=cRow, col=cCol

  float tmp = 0.0;
  for (int bkIdx = 0; bkIdx < K; bkIdx += BLOCKSIZE) {
    // 合并加载：同 Warp 内 threadRow 恒定，threadCol = 0..31 连续递增
    As[threadRow * BLOCKSIZE + threadCol] = A[threadRow * K + threadCol];
    Bs[threadRow * BLOCKSIZE + threadCol] = B[threadRow * N + threadCol];

    __syncthreads(); // 屏障 1：消除 RAW（写后读）数据冒险
    A += BLOCKSIZE;
    B += BLOCKSIZE * N;

    for (int dotIdx = 0; dotIdx < BLOCKSIZE; ++dotIdx) {
      tmp += As[threadRow * BLOCKSIZE + dotIdx] *
             Bs[dotIdx * BLOCKSIZE + threadCol];
    }
    __syncthreads(); // 屏障 2：消除 WAR（读后写）数据冒险
  }
  C[threadRow * N + threadCol] =
      alpha * tmp + beta * C[threadRow * N + threadCol];
}
```

上游 `src/runner.cu` 在启动该核函数前，额外调用了统一缓存切分 API：

```cpp
dim3 gridDim(CEIL_DIV(M, 32), CEIL_DIV(N, 32));
dim3 blockDim(32 * 32);
cudaFuncSetAttribute(sgemm_shared_mem_block<32>,
                     cudaFuncAttributePreferredSharedMemoryCarveout,
                     cudaSharedmemCarveoutMaxShared);
sgemm_shared_mem_block<32><<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
```

### 硬件执行路径拆解：合并、双屏障与零 Bank Conflict

1. **GMEM 阶段的双重完美合并（Coalescing）**：
   因为 `blockDim = 1024` 是一维线程块，第 $w$ 个 Warp 的 32 条线程对应 `threadIdx.x` $\in [32w, 32w+31]$。由于 `BLOCKSIZE = 32`，同一 Warp 内所有线程拥有完全相同的 `threadRow = w`，而 `threadCol` 恰好遍历 `0, 1, ..., 31`。
   - 读 `A[threadRow * K + threadCol]`：访问同一行的 32 个连续 `float`（128 B），对齐时仅触发 1 次 128 B 缓存行事务（4 个 32 B L2 Sector）。
   - 读 `B[threadRow * N + threadCol]`：同样访问连续 32 个 `float`（128 B），实现 100% 合并。
2. **为什么必须有两个 `__syncthreads()`？**
   SM 内的 32 个 Warp 由 4 个 Warp Scheduler 独立异步调度，彼此执行进度并不锁步：
   - **屏障 1（加载后、点积前）**：防止 **RAW（Read-After-Write）冒险**。若 Warp 0 率先写完自己那一行 `As`/`Bs` 就直接进入 `dotIdx` 循环，它会读取其他 Warp 尚未写完的 `Bs` 行，得到垃圾数据。
   - **屏障 2（点积后、下轮迭代前）**：防止 **WAR（Write-After-Read）冒险**。若 Warp 0 率先算完当前分块并跳回外层循环头部，把下一个 $K$ 分块覆盖写入 `As`/`Bs`，而慢速的 Warp 31 仍在读取旧分块做点积，结果立刻损坏。
3. **Shared Memory 32-Bank 访问验证（零 Bank Conflict！）**：
   SMEM 在硬件上被划分为 **32 个独立存储体（Bank）**，每个 Bank 宽度为 4 B（1 个 `float`），地址 `idx` 映射到 $\text{Bank}(\text{idx}) = \text{idx} \bmod 32$。检验同一 Warp（`threadRow` 固定，`threadCol` $= 0 \dots 31$）的 4 处 SMEM 访问：
   - 写 `As[threadRow * 32 + threadCol]`：$\text{Bank} = (32 \cdot \text{threadRow} + \text{threadCol}) \bmod 32 = \text{threadCol}$，32 条线程一对一命中 Bank `0..31` $\implies$ **无冲突**。
   - 写 `Bs[threadRow * 32 + threadCol]`：同理，命中 Bank `0..31` $\implies$ **无冲突**。
   - 读 `As[threadRow * 32 + dotIdx]`：32 条线程读取**完全相同的地址**，触发硬件 **1-to-32 Broadcast（广播机制）**，单事务完成 $\implies$ **无冲突**。
   - 读 `Bs[dotIdx * 32 + threadCol]`：$\text{Bank} = (32 \cdot \text{dotIdx} + \text{threadCol}) \bmod 32 = \text{threadCol}$，命中 Bank `0..31` $\implies$ **无冲突**。

<div class="callout" markdown="1">
**关键微架构结论**：Kernel 3 在 GMEM 上实现了 **100% 访存合并**，在 SMEM 上实现了 **0 Bank Conflict**！它跑得慢并不是因为写出了糟糕的访存模式，而是因为**算法层级的数据复用度（算术强度）触碰到了物理天花板**。
</div>

## 3. 算术强度逐级推导与 Roofline 瓶颈定位

仅看全局内存层的 Roofline 图像，就能直观看到 Kernel 3 与 cuBLAS 之间的结构性鸿沟：

![Kernel 3 的 Roofline 性能分析图](/assets/images/roofline_kernel_3.png)

图中有一个极其耐人寻味的现象：**Kernel 3 的实测显存带宽利用率甚至高于 cuBLAS，但最终算力却远远低于 cuBLAS**。原因在于二者的**算术强度（Arithmetic Intensity, AI）**相差超过一个数量级。下面我们把 GMEM 与 SMEM 两级存储的算术强度完整推导出来。

### 第一层推导：GMEM 算术强度（$\text{AI}_{\text{GMEM}}$）

设分块边长为 $B = \text{BLOCKSIZE} = 32$。在每一轮外层循环 `bkIdx` 中，单个 Thread Block 的工作量与 GMEM 流量为：
- **GMEM 读取字节数**：加载 $A_s$（$B \times B$ 个 `float`）与 $B_s$（$B \times B$ 个 `float`）：
  $$\text{Bytes}_{\text{GMEM}} = 2 \times B^2 \times 4\text{ B} = 8 B^2\text{ B}$$
- **浮点计算量**：$B^2$ 个输出元素，每个执行 $B$ 次 FMA（每次 FMA 含 1 次乘 + 1 次加 = $2\text{ FLOP}$）：
  $$\text{FLOPs} = 2 B^3\text{ FLOP}$$
- **GMEM 算术强度**：
  $$\text{AI}_{\text{GMEM}} = \frac{2 B^3}{8 B^2} = \frac{B}{4}$$

代入 $B = 32$，得到：

$$\text{AI}_{\text{GMEM}}(\text{K3}) = \frac{32}{4} = 8.0\text{ FLOP/Byte}$$

对照 RTX A6000 的硬件算力拐点（Ridge Point）：

$$\text{AI}_{\text{ridge, GMEM}} = \frac{30.9\text{ TFLOP/s}}{0.768\text{ TB/s}} \approx 40.2\text{ FLOP/Byte}$$

由于 $8.0 < 40.2$，哪怕理想状态下完全打满 `768 GB/s` 的 GDDR6 显存带宽，K3 的理论算力天花板也只有：

$$P_{\text{cap, GMEM}} = 8.0\text{ FLOP/Byte} \times 768\text{ GB/s} \approx 6.14\text{ TFLOP/s}$$

这解释了 Roofline 图中 K3 为何仍牢牢被压在左侧斜坡上，远不及 cuBLAS（$\text{AI} \approx 245\text{ FLOP/Byte}$，早已越过拐点进入右侧平台区）。

### 第二层推导：SMEM 算术强度（$\text{AI}_{\text{SMEM}}$）——真正的致命紧箍咒！

但实测 K3 甚至连 `6.14 TFLOP/s` 都没摸到，只跑到 `2.2–2.98 TFLOP/s`！为什么？因为瓶颈甚至还没轮到 GMEM，就已经被 **SMEM 算术强度** 锁死了！

看内层 `dotIdx` 循环的每一次迭代：
- 每个线程从 `As` 读 1 个 `float`（`4 B`），从 `Bs` 读 1 个 `float`（`4 B`），合计 `8 B` SMEM 流量；
- 执行 1 次 FMA = `2 FLOP`。

因此，Kernel 3 在片上共享内存层面的算术强度仅为：

$$\text{AI}_{\text{SMEM}}(\text{K3}) = \frac{2\text{ FLOP}}{2 \times 4\text{ B}} = 0.25\text{ FLOP/Byte}$$

估算 RTX A6000（或同级别 Volta/Ampere）的片上 SMEM 有效总带宽约为 `12–13 TB/s`（Volta 论文实测 `12,080 GiB/s` $\approx 12.97\text{ TB/s}$）。计算 SMEM 层的 Roofline 拐点与 K3 的 SMEM 算力封顶：

$$\text{AI}_{\text{ridge, SMEM}} = \frac{30.9\text{ TFLOP/s}}{12.97\text{ TB/s}} \approx 2.38\text{ FLOP/Byte}$$

$$P_{\text{cap, SMEM}} = 0.25\text{ FLOP/Byte} \times 12.97\text{ TB/s} \approx 3.24\text{ TFLOP/s}$$

**计算结果与实测高度吻合！** `3.24 TFLOP/s` 的理论 SMEM 带宽天花板（再扣除 `__syncthreads()` 与地址计算开销），精准框定了 K3 在 `2.2–2.98 TFLOP/s` 停滞不前的根本原因。

{% details 自测推导：如果直接把 BLOCKSIZE 从 32 扩大到 64，能打破 K3 的天花板吗？ %}
**不能，原因有二：**

1. **硬性线程数上限**：K3 采用“1 线程 = 1 输出元素”的映射，若 `BLOCKSIZE = 64`，单 Block 需要 $64 \times 64 = 4096$ 个线程，直接超过 CUDA 架构单 Block 最大 `1024` 线程的硬件硬上限，根本无法启动。
2. **即便放宽限制，SMEM 瓶颈依旧纹丝不动**：即使把单 Block 线程数保持在 1024、让每个线程加载 4 个元素进 SMEM 来扩大 $B$，从而提高 $\text{AI}_{\text{GMEM}} = B/4$，只要内层循环仍是“每次 FMA 读 2 个 SMEM 元素”，$\text{AI}_{\text{SMEM}}$ 就永远停留在 $0.25\text{ FLOP/Byte}$，算力依然被 SMEM 锁死在 `~3 TFLOP/s`！

唯一解法是**打破“1 线程算 1 个输出”的假设**，让每个线程把数据读进**寄存器文件**并在寄存器中复用，同时计算 $T_M$（1D）或 $T_M \times T_N$（2D）个输出元素。
{% enddetails %}

## 4. SM 资源边界、Occupancy 精确推导与“尖点行为”

在排查性能瓶颈时，CUDA 工程师最常怀疑的指标之一是 **Occupancy（占用率）**：

$$\text{Occupancy} = \frac{\text{Active Warps per SM}}{\text{Max Active Warps per SM}}$$

更高的占用率意味着 SM 上常驻的可调度 Warp 池更大，当部分 Warp 因访存（~400 cycles GMEM / ~25 cycles SMEM）或算术流水线延迟（4 cycles FMA）停顿时，Warp Scheduler 可以零开销切换到其他就绪 Warp 以隐藏延迟。

### RTX A6000（GA102, CC 8.6）逐项资源边界计算

编译 `3_kernel_shared_mem_blocking.cuh` 时加上 `--ptxas-options=-v`，得到编译器报告：`Used 37 registers, 8192 bytes smem, 400 bytes cmem[0]`。结合 `cudaGetDeviceProperties` 查询到的 GA102 硬件规格，以 **Block 为调度粒度** 计算三道硬边界：

| 约束资源 | GA102 单 SM 上限 | Kernel 3 单 Block 需求（含硬件对齐/运行时开销） | 单 SM 最大驻留 Block 数 |
| --- | --- | --- | --- |
| **共享内存（SMEM）** | `102,400 B`（100 KB） | `8,192 B`（`As`+`Bs`）+ `1,024 B`（CUDA Runtime 开销）= `9,216 B` | $\lfloor 102400 / 9216 \rfloor = \mathbf{11}$ |
| **线程 / Warp 数** | `1,536` 线程（`48` Warps） | `1,024` 线程（`32` Warps） | $\lfloor 1536 / 1024 \rfloor = \mathbf{1}$ |
| **寄存器文件（RF）** | `65,536` 个 32-bit 寄存器（`256 KB`） | 按 Warp 级 `256` 粒度向上取整：$\lceil \frac{37 \times 32}{256} \rceil \times 256 = 1280\text{ regs/warp}$，共 $1280 \times 32 = 40,960\text{ regs/block}$ | $\lfloor 65536 / 40960 \rfloor = \mathbf{1}$ |

三者取最小值：

$$\text{Active Blocks per SM} = \min(11, 1, 1) = 1$$

$$\text{Occupancy} = \frac{1 \times 32\text{ Warps}}{48\text{ Max Warps}} = 66.7\%$$

<div class="callout" markdown="1">
**容易忽略的硬件事实：寄存器文件容量远大于共享内存！**

在 GA102 架构中，单 SM 共享内存上限是 `100 KB`（静态单 Block 上限仅 `48 KB`），但单 SM 寄存器文件高达 $65536 \times 4\text{ B} = 262,144\text{ B}$ = **256 KiB**——是最大共享内存的 **2.56 倍**，且延迟更低、带宽高出近一个数量级！这也是为什么从 Kernel 4 开始，把核心累加与复用数组搬进寄存器能带来数倍性能爆发的硬件底气。
</div>

{% details 源码细节：为什么 37 个寄存器会向上取整到 1280？如果压到 32 个寄存器能提升占用率吗？ %}
在 NVIDIA GPU 中，寄存器并非按单线程逐个分配，而是以 **Warp 为单位、256 个寄存器为步长（reg allocation unit size = 256）** 切分给硬件寄存器槽位：
- 当编译器使用 `37` regs/thread 时，单 Warp 原始需求为 $37 \times 32 = 1184$，除以 `256` 得 `4.625`，向上取整为 `5` 个分配单元 $\implies 5 \times 256 = 1280$ regs/warp；单 Block 32 Warps 消耗 `40,960` 寄存器。
- 假设通过 `--maxrregcount=32` 将其压低到 `32` regs/thread，单 Warp 需 $32 \times 32 = 1024$（恰好 4 个单元），单 Block 需 `32,768` 寄存器，寄存器上限会放宽到 $\lfloor 65536 / 32768 \rfloor = 2$ 个 Block。
- **但依然无法提升占用率！** 因为单 Block 线程数高达 `1024`，而 GA102 单 SM 最大仅支持 `1536` 线程，线程上限依然把驻留 Block 数死死卡在 `1` 个（`66.7%` 占用率）。同时 `runner.cu` 中调用 `cudaSharedmemCarveoutMaxShared` 扩大 SMEM 配额也同理，因为 SMEM 本身就允许 11 个 Block，远不是当前瓶颈。
{% enddetails %}

### 66.7% 的占用率够用吗？——Volkov 的“尖点行为（Cusp Behaviour）”

`66.7%` 的占用率已经处于健康区间，它绝不是 K3 仅跑出 12.8% cuBLAS 性能的罪魁祸首。事实上，高占用率从来不是 GPU 性能的唯一目标。Vasily Volkov 在其经典 UC Berkeley 博士论文（*Understanding Latency Hiding on GPUs*, 2016）中基于利特尔法则（Little's Law：$\text{所需并发度} = \text{延迟} \times \text{吞吐}$）揭示了著名的 **Cusp Behaviour（尖点行为）**：

![V. Volkov 博士论文中的算术强度与占用率“尖点行为（Cusp Behaviour）”曲线](/assets/images/Cusp_behaviour.png)

这条曲线指明了 GPU 性能工程的一条铁律：
- **极低算术强度区间（纯 Memory-Bound）**：少量 Warp 发出足够多的在途访存请求即可打满显存带宽，无需极高占用率；
- **极高算术强度区间（纯 Compute-Bound，例如 cuBLAS 达到 `~245 FLOP/Byte`）**：只要单个线程内部拥有足够的指令级并行（ILP，如展开的独立 FMA 链）与中等数量的活跃 Warp，即可轻松隐藏 4 周期的 FMA 延迟，同样不需要 100% 占用率——这也是后续 Kernel 5/9/10 宁愿每线程吃掉上百个寄存器、把占用率降到 `25%–50%` 也要换取极高算术强度的理论依据；
- **唯有在 Roofline 拐点附近（尖点处）**，计算与访存两条流水线同时承压，才需要最高的占用率来同时掩盖两种延迟。

## 5. Nsight Compute 微架构剖析：LDS:FFMA = 2:1 与 MIO Throttle

为了彻底坐实瓶颈位置，我们直接查看 Nsight Compute 对 Kernel 3 的两张核心采样图表。

### 证据一：执行指令构成（Instruction Mix）

![Nsight Compute 采集的 Kernel 3 执行指令构成统计](/assets/images/kernel_3_profiler_instr_mix.png)

指令柱状图呈现压倒性的失衡：**`LDS`（Load from Shared Memory）的数量几乎是 `FFMA`（FP32 融合乘加）的 2 倍**，此外还夹杂着用于 $K$ 维指针偏移的 `IADD3`（三输入整数加法）。查看内层点积循环编译生成的 PTX 汇编代码，结构一目了然：

```cpp
ld.shared.f32   %f91, [%r8+3456];
ld.shared.f32   %f92, [%r7+108];
fma.rn.f32      %f93, %f92, %f91, %f90;
```

每执行 **1 条算术指令（`fma.rn.f32`）**，SM 都必须先发射 **2 条共享内存加载指令（`ld.shared.f32`）**。

### 证据二：Warp 停顿采样（Warp Stall Reasons）

![Nsight Compute 采集的 Kernel 3 Warp 停顿状态采样分布](/assets/images/kernel_3_profiler_warp_stalls.png)

图中有两条最关键的柱子共同拼出了完整的硬件诊断报告：

1. **头号杀手：`Stall MIO Throttle`（MIO 节流停顿）**
   在 Ampere SM 内部，每个 SM 包含 4 个子分区（Sub-partition），各自配有 1 个 Warp Scheduler 和 FP32 算术流水线；而所有共享内存访存指令（`LDS`/`STS`）、特殊数学函数（SFU）及动态分支指令，都必须先进入 **MIO（Memory Input/Output）指令队列**，再经由 LSU（Load/Store Unit）访问共享内存 Crossbar。
   当内层循环以 **2 条 `LDS` : 1 条 `FFMA`** 的高密度连续发射共享内存请求时，MIO 指令队列迅速被塞满，后续 Warp 想发射下一条 `LDS` 时只能被迫停顿等待队列腾出空位——这正是 `Stall MIO Throttle` 居高不下的微观物理原因。
2. **佐证指标：`Stall Not Selected`（就绪未被选中）**
   紧随其后的 `Stall Not Selected` 表示大量 Warp 实际上**已经处于就绪可发射状态**，只是调度器在同周期选择了另一个同样就绪的 Warp。这从硬件层面二次确证了第 4 节的推论：**当前根本不缺活跃 Warp（Occupancy 不是瓶颈），瓶颈纯粹是 MIO 管线被过多的 `LDS` 指令打爆了**。

<div class="callout" markdown="1">
**通往 Kernel 4 与 Kernel 5 的优化方程**

既然核心症结是 **“每条 `FFMA` 伴随了 2 条 `LDS`（$\text{LDS}:\text{FFMA} = 2:1$）”**，那么下一步的优化目标就极其明确——**把数据复用再往上推一层，推入容量更大（256 KB/SM）、速度更快的寄存器文件（Register File）**！

- 在 **Kernel 4（1D Blocktiling）** 中，每个线程计算同一列的 $T_M = 8$ 个输出元素，从 `Bs` 加载的 1 个元素在寄存器中被复用 $T_M$ 次：
  $$\frac{\text{LDS}}{\text{FFMA}} = \frac{T_M + 1}{T_M} = \frac{9}{8} = 1.125 \quad (\text{比 K3 削减近一半 } \text{LDS}！)$$
- 在 **Kernel 5（2D Blocktiling）** 中，每个线程计算 $T_M \times T_N = 8 \times 8 = 64$ 个输出元素，从 `As` 读 $T_M$ 个、从 `Bs` 读 $T_N$ 个到寄存器后执行外积：
  $$\frac{\text{LDS}}{\text{FFMA}} = \frac{T_M + T_N}{T_M \cdot T_N} = \frac{16}{64} = 0.25 \quad (\text{削减 } 8\times，\text{彻底解放 MIO 管线！})$$
</div>
