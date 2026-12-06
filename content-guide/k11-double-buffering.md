Kernel 10（Warptiling）已经把手写 CUDA SGEMM 推到了 **21,779.3 GFLOP/s**（RTX A6000 上 cuBLAS 的 **93.7%**）。从这里迈入深水区的第一站，是上游仓库中的 **`11_kernel_double_buffering.cuh`**——看似理所应当的“双缓冲重叠计算与访存”，为什么在 A6000 上反而暴跌 **20.7%**（降至 17,278.3 GFLOP/s）？

本章从单缓冲屏障排空的硬件停顿模型出发，通过三阶段错相时间线与 GA102 子分区（Sub-core）调度器账本，定量解释 Kernel 11 与其自动调优脚本 `kernel_11_autotuner.sh` 背后的双杀机制。

## 为什么需要双缓冲？单缓冲主循环的硬件停顿模型

在 Kernel 10 的主循环中，每个 `BK` 迭代严格服从“**加载 $\rightarrow$ 屏障 $\rightarrow$ 计算 $\rightarrow$ 屏障**”的串行节拍：

```text
Kernel 10（单缓冲，所有 Warp 同步交替）：
[Load Tile 0] ─sync─▶ [Compute Tile 0] ─sync─▶ [Load Tile 1] ─sync─▶ [Compute Tile 1] ─sync─▶ ...
|<── T_load ─>|       |<─── T_comp ──>|       |<── T_load ─>|       |<─── T_comp ──>|
```

以 `BM = 128, BN = 128, BK = 16` 为例，单个 Blocktile 的算术与访存规模如下：

$$
\text{FLOPs}_{\text{tile}} = 2 \cdot BM \cdot BN \cdot BK = 2 \times 128 \times 128 \times 16 = 524{,}288\text{ FLOPs} \quad (262{,}144\text{ FMA})
$$

$$
\text{Bytes}_{\text{GMEM,tile}} = (BM \cdot BK + BK \cdot BN) \times 4\text{ B} = 4{,}096 \times 4\text{ B} = 16{,}384\text{ B} = 16\text{ KB}
$$

此时块级算术强度高达 $524{,}288 / 16{,}384 = 32\text{ FLOP/B}$，在 RTX A6000（GDDR6 带宽 768 GB/s，cuBLAS 实测算力 23.25 TFLOP/s，硬件平衡点约为 $23.25\text{ T} / 0.768\text{ T} \approx 30.3\text{ FLOP/B}$）上已进入算力受限区。然而，即使 $T_{\text{comp}} > T_{\text{load}}$，单缓冲仍存在不可回避的硬件空泡：

1. **屏障排空开销（Barrier Drain）**：每次 `Load` 结束后的 `__syncthreads()` 必须等待线程块内**最慢的那一条 L2/DRAM 缓存行**返回（通常 200–400 周期），期间所有已经拿到数据的 Warp 全部处于 `Stall Barrier` 状态，FP32 ALU 完全空闲。
2. **指令流串行化**：由于 `As` / `Bs` 只有一份槽位，硬件无法在当前分块还在计算时提前发射下一个分块的 `LDG` 请求，因此单缓冲的总耗时为串行相加：

$$
T_{\text{single}}(N_{\text{tiles}}) = N_{\text{tiles}} \cdot (T_{\text{load}} + T_{\text{comp}} + 2 T_{\text{sync}})
$$

而理想两级双缓冲（分配两份 SMEM 槽位 `B0` 与 `B1`）允许在计算当前槽位的同时后台预取下一槽位，理想总耗时收敛至两者的最大值：

$$
T_{\text{double,ideal}}(N_{\text{tiles}}) \approx T_{\text{load}} + (N_{\text{tiles}} - 1) \cdot \max(T_{\text{load}}, T_{\text{comp}}) + T_{\text{comp}}
$$

当 $T_{\text{comp}} \ge T_{\text{load}}$ 时，GMEM 加载延迟理论上可以被**完全隐藏**在计算周期背后。

<div markdown="1" class="callout takeaway">
**硬件第一性原理**：双缓冲能否带来真实加速，取决于两个严苛前提：（1）SMEM 翻倍不能把 SM 占用率压垮到无法隐藏指令发射延迟；（2）负责预取的操作本身不能抢占过多 Warp 调度槽或引入额外的串行同步阶段。Kernel 11 恰好同时踩中了这两个陷阱。
</div>

---

## Kernel 11 深潜：半块错相分工为何反而暴跌 20.7%？

上游仓库的 `11_kernel_double_buffering.cuh` 在 4096×4096 基准测试中仅跑出 **17,278.3 GFLOP/s（74.3% cuBLAS）**，比未做双缓冲的 Kernel 10（21,779.3 GFLOP/s）整整慢了 **20.7%**。许多初学者直觉上会以为“加了双缓冲怎么反而更慢？”——只要把它的三阶段同步时间线与 GA102 的 SM 资源账算清楚，答案会精确得令人惊讶。

### 1. Kernel 11 的三阶段错相执行时间线

Kernel 11 通过 `bool doubleBufferIdx = threadIdx.x >= (NUM_THREADS / 2)` 将 256 个线程（8 个 Warp）平分为 **Half 0（Warp 0–3）** 与 **Half 1（Warp 4–7）**。由于每个 Warp 都负责矩阵 `C` 中互不重叠的一块 `WM × WN` 输出区域，Half 0 与 Half 1 **都必须对所有分块执行计算**，无法像 Hopper Warp Specialization 那样“一半只读、一半只算”。因此，作者设计了一个步长为 `2 * BK`、包含 3 个 `__syncthreads()` 的错相周期：

```text
Prologue:
  Half 0 (W0..3): [Load B0 (tile 0)]  ──▶ sync
  Half 1 (W4..7): [      IDLE      ]  ──▶ sync

Main Loop (每次迭代步进 2*BK，处理 B0 与 B1 两个分块):
  ┌─────────────── Phase 1 ──────────────┐   ┌────────── Phase 2 ──────────┐   ┌─────────────── Phase 3 ──────────────┐
  │ Half 0: Compute B0 (4 Warps 计算)     │─▶│ Half 0: Compute B1 (4 Warps) │─▶│ Half 0: Load next B0 (随后干等!)      │─▶
  │ Half 1: Load B1 (随后干等!)           │─▶│ Half 1: Compute B0 (4 Warps) │─▶│ Half 1: Compute B1 (4 Warps 计算)      │─▶
  └──────────────────────────────────────┘   └─────────────────────────────┘   └──────────────────────────────────────┘
                 sync #1                                 sync #2                               sync #3
```

### 2. 致命瓶颈一：三阶段屏障强行把“2 块计算”拉长成“3 拍串行”

请直接推导每 `2 * BK`（即 **2 个分块**）在 Kernel 11 中的关键路径耗时：

- **Phase 1**：Half 0 用 4 个 Warp 计算 `B0`（耗时 $T_{\text{comp,half}}$），Half 1 用 4 个 Warp 加载 `B1`（耗时 $T_{\text{load,half}}$）。受 `sync #1` 制约，Phase 1 耗时为 $\max(T_{\text{comp,half}}, T_{\text{load,half}})$。
- **Phase 2**：Half 0 算 `B1`、Half 1 算 `B0`，全块 8 个 Warp 同时满载计算，耗时为 $T_{\text{comp,all}}$。
- **Phase 3**：Half 0 加载下一轮 `B0`，Half 1 用 4 个 Warp 计算 `B1`。受 `sync #3` 制约，Phase 3 耗时为 $\max(T_{\text{comp,half}}, T_{\text{load,half}})$。

因此，Kernel 11 处理 2 个分块的总耗时为：

$$
T_{\text{K11}}(2\text{ tiles}) = T_{\text{comp,all}} + 2 \cdot \max(T_{\text{comp,half}}, T_{\text{load,half}}) + 3 T_{\text{sync}}
$$

在算力受限区（$T_{\text{comp,half}} \gg T_{\text{load,half}}$），即便假设加载时间归零，总耗时仍然满足：

$$
T_{\text{K11}}(2\text{ tiles}) \ge T_{\text{comp,all}} + 2 T_{\text{comp,half}}
$$

**核心问题来了：$T_{\text{comp,half}}$ 等于 $\frac{1}{2} T_{\text{comp,all}}$ 吗？**

**不等于！** 在 RTX A6000（GA102）上，单个 SM 有 4 个独立分区（Sub-core / Warp Scheduler），每个分区每周期可发射 1 条 32-wide FP32 FFMA 指令，但 FFMA 指令流水线延迟为 **4 个周期**，而 SMEM `LDS` 延迟约为 **20–30 个周期**。

- 在 Kernel 11 的默认配置（`NUM_THREADS=256, BM=128, BN=256, BK=16, WM=128, WN=32, WMITER=2, WNITER=1, TM=8, TN=8`）下，由于寄存器和共享内存限制，**每个 SM 只能驻留 1 个线程块（共 8 个 Warp，平均每个 Warp Scheduler 仅 2 个 Warp）**。
- 在 **Phase 1 和 Phase 3** 中，负责加载的那 4 个 Warp 一旦把 12 条 `LDG.E.128` 写完 SMEM，就立即撞上 `__syncthreads()` 进入休眠！此时整个 SM 上只有 **4 个计算 Warp**——也就是**每个 Warp Scheduler 只剩下 1 个活跃 Warp**！
- 单 Warp 在单分区内无法通过 Warp 级切换（TLP）来掩盖 `LDS` 读延迟和寄存器数据依赖停顿，导致 4 个 Warp 算完自己那一半输出所需的时间 $T_{\text{comp,half}}$ **远大于 $\frac{1}{2} T_{\text{comp,all}}$**（逼近 $0.75\text{–}0.85 \cdot T_{\text{comp,all}}$）！
- 代入上式：$T_{\text{K11}}(2\text{ tiles}) \approx (1 + 2 \times 0.8) T_{\text{comp,all}} = 2.6 \, T_{\text{comp,all}}$，相比全块满载所需的 $2.0 \, T_{\text{comp,all}}$，有效计算吞吐直接打折到 $2.0 / 2.6 \approx 77\%$——这与实测从 21,779.3 跌至 17,278.3 GFLOP/s（比率 **79.3%**）完美吻合！

### 3. 致命瓶颈二：同一 Kernel 内的“寄存器并集膨胀”

在 `if (doubleBufferIdx == 0) { ... } else { ... }` 这种软件分支分工模式下，CUDA 编译器必须为线程块内的**所有 256 个线程**统一分配相同的寄存器数——即“加载路径所需寄存器”与“计算路径所需寄存器”的**并集**：

- `threadResults[WMITER * TM * WNITER * TN]` = `float[2 * 8 * 1 * 8]` = **128 个寄存器**
- `regM[16]` + `regN[8]` = **24 个寄存器**
- `float4 tmp`、双分支的循环计数器、Gmem/Smem 偏移指针与谓词寄存器 $\approx$ **25–40 个寄存器**
- 合计单线程约 **175–190 个寄存器**！

{% details 自测推导：计算 Kernel 11 在 RTX A6000 (GA102) 上的 Occupancy 上界与脚本剪枝缺陷 %}

**1. GA102 单 SM 硬件上限与 K11 资源核算**

RTX A6000（GA102, `sm_86`）单个 SM 具备：
- 32-bit 寄存器总量：$65{,}536$ 个（单线程上限 255 个）
- 共享内存总量：$100\text{ KB}$（单线程块默认静态上限 $48\text{ KB}$）
- 最大驻留线程数：$1{,}536$（48 个 Warp），最大驻留块数：16

对于 K11 默认配置（`NUM_THREADS=256, BM=128, BN=256, BK=16, TM=8, TN=8, WMITER=2, WNITER=1`）：
- **SMEM 限制**：
  $$\text{SMEM}_{\text{block}} = 2 \times (128 \times 16 + 16 \times 256) \times 4\text{ B} = 49{,}152\text{ B} = 48\text{ KB}$$
  SMEM 最多允许 $\lfloor 100 / 48 \rfloor = 2$ 个 Block/SM。
- **寄存器限制**：
  按单线程 180 个寄存器估算，单块占用 $256 \times 180 = 46{,}080$ 个寄存器。
  寄存器文件最多允许：
  $$\left\lfloor \frac{65{,}536}{46{,}080} \right\rfloor = \mathbf{1}\text{ Block/SM}$$
- **结论**：K11 被寄存器文件锁死在 **1 Block/SM（8 Warps/SM，理论占用率 $8/48 = 16.7\%$）**；而在 Phase 1 与 Phase 3 中，仅有 4 个 Warp 在计算，实际活跃计算占用率腰斩至 **$4/48 = 8.3\%$（每 Scheduler 1 Warp）**！

**2. `scripts/kernel_11_autotuner.sh` 中隐藏的剪枝缺陷**

对比 `scripts/kernel_11_autotuner.sh`（第 64–87 行）与 `src/runner.cu`（第 430–445 行）：
- 在 K11 中，每次 `loadFromGmem` 仅由 `NUM_THREADS / 2` 个线程执行，因此 `runner.cu` 中的 `static_assert` 检查的是：
  ```cpp
  static_assert((K11_NUM_THREADS / 2 * 4) % K11_BK == 0);
  static_assert((K11_BM * K11_BK) % (4 * K11_NUM_THREADS / 2) == 0);
  ```
- 但 `kernel_11_autotuner.sh` 沿用了 K10 的检查公式 `(NUM_THREADS * 4) % BK == 0` 与 `(BM * BK) % (4 * NUM_THREADS) == 0`（少了 `/ 2`），也没有过滤掉 `2 * (BM * BK + BK * BN) * 4 > 49152` 的共享内存超限配置。因此自动调优过程中会有大量无效配置逃过脚本剪枝、在 `make` 阶段才触发编译报错，白白耗费搜索时间。

{% enddetails %}



---

<div markdown="1" class="callout announce">
**破局方向（详见下一章 Part 12）**

Kernel 11 证明了在缺乏动态寄存器重分配（`setmaxnreg`）的 Ampere GPU 上，靠分支把单个 Thread Block 劈成两半反而破坏发射并行度。要实现真正有效的软件流水，必须让 **100% 的 Warp 同时参与计算**，并交给硬件异步拷贝引擎 **`cp.async`（`LDGSTS`）** 完成后台搬运——这正是 **[Part 12：Kernel 12 `cp.async` 与 CUTLASS / Tensor Core 演进 →](../k12-double-buffering-async/)** 的主题。
</div>
