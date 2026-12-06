在 [Kernel 10（Warptiling）](../k10-warptiling/) 中，手写 CUDA SGEMM 在 RTX A6000 上已达到 **21,779.3 GFLOP/s**（cuBLAS 的 **93.7%**）。上游仓库紧接着给出了首个双缓冲内核 `src/kernels/11_kernel_double_buffering.cuh`——然而在完全相同的 $4096 \times 4096 \times 4096$ FP32 基准测试中，它不仅没有逼近 cuBLAS，吞吐量反而暴跌 **20.7%**，跌至 **17,278.3 GFLOP/s**（74.3% cuBLAS），甚至低于早期的 [Kernel 6](../k6-vectorize/)。

| Kernel（RTX A6000, $4096^3$ FP32） | 实测吞吐量 (GFLOP/s) | 相对 cuBLAS 比例 | 相对 Kernel 10 变化 |
| :--- | :---: | :---: | :---: |
| Kernel 6：Vectorized Mem Access | `18,237.3` | 78.4% | −16.3% |
| Kernel 9：Autotuning | `19,721.0` | 84.8% | −9.5% |
| Kernel 10：Warptiling | `21,779.3` | 93.7% | 基准（0.0%） |
| **Kernel 11：Double Buffering** | **`17,278.3`** | **74.3%** | **−20.7%（−4,501.0）** |
| Kernel 0：cuBLAS | `23,249.6` | 100.0% | +6.8% |

更反直觉的是：Kernel 11 默认配置（`BM=128, BN=256, BK=16`）的全局内存算术强度高达 **42.67 FLOP/B**（显著高于 Kernel 10 的 32.00 FLOP/B），共享内存算术强度也与 Kernel 10 完全持平（2.67 FLOP/B）。本章直接从 `11_kernel_double_buffering.cuh` 源码、GA102（Ampere `sm_86`）子核微架构与 `scripts/kernel_11_autotuner.sh` 调优脚本出发，逐项推导其索引映射、算术强度、三阶段屏障关键路径、寄存器并集膨胀与 32-Bank 冲突，精确还原这 **−20.7%** 的性能去向。

---

## 1. 双缓冲的硬件动机：单缓冲主循环的屏障停顿模型

在 Kernel 10 的单缓冲主循环中，每个 `BK` 分块迭代严格串行执行“加载 $\rightarrow$ 屏障 $\rightarrow$ 计算 $\rightarrow$ 屏障”四步节拍：

```text
Kernel 10（单缓冲，所有 Warp 同步交替）：
[Load Tile 0] ─sync─▶ [Compute Tile 0] ─sync─▶ [Load Tile 1] ─sync─▶ [Compute Tile 1] ─sync─▶ ...
|<── T_load ─>|       |<─── T_comp ──>|       |<── T_load ─>|       |<─── T_comp ──>|
```

即便计算时间 $T_{\text{comp}}$ 远大于单块加载时间 $T_{\text{load}}$，单缓冲仍会产生两类无法消除的微架构空泡：

1. **屏障排空开销**（Barrier Drain）：每次 `loadFromGmem` 末尾的 `__syncthreads()` 必须等待线程块内最慢的一条 L2/DRAM 缓存行返回（典型延迟 200–400 周期）。在此期间，已拿到数据的 Warp 全部卡在 `Stall Barrier`，FP32 ALU 完全闲置。
2. **指令流串行化**：由于 `As` / `Bs` 只有一份片上存储槽位，硬件无法在当前分块仍在被 `processFromSmem` 消费时提前发射下一分块的 `LDG` 请求，计算完成后还必须再经历一次 `__syncthreads()` 防止覆写。

<div class="formula-card">
<div class="box-label">时序模型 · 单缓冲 vs 理想两级双缓冲</div>

设 $K$ 维共划分为 $N_{\text{tiles}} = K / B_K$ 个分块，单次 `__syncthreads()` 同步开销为 $T_{\text{sync}}$。单缓冲主循环总耗时为各阶段严格串行相加：

$$
T_{\text{single}}(N_{\text{tiles}}) = N_{\text{tiles}} \cdot \big(T_{\text{load}} + T_{\text{comp}} + 2\,T_{\text{sync}}\big)
$$

若在 Shared Memory 中分配两份独立槽位 `B0`、`B1`，在消费当前槽位的同时后台预取下一槽位，则理想两级流水线耗时收敛至两者的较大值（加上首块预热与末块收尾）：

$$
T_{\text{double,ideal}}(N_{\text{tiles}}) \approx T_{\text{load}} + (N_{\text{tiles}} - 1)\cdot \max(T_{\text{load}}, T_{\text{comp}}) + T_{\text{comp}} + N_{\text{tiles}}\cdot T_{\text{sync}}
$$

当 $T_{\text{comp}} \ge T_{\text{load}}$ 时，加载阶段理论上可被完全隐藏在计算周期背后，理论加速比上界为：

$$
S_{\text{ideal}} = \lim_{N_{\text{tiles}} \to \infty} \frac{T_{\text{load}} + T_{\text{comp}} + 2\,T_{\text{sync}}}{\max(T_{\text{load}}, T_{\text{comp}}) + T_{\text{sync}}} \approx 1 + \frac{T_{\text{load}}}{T_{\text{comp}}}
$$

</div>

Simon Boehm 在原著工作日志末尾的“Work in Progress: Kernel 11”一节指出，工业级库（如 CUTLASS）实际上在**两个存储层级**同时实施双缓冲：**GMEM $\Rightarrow$ SMEM** 与 **SMEM $\Rightarrow$ Register File**；同时结合 Hopper 架构的 Warp 专业化（Warp Specialization，允许部分 Warp 主动削减寄存器配额）以及绕过寄存器的直接 GMEM $\Rightarrow$ SMEM 拷贝指令来压低寄存器压力。Kernel 11 正是作者在 Ampere 上尝试用纯软件分支实现 GMEM $\Rightarrow$ SMEM 双缓冲的一次硬核实验。

<div class="intuition-box">
<div class="box-label">第一性原理判断</div>

双缓冲绝不是“免费午餐”。它能否兑现正收益，取决于两个硬约束：**第一**，共享内存翻倍不能把 SM 驻留线程块数压垮到无法隐藏指令延迟；**第二**，负责预取的路径不能挤占计算 Warp 的调度槽位或拉长串行屏障链。Kernel 11 恰好同时撞碎了这两条红线。

</div>

---

## 2. Kernel 11 源码全解与三级分块几何映射

上游 `src/kernels/11_kernel_double_buffering.cuh` 沿用了 Kernel 10 的三级分块框架（Block $\rightarrow$ Warp $\rightarrow$ Thread），核心改动是将 `As` / `Bs` 容量翻倍，并将整个 Thread Block 对半劈为 `Half 0` 与 `Half 1` 两组 Warp 交替执行加载与计算。

### 2.1 设备端辅助函数：`db::loadFromGmem` 与 `db::processFromSmem`

```cpp
namespace db {

template <const int BM, const int BN, const int BK, const int rowStrideA,
          const int rowStrideB>
__device__ void loadFromGmem(const int N, const int K, float *A, float *B,
                             float *As, float *Bs, const int innerRowA,
                             const int innerColA, const int innerRowB,
                             const int innerColB) {
  for (uint offset = 0; offset + rowStrideA <= BM; offset += rowStrideA) {
    float4 tmp = reinterpret_cast<float4 *>(
        &A[(innerRowA + offset) * K + innerColA * 4])[0];
    // transpose A while storing it
    As[(innerColA * 4 + 0) * BM + innerRowA + offset] = tmp.x;
    As[(innerColA * 4 + 1) * BM + innerRowA + offset] = tmp.y;
    As[(innerColA * 4 + 2) * BM + innerRowA + offset] = tmp.z;
    As[(innerColA * 4 + 3) * BM + innerRowA + offset] = tmp.w;
  }

  for (uint offset = 0; offset + rowStrideB <= BK; offset += rowStrideB) {
    reinterpret_cast<float4 *>(
        &Bs[(innerRowB + offset) * BN + innerColB * 4])[0] =
        reinterpret_cast<float4 *>(
            &B[(innerRowB + offset) * N + innerColB * 4])[0];
  }
}

template <const int BM, const int BN, const int BK, const int WM, const int WN,
          const int WMITER, const int WNITER, const int WSUBM, const int WSUBN,
          const int TM, const int TN>
__device__ void
processFromSmem(float *regM, float *regN, float *threadResults, const float *As,
                const float *Bs, const uint warpRow, const uint warpCol,
                const uint threadRowInWarp, const uint threadColInWarp) {
  for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
    // populate registers for whole warptile
    for (uint wSubRowIdx = 0; wSubRowIdx < WMITER; ++wSubRowIdx) {
      for (uint i = 0; i < TM; ++i) {
        regM[wSubRowIdx * TM + i] =
            As[(dotIdx * BM) + warpRow * WM + wSubRowIdx * WSUBM +
               threadRowInWarp * TM + i];
      }
    }
    for (uint wSubColIdx = 0; wSubColIdx < WNITER; ++wSubColIdx) {
      for (uint i = 0; i < TN; ++i) {
        regN[wSubColIdx * TN + i] =
            Bs[(dotIdx * BN) + warpCol * WN + wSubColIdx * WSUBN +
               threadColInWarp * TN + i];
      }
    }

    // execute warptile matmul
    for (uint wSubRowIdx = 0; wSubRowIdx < WMITER; ++wSubRowIdx) {
      for (uint wSubColIdx = 0; wSubColIdx < WNITER; ++wSubColIdx) {
        // calculate per-thread results
        for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
          for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {
            threadResults[(wSubRowIdx * TM + resIdxM) * (WNITER * TN) +
                          (wSubColIdx * TN) + resIdxN] +=
                regM[wSubRowIdx * TM + resIdxM] *
                regN[wSubColIdx * TN + resIdxN];
          }
        }
      }
    }
  }
}

} // namespace db
```

### 2.2 核函数主体：`sgemmDoubleBuffering`（含三阶段主循环与写回）

```cpp
template <const int BM, const int BN, const int BK, const int WM, const int WN,
          const int WNITER, const int TM, const int TN, const int NUM_THREADS>
__global__ void __launch_bounds__(NUM_THREADS)
    sgemmDoubleBuffering(const int M, const int N, const int K,
                         const float alpha, float *A, float *B, float beta,
                         float *C) {
  const uint cRow = blockIdx.y;
  const uint cCol = blockIdx.x;

  // Placement of the warp in the threadblock tile
  const uint warpIdx = threadIdx.x / WARPSIZE; // the warp this thread is in
  const uint warpCol = warpIdx % (BN / WN);
  const uint warpRow = warpIdx / (BN / WN);

  // size of the warp subtile
  constexpr uint WMITER = (WM * WN) / (WARPSIZE * TM * TN * WNITER);
  constexpr uint WSUBM = WM / WMITER; // 64/2=32
  constexpr uint WSUBN = WN / WNITER; // 32/2=16

  // Placement of the thread in the warp subtile
  const uint threadIdxInWarp = threadIdx.x % WARPSIZE;         // [0, 31]
  const uint threadColInWarp = threadIdxInWarp % (WSUBN / TN); // i%(16/4)
  const uint threadRowInWarp = threadIdxInWarp / (WSUBN / TN); // i/4

  // allocate space for the current blocktile in SMEM
  __shared__ float As[2 * BM * BK];
  __shared__ float Bs[2 * BK * BN];

  // setup double buffering split
  bool doubleBufferIdx = threadIdx.x >= (NUM_THREADS / 2);

  // Move blocktile to beginning of A's row and B's column
  A += cRow * BM * K;
  B += cCol * BN;
  // Move C_ptr to warp's output tile
  C += (cRow * BM + warpRow * WM) * N + cCol * BN + warpCol * WN;

  // calculating the indices that this thread will load into SMEM
  // for the loading, we're pretending like there's half as many threads
  // as there actually are
  const uint innerRowA = (threadIdx.x % (NUM_THREADS / 2)) / (BK / 4);
  const uint innerColA = (threadIdx.x % (NUM_THREADS / 2)) % (BK / 4);
  constexpr uint rowStrideA = ((NUM_THREADS / 2) * 4) / BK;
  const uint innerRowB = (threadIdx.x % (NUM_THREADS / 2)) / (BN / 4);
  const uint innerColB = (threadIdx.x % (NUM_THREADS / 2)) % (BN / 4);
  constexpr uint rowStrideB = (NUM_THREADS / 2) / (BN / 4);

  // allocate thread-local cache for results in registerfile
  float threadResults[WMITER * TM * WNITER * TN] = {0.0};
  // we cache into registers on the warptile level
  float regM[WMITER * TM] = {0.0};
  float regN[WNITER * TN] = {0.0};

  if (doubleBufferIdx == 0) {
    // load first (B0)
    db::loadFromGmem<BM, BN, BK, rowStrideA, rowStrideB>(
        N, K, A, B, As, Bs, innerRowA, innerColA, innerRowB, innerColB);
  }
  __syncthreads();

  // outer-most loop over block tiles
  for (uint bkIdx = 0; bkIdx < K; bkIdx += 2 * BK) {
    if (doubleBufferIdx == 0) {
      // process current (B0)
      db::processFromSmem<BM, BN, BK, WM, WN, WMITER, WNITER, WSUBM, WSUBN, TM,
                          TN>(regM, regN, threadResults, As, Bs, warpRow,
                              warpCol, threadRowInWarp, threadColInWarp);
      __syncthreads();

      // process current+1 (B1)
      if (bkIdx + BK < K) {
        db::processFromSmem<BM, BN, BK, WM, WN, WMITER, WNITER, WSUBM, WSUBN,
                            TM, TN>(regM, regN, threadResults, As + (BM * BK),
                                    Bs + (BK * BN), warpRow, warpCol,
                                    threadRowInWarp, threadColInWarp);
      }
      __syncthreads();

      // load current + 2 (B0)
      if (bkIdx + 2 * BK < K) {
        db::loadFromGmem<BM, BN, BK, rowStrideA, rowStrideB>(
            N, K, A + 2 * BK, B + 2 * BK * N, As, Bs, innerRowA, innerColA,
            innerRowB, innerColB);
      }
    } else {
      // load current + 1 (B1)
      if (bkIdx + BK < K) {
        db::loadFromGmem<BM, BN, BK, rowStrideA, rowStrideB>(
            N, K, A + BK, B + BK * N, As + (BM * BK), Bs + (BK * BN), innerRowA,
            innerColA, innerRowB, innerColB);
      }
      __syncthreads();

      // process current (B0)
      db::processFromSmem<BM, BN, BK, WM, WN, WMITER, WNITER, WSUBM, WSUBN, TM,
                          TN>(regM, regN, threadResults, As, Bs, warpRow,
                              warpCol, threadRowInWarp, threadColInWarp);
      __syncthreads();

      // process current+1 (B1)
      if (bkIdx + BK < K) {
        db::processFromSmem<BM, BN, BK, WM, WN, WMITER, WNITER, WSUBM, WSUBN,
                            TM, TN>(regM, regN, threadResults, As + (BM * BK),
                                    Bs + (BK * BN), warpRow, warpCol,
                                    threadRowInWarp, threadColInWarp);
      }
    }

    A += 2 * BK;     // move BK columns to right
    B += 2 * BK * N; // move BK rows down
    __syncthreads();
  }

  // write out the results
  for (uint wSubRowIdx = 0; wSubRowIdx < WMITER; ++wSubRowIdx) {
    for (uint wSubColIdx = 0; wSubColIdx < WNITER; ++wSubColIdx) {
      // move C pointer to current warp subtile
      float *C_interim = C + (wSubRowIdx * WSUBM) * N + wSubColIdx * WSUBN;
      for (uint resIdxM = 0; resIdxM < TM; resIdxM += 1) {
        for (uint resIdxN = 0; resIdxN < TN; resIdxN += 4) {
          // load C vector into registers
          float4 tmp = reinterpret_cast<float4 *>(
              &C_interim[(threadRowInWarp * TM + resIdxM) * N +
                         threadColInWarp * TN + resIdxN])[0];
          // perform GEMM update in reg
          const int i = (wSubRowIdx * TM + resIdxM) * (WNITER * TN) +
                        wSubColIdx * TN + resIdxN;
          tmp.x = alpha * threadResults[i + 0] + beta * tmp.x;
          tmp.y = alpha * threadResults[i + 1] + beta * tmp.y;
          tmp.z = alpha * threadResults[i + 2] + beta * tmp.z;
          tmp.w = alpha * threadResults[i + 3] + beta * tmp.w;
          // write back
          reinterpret_cast<float4 *>(
              &C_interim[(threadRowInWarp * TM + resIdxM) * N +
                         threadColInWarp * TN + resIdxN])[0] = tmp;
        }
      }
    }
  }
}
```

### 2.3 `src/runner.cu` 中的两组实战配置（A6000 vs A100）

在 `src/runner.cu`（第 392–451 行）中，作者为 A6000（启用）与 A100（注释保留）分别记录了不同的模板参数：

| 几何与资源维度 | RTX A6000（GA102，启用配置） | NVIDIA A100（GA100，注释配置） |
| :--- | :--- | :--- |
| `NUM_THREADS` / `NUM_WARPS` | `256` 线程 / **8 Warps** | `256` 线程 / **8 Warps** |
| Block Tile（`BM × BN × BK`） | `128 × 256 × 16` | `64 × 128 × 16` |
| Warp Tile（`WM × WN`） | `128 × 32` | `32 × 32` |
| Block 内 Warp 网格 `(BM/WM) × (BN/WN)` | **`1 × 8`**（横向排开 8 个 Warp） | **`2 × 4`**（2 行 × 4 列） |
| Subtile 迭代数 `WMITER × WNITER` | **`2 × 1`**（`WMITER = 2, WNITER = 1`） | **`1 × 2`**（`WMITER = 1, WNITER = 2`） |
| Warp Subtile（`WSUBM × WSUBN`） | `64 × 32` | `32 × 16` |
| Thread Tile（`TM × TN`） | `8 × 8` | `4 × 4` |
| Subtile 内 32 线程排布 `(WSUBM/TM) × (WSUBN/TN)` | **`8 × 4`**（8 行 × 4 列） | **`8 × 4`**（8 行 × 4 列） |
| 单线程结果寄存器 `threadResults` | $2 \times 8 \times 1 \times 8 = \mathbf{128}$ floats | $1 \times 4 \times 2 \times 4 = \mathbf{32}$ floats |
| 操作数寄存器 `regM + regN` | $16 + 8 = \mathbf{24}$ floats | $4 + 8 = \mathbf{12}$ floats |
| 单槽位 SMEM（`As + Bs`） | $(2048 + 4096) \times 4 = \mathbf{24\text{ KB}}$ | $(1024 + 2048) \times 4 = \mathbf{12\text{ KB}}$ |
| 双缓冲静态 SMEM 总占用 | **`48 KB`**（触及默认静态上限） | **`24 KB`** |

### 2.4 半块搬运索引与步长的完整推导

因为 `doubleBufferIdx` 每次只派出一半线程（$N_{\text{load}} = N_{\text{threads}} / 2 = 128$ 个线程）执行 `db::loadFromGmem`，搬运坐标必须基于“虚拟半块线程编号”重构：

$$
t_{\text{load}} = \text{threadIdx.x} \bmod \left(\frac{N_{\text{threads}}}{2}\right) \in [0, 127]
$$

每条搬运线程在单次循环迭代中加载一个 `float4`（4 个连续 `float`，16 字节）。代入 A6000 配置（`BM = 128, BN = 256, BK = 16, N_load = 128`）：

1. **搬运矩阵 $A$（尺寸 $B_M \times B_K = 128 \times 16$，每行 $B_K / 4 = 4$ 个 `float4`）**：
   $$
   \text{innerRowA} = \left\lfloor \frac{t_{\text{load}}}{B_K / 4} \right\rfloor = \left\lfloor \frac{t_{\text{load}}}{4} \right\rfloor \in [0, 31], \qquad \text{innerColA} = t_{\text{load}} \bmod 4 \in \{0, 1, 2, 3\}
   $$
   128 条线程一轮覆盖的行跨度（`rowStrideA`）与总迭代次数 $I_A$ 为：
   $$
   \text{rowStrideA} = \frac{N_{\text{load}} \cdot 4}{B_K} = \frac{128 \times 4}{16} = 32\text{ 行/轮}, \qquad I_A = \frac{B_M}{\text{rowStrideA}} = \frac{128}{32} = \mathbf{4}\text{ 轮}
   $$
   总量校验：$128\text{ 线程} \times 4\text{ 轮} \times 4\text{ floats} = 2{,}048 = 128 \times 16$。

2. **搬运矩阵 $B$（尺寸 $B_K \times B_N = 16 \times 256$，每行 $B_N / 4 = 64$ 个 `float4`）**：
   $$
   \text{innerRowB} = \left\lfloor \frac{t_{\text{load}}}{B_N / 4} \right\rfloor = \left\lfloor \frac{t_{\text{load}}}{64} \right\rfloor \in \{0, 1\}, \qquad \text{innerColB} = t_{\text{load}} \bmod 64 \in [0, 63]
   $$
   行跨度（`rowStrideB`）与总迭代次数 $I_B$ 为：
   $$
   \text{rowStrideB} = \frac{N_{\text{load}}}{B_N / 4} = \frac{128}{64} = 2\text{ 行/轮}, \qquad I_B = \frac{B_K}{\text{rowStrideB}} = \frac{16}{2} = \mathbf{8}\text{ 轮}
   $$
   总量校验：$128\text{ 线程} \times 8\text{ 轮} \times 4\text{ floats} = 4{,}096 = 16 \times 256$。

3. **单条搬运线程的指令负荷**：每个分块需发射 $I_A + I_B = 4 + 8 = \mathbf{12}$ 条 `LDG.E.128`（搬运 $12 \times 16 = 192\text{ B}$），其中矩阵 $A$ 拆分为 $4 \times 4 = 16$ 条 `STS.32` 转置写入 `As`，矩阵 $B$ 直接发 $8$ 条 `STS.128` 写入 `Bs`。

<div class="intuition-box">
<div class="box-label">工程细节 · 为何奇数个分块不会引发 `__syncthreads()` 死锁？</div>

主循环步长为 `2 * BK`，若 $K / B_K$ 为奇数（例如 $K = 3\,B_K$），末轮迭代 `bkIdx = 2 * BK` 只有 `B0` 有效而 `B1` 越界。代码中把 `if (bkIdx + BK < K)` 与 `if (bkIdx + 2 * BK < K)` 严格放在**无条件执行的三个 `__syncthreads()` 之间**——于是无论 $K / B_K$ 是奇数还是偶数，Half 0 与 Half 1 的全部 256 个线程都会精准穿过相同次数的块级屏障，避免屏障失配死锁。

</div>

---

## 3. 算术强度验算：先排除“带宽受限”假说

在定位性能骤降之前，必须先用精确计算验证：Kernel 11 是不是因为分块形状变差而掉回了显存带宽受限区？

<div class="formula-card">
<div class="box-label">两级算术强度推导 · Kernel 11（A6000 配置）vs Kernel 10</div>

**1. GMEM $\rightarrow$ SMEM 层级**

对于单个 Block Tile（`BM = 128, BN = 256, BK = 16`）：

$$
\text{FLOPs}_{\text{tile}} = 2 \cdot B_M \cdot B_N \cdot B_K = 2 \times 128 \times 256 \times 16 = 1{,}048{,}576\text{ FLOPs} \quad (524{,}288\text{ FFMA})
$$

$$
\text{Bytes}_{\text{GMEM,tile}} = (B_M B_K + B_K B_N) \times 4\text{ B} = (2{,}048 + 4{,}096) \times 4\text{ B} = 24{,}576\text{ B} = 24\text{ KB}
$$

约去 $B_K$ 后得到块级全局内存算术强度：

$$
\text{AI}_{\text{GMEM}}^{\text{K11}} = \frac{2\,B_M B_N B_K}{4(B_M B_K + B_K B_N)} = \frac{B_M B_N}{2(B_M + B_N)} = \frac{128 \times 256}{2 \times 384} = \frac{128}{3} \approx \mathbf{42.67\text{ FLOP/B}}
$$

对比 Kernel 10（`BM = BN = 128`）：$\text{AI}_{\text{GMEM}}^{\text{K10}} = \frac{128 \times 128}{2 \times 256} = \mathbf{32.00\text{ FLOP/B}}$。RTX A6000 的 GDDR6 显存带宽为 `768 GB/s`，相对 cuBLAS 实测算力（`23.25 TFLOP/s`）的硬件平衡点为 $23.25 / 0.768 \approx 30.3\text{ FLOP/B}$（相对理论 FP32 峰值 `30.9 TFLOP/s` 为 `40.2 FLOP/B`）。**Kernel 11 的 GMEM 算术强度比 Kernel 10 还高出 33.3%，稳居算力受限区！**

**2. SMEM $\rightarrow$ Register File 层级**

在 `processFromSmem` 的每一步 `dotIdx` 中，每线程从 `As` 读入 $W_{\text{MITER}} T_M = 2 \times 8 = 16$ 个 `float`，从 `Bs` 读入 $W_{\text{NITER}} T_N = 1 \times 8 = 8$ 个 `float`，执行 $16 \times 8 = 128$ 次 FFMA（256 FLOPs）：

$$
\text{AI}_{\text{SMEM}}^{\text{K11}} = \frac{2\,(W_{\text{MITER}} T_M)(W_{\text{NITER}} T_N)}{4\,(W_{\text{MITER}} T_M + W_{\text{NITER}} T_N)} = \frac{2 \times 16 \times 8}{4 \times (16 + 8)} = \frac{256}{96} = \mathbf{2.67\text{ FLOP/B}}
$$

这与 Kernel 10（$W_{\text{MITER}} T_M = 8,\; W_{\text{NITER}} T_N = 16$）的 **2.67 FLOP/B 完全一致**。

</div>

**关键推论**：Kernel 11 在 GMEM 算术强度上占优、在 SMEM 算术强度上持平，因此性能暴跌 **20.7%** 与算术强度无关，根源必然藏在**执行流水线排程、SM 占用率与指令微架构停顿**之中。

<div class="interactive-widget" data-widget="sgemm-tiling-ai"></div>

> **动手实验提示**：将上方计算器调至 `BM=BN=128`、`BK=16`、`TM=TN=8`，先记录单缓冲 SMEM（`16.0 KB`）与单线程寄存器估算值（`96`）。随后对照 Kernel 11 的实际扩张：当 `BN` 扩至 `256` 且槽位翻倍为双缓冲时，静态 SMEM 从 `16 KB` 跃升至 **`48 KB`**（直接触顶）；而 `WMITER=2` 将单线程累加器从 $8\times 8 = 64$ 翻倍至 **128 个寄存器**，把整块寄存器开销推过 GA102 的 1 Block/SM 悬崖。

---

## 4. 负优化主因一：三阶段错相屏障墙与半块调度器饥饿

为什么 Kernel 11 不能像 Hopper Warp Specialization 那样让 Half 0 只负责加载、Half 1 只负责计算？原因很简单：**全部 8 个 Warp 各自负责输出矩阵 $C$ 中互不重叠的 `128 × 32` 区域**（Half 0 覆盖列 `[0, 128)`，Half 1 覆盖列 `[128, 256)`）。两个半块都必须对每一个 $K$ 维分块调用 `processFromSmem`，谁也不能只做搬运工。

为此，Kernel 11 构造了一个步长为 `2 * BK`、包含 3 道 `__syncthreads()` 的错相周期：

```text
Prologue:
  Half 0 (W0..3): [Load B0 (tile 0)]  ──▶ sync
  Half 1 (W4..7): [      IDLE      ]  ──▶ sync

Main Loop (每次迭代步进 2*BK，处理 B0 与 B1 两个分块):
  ┌─────────────── Phase 1 ──────────────┐   ┌────────── Phase 2 ──────────┐   ┌─────────────── Phase 3 ──────────────┐
  │ Half 0: Compute B0 (4 Warps 计算)     │─▶│ Half 0: Compute B1 (4 Warps) │─▶│ Half 0: Load next B0 (写完即干等!)   │─▶
  │ Half 1: Load B1 (写完即干等!)         │─▶│ Half 1: Compute B0 (4 Warps) │─▶│ Half 1: Compute B1 (4 Warps 计算)    │─▶
  └──────────────────────────────────────┘   └─────────────────────────────┘   └──────────────────────────────────────┘
                 sync #1                                 sync #2                               sync #3
```

### 4.1 关键路径推导：把“2 块计算”强行拉成“3 拍串行”

设全块 8 个 Warp 同时满载计算完 1 个 `BK` 分块（各自算完自己那一半 `C`）所需时间为 $T_{\text{comp,all}}$；仅半块 4 个 Warp 计算自己那一半 `C` 所需时间为 $T_{\text{comp,half}}$；半块 4 个 Warp 从 GMEM 加载 1 个分块所需时间为 $T_{\text{load,half}}$。逐阶段累加每 `2 * BK`（2 个分块）的耗时：

- **Phase 1**：Half 0 计算 `B0`（$T_{\text{comp,half}}$），Half 1 加载 `B1`（$T_{\text{load,half}}$），受 `sync #1` 截断，耗时 $\max(T_{\text{comp,half}}, T_{\text{load,half}})$。
- **Phase 2**：Half 0 计算 `B1`、Half 1 计算 `B0`，全块 8 个 Warp 并发满载，耗时 $T_{\text{comp,all}}$。
- **Phase 3**：Half 0 加载下轮 `B0`（$T_{\text{load,half}}$），Half 1 计算 `B1`（$T_{\text{comp,half}}$），受 `sync #3` 截断，耗时 $\max(T_{\text{comp,half}}, T_{\text{load,half}})$。

<div class="formula-card">
<div class="box-label">关键路径与有效吞吐折损公式</div>

Kernel 11 处理 2 个分块的总耗时为：

$$
T_{\text{K11}}(2\text{ tiles}) = T_{\text{comp,all}} + 2\cdot \max(T_{\text{comp,half}}, T_{\text{load,half}}) + 3\,T_{\text{sync}}
$$

因为系统处于算力受限区（$T_{\text{comp,half}} \gg T_{\text{load,half}}$），即便假设 GMEM 加载时间为零，总耗时依然存在不可压缩的下界：

$$
T_{\text{K11}}(2\text{ tiles}) \ge T_{\text{comp,all}} + 2\,T_{\text{comp,half}} + 3\,T_{\text{sync}}
$$

定义半块计算的相对耗时系数 $\gamma = T_{\text{comp,half}} / T_{\text{comp,all}}$（理想线性缩放时 $\gamma = 0.5$，但调度器饥饿时 $\gamma \to 0.75\text{–}0.85$），则相对全块满载计算 2 个分块所需时间 $2\,T_{\text{comp,all}}$，Kernel 11 的有效计算效率上限为：

$$
\eta_{\text{eff}} = \frac{2\,T_{\text{comp,all}}}{T_{\text{comp,all}} + 2\gamma\,T_{\text{comp,all}}} = \frac{2}{1 + 2\gamma}
$$

</div>

### 4.2 为什么 $T_{\text{comp,half}}$ 远大于 $\frac{1}{2} T_{\text{comp,all}}$？

答案落在 RTX A6000（GA102）SM 的 **4 个独立子核**（Sub-core / Warp Scheduler）结构上：

- 每个 Sub-core 每周期可发射 1 条 32-wide FP32 `FFMA` 指令，但 `FFMA` 流水线延迟为 **4 个周期**，而 SMEM `LDS` 延迟约为 **20–30 个周期**。
- 如第 5 节推导所示，Kernel 11 被寄存器文件锁死在 **每 SM 仅 1 个线程块（共 8 个 Warp，平均每个 Warp Scheduler 仅 2 个 Warp）**。
- 在 **Phase 1 与 Phase 3** 中，负责加载的 4 个 Warp 发射完 12 条 `LDG.E.128` 并写完 SMEM 后，立刻撞上 `__syncthreads()` 进入休眠；此时整个 SM 上只剩 **4 个计算 Warp**——即**每个 Warp Scheduler 仅剩 1 个活跃 Warp**！
- 单调度器仅 1 个 Warp 时，线程级并行（TLP）彻底归零：每当该 Warp 遇到 `LDS` 读延迟（`Stall Short Scoreboard`）、寄存器 Bank 冲突或循环边界依赖时，Sub-core 没有任何备用 Warp 可切，FP32 发射槽被迫空转。
- 这使得 4 个 Warp 完成半块计算的时间 $T_{\text{comp,half}}$ 并非 $0.5\,T_{\text{comp,all}}$，而是膨胀至 $\mathbf{\gamma \approx 0.75\text{–}0.85}$。代入上式：
  $$
  \eta_{\text{eff}}(\gamma = 0.80) = \frac{2}{1 + 2 \times 0.80} = \frac{2}{2.6} \approx \mathbf{76.9\%}
  $$
  这与实测比率 $17{,}278.3 / 21{,}779.3 = \mathbf{79.3\%}$ 高度吻合！

---

## 5. 负优化主因二：寄存器并集膨胀与 1 Block/SM 锁死

在 CUDA 编译模型中，同一个线程块内的所有线程必须分配**完全相同的寄存器数量**。Kernel 11 用 `if (doubleBufferIdx == 0) { ... } else { ... }` 把加载与计算合并在同一个核函数体内，NVCC 必须为全部 256 个线程分配加载路径与计算路径寄存器需求的**并集**：

| 寄存器分类 | 对应代码变量 | 单线程 32-bit 寄存器数 |
| :--- | :--- | :---: |
| 累加器阵列 | `float threadResults[WMITER * TM * WNITER * TN]` = `float[128]` | **128** |
| SMEM 切片缓存 | `float regM[16]` + `float regN[8]` | **24** |
| 搬运暂存与地址状态 | `float4 tmp`（4）、`A/B/As/Bs/C` 指针、半块行列索引、双分支循环计数器与谓词 | **25–40** |
| **单线程合计** | 向上按 Ampere 粒度对齐（每 Warp 256 寄存器 $\equiv$ 单线程 8 的倍数） | **176–192（典型 184）** |

按 RTX A6000（GA102，`sm_86`）单 SM 硬件资源上限逐项核算驻留块数（Occupancy）：

| SM 硬件资源（GA102） | 单 SM 上限 | Kernel 11 单 Block 占用（A6000 配置） | 最大允许 Blocks/SM |
| :--- | :---: | :---: | :---: |
| 最大线程数 / Warp 数 | 1,536 线程（48 Warps） | 256 线程（8 Warps） | $\lfloor 1536 / 256 \rfloor = 6$ |
| 静态共享内存（默认上限） | 48 KB/Block（SM 总量 100 KB） | $2 \times (128\times 16 + 16\times 256) \times 4 = \mathbf{48\text{ KB}}$ | $\lfloor 100 / 48 \rfloor = 2$ |
| **32-bit 寄存器文件**（瓶颈） | **65,536 个**（单线程上限 255） | $256 \times 184 = \mathbf{47{,}104}$ 个（即使按 176 算也达 45,056） | $\lfloor 65536 / 47104 \rfloor = \mathbf{1}$ |

<div class="takeaway">

**双杀闭环**：寄存器并集把 Kernel 11 锁死在 **1 Block/SM（8 Warps/SM，理论占用率 $8/48 = 16.7\%$）**；而 Kernel 10 虽然理论占用率同样是 `16.7%`，但 Kernel 10 是 **2 Blocks/SM × 4 Warps/Block = 8 个全程活跃的计算 Warp**，且两个 Block 彼此屏障独立——一个 Block 撞上 `__syncthreads()` 时，另一个 Block 仍可喂满 4 个 Warp Scheduler。Kernel 11 只有 **1 个大块**，一旦进入 Phase 1 / Phase 3，整个 SM 便陷入每调度器仅 1 Warp（有效计算占用率 $4/48 = \mathbf{8.3\%}$）的饥饿态，彻底丧失块间延迟掩盖能力。

</div>

{% details 对比推导：为什么 `runner.cu` 中 A100 的注释配置选用了小得多的 `BM=64, BN=128, TM=TN=4`？ %}

代入 `runner.cu` 第 395–403 行的 A100 配置（`NUM_THREADS=256, BM=64, BN=128, BK=16, WM=32, WN=32, WNITER=2, WMITER=1, TM=4, TN=4`）：

1. **双缓冲 SMEM**：
   $$
   \text{SMEM}_{\text{A100}} = 2 \times (64 \times 16 + 16 \times 128) \times 4\text{ B} = 24{,}576\text{ B} = \mathbf{24\text{ KB}}
   $$
   相比 A6000 的 48 KB 直接减半，GA100（单 SM 最高 164 KB SMEM）可轻松容纳多个块。
2. **寄存器需求骤降**：
   `threadResults` 仅 $1 \times 4 \times 2 \times 4 = 32$ 个，`regM + regN` 仅 $4 + 8 = 12$ 个，加上地址与分支寄存器，单线程约 **72–88 个寄存器**（对齐后按 88 计）：
   $$
   256 \times 88 = 22{,}528\text{ regs/Block} \implies \left\lfloor \frac{65{,}536}{22{,}528} \right\rfloor = \mathbf{2\text{ Blocks/SM}}
   $$
   （若编译优化至 $\le 80$ 寄存器/线程，甚至可达 **3 Blocks/SM**）。
3. **代价权衡**：A100 配置虽然恢复了多块驻留、缓解了调度器饥饿，但 SMEM 算术强度大幅滑坡至：
   $$
   \text{AI}_{\text{SMEM}}^{\text{A100}} = \frac{2 \times 4 \times 8}{4 \times (4 + 8)} = \frac{64}{48} = \mathbf{1.33\text{ FLOP/B}}
   $$
   仅为 A6000 配置（`2.67 FLOP/B`）的一半，受限于 `LDS` 发射带宽（MIO Throttle），这正暴露了 Kernel 11 在“高寄存器外积”与“多块驻留”之间进退两难的结构性矛盾。

{% enddetails %}

---

## 6. 次级微架构损耗：Shared Memory 32-Bank 冲突与 Epilogue 跨步写回

除了三阶段屏障与调度器饥饿这两个主导瓶颈外，逐行展开 Kernel 11（A6000 配置）的内存地址模 32 运算，还能发现三处直接放大 `LDS` / `STS` 延迟的次级损耗。

### 6.1 `loadFromGmem` 阶段：写入 `As` 触发 4-way Bank Conflict

在 `db::loadFromGmem` 第 24–27 行中，矩阵 $A$ 在写入 `As` 时实时转置：

```cpp
As[(innerColA * 4 + c) * BM + innerRowA + offset] = tmp.{x, y, z, w}; // c = 0, 1, 2, 3
```

考察任意一个搬运 Warp（32 条连续 `t_load = 32w + lane`，其中 `lane ∈ [0, 31]`）：
- `innerRowA = 8w + floor(lane / 4)`（每 4 个相邻 Lane 共享同一个行号）
- `innerColA = lane % 4 ∈ {0, 1, 2, 3}`

代入 `BM = 128` 并对 32 个 SMEM Bank 取模（因 $128 \equiv 0 \pmod{32}$）：

$$
\text{Bank}_{As,\text{write}}(\text{lane}, c) = \Big(\underbrace{\big((\text{lane} \bmod 4)\cdot 4 + c\big)\cdot 128}_{\equiv\, 0 \pmod{32}} + 8w + \left\lfloor\frac{\text{lane}}{4}\right\rfloor + \text{offset}\Big) \bmod 32 = \Big(8w + \left\lfloor\frac{\text{lane}}{4}\right\rfloor + \text{offset}\Big) \bmod 32
$$

结果显而易见：对于同一个 `innerRowA` 的 4 个线程（例如 `lane = 0, 1, 2, 3`），它们写入的 4 个目标地址分别为 `As[0]`、`As[512]`、`As[1024]`、`As[1536]`——**地址完全不同，却 100% 落在同一个 Bank 0**！共享内存写入不存在广播合并，因此每次标量 `STS.32` 都必然产生 **4-way Bank Conflict**。

相比之下，矩阵 $B$ 的 `STS.128`（`Bs[(innerRowB + offset) * 256 + innerColB * 4]`）沿列连续分布，同 Warp 内 `innerColB` 连续递增，每 8 条 Lane 精准覆盖 32 个连续 `float`（Bank `0..31` 一一对应），达到 **0-way 无冲突**。

### 6.2 `processFromSmem` 阶段：读取 `As` 存在 2-way Bank Conflict

在 `db::processFromSmem`（第 47–60 行）中，A6000 配置的 Warp 内线程排布为 `8 × 4`（`threadRowInWarp = lane / 4 ∈ {0..7}`，`threadColInWarp = lane % 4 ∈ {0..3}`，`TM = 8, TN = 8`）：

1. **读取 `As`（2-way 冲突 + 4-way 广播）**：
   $$
   \text{idx}_{As}(\text{lane}, i) = \text{dotIdx}\cdot 128 + \text{wSubRowIdx}\cdot 64 + \text{threadRowInWarp}\cdot 8 + i
   $$
   同一 `threadRowInWarp` 的 4 个 `threadColInWarp` 线程读完全相同的地址，触发 **4-way 广播**。但 8 个不同 `threadRowInWarp ∈ {0..7}` 的地址偏移为 `{0, 8, 16, 24, 32, 40, 48, 56} + i`：
   $$
   \text{Bank}(\text{row} = r) \equiv (8r + i) \bmod 32 \equiv (8(r + 4) + i) \bmod 32 = \text{Bank}(\text{row} = r + 4)
   $$
   因此 `(row 0, row 4)`、`(row 1, row 5)`、`(row 2, row 6)`、`(row 3, row 7)` 四对不同地址两两碰撞到相同 Bank，形成 **2-way Bank Conflict**（即使编译器将 `i = 0..3` 合并为 `LDS.128`，行 0 与行 4 仍共同争抢 Bank `0..3`，冲突路数依旧为 2-way）。

2. **读取 `Bs`（0-way 无冲突 + 8-way 广播）**：
   $$
   \text{idx}_{Bs}(\text{lane}, i) = \text{dotIdx}\cdot 256 + \text{warpCol}\cdot 32 + \text{threadColInWarp}\cdot 8 + i
   $$
   `threadColInWarp` 仅取 `{0, 1, 2, 3}` 四个值，对应偏移 `{0, 8, 16, 24} + i` 严格落在互不重叠的 Bank 区间（`{0..3}, {8..11}, {16..19}, {24..27}`），且每个值由 8 个行线程共享，触发 **8-way 广播 + 0-way Bank Conflict**。

### 6.3 写回阶段（Epilogue）：`TN = 8` 造成的 16 字节跨步间隙

对比 [Kernel 10](../k10-warptiling/)（`TN = 4, WNITER = 4`）与 Kernel 11（`TN = 8, WNITER = 1`）的 `C` 写回循环（第 200–216 行）：
- Kernel 10 中，同行的 4 个列线程（`threadColInWarp = 0, 1, 2, 3`）单条 `STG.E.128` 写入列偏移 `0, 4, 8, 12`（连续 64 字节，2 个 L2 Sector 满载无间隙）。
- Kernel 11 中，`threadColInWarp * 8 + resIdxN` 使得 `resIdxN = 0` 轮次写入偏移 `0, 8, 16, 24`，相邻线程之间出现 **16 字节（4 个 `float`）的空洞**，直到 `resIdxN = 4` 才补写空洞，增加了单条写指令触及的 L2 Sector 数量。

| 访存操作（A6000 默认配置） | 指令类型 | Bank 冲突 / 合并特征 | 根因说明 |
| :--- | :---: | :--- | :--- |
| `loadFromGmem` 写 `As` | `STS.32` × 4/轮 | **4-way Bank Conflict** | `BM = 128 ≡ 0 (mod 32)`，同行的 4 列线程落入同一 Bank |
| `loadFromGmem` 写 `Bs` | `STS.128` × 1/轮 | **0-way（无冲突）** | 32 线程连续写 128 个 `float`，完整平铺 32 Bank |
| `processFromSmem` 读 `As` | `LDS.128` / `LDS.32` | **2-way Conflict** + 4-way 广播 | `TM = 8` 跨度令行 `r` 与行 `r+4` 相差 32 floats |
| `processFromSmem` 读 `Bs` | `LDS.128` / `LDS.32` | **0-way（无冲突）** + 8-way 广播 | 仅 4 个列偏移 `{0, 8, 16, 24}`，互不碰撞 |
| Epilogue 写回 `C` | `STG.E.128` × 2/行 | **16B 跨步间隙** | `TN = 8` 导致同行相邻线程 `float4` 间空出 4 个 `float` |

<div class="interactive-widget" data-widget="sgemm-bank-sim"></div>

> **动手实验提示**：将上方模拟器设为 `Stride = 128`、`Extra-Col Padding = 0`，观察所有 32 个跨步访问塌缩至同一 Bank 的冲突本质（正如 K11 按 `BM = 128` 转置写 `As` 时同组线程碰撞）。尝试把 `Padding` 分别调到 `+1` 与 `+4`：你会直观看到 `+1` 虽能把冲突降至 `1-way`，却立刻破坏 `4-float (16B)` 向量化对齐（即 [Kernel 8](../k8-bank-extra-col/) 踩过的坑）；而 `+4` 虽保持对齐却只能缓解而无法根治冲突——这也是工业界转向 **XOR Swizzle** 的根本动因。

---

## 7. 自动调优脚本 `kernel_11_autotuner.sh` 审计与剪枝偏差

上游仓库在 `scripts/kernel_11_autotuner.sh` 中为 Kernel 11 编写了 9 维穷举搜索脚本，总参数空间规模为：

$$
|\mathcal{S}| = \underbrace{4}_{B_K} \times \underbrace{3}_{B_M} \times \underbrace{3}_{B_N} \times \underbrace{4}_{W_M} \times \underbrace{4}_{W_N} \times \underbrace{4}_{W_{\text{NITER}}} \times \underbrace{4}_{T_M} \times \underbrace{4}_{T_N} \times \underbrace{2}_{N_{\text{threads}}} = \mathbf{73{,}728}\text{ 种配置}
$$

其中候选集合为：`BK ∈ {8,16,32,64}`、`BM, BN ∈ {64,128,256}`、`WM, WN ∈ {32,64,128,256}`、`WNITER ∈ {1,2,4,8}`、`TM, TN ∈ {4,8,16,32}`、`NUM_THREADS ∈ {128,256}`。脚本通过 `sed` 原地修改 `src/runner.cu` 中的 `K11_*` 常量，调用 `make` 重编译后使用 `timeout -v 8 ./sgemm 11` 限流运行。

将 `scripts/kernel_11_autotuner.sh`（第 64–87 行）与 `src/runner.cu`（第 430–445 行）逐条对齐，可发现两处隐蔽的剪枝缺陷：

| 校验项 | `src/runner.cu` 实际 `static_assert` | `kernel_11_autotuner.sh` 脚本写法 | 实际工程后果 |
| :--- | :--- | :--- | :--- |
| 半块行宽整除 | `(NUM_THREADS / 2 * 4) % BK == 0`<br>`(NUM_THREADS / 2 * 4) % BN == 0` | `(NUM_THREADS * 4) % BK == 0`<br>`(NUM_THREADS * 4) % BN == 0` | 漏写 `/ 2`（本网格内因 `64*4=256` 恰被最大 `BN=256` 整除而侥幸未触发，但扩展 `BN=512` 即失效） |
| **总元素数整除** | **`(BM * BK) % (4 * NUM_THREADS / 2) == 0`**<br>**`(BN * BK) % (4 * NUM_THREADS / 2) == 0`** | **`(BM * BK) % (4 * NUM_THREADS) == 0`**<br>**`(BN * BK) % (4 * NUM_THREADS) == 0`** | **反向过度剪枝（False Rejection）！** 条件严了 2 倍，导致合法单轮加载配置被错误跳过 |
| **静态 SMEM 上限** | 受 `sm_86` 默认 48 KB 限制：<br>`2 * (BM * BK + BK * BN) * 4 <= 49152` | **完全缺失** | 大量 64–256 KB 超限配置逃过剪枝，在 `make` / `ptxas` 阶段白白编译报错 |

{% details 工程自测：举出具体反例验证上述两类剪枝缺陷，并写出修正后的剪枝条件 %}

**1. 过度剪枝反例（合法配置被误杀）**

取 `NUM_THREADS = 256, BM = 64, BN = 128, BK = 8`：
- 实际参与加载的线程数为 $256 / 2 = 128$，每轮每线程读 4 个 `float`，一轮恰好搬运 $128 \times 4 = 512$ 个 `float`。
- 矩阵 $A$ 分块总元素 $B_M \cdot B_K = 64 \times 8 = 512$，正好 **1 轮完整加载**，`runner.cu` 中 `512 % (4 * 128) == 0` 完全合法！
- 但 `kernel_11_autotuner.sh` 第 80 行判断 `512 % (4 * 256) == 512 % 1024 != 0`，直接将该配置丢弃。同理，`BK = 8` 且 `BM = 64` 或 `BN = 64` 的全部 `256` 线程合法配置均被误杀。

**2. 漏检超限反例（浪费重编译时间）**

取 `BM = 128, BN = 256, BK = 32`：
- 双缓冲共享内存需求为 $2 \times (128\times 32 + 32\times 256) \times 4\text{ B} = 98{,}304\text{ B} = \mathbf{96\text{ KB}} > 48\text{ KB}$。
- 脚本未加 SMEM 上限检查，仍会改写 `runner.cu` 并触发完整 `make`，直至 `ptxas` 报 static shared memory overflow 才中断。

**3. 修正后的脚本剪枝条件**

```bash
HALF_THREADS=$(( NUM_THREADS / 2 ))
if ! (( (HALF_THREADS * 4) % BK == 0 && (HALF_THREADS * 4) % BN == 0 )); then continue; fi
if ! (( (BM * BK) % (4 * HALF_THREADS) == 0 && (BN * BK) % (4 * HALF_THREADS) == 0 )); then continue; fi
if (( 2 * (BM * BK + BK * BN) * 4 > 49152 )); then continue; fi
```

{% enddetails %}

---

## 8. 本章总结与演进路线

<div class="takeaway">

**Kernel 11 负优化（21,779.3 $\rightarrow$ 17,278.3 GFLOP/s）揭示的三条 GPU 流水线铁律**：

1. **绝不能在无动态寄存器重分配（`setmaxnreg`）的架构上把计算块劈成两半**：当所有 Warp 都需要计算输出块时，半块交替加载会把 2 块计算拉长成 3 阶段串行屏障，并使 50% 的 Warp Scheduler 在 2/3 的阶段内陷入单 Warp 饥饿。
2. **软件双缓冲必须算清“SMEM 翻倍 + 寄存器并集”的 Occupancy 账**：单 SM 仅剩 1 个线程块时，块内同步期间没有任何其他常驻 Block 可以兜底填充流水线。
3. **真正的双缓冲需要硬件异步拷贝引擎接管搬运**：只有让 **100% 的 Warp 全程参与计算**，并由硬件绕过寄存器直接完成 GMEM $\rightarrow$ SMEM 拷贝（Ampere `cp.async` / Hopper `TMA`），才能在零寄存器中转、零半块闲置的前提下隐藏全局内存延迟。

</div>

<div class="next-section">

看清了半块软件双缓冲的三重病灶后，下一章 **[Part 12：Kernel 12 `cp.async` 异步双缓冲与 CUTLASS / Tensor Core 演进 →](../k12-double-buffering-async/)** 将拆解作者如何启用 Ampere `cuda::memcpy_async` 与双 `mbarrier` 实现全块协同流水线，剖析其残留的三处短板，并完整衔接 CUTLASS 多级流水、XOR Swizzle、Hopper TMA + WGMMA 与 Blackwell TMEM 的工业级演进闭环。

</div>
