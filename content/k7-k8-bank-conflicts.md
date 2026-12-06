在完成了 Kernel 6 的 `float4` 向量化访存后，NVIDIA Nsight Compute 性能分析器指出：当前内核仍存在 **Shared Memory Bank Conflict（共享内存存储体冲突）**，而 cuBLAS 则几乎完全避免了这类冲突。为此，Simon Boehm 在代码仓库中编写了 **Kernel 7（`7_kernel_resolve_bank_conflicts.cuh`）**、**Kernel 8（`8_kernel_bank_extra_col.cuh`）** 以及辅助分析脚本 **`scripts/bank_calc.py`**，分别尝试用**内存布局线性化（Linearize）**与**额外列填充（Extra-Col Padding）**两种经典手法消除 Bank Conflict。

然而，在博客正文中 Simon Boehm 跳过了这两个内核，仅在 Kernel 9 开头以脚注形式简短说明：

> “我跳过了 Kernel 7 和 Kernel 8，这两个内核是我研究如何最佳消除共享内存 Bank Conflict 时写的。它们确实消除了冲突（或尝试消除冲突），但整体性能反而更慢，因此这里不再展开讨论。”

从项目 `README.md` 的实测基准（NVIDIA RTX A6000，矩阵规模 $4096 \times 4096$）可以清晰看到这次“负优化”的量化结果：

| Kernel | A6000 吞吐量（GFLOP/s） | 相对 cuBLAS 性能 | 相对 Kernel 6 变化 |
| :--- | :---: | :---: | :---: |
| Kernel 5: 2D Blocktiling | `15,971.7` | 68.7% | -12.4% |
| **Kernel 6: Vectorized Mem Access** | **`18,237.3`** | **78.4%** | **基线（0%）** |
| **Kernel 7: Avoid Bank Conflicts (Linearize)** | **`16,213.4`** | **69.7%** | **-11.1%** |
| **Kernel 8: Avoid Bank Conflicts (Offset / Extra-Col)** | **`16,459.2`** | **70.8%** | **-9.7%** |
| Kernel 0: cuBLAS (FP32) | `23,249.6` | 100.0% | +27.5% |

尽管在正文里被略过，但这两个“失败实验”恰好揭示了 GPU 底层优化中极易踩坑的核心权衡：**消除 Bank Conflict 如果以牺牲 128-bit 向量化指令（`LDS.128` / `STS.128`）和引入额外地址计算为代价，净吞吐量反而会显著倒退。** 下面完整呈现上游仓库中的三个源文件，并逐行进行工程剖析。

---

## Kernel 7：`7_kernel_resolve_bank_conflicts.cuh`（线性化 `Bs` 布局）

Kernel 7 基于 Kernel 6（默认启动参数 $BM = BN = 128,\; BK = TM = TN = 8$，每 Block 共 $(128 \times 128)/(8 \times 8) = 256$ 个线程，即 8 个 Warp），核心改动是对共享内存矩阵 `Bs` 的存储布局进行**线性化重排（Linearize）**，使得内层点积循环中同一 Warp 的相邻线程能够连续读取 `Bs` 中相邻地址的元素，从而在读取 `Bs` 时彻底避免 Bank Conflict。

### 完整源码：`src/kernels/7_kernel_resolve_bank_conflicts.cuh`

```cpp
#pragma once

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#define CEIL_DIV(M, N) (((M) + (N)-1) / (N))

template <const int BM, const int BN, const int BK, const int TM, const int TN>
__global__ void sgemmResolveBankConflicts(int M, int N, int K, float alpha,
                                          float *A, float *B, float beta,
                                          float *C) {
  const uint cRow = blockIdx.y;
  const uint cCol = blockIdx.x;

  // BN/TN are the number of threads to span a column
  const int threadCol = threadIdx.x % (BN / TN);
  const int threadRow = threadIdx.x / (BN / TN);

  // allocate space for the current blocktile in smem
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  // Move blocktile to beginning of A's row and B's column
  A += cRow * BM * K;
  B += cCol * BN;
  C += cRow * BM * N + cCol * BN;

  // calculating the indices that this thread will load into SMEM
  // we'll load 128bit / 32bit = 4 elements per thread at each step
  const uint innerRowA = threadIdx.x / (BK / 4);
  const uint innerColA = threadIdx.x % (BK / 4);
  const uint innerRowB = threadIdx.x / (BN / 4);
  const uint innerColB = threadIdx.x % (BN / 4);

  // allocate thread-local cache for results in registerfile
  float threadResults[TM * TN] = {0.0};
  float regM[TM] = {0.0};
  float regN[TN] = {0.0};

  // outer-most loop over block tiles
  for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {
    // populate the SMEM caches
    // transpose A while loading it
    float4 tmp =
        reinterpret_cast<float4 *>(&A[innerRowA * K + innerColA * 4])[0];
    As[(innerColA * 4 + 0) * BM + innerRowA] = tmp.x;
    As[(innerColA * 4 + 1) * BM + innerRowA] = tmp.y;
    As[(innerColA * 4 + 2) * BM + innerRowA] = tmp.z;
    As[(innerColA * 4 + 3) * BM + innerRowA] = tmp.w;

    // "linearize" Bs while storing it
    tmp = reinterpret_cast<float4 *>(&B[innerRowB * N + innerColB * 4])[0];
    Bs[((innerColB % 2) * 4 + innerRowB * 8 + 0) * 16 + innerColB / 2] = tmp.x;
    Bs[((innerColB % 2) * 4 + innerRowB * 8 + 1) * 16 + innerColB / 2] = tmp.y;
    Bs[((innerColB % 2) * 4 + innerRowB * 8 + 2) * 16 + innerColB / 2] = tmp.z;
    Bs[((innerColB % 2) * 4 + innerRowB * 8 + 3) * 16 + innerColB / 2] = tmp.w;
    __syncthreads();

    // advance blocktile
    A += BK;     // move BK columns to right
    B += BK * N; // move BK rows down

    // calculate per-thread results
    for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
      // block into registers
      for (uint i = 0; i < TM; ++i) {
        regM[i] = As[dotIdx * BM + threadRow * TM + i];
      }
      for (uint i = 0; i < TN; ++i) {
        regN[i] = Bs[(dotIdx * 8 + i) * 16 + threadCol];
      }
      for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
        for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {
          threadResults[resIdxM * TN + resIdxN] +=
              regM[resIdxM] * regN[resIdxN];
        }
      }
    }
    __syncthreads();
  }

  // write out the results
  for (uint resIdxM = 0; resIdxM < TM; resIdxM += 1) {
    for (uint resIdxN = 0; resIdxN < TN; resIdxN += 4) {
      // load C vector into registers
      float4 tmp = reinterpret_cast<float4 *>(
          &C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN])[0];
      // perform GEMM update in reg
      tmp.x = alpha * threadResults[resIdxM * TN + resIdxN] + beta * tmp.x;
      tmp.y = alpha * threadResults[resIdxM * TN + resIdxN + 1] + beta * tmp.y;
      tmp.z = alpha * threadResults[resIdxM * TN + resIdxN + 2] + beta * tmp.z;
      tmp.w = alpha * threadResults[resIdxM * TN + resIdxN + 3] + beta * tmp.w;
      // write back
      reinterpret_cast<float4 *>(
          &C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN])[0] =
          tmp;
    }
  }
}
```

### 逐行源码解析与性能退化原因

相较于 Kernel 6，Kernel 7 仅修改了 `Bs` 的**写入端（第 55–59 行）**和**读取端（第 73–75 行）**，`As` 与 `C` 的读写逻辑完全不变。

1. **索引重排的数学等价性（行内 $16 \times 8 \to 8 \times 16$ 转置）**
   在默认配置 $BN = 128, TN = 8$ 下，每行有 $BN / TN = 16$ 个 `threadCol`（范围 $0\dots 15$），每个 `threadCol` 负责连续的 $TN = 8$ 列（即 $i \in [0, 7]$）。
   - 写入阶段：每个线程通过 `float4` 从全局内存加载 `B[r, c]`，其中行号 $r = \text{innerRowB} \in [0, 7]$，列号 $c = 4 \cdot \text{innerColB} + j$（$\text{innerColB} \in [0, 31],\; j \in \{0,1,2,3\}$）。
   - 将列号 $c$ 按 $TN = 8$ 拆分：
     $$\text{threadCol} = \left\lfloor \frac{c}{8} \right\rfloor = \left\lfloor \frac{4 \cdot \text{innerColB} + j}{8} \right\rfloor = \left\lfloor \frac{\text{innerColB}}{2} \right\rfloor$$
     $$i = c \bmod 8 = (\text{innerColB} \bmod 2) \cdot 4 + j$$
   - 代入第 56–59 行的写入下标，正好得到：
     $$\text{idx}_{\text{store}} = (r \cdot 8 + i) \cdot 16 + \text{threadCol}$$
   - 这与第 74 行读取下标 `Bs[(dotIdx * 8 + i) * 16 + threadCol]` 完全一致。逻辑上，Kernel 7 把 `Bs` 从 `[BK][BN/TN][TN]` = `[8][16][8]` 重排成了 `[BK][TN][BN/TN]` = `[8][8][16]`。
   - **硬编码局限**：注意源码中直接写死了常量 `8` 和 `16`（分别对应 `TN` 和 `BN/TN`），因此当 $M < 128$ 或 $N < 128$（`runner.cu` 回退至 `BM = BN = 64`）时该映射甚至不再通用。

2. **读取 `Bs` 确实实现了 0 Bank Conflict，但彻底失去了 `LDS.128`**
   - 在固定 `dotIdx` 与 `i` 时，Warp 内 Lane $0\dots 15$ 的 `threadCol` 为 $0\dots 15$，访问 16 个连续 float（16 个互异 Bank），Lane $16\dots 31$ 访问与 Lane $0\dots 15$ **完全相同的地址**并触发硬件广播（Broadcast），因此读取 `Bs` 为 **0-way Bank Conflict**。
   - **致命代价**：对单个线程而言，`i` 与 `i+1` 在 `Bs` 中的地址跨度变成了 **16 个 float（64 字节）**，不再连续。编译器无法再将 `for (i = 0; i < 8; ++i)` 合并为两条 128-bit `LDS.128` 指令，而是被迫生成 **8 条独立的 32-bit 标量 `LDS` 指令**——每个 `dotIdx` 步的 `Bs` 加载指令数暴涨 **4 倍**。

3. **写入 `Bs` 不仅失去 `STS.128`，还新引入了 2-way 写冲突**
   - 在 Kernel 6 中，写入 `Bs` 是一条无冲突的 128-bit `STS.128` 指令。
   - 在 Kernel 7 中，由于 `tmp.x/y/z/w` 分散在跨度为 16 个 float 的位置上，写入被迫拆解为 **4 条标量 `STS` 指令**，并夹杂了额外的整数地址计算（`% 2`、`/ 2`、`* 4`、`* 16`）。
   - 更糟的是，检验同一 Warp（固定 `innerRowB = w`，`innerColB = l` $\in [0, 31]$）执行写入 `tmp.x` 时的 Bank 编号：
     $$\text{bank}(l) = \big(128w + 64(l \bmod 2) + \lfloor l/2 \rfloor\big) \bmod 32 = \lfloor l/2 \rfloor$$
     因为 $64 \equiv 0 \pmod{32}$，偶数 Lane $2k$ 与奇数 Lane $2k+1$ 映射到**同一个 Bank $k$**，却写入相差 64 个 float 的不同地址，反而从 Kernel 6 的 0 冲突退化成了 **2-way 写冲突**！

4. **净性能反而下降 11.1%（18,237.3 $\to$ 16,213.4 GFLOP/s）**
   - 每次标量 `LDS` 仅用到 16/32 个 Bank（因为 Warp 内只有 16 个不同 `threadCol`），有效带宽仅 64 B/cycle——与 Kernel 6 中带有 2-way 冲突的 `LDS.128`（同样 16/32 Bank 活跃，64 B/cycle）并无带宽优势，却使 MIO（Memory I/O）指令队列的 `LDS`/`STS` 指令发射数量激增，加剧了指令发射与 MIO 队列节流开销。

---

## Kernel 8：`8_kernel_bank_extra_col.cuh`（`extraCols` 列填充法）

在 Kernel 7 失败后，Simon Boehm 尝试了教科书上另一种常见的消除 Bank Conflict 手段：为共享内存数组 `Bs` 的每一行增加额外填充列（Padding），即设置 `const int extraCols = 5`，将 `Bs` 的行宽从 `BN`（128）拉长到 `BN + extraCols`（133），期望通过与 32 互质的行跨度错开相邻行的 Bank 映射，同时保留 `regN[i]` 沿列方向连续访问的结构。

### 完整源码：`src/kernels/8_kernel_bank_extra_col.cuh`

```cpp
#pragma once

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#define CEIL_DIV(M, N) (((M) + (N)-1) / (N))

template <const int BM, const int BN, const int BK, const int TM, const int TN>
__global__ void sgemmResolveBankExtraCol(int M, int N, int K, float alpha,
                                         float *A, float *B, float beta,
                                         float *C) {
  const uint cRow = blockIdx.y;
  const uint cCol = blockIdx.x;

  // BN/TN are the number of threads to span a column
  const int threadCol = threadIdx.x % (BN / TN);
  const int threadRow = threadIdx.x / (BN / TN);

  // allocate space for the current blocktile in smem
  __shared__ float As[BM * BK];
  const int extraCols = 5;
  __shared__ float Bs[BK * (BN + extraCols)];

  // Move blocktile to beginning of A's row and B's column
  A += cRow * BM * K;
  B += cCol * BN;
  C += cRow * BM * N + cCol * BN;

  // calculating the indices that this thread will load into SMEM
  // we'll load 128bit / 32bit = 4 elements per thread at each step
  const uint innerRowA = threadIdx.x / (BK / 4);
  const uint innerColA = threadIdx.x % (BK / 4);
  const uint innerRowB = threadIdx.x / (BN / 4);
  const uint innerColB = threadIdx.x % (BN / 4);

  // allocate thread-local cache for results in registerfile
  float threadResults[TM * TN] = {0.0};
  float regM[TM] = {0.0};
  float regN[TN] = {0.0};

  // outer-most loop over block tiles
  for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {
    // populate the SMEM caches
    // transpose A while loading it
    float4 tmp =
        reinterpret_cast<float4 *>(&A[innerRowA * K + innerColA * 4])[0];
    As[(innerColA * 4 + 0) * BM + innerRowA] = tmp.x;
    As[(innerColA * 4 + 1) * BM + innerRowA] = tmp.y;
    As[(innerColA * 4 + 2) * BM + innerRowA] = tmp.z;
    As[(innerColA * 4 + 3) * BM + innerRowA] = tmp.w;

    tmp = reinterpret_cast<float4 *>(&B[innerRowB * N + innerColB * 4])[0];
    Bs[innerRowB * (BN + extraCols) + innerColB * 4 + 0] = tmp.x;
    Bs[innerRowB * (BN + extraCols) + innerColB * 4 + 1] = tmp.y;
    Bs[innerRowB * (BN + extraCols) + innerColB * 4 + 2] = tmp.z;
    Bs[innerRowB * (BN + extraCols) + innerColB * 4 + 3] = tmp.w;
    __syncthreads();

    // advance blocktile
    A += BK;     // move BK columns to right
    B += BK * N; // move BK rows down

    // calculate per-thread results
    for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
      // block into registers
      for (uint i = 0; i < TM; ++i) {
        regM[i] = As[dotIdx * BM + threadRow * TM + i];
      }
      for (uint i = 0; i < TN; ++i) {
        regN[i] = Bs[dotIdx * (BN + extraCols) + threadCol * TN + i];
      }
      for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
        for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {
          threadResults[resIdxM * TN + resIdxN] +=
              regM[resIdxM] * regN[resIdxN];
        }
      }
    }
    __syncthreads();
  }

  // write out the results
  for (uint resIdxM = 0; resIdxM < TM; resIdxM += 1) {
    for (uint resIdxN = 0; resIdxN < TN; resIdxN += 4) {
      // load C vector into registers
      float4 tmp = reinterpret_cast<float4 *>(
          &C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN])[0];
      // perform GEMM update in reg
      tmp.x = alpha * threadResults[resIdxM * TN + resIdxN] + beta * tmp.x;
      tmp.y = alpha * threadResults[resIdxM * TN + resIdxN + 1] + beta * tmp.y;
      tmp.z = alpha * threadResults[resIdxM * TN + resIdxN + 2] + beta * tmp.z;
      tmp.w = alpha * threadResults[resIdxM * TN + resIdxN + 3] + beta * tmp.w;
      // write back
      reinterpret_cast<float4 *>(
          &C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN])[0] =
          tmp;
    }
  }
}
```

### 逐行源码解析与性能退化原因

Kernel 8 在 `Bs` 声明与读写中引入了 `extraCols = 5`（第 25–26 行、56–60 行、74 行），但这带来了三个直接问题：

1. **破坏 128-bit（16 字节）地址对齐，同时丧失 `STS.128` 与大部分 `LDS.128`**
   - 128-bit 向量化指令（`STS.128` / `LDS.128`）要求起始地址必须是 **16 字节（即 4 个 `float`）的整数倍**。
   - 当 $BN = 128,\; \text{extraCols} = 5$ 时，行跨度为 $133$ 个 `float`（$133 \bmod 4 = 1$）。
   - **写入端（第 57–60 行）**：对于非 4 倍数行（`innerRowB = 1, 2, 3, 5, 6, 7`），`&Bs[innerRowB * 133 + innerColB * 4]` 不再 16 字节对齐，因此代码被迫将原本 1 条 `STS.128` 拆成 4 条标量 `STS`。更严重的是，32 个线程按 `innerColB * 4 + j` 以步长 4 写入标量 `float` 时，由于 $\gcd(4, 32) = 4$，仅命中 8 个 Bank，原本 0 冲突的 `STS.128` 瞬间退化成了 **4 条各带 4-way 冲突的标量 `STS`**！
   - **读取端（第 73–75 行）**：内层循环 `dotIdx = 0..7` 展开后，只有 `dotIdx = 0, 4` 的行首偏移是 4 的倍数（可生成 `LDS.128`）；`dotIdx = 2, 6` 仅为 2 的倍数（退化为 `LDS.64`，4 条指令）；而 `dotIdx = 1, 3, 5, 7` 完全无法对齐（退化为 8 条标量 `LDS`）。

2. **对同一 Warp 内的 `Bs` 行内读取冲突实际无效**
   - 仔细考察第 74 行的 Bank 映射：
     $$\text{bank}(\text{threadCol}) = \big(\underbrace{\text{dotIdx} \cdot 133}_{\text{全 Warp 相同常数}} + \text{threadCol} \cdot 8 + i\big) \bmod 32$$
   - 在任意一次 `dotIdx` 迭代中，同一 Warp 内的 32 个线程共享**完全相同的 `dotIdx`**。因此 `dotIdx * 5` 只是把所有 32 个线程的 Bank 编号统一平移了相同的偏移量，`threadCol = k` 与 `threadCol = k + 4` 之间相差 $4 \times 8 = 32 \equiv 0 \pmod{32}$ 个 Bank 的碰撞关系**丝毫未变**！
   - 行尾 Padding 仅对**跨行访问（同一 Warp 内不同线程访问不同行）**有效，无法解决单行内步长为 `TN = 8` 引起的 Bank Conflict。

3. **为何 Kernel 8（16,459.2 GFLOP/s）略快于 Kernel 7（16,213.4 GFLOP/s），仍大幅落后于 Kernel 6（18,237.3 GFLOP/s）？**
   - 相比 Kernel 7 所有 8 次 `dotIdx` 全部退化为 8 条标量 `LDS` 且伴有复杂的 `% 2`、`/ 2` 地址重排，Kernel 8 在 `dotIdx = 0, 4` 仍保留了 `LDS.128`、在 `dotIdx = 2, 6` 可退而使用 `LDS.64`，平均每步 `Bs` 加载指令数约 5.5 条（低于 K7 的 8 条），地址算术开销也更低，因此略快于 K7；但相比 Kernel 6 稳定的 2 条 `LDS.128` + 1 条无冲突 `STS.128`，依然损失了约 9.7% 的实测吞吐量。

---

## 辅助脚本：`scripts/bank_calc.py`（Bank Conflict 离线计算脚本）

上游仓库还保留了 Simon Boehm 在调试 Padding 方案时随手编写的 Python 脚本 `scripts/bank_calc.py`，用于离线模拟一个 32 线程 Warp 在不同行跨度（32 vs 33）下的 Bank 命中分布与冲突路数。

### 完整源码：`scripts/bank_calc.py`

```python
banks_naive = lambda r, c: (r * 32 + c) % 32
banks_one_extra = lambda r, c: (r * 33 + c) % 32

ITEMS_PER_WARP = 8


def printBankConflicts(bank_fun):
    for c in range(1):
        banks = []
        for i in range(32):
            row = (i * ITEMS_PER_WARP) // 16 
            col = (i * ITEMS_PER_WARP + c) % 16
            banks.append((i, row, col, bank_fun(row, col)))
        print("Step", c, "\n", "\n".join(["(" + ",".join(str(x) for x in i) + ")" for i in banks]))
        d = {k: 0 for k in range(32)}
        for i in banks:
            d[i[-1]] += 1

        count = 0
        for key, val in d.items():
            if val > 0:
                count += 1

        print(
            f"Bank conflicts (Step {c}): {sorted(d.items(), key=lambda item: item[1], reverse=True)[0][1]}, banks accessed: {count}/32\n"
        )


print("---NAIVE---")
printBankConflicts(banks_naive, 32)

print("\n---EXTRA COL---")
printBankConflicts(banks_one_extra, 33)
```

### 脚本机制解析与细节勘误

1. **脚本的建模对象（跨行访存场景）**
   - 脚本假设一个 32 线程的 Warp（`i = 0..31`）按如下方式映射到二维坐标 `(row, col)`：
     $$\text{row} = \left\lfloor \frac{8i}{16} \right\rfloor = \left\lfloor \frac{i}{2} \right\rfloor \in [0, 15], \qquad \text{col} = (8i) \bmod 16 \in \{0, 8\}$$
   - 也就是说，32 个线程分布在了 **16 个不同的行**（每行 2 个线程，分别在列 0 和列 8）。
   - **`banks_naive`（行跨度 32）**：由于 $(32r + c) \bmod 32 = c \bmod 32$，16 个偶数线程全部撞在 **Bank 0**，16 个奇数线程全部撞在 **Bank 8**——结果为 **16-way Bank Conflict**，仅利用 `2/32` 个 Bank。
   - **`banks_one_extra`（行跨度 33，+1 Padding）**：由于 $(33r + c) \bmod 32 = (r + c) \bmod 32$，偶数线程分布到 Bank `0..15`，奇数线程分布到 Bank `8..23`；仅 Bank `8..15` 重叠 2 次——冲突从 **16-way 骤降至 2-way**，活跃 Bank 数从 `2/32` 跃升至 **`24/32`**。

2. **上游草稿脚本中的一处小笔误**
   - 注意第 7 行函数定义为单参数 `def printBankConflicts(bank_fun):`，而第 31、34 行调用时传入了两个参数 `printBankConflicts(banks_naive, 32)` 和 `printBankConflicts(banks_one_extra, 33)`。直接运行会抛出 `TypeError: printBankConflicts() takes 1 positional argument but 2 were given`；去掉多余的第二个实参即可运行并得到上述精确统计。这也印证了它是作者在工作日志开发过程中快速验证想法的草稿工具。

3. **脚本模型与 Kernel 8 实际访存的关键偏差**
   - `bank_calc.py` 验证的是**多行同列访问（`row` 随线程编号变化）**时 `+1` 列填充的收益；而在 Kernel 8 的内层循环中，一个 Warp 内的所有线程访问的是 `Bs` 的**同一行 `dotIdx`**（`row` 不变，变化的是列号 `threadCol * 8`），因此把脚本中的列填充结论直接套用到 `Bs` 上并未奏效，反而因破坏 128-bit 对齐付出了更高代价。

---

## 总结对比：Kernel 6 vs Kernel 7 vs Kernel 8

| 对比维度（$BM=BN=128, BK=TM=TN=8$） | Kernel 6（Vectorize） | Kernel 7（Linearize） | Kernel 8（Extra-Col = 5） |
| :--- | :--- | :--- | :--- |
| `Bs` 共享内存大小 | $8 \times 128 = 1024$ floats（4 KB） | $8 \times 128 = 1024$ floats（4 KB） | $8 \times 133 = 1064$ floats（4.16 KB） |
| `Bs` 写入指令（GMEM $\to$ SMEM） | **1 条 `STS.128`** | 4 条标量 `STS` + 位/乘除算术 | 4 条标量 `STS` |
| `Bs` 写入 Bank Conflict | **0-way（无冲突）** | 2-way（奇偶 Lane 碰撞） | **4-way**（stride=4 标量写） |
| `Bs` 读取指令（每 `dotIdx` 步） | **2 条 `LDS.128`** | 8 条标量 `LDS` | 混合（`0,4` 为 `LDS.128`；`2,6` 为 `LDS.64`；奇数步为 8 条 `LDS`） |
| `Bs` 读取 Bank Conflict | 2-way（16/32 Bank 活跃） | **0-way**（仍仅 16/32 Bank 活跃） | 未消除（2-way / 4-way 依然存在） |
| `As` 读写行为 | 2-way 写冲突 / 0 冲突 `LDS.128` 读 | 与 K6 相同 | 与 K6 相同 |
| A6000 实测性能（$4096^2$） | **18,237.3 GFLOP/s（78.4%）** | 16,213.4 GFLOP/s（69.7%） | 16,459.2 GFLOP/s（70.8%） |

这一对照实验为后续优化指明了清晰方向：**不要为了消灭单个 Profiler 警告而牺牲 128-bit 向量化指令与 MIO 发射效率。** 真正既能维持 `LDS.128` / `STS.128` 又能提升计算访存比的路线，是下一章的**超参数自动调优（Kernel 9）**以及将线程布局提升到 Warp 层次的 **Warptiling（Kernel 10）**。
