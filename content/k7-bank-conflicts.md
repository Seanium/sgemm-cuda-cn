在完成了 Kernel 6 的 `float4` 向量化访存后，NVIDIA Nsight Compute 性能分析器指出：当前内核仍存在 **Shared Memory Bank Conflict（共享内存存储体冲突）**，而 cuBLAS 则几乎完全避免了这类冲突。为此，Simon Boehm 在代码仓库中分别尝试了 **Kernel 7（`7_kernel_resolve_bank_conflicts.cuh`：线性化布局）** 与 Kernel 8（列填充法，详见下一章 Part 8）。本节首先独立呈现 **Kernel 7** 的完整源码与逐行剖析。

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

<div class="next-section" markdown="1">

线性化布局虽然把 `Bs` 读冲突压到了 0-way，却因毁掉 `LDS.128`/`STS.128` 而慢了 11.1%。在下一章 **[Part 8：Kernel 8 Extra-Col 列填充与 bank_calc.py →](../k8-bank-extra-col/)** 中，我们将继续剖析另一种思路——行尾填充 `extraCols = 5`，看它为何仍未逃脱向量化对齐与跨度碰撞的双重陷阱。

</div>
