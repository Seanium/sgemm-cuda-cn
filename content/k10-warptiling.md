本节完整精译 Simon Boehm 原文中的 **Kernel 10: Warptiling** 章节，并附上上游仓库 `src/kernels/10_kernel_warptiling.cuh` 与 `scripts/kernel_10_autotuner.sh` 的完整源码及逐段工程注释。通过引入介于 Blocktiling 与 Threadtiling 之间的 **Warp 级分块（Warptiling）**，并在自动调优后配合 `float4` 向量化访存，我们在 RTX A6000（4096×4096）上将 SGEMM 性能从 Kernel 9 的 `19,721.0 GFLOP/s`（84.8% cuBLAS）推升至 **`21,779.3 GFLOP/s`（21.78 TFLOP/s，达到 cuBLAS 的 93.7%）**。

## 三级分块结构与 Warp 抽象

目前，我们的循环结构如下所示：

![引入 Warptiling 之前的 Blocktiling 与 Threadtiling 两级循环结构示意图](/assets/images/Loop_structure.png)

现在我们将在 Blocktiling 循环与 Threadtiling 循环之间再加入一层分块层次：**Warptiling（Warp 级分块）**。初看之下，Warptiling 可能会让人有些困惑，因为与线程块（Block）和线程（Thread）不同，Warp 并不会显式出现在 CUDA 代码的任何语法中。Warp 是一种硬件层面的执行特征，在标量化的 CUDA 软件编程模型里没有直接对应的显式对象。我们可以通过 `warpId = threadIdx.x % warpSize` 来计算给定线程的 Warp 编号<d-footnote>【译者工程注】此处为 Simon 原文中的一处笔误：在随后的完整内核源码 `10_kernel_warptiling.cuh` 第 234 行中，实际正确的写法是整数除法 `const uint warpIdx = threadIdx.x / WARPSIZE;`（决定线程属于哪一个 Warp），而取模运算 `threadIdx.x % WARPSIZE` 计算的是该线程在 Warp 内部的 Lane 索引（`threadIdxInWarp`，范围 `[0, 31]`）。</d-footnote>，其中 `warpSize` 是一个 CUDA 内置变量，在我用过的所有 CUDA GPU 上它的值都等于 32。

Warp 之所以对性能至关重要，主要原因包括（但不限于）：

- **Warp 是映射到 SM 内部 Warp Scheduler（Warp 调度器）的基本调度单元。**<d-footnote>在我的 RTX A6000 上，每个 SM 中有 4 个 Warp 调度器（Warp Scheduler），下面这张图展示了我对这一硬件结构的理解。</d-footnote>

![SM 内部 4 个 Warp 调度器（Warp Schedulers）与多个常驻 Warp 并发调度的结构示意图](/assets/images/WarpSchedulers.png)

- **共享内存（Shared Memory）的 Bank Conflict 只发生在同一个 Warp 内的线程之间**（关于 Bank Conflict 的细节我会在后续文章中专门展开）。
- **较新的 GPU 架构中存在寄存器缓存（Register Cache）**，更紧凑的 Threadtiling 能够为我们带来更好的寄存器缓存局部性（Register Cache Locality）。

Warptiling 的优雅之处在于，它使硬件上的**全部三个并行层次**都在代码中显式呈现了出来：

- **Blocktiling（块级分块）**：不同的线程块（Block）可以在不同的 SM 上并行执行。
- **Warptiling（Warp 级分块）**：不同的 Warp 可以在不同的 Warp 调度器上真正并行执行，也可以在同一个 Warp 调度器上并发交错执行（以隐藏指令延迟）。
- **Threadtiling（线程级分块）**：（非常有限数量的）指令可以在同一个 CUDA Core 上并行执行（即指令级并行，Instruction-Level Parallelism，简称 **ILP**）。

## Warptiling 核心循环代码与几何结构

Warptiling 在 CUDA 代码中的核心计算循环如下所示<d-footnote>完整汇编对比可查看原文附带的 [Godbolt 链接](https://godbolt.org/#z:OYLghAFBqd5TKALEBjA9gEwKYFFMCWALugE4A0BIEAZgQDbYB2AhgLbYgDkAjF%2BTXRMiAZVQtGIHgBYBQogFUAztgAKAD24AGfgCsp5eiyahUAV0wtyKxqiIEh1ZpgDC6embZMQAVnLOAGQImbAA5TwAjbFIpACZyAAd0JWIHJjcPL19E5NShIJDwtiiYnnibbDs0kSIWUiIMz28/CqqhGrqiArDI6LjrWvrGrJbBruCe4r6ygEprdDNSVE4uAFJYgGZg1A8cAGpVjZcJYDJiJDZD3FWtAEF1raYdi2wDo/ElFXqrm/vN7d2r0OLlQSiIhHQPzuDwBLzeILBmHoBAiUL%2Bj2e%2B2B5giRiUAH0AG6xAB0SDRMKegPh5ks%2BNIZmEBA4ZIp0M2ODoIT2LlwAEkAviACJ8gBqEAAsuQ9qEZnsoJK5esAELy2UAWh4coA9GqZjNfhgmGC9sEiHsAOq3ABKqhEfIAWrg3kK9htYodVdrdQB3OoJEQEABerwISj2THQ5qNYOw6gSpF%2Bv21ACpfnsU3sAAJEBJ1dh7ZUSvYAFSQryISFI2BYmFx6FQAGs9ikQ3tBKQ9sXCBxjWk9iIJbhi%2BJUEhgsASenMzm86QC8rQqXy3tK9Xa/Wmy3g68OzK9j3mCkhAOhyOWGOJ1O7hns7n82xCwBpZcVqs1uv0BvN1u7sh7F9Dz7E9B2HPZR3HExr1uW9ZwfS1i27Zk9nQGhwPkYIzAWcN7EYdC2ASMwiGwTA9giABPPYazHPY/VIBJpzvOcCwtJclx7FC0KNewmCwswcIYV4MAIoiSLIyjqKQWj/UYuD50fC0JT5EtcGtV8I16TtUJbMwIjohJVwYCcW2IhJw2CLsD2ZI80mg2D73ky1QmU1T1N4qYtLQpRdP0wzkRMEzsDM00mH3IDjyYOyZwcgsS2LMtXgSaJ1TXD8/NeX923/JDewiqKmPgkslwSvYktIFL31rdLtzbPd2Os4DIunbUkzuGNzTMM0ZQUCV8RLAAJa1cFuIURBdPYygADk9VrbnxfFgC/CIJHmvZCXQAhSPmoxGTHfEIgWJhMAJfEIFCHq%2BsG4bRoNG89nupRgGwNg2Atf1cInCAuqlELzVCaUuqfaUaC/FhzQkBIkCsdtQfNFNbmB2GM2Vch03u9GMcxzGQfQMGyOwWpEdxuGXCVAB2ZU0favZOuEQsl0OV0ppmu7qdp80i3GgA2aQWZg9DjQ6rrlRfRm9mmjZKdZoQTXZpzud5yWqZloW6cU8b3T5%2B62a61iXLUsWPSV6XBZprqivGxWpf5nW6biy2%2BeV025dQa10B9cbN0bPlMHUElyK1gXZa61AMk9r8mx9v31Edu7vT2VQjGWXtzW0ytXl8iz09XSrP2/dKneDun9Kj8bUtrKOSXUPZdStW17SdT0a91bPfMrMMc/XUiO%2BCQvVfNfSw7FkvfYOWIfHlRca6cg1jZtlWzeL/03Y94f/VL3UICn2vZVj/n48ytOV187yIlw7A%2B7jBNF/NRT9fGiB1czVidXlOu7UdZ1M3t7%2Bl2f5yVLWlntbbWKsr6djlhaEQChOZi3VrXJSgCm7xx5tqI2QpNYm1jPGCButoFTzgUuHe%2BtkG6ndGgxmPAuazXuvHROF5nrMFTmhbO5du6hVbv6HSZ9BJ9xvp3D8Uc%2BRMDevRMuudK7V3WBPd%2BDdriSyxujeOqwfDKi0NKDYPAVFCj4XLNhGRhGiIMmLNhQiRFcOkW/fBRDSy7wUfHAg0iIBUO1NIW689nZdTYSvQxFiNiulMb7XxYjN5QJgTYoqwDm6mlcTQ6JEgI5gwynmZYWVOzZ3MKQasdMvbnxCqeYcaN5pKChtWTAq0cZ41uEoFRypOaZhFtowOxTSkkQqUjZUNTVEi1vIuJpc80bxwlOgQkrxcmCVXOgfGwBghMGMtpW4YAuDhlIO7PYxhSLKiWeGDAmQmBoxgiqMWrs1kNOLJmJ8gdVRHP8eBMODTQiByGSM14Lh8QJCIOkqZ%2BltkoSIoRc0580YuDHpTW5EATkezOaC6S9EV63kUnKTMDNYiqlDu4XpKLVSDwxf/PetDdTiHoOYIwPFgA51DEdAgywcJQ0BeOWlXdaIMHoHsUG7CSAFIlIM302Aln0FZeyiasRJoRGINPd0YrzRi2kFRRgKdwxlQEVVPGklAoMSwf3EKIRSAr0ObcwJ0dp5bxfLqNxgdbbmlmdEDI%2BqAkSN9lXMeE8TXT3NXPUBgtwH8NWT6GopBNrYDtWqC6A0hojTGpmNx09GkeqDlq61ur3bXINQ6o1m9t57HdSA%2BN/DE0ZBTfarukjnWTxsdmy%2BOCfXu39YGwt3VephuumNDN5bgFxPjgkhsSTlWYHVIk1lEE/ydmrN5egRBzKhWrDM2MpA6CMDRpU%2BlXdrTYDHRO2pd9AG3h/k5e%2Bv9tHjVWBTLQJItDHp0XG%2BOPohIXhXGaKZ06wzEVIOGE8nD6J5MYKM%2Bgi6kbTu5aordrlv6AddGLY9aiz0XsDkuvY07HlAYASB2xh6IMnug2TS91seV/JfeqNgyRzRfnQAZF5nYvbpRqXdPcEA5YRG9qPMW56FEMdLsCACTc2NMdRWLEW5Mc33Vo3LVCNAVDStuSx1UonxMwt9bWnA%2BqXB8e5QomTBNQVi3k58wNtwBNowxku2VRACLjWrGaaICYCb4g%2BEQYERmMxXAgAZxR6wub3FUV9JgOq9UwvU0QJFAEYX5vcDBKN2iDSqPPT4bDLmCWrnnMaJIKg9gwR9OOPCYIzgBWIHF1LXTlReZ1ba28sqVR7C0IF2BqLtXRF8%2BV/zaGDUESroHDG1TalFZtaF0rMKtS9OLOVxN9WauNZi2XFrAc43tYK110gJWo0wtiFVwbNXhvu0OaNmgYmCZNYCS1oMbX0Ydc8yF%2BgYWs0wo2Ct4L3m6sbb89t8Te3VwtZ9EdmD0I7pCf/HRrq/nxpSc4jt6VNXtMBpwCm5TtzY3Saexpm5rpwd1v0999G5nhCWerEQGzLAwT2dhrKtMGxcDObR1jNznTOvrZ9NcrbIOqtYtq/N9wqpwsxci2ovbeWMYY5fVZnHtmCfEyJ05nnrnYhc0pqdu7SbaePYZ7eJnZ22dZoi7U6LsW0eff5vdYp5EnhsKUBAdtX3ddpPlHLTAUZ2OSabtbogtuQWw806ih3UdUfm/i0kQipLXhPtneGPc6X3AZ3erw8nFu/vFxELpHxTG7cKL9XH92TuEIkIUUc1FyeIjx/UJ7xRUe5YEEB03EvHG4pNyz8qAgBfC/wewMAQDyoc9553at1UjjxuM3F1jE7hX3ejzOUqGr%2Bl4XPw77RWPufU9D8tPgjvvfC/eNT%2BYsRoHgv9ME5jHXFOsN5eE11HPBiE%2BuiB8f9wae9ZIMz7x7P0%2BT/54OBTcXh%2B6bl8T53%2BEqHb%2BU1RbX5/bfLGBDWpC/egUuX%2BTfbvfxJfDGKnTzQfauB5EfbFf0e5eWcrMAiA%2BfcJTTSPeve6fRS/NfAySAobLfcXXfHfffM3LGeOOMSoUSWFD5CZNgMGNgMwX9SPN/AeafNvZjJuVvWfKRI4dPG/OnP/FvPg4QuvLGHgqfXSR/UvJPB/S/BPEFa/VSKvO/KQxQtQp/SDJfeOIlElHtMqCqJlUdTgjdfA9GeQ0dKOQbT/BvJQRw7/SvX/FUBw32CUWQ%2BvewtdKOBmZw7w9QYIkFIqbQyQ0I2UQA2A9GbxNdaw2bIQn0bA%2B2crUI3w28R%2BZDNSX%2BFA%2BIggrGCALAufSJOTQI32RDcDXjGA2wgggDUA6QtI8oyfLIw9NMBo%2BvEA1RMopA2xSo1w6oig7o%2B6KgwvCY6gnRSPKYqYzbMFV0F3DGeOQjUZZ8dCPZHCR9AgYAJAOzNHCQvjF8ZFUhPYNY14HpX1cMa3H0fZNHfXQ3XOY3U3fmHXXDH0ANYiPDClFw5IxdX7OWVI23M/QQloq/RBLQzw%2B/FPVogwl/NHeQ/o5Q7FVQ8A9QvdcQ13XQiIR/Pw%2BLC4nkUqDaTHL5cCRYbJAeLhU%2BIFbgpGFMN5CzANR8MWEFcrUo8EufMJIsQLJnZE5%2BaxI7H7TsaPc0LIlElwtwivVTVUcUxHCafEuwwErqGIiU1UivR5BRdUuo10aNQw7o%2BOIVEFUZOwf8B9BvGdF9ajL3bGQnV7YxW5PnLHazIXI4BzYnUnIoseLmRk0k5kTrFfNIkg9vIYxw3kvAm04o5fXOAxYMsgsHKosI9XKLUYyMpRXUMqDsR8AAcWHGLDMASEsG%2BIsmnSX2pi6g/1dA5NhPSPaMTOyMzFyP3VsUKLGKjIUNxP0J3SZxiKFMxhMwSCdTFghihlvESPXQK3Lxq01xhSiFqDHJaxjmm0UQHP9nGhHJYDHNzlXQnNqSnNVC0W7xqznM3MzFXKmyAP7IO3XPoEhlPN7R3P%2BNUX3L2A9CPNVBPIXMHMO2XKxlXNXluQ3K3JXSSPHUnKuzQ2PIJnvP/L7JWN9C%2BLGQvEbCXydPomx1x3xzdLtI9LJzTIp0l19JfX9M80DOCVINLDrOGPUAbP3COTbPbKIPALjMGMyMTJqM5xnJMQIjgufxmJtLmJoLeKEovS4DmHoG4B8H4G8C4B0HIHQG4BcAUCFBgmUx0JbAWCWCBE2D4HICIG0DErmEbF8FPUmjJg2E0XMo2AAE5YgeAfANgyYuZDBuBpB%2BA2AQAyYyYSQeZJppARVpAtAfAyhYhNhyAZK5KFKuB%2BAlAQB1F9LZKxLyA4BYAUAFhcwiJKBqBhIEhBJSBQh2AVgJQAg%2BQ1JSNzQZAz0SQpL/BCASAIcDBBBhAxAJBOAZA5BhBlA1BNBEryB9AeByBPiWAEhuA%2BBxLJLpKDL5LuAAB5f5IiTiGUUUFwEFMoKqngeUNwAiPKseTRGYfgBKnQOYCAFAHKvKrKiFdAbaxgGIJgQkVAVAMoLQMwAanAQkalbAUUAgbAH0GapKCK/gedK06gCIKasVVgUgciUa/gcGuociGaiIXQSoBK3S4SFOGapgegKG3qnANgkwSQHGggasKoUZWK3qhg8wYiaGygTHCS3q5ECIecSGtwHAKanTDy3gJKkGFgYAJQL6n6v65gampq0QIlNq2QEWrqjQKa/qwwYwUwCwKwBm2KyAOYcqtIMm9UGajYPYdUIUUIIUXAZUBQbM3W9UJ6HVJJdUDAHARmOoMcRmHK0SfESaZym2i%2BGA1RJ24iF25ypQNgX2w9dUdUD5dQPHdUdWmWRmdUQkXWxER26vHgMmGK7AWwewRwCAZwYYbwAawICYIoEoAwZLPIdIdwJoIu3IdOpgboAu6YawVO5G6oMYbOgwVoKujoeoGuzSVu5usurIAasEToLujyKQOYJQTS5YUelyrgGqgG6argJala4Vda%2BUfAYgf8B4LUA6gy/UcgcsWsPoE3aety8gDy0KkkDYYKnwMmey6y6QMyry5yueqKmKgwQ6wy8gYynwU9WIayngHgIKry6y8yvysmaejYSa3ql%2BvSne5KxAE6kAN6j6i6s6m6gqjgbgUIZa1a0kU9XSpByergEQW4EQMaCAf232/a2q9ehqgakWlqyQdqyWlQaW3q2WtutIJwI6Fu3Oo6Yewuga4uqunhnIFIKu/huujh9oXuvZVuhutoJgDu8YQobugemR8utRoe/O1RuYT5bAbATaOK8ameyByK7gIUbAd61Jfmm9TsLBpetavB1euqjenS6ULa3Km63aremBxK3e4y6QaykkMmLQSaSaO%2B0KrQSXey2QOmk%2B5%2B7gV%2B%2BKne4x2IUx/gaB9%2B3e0ZV9Th6QIAA%3D)。</d-footnote>：

```cpp
// dotIdx 遍历共享内存（SMEM）中缓存的 BK 维度切片
for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
  // 将当前线程负责的 warptile 切片填充到寄存器中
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

  // 执行 warptile 矩阵乘法。后续这种结构也能很好地映射到
  // 运行在 Tensor Core 上的 Warp 级矩阵指令。
  for (uint wSubRowIdx = 0; wSubRowIdx < WMITER; ++wSubRowIdx) {
    for (uint wSubColIdx = 0; wSubColIdx < WNITER; ++wSubColIdx) {
      // 利用寄存器缓存局部性计算单线程负责的结果子块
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
```

我尽最大努力在下面画出了全部三个分块层次的可视化示意图，尽管整体结构已经变得相当复杂<d-footnote>NVIDIA 官方的 [CUTLASS 高效 GEMM 文档](https://github.com/NVIDIA/cutlass/blob/master/media/docs/efficient_gemm.md) 对 Warptiling 进行了更加深入的剖析，其中的层次可视化图示极具启发性。</d-footnote>。每个 Warp 将负责计算一个尺寸为 `(WSUBN * WNITER) x (WSUBM * WMITER)` 的输出块；而每个线程则负责计算 `WNITER * WMITER` 个尺寸为 `TM * TN` 的子块。

![Kernel 10 Warptiling 三级分块（Block → Warp → Thread）完整几何映射与寄存器索引示意图](/assets/images/kernel_10_warp_tiling.png)

## 自动调优结果与多尺寸 cuBLAS 性能对比

在对参数进行自动调优（Autotuning）之后，性能从 19.7 TFLOP/s 提升到了 21.7 TFLOP/s（原文写为在 A100 上）<d-footnote>【译者数据核对】根据上游仓库 `README.md` 的实测基准表，19.72 TFLOP/s（`19,721.0 GFLOP/s`，cuBLAS 的 84.8%）提升至 21.78 TFLOP/s（`21,779.3 GFLOP/s`，cuBLAS 的 93.7%）是在 **RTX A6000（GA102）** 4096×4096 尺寸下的实测数据；而紧随其后的多尺寸对比折线图（FP32 峰值接近 19.5 TFLOP/s）则是在 **NVIDIA A100（GA100）** 上生成的。</d-footnote>。

下面这张图表展示了我们的 Warptiling 内核与 cuBLAS 在矩阵尺寸递增时的性能对比<d-footnote>这张多尺寸对比图是在 NVIDIA A100 上生成的，因此纵轴的绝对 FLOP/s 数值与 RTX A6000 上的结果有所不同。</d-footnote>：

![Kernel 10 Warptiling 与 cuBLAS 在不同方阵尺寸下的 GFLOP/s 性能对比折线图（A100 实测）](/assets/images/cublas_vs_kernel_10_sizes.png)

在 2048 和 4096 维度下，我们实测的 FLOP/s 吞吐量仅比 cuBLAS 慢了几个百分点。然而，在更小的矩阵尺寸下，相比 NVIDIA 官方库我们的表现却相当糟糕！

造成这一现象的原因在于：cuBLAS 内部并非只有单一一份 SGEMM 实现，而是包含了**数百个特化内核**<d-footnote>这大概也解释了为什么编译好的 cuBLAS 动态库体积高达 500 MB。要打印其中的所有内核名称，可以运行：`cuobjdump --list-text <cublas location>`。</d-footnote>。在运行时，cuBLAS 会根据输入矩阵的维度动态挑选最合适的内核来执行<d-footnote>我针对 4096 以内的所有方阵维度都发起过矩阵乘法测试，一共观察到了 16 个不同的 SGEMM 内核。这里有一份[追踪 cuBLAS 实际启动内核的脚本](https://gist.github.com/Chillee/f86675147366a7a0c6e244eaa78660f7#file-4-matmul-bench-py-L11)（感谢 [Horace He](https://horace.io/) 分享）。</d-footnote>。我对 cuBLAS 的调用进行了轨迹追踪，以下是它在各个矩阵尺寸下实际调用的内核与耗时<d-footnote>此处的内核追踪数据是通过 [Nsight Systems](https://developer.nvidia.com/nsight-systems) 命令行工具采集的。</d-footnote>：

| 矩阵尺寸（Matrix size） | cuBLAS 调度内核名称（Name） | 执行耗时（Duration） |
|---:|---|---:|
| 128 | `ampere_sgemm_32x32_sliced1x4_nn` | 15.295 μs |
| 256 | `ampere_sgemm_64x32_sliced1x4_nn` *紧接* `splitKreduce_kernel` | 12.416 μs + 6.912 μs |
| 512 | `ampere_sgemm_32x32_sliced1x4_nn` | 41.728 μs |
| 1024 | `ampere_sgemm_128x64_nn` | 165.953 μs |
| 2048 | `ampere_sgemm_128x64_nn` | 1.247 ms |
| 4096 | `ampere_sgemm_128x64_nn` | 9.290 ms |

在维度 256 时，cuBLAS 实际上连续调用了两个内核：先执行一个矩阵乘法内核，紧接着执行一个归约（Reduction）内核。这里的 **Split-K** 技术指的是将 $K$ 维度切分到多个线程块（Threadblock）上并行计算。这意味着每个线程块只计算矩阵 $C$ 对应输出块的一部分累加和，随后 cuBLAS 再启动一个归约内核将各部分结果汇总为最终输出。这需要分配额外的显存工作空间，用于在归约之前暂存中间结果。我设想其执行方式如下图所示（但对此处的底层实现细节并不完全确定）：

![Split-K 策略示意图：沿 K 维度将矩阵乘法切分给多个线程块并行累加，再由归约内核汇总至最终输出矩阵 C](/assets/images/split_k.png)

因此，如果我们的目标是编写一个在所有矩阵形状和尺寸上都能保持高性能的通用数学库，我们就需要针对不同尺寸区间编写多种特化内核，并在运行时动态分发（Dispatch）到最匹配的实现。

## 负结果记录：Threadblock Swizzling 与循环重排

在这里我也想汇报一项**负结果（Negative Result）**：针对这个内核，我原本还额外实现了一项被称为 **Thread Swizzling（线程块坐标重排）** 的优化。该技术假设 GPU 会按照 `blockIdx` 递增的顺序派发线程块，通过优化 `blockIdx` 到矩阵 $C$ 分块坐标的映射关系来提升 L2 Cache 局部性<d-footnote>请记住，L2 缓存是面向全局内存（Global Memory）的缓存，且整张 GPU 共享同一块 L2 缓存。</d-footnote>（更多原理与可视化可参考这篇 [NVIDIA 官方博客](https://developer.nvidia.com/blog/optimizing-compute-shaders-for-l2-locality-using-thread-group-id-swizzling/)）。然而在实测中它并没有带来性能提升——推测是因为当前内核的 L2 命中率本身已经达到了相当高的 80%——因此我最终移除了这段 Swizzling 代码<d-footnote>如果对具体实现感兴趣，可以查看[此次提交记录](https://github.com/siboehm/SGEMM_CUDA/commit/9a4dd77232d416649c13401c2382cdf95ded3760)。</d-footnote>。

将沿 `BK` 维度的循环提到外层是非常合理的，因为它严格遵循了我们的核心准则——**“加载一批数据，然后尽可能多地在这些数据上做计算”**。更进一步地，这意味着 `BK` 循环内部发生的所有*计算*操作彼此都是相互独立的，从而可以被并行执行（例如充分利用指令级并行 ILP）。

在此基础上，我们现在也可以开始提前预取（Prefetch）下一轮循环所需的数据，这项技术被称为**双缓冲（Double Buffering）**（将在下一章深入展开）。

---

## 完整源码参考：`src/kernels/10_kernel_warptiling.cuh`

以下为上游仓库 `siboehm/SGEMM_CUDA` 中 Kernel 10 的完整代码：

```cpp
#pragma once

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#define CEIL_DIV(M, N) (((M) + (N)-1) / (N))
const int WARPSIZE = 32; // warpSize is not constexpr

namespace wt {
template <const int BM, const int BN, const int BK, const int rowStrideA,
          const int rowStrideB>
__device__ void loadFromGmem(int N, int K, const float *A, const float *B,
                             float *As, float *Bs, int innerRowA, int innerColA,
                             int innerRowB, int innerColB) {
  for (uint offset = 0; offset + rowStrideA <= BM; offset += rowStrideA) {
    const float4 tmp = reinterpret_cast<const float4 *>(
        &A[(innerRowA + offset) * K + innerColA * 4])[0];
    // float4 tmp;
    // asm("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
    //     : "=f"(tmp.x), "=f"(tmp.y), "=f"(tmp.z), "=f"(tmp.w)
    //     : "l"(&A[(innerRowA + offset) * K + innerColA * 4]));
    As[(innerColA * 4 + 0) * BM + innerRowA + offset] = tmp.x;
    As[(innerColA * 4 + 1) * BM + innerRowA + offset] = tmp.y;
    As[(innerColA * 4 + 2) * BM + innerRowA + offset] = tmp.z;
    As[(innerColA * 4 + 3) * BM + innerRowA + offset] = tmp.w;
  }

  for (uint offset = 0; offset + rowStrideB <= BK; offset += rowStrideB) {
    reinterpret_cast<float4 *>(
        &Bs[(innerRowB + offset) * BN + innerColB * 4])[0] =
        reinterpret_cast<const float4 *>(
            &B[(innerRowB + offset) * N + innerColB * 4])[0];
    // asm("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];"
    //     : "=f"(Bs[(innerRowB + offset) * BN + innerColB * 4 + 0]),
    //       "=f"(Bs[(innerRowB + offset) * BN + innerColB * 4 + 1]),
    //       "=f"(Bs[(innerRowB + offset) * BN + innerColB * 4 + 2]),
    //       "=f"(Bs[(innerRowB + offset) * BN + innerColB * 4 + 3])
    //     : "l"(&B[(innerRowB + offset) * N + innerColB * 4]));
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

} // namespace wt

/*
 * @tparam BM The threadblock size for M dimension SMEM caching.
 * @tparam BN The threadblock size for N dimension SMEM caching.
 * @tparam BK The threadblock size for K dimension SMEM caching.
 * @tparam WM M dim of continuous tile computed by each warp
 * @tparam WN N dim of continuous tile computed by each warp
 * @tparam WMITER The number of subwarp tiling steps in M dimension.
 * @tparam WNITER The number of subwarp tiling steps in N dimension.
 * @tparam TM The per-thread tile size for M dimension.
 * @tparam TN The per-thread tile size for N dimension.
 */
template <const int BM, const int BN, const int BK, const int WM, const int WN,
          const int WNITER, const int TM, const int TN, const int NUM_THREADS>
__global__ void __launch_bounds__(NUM_THREADS)
    sgemmWarptiling(int M, int N, int K, float alpha, float *A, float *B,
                    float beta, float *C) {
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
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  // Move blocktile to beginning of A's row and B's column
  A += cRow * BM * K;
  B += cCol * BN;
  // Move C_ptr to warp's output tile
  C += (cRow * BM + warpRow * WM) * N + cCol * BN + warpCol * WN;

  // calculating the indices that this thread will load into SMEM
  // we'll load 128bit / 32bit = 4 elements per thread at each step
  const uint innerRowA = threadIdx.x / (BK / 4);
  const uint innerColA = threadIdx.x % (BK / 4);
  constexpr uint rowStrideA = (NUM_THREADS * 4) / BK;
  const uint innerRowB = threadIdx.x / (BN / 4);
  const uint innerColB = threadIdx.x % (BN / 4);
  constexpr uint rowStrideB = NUM_THREADS / (BN / 4);

  // allocate thread-local cache for results in registerfile
  float threadResults[WMITER * TM * WNITER * TN] = {0.0};
  // we cache into registers on the warptile level
  float regM[WMITER * TM] = {0.0};
  float regN[WNITER * TN] = {0.0};

  // outer-most loop over block tiles
  for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {
    wt::loadFromGmem<BM, BN, BK, rowStrideA, rowStrideB>(
        N, K, A, B, As, Bs, innerRowA, innerColA, innerRowB, innerColB);
    __syncthreads();
    wt::processFromSmem<BM, BN, BK, WM, WN, WMITER, WNITER, WSUBM, WSUBN, TM,
                        TN>(regM, regN, threadResults, As, Bs, warpRow, warpCol,
                            threadRowInWarp, threadColInWarp);
    A += BK;     // move BK columns to right
    B += BK * N; // move BK rows down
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

### 源码关键模块逐段解析

1. **`__launch_bounds__(NUM_THREADS)` 与编译期常量化**：
   - `const int WARPSIZE = 32;` 绕过了内置变量 `warpSize` 不是 `constexpr` 的限制，使 `WMITER`、`WSUBM`、`WSUBN`、`rowStrideA`、`rowStrideB` 全部成为编译期常量，编译器得以将 `processFromSmem` 中的所有内层循环彻底展开，并将数组 `threadResults`、`regM`、`regN` 静态映射到物理寄存器（避免回退到慢速 Local Memory）。
   - `__launch_bounds__(NUM_THREADS)` 显式告知 NVCC 每个 Block 仅包含 `NUM_THREADS`（A6000 最优配置下为 `128`）个线程，方便编译器在寄存器分配与 SM 占用率之间做更激进的调度权衡。
2. **`wt::loadFromGmem`（GMEM → SMEM 128-bit 向量化加载与 A 矩阵转置）**：
   - 每个线程单步以 `float4`（128-bit）读取 4 个连续 `float`。
   - 对矩阵 $A$：读入 `tmp` 后按列主序转置写入 `As`（`As[(innerColA * 4 + c) * BM + innerRowA + offset]`），使后续 `processFromSmem` 沿 `M` 方向读取 `As` 时访问连续地址，从而生成 `LDS.128` 指令。
   - 对矩阵 $B$：直接以 `float4` 向量化读取并向量化写入 `Bs`，同时生成 `LDG.E.128` 与 `STS.128`。
3. **三级坐标映射（`sgemmWarptiling` 第 234–246 行）**：
   - **Block 内 Warp 定位**：`warpIdx = threadIdx.x / 32`，随后在 `(BM / WM) × (BN / WN)` 的 Warp 网格中定位 `(warpRow, warpCol)`。
   - **Warp 内子块（Warp Subtile）划分**：由模板参数 `WNITER` 推导出 `WMITER = (WM * WN) / (32 * TM * TN * WNITER)`，每个 Warp 迭代覆盖 `WMITER × WNITER` 个子块，单个子块大小为 `WSUBM × WSUBN`。
   - **Subtile 内线程定位**：`threadIdxInWarp = threadIdx.x % 32`，32 个线程按行主序铺满 `WSUBM × WSUBN`（共 `(WSUBM / TM) × (WSUBN / TN) = 32` 个线程块位）。
4. **`wt::processFromSmem`（Warp 级寄存器缓存与外积累加）**：
   - 针对每个 `dotIdx ∈ [0, BK)`，先一次性将该线程跨越 `WMITER` 个子块的 `WMITER * TM` 个 $A$ 元素装入 `regM`，再将跨越 `WNITER` 个子块的 `WNITER * TN` 个 $B$ 元素装入 `regN`。
   - 随后在四重循环中执行纯寄存器外积累加，完全复用 `regM` 与 `regN`。
5. **向量化 Epilogue 写回（第 286–311 行）**：
   - 指针 `C` 预先偏移至当前 Warp 的输出块左上角；外层遍历 `WMITER × WNITER` 个 Warp 子块，内层沿 `TN` 维度以步长 `4` 执行 `float4` 向量化读-改-写（`alpha * acc + beta * C`），前提条件为 `TN` 必须是 4 的倍数。
6. **上游 `src/runner.cu` 中调优出的两组最优超参**：
   - **RTX A6000（GA102）**：`NUM_THREADS=128, BM=128, BN=128, BK=16, WM=64, WN=64, WNITER=4, TM=8, TN=4`（推导出 `WMITER=1, WSUBM=64, WSUBN=16`）。
   - **NVIDIA A100（GA100）**：`NUM_THREADS=128, BM=64, BN=128, BK=16, WM=32, WN=64, WNITER=1, TM=4, TN=4`（推导出 `WMITER=4, WSUBM=8, WSUBN=64`）。

---

## 自动调优脚本：`scripts/kernel_10_autotuner.sh`

以下为上游仓库用于搜索 Kernel 10 九维模板参数空间的完整自动调优脚本：

```bash
#!/usr/bin/env bash

set -u 

# Define the range of values for each parameter
BK_VALUES=(8 16 32 64)
BM_VALUES=(64 128 256)
BN_VALUES=(64 128 256)
WM_VALUES=(32 64 128 256)
WN_VALUES=(32 64 128 256)
WNITER_VALUES=(1 2 4 8)
TM_VALUES=(4 8 16 32)
TN_VALUES=(4 8 16 32)
NUM_THREADS_VALUES=(128 256)

cd "$(dirname "$0")"
cd "../build"

RUNNER="../src/runner.cu"
OUTPUT="../benchmark_results/kernel_10_autotune_results.txt"

# Clear the output file
echo "" > $OUTPUT

# Set GPU to use
export DEVICE="0"
WARPSIZE=32


TOTAL_CONFIGS="$(( ${#BK_VALUES[@]} * ${#BM_VALUES[@]} * ${#BN_VALUES[@]} * ${#WM_VALUES[@]} * ${#WN_VALUES[@]} * ${#WNITER_VALUES[@]} * ${#TM_VALUES[@]} * ${#TN_VALUES[@]} * ${#NUM_THREADS_VALUES[@]} ))"
CONFIG_NUM=0

# Loop through all combinations of parameters
for BK in "${BK_VALUES[@]}"; do
for BM in "${BM_VALUES[@]}"; do
for BN in "${BN_VALUES[@]}"; do
for WM in "${WM_VALUES[@]}"; do
for WN in "${WN_VALUES[@]}"; do
for WN_ITER in "${WNITER_VALUES[@]}"; do
for TM in "${TM_VALUES[@]}"; do
for TN in "${TN_VALUES[@]}"; do
for NUM_THREADS in "${NUM_THREADS_VALUES[@]}"; do
echo ""
CONFIG_NUM=$(( CONFIG_NUM + 1 ))
# skip configurations that don't fullfil preconditions
NUM_WARPS=$(( NUM_THREADS / 32 ))
if ! (( BN % WN == 0 && BM % WM == 0 )); then
  echo "Error: BN % WN must be 0 and BM % WM must be 0."
  continue
fi
if ! (( (BN / WN) * (BM / WM) == NUM_WARPS )); then
  echo "Error: (BN / WN) * (BM / WM) must be equal to NUM_WARPS."
  continue
fi
if ! (( (WM * WN) % (WARPSIZE * TM * TN * WN_ITER) == 0 )); then
  echo "Error: (WM * WN) % (WARPSIZE * TM * TN * WN_ITER) must be 0."
  continue
fi
WM_ITER=$(( (WM * WN) / (WARPSIZE * TM * TN * WN_ITER) ))
if ! (( WM % WM_ITER == 0 && WN % WN_ITER == 0 )); then
  echo "Error: WM % WM_ITER must be 0 and WN % WN_ITER must be 0."
  continue
fi
if ! (( (NUM_THREADS * 4) % BK == 0 )); then
  echo "Error: (NUM_THREADS * 4) % BK must be 0."
  continue
fi
if ! (( (NUM_THREADS * 4) % BN == 0 )); then
  echo "Error: (NUM_THREADS * 4) % BN must be 0."
  continue
fi
if ! (( BN % (16 * TN) == 0 )); then
  echo "Error: BN must be a multiple of 16 * TN."
  continue
fi
if ! (( BM % (16 * TM) == 0 )); then
  echo "Error: BM must be a multiple of 16 * TM."
  continue
fi
if ! (( (BM * BK) % (4 * NUM_THREADS) == 0 )); then
  echo "Error: (BM * BK) % (4 * NUM_THREADS) must be 0."
  continue
fi
if ! (( (BN * BK) % (4 * NUM_THREADS) == 0 )); then
  echo "Error: (BN * BK) % (4 * NUM_THREADS) must be 0."
  continue
fi

# Update the parameters in the source code
sed -i "s/const uint K10_NUM_THREADS = .*/const uint K10_NUM_THREADS = $NUM_THREADS;/" $RUNNER
sed -i "s/const uint K10_BN = .*/const uint K10_BN = $BN;/" $RUNNER
sed -i "s/const uint K10_BM = .*/const uint K10_BM = $BM;/" $RUNNER
sed -i "s/const uint K10_BK = .*/const uint K10_BK = $BK;/" $RUNNER
sed -i "s/const uint K10_WM = .*/const uint K10_WM = $WM;/" $RUNNER
sed -i "s/const uint K10_WN = .*/const uint K10_WN = $WN;/" $RUNNER
sed -i "s/const uint K10_WNITER = .*/const uint K10_WNITER = $WN_ITER;/" $RUNNER
sed -i "s/const uint K10_TM = .*/const uint K10_TM = $TM;/" $RUNNER
sed -i "s/const uint K10_TN = .*/const uint K10_TN = $TN;/" $RUNNER

# Rebuild the program
make

echo "($CONFIG_NUM/$TOTAL_CONFIGS): BK=$BK BM=$BM BN=$BN WM=$WM WN=$WN WN_ITER=$WN_ITER TM=$TM TN=$TN NUM_THREADS=$NUM_THREADS" |& tee -a $OUTPUT
# Run the benchmark and get the result
# Kill the program after 4 seconds if it doesn't finish
timeout -v 8 ./sgemm 10 | tee -a $OUTPUT
done
done
done
done
done
done
done
done
done
```

### 调优脚本设计要点

- **暴力笛卡尔积与前置约束剪枝**：9 个超参的原始组合数高达 $4 \times 3 \times 3 \times 4 \times 4 \times 4 \times 4 \times 4 \times 2 = 73,728$ 种。脚本在调用 `make` 重新编译之前，先通过 10 条整除与几何守恒检查（与 `src/runner.cu` 中的 `static_assert` 一一对应）过滤掉绝大多数非法配置，避免无谓的 NVCC 编译耗时。
- **编译期模板注入**：通过 `sed -i` 直接修改 `src/runner.cu` 中的 `const uint K10_*` 常量并增量编译，保证所有分块参数作为模板非类型参数（NTTP）进入 NVCC 优化管线。
- **超时保护**：使用 `timeout -v 8 ./sgemm 10` 防止寄存器严重溢出（Register Spilling）或占用率过低的极端配置拖慢整个搜索任务。
