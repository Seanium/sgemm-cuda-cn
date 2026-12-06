# SGEMM_CUDA：从零优化 CUDA 矩阵乘法至 cuBLAS 级别（中文双版本）

基于 [siboehm/SGEMM_CUDA](https://github.com/siboehm/SGEMM_CUDA) 与 Simon Boehm 原著 Worklog [*How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance*](https://siboehm.com/articles/22/CUDA-MMM) 构建的中文双版本学习站，逐页覆盖全部 12 个 CUDA SGEMM Kernel（`1_naive.cuh` 至 `12_kernel_double_buffering.cuh`）、全部 29 张原理与基准测试图，以及 RTX A6000 硬件微架构交互实验室。

## 在线阅读

- 交互精学版：https://seanium.github.io/sgemm-cuda-cn/guide/
- 完整译文与源码版：https://seanium.github.io/sgemm-cuda-cn/

## 章节目录（13 章 / 双版本共 26 页）

- Part 0：总览、A6000 硬件基线、Benchmark 框架（`sgemm.cu` / `cuBLAS_sgemm.cu` / `runner.cu`）与 12 Kernel 演进全景
- Part 1：Kernel 1 — 朴素实现（309 GFLOP/s）、4.5 ms Roofline 下界与非合并访存分析
- Part 2：Kernel 2 — Global Memory 合并访存（1,986 GFLOP/s，+6.4x）与 Warp 线程索引重排
- Part 3：Kernel 3 — Shared Memory 分块缓存（2,980 GFLOP/s）、Occupancy 计算与 Nsight Compute 停顿剖析
- Part 4：Kernel 4 — 1D Blocktiling（8,474 GFLOP/s）、编译器优化与算术强度跃升
- Part 5：Kernel 5 — 2D Blocktiling（15,971 GFLOP/s，68.7% cuBLAS）与寄存器外积复用
- Part 6：Kernel 6 — `float4` 128-bit 向量化访存与共享内存 `As` 转置（18,237 GFLOP/s，78.4% cuBLAS）
- Part 7：Kernel 7 — Shared Memory Bank Conflict 线性化消除与负优化剖析（16,213 GFLOP/s）
- Part 8：Kernel 8 — Extra-Col 列填充实验、`scripts/bank_calc.py` 与对齐悖论（16,459 GFLOP/s）
- Part 9：Kernel 9 — 模板参数化与自动化超参搜索（19,721 GFLOP/s，84.8% cuBLAS）
- Part 10：Kernel 10 — Warptiling 三级分块（21,779 GFLOP/s，93.7% cuBLAS）与小矩阵 Split-K
- Part 11：Kernel 11 — 半块 Warp 分工双缓冲与 `kernel_11_autotuner.sh` 实战复盘（17,278 GFLOP/s）
- Part 12：Kernel 12 — `cuda::memcpy_async` 双缓冲原型、cuBLAS 边界与 CUTLASS / Tensor Core 演进

## 本地构建

```bash
npm install
npm run build
```

静态站点输出至 `docs/`，可直接通过 GitHub Pages 部署。
