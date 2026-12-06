**2022 年 12 月** · 本文为 Simon Boehm 经典工程实录 *How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog*（仓库 [`siboehm/SGEMM_CUDA`](https://github.com/siboehm/SGEMM_CUDA)）的中文完整译文与源码参考版。本总览章节完整翻译原文导言与 `README.md` 基准测试说明，梳理 NVIDIA RTX A6000 硬件参数，并逐字收录基准测试框架的全部核心源码（`sgemm.cu`、`cuBLAS_sgemm.cu` 与 `src/runner.cu`）及其逐段工程注释。

## 原文导言：从零优化 CUDA 矩阵乘法至 cuBLAS 级别

在这篇文章中，我将以迭代的方式逐步优化一个用 CUDA 编写的矩阵乘法实现。我的目标并不是去打造一个 cuBLAS 的替代品，而是深入理解现代深度学习所依赖的 GPU 上最核心的性能特征——其中包括全局内存访问合并（Coalescing Global Memory Accesses）、共享内存缓存（Shared Memory Caching）以及占用率优化（Occupancy Optimizations）等关键机制。<d-footnote>你可以从 GitHub 下载所有 Kernel 的完整代码（<code>siboehm/SGEMM_CUDA</code>）。同时推荐查看 <code>wangzyon/NVIDIA_SGEMM_PRACTICE</code> 仓库，本文的基准测试框架正是借鉴自该仓库。相比我平时发布的文章，本文在润色上略显粗犷，也包含更多旁注；我在编写这些 Kernel 的过程中将其当作记录灵感与草稿的笔记本——这正是我称之为“工作日志（Worklog）”的原因 :)</d-footnote>

考虑到大尺度深度学习模型在训练与推理过程中几乎全部的浮点运算（FLOPs）都来自矩阵乘法，GPU 上的矩阵乘法或许是目前现存最重要的算法。那么，从零开始编写一个高性能的 CUDA SGEMM<d-footnote>SGEMM 以单精度（32-bit FP32）执行广义矩阵乘法：$C = \alpha A B + \beta C$。</d-footnote>究竟需要多少工作量？我将从一个最朴素（Naive）的 Kernel 起步，一步一步叠加各项优化，直到在理想情况下达到 NVIDIA 官方矩阵计算库 cuBLAS 性能的 95% 左右。<d-footnote>这里特指 FP32 精度的 cuBLAS。在我的实验环境下，若改用 TF32 或 BF16 精度执行矩阵乘法，cuBLAS 会启用 Tensor Core，从而将 FLOPS 吞吐再提升 2.5 倍或 3.5 倍。关于 Tensor Core 与 Warp 级矩阵指令（WMMA / MMA），我可能会在后续文章中探讨。</d-footnote>

### 原文核心迭代性能一览（4096 × 4096 FP32）

下表对应 Simon Boehm 原文正文开头给出的 8 个核心里程碑 Kernel 与 cuBLAS 的对比（运行于 NVIDIA RTX A6000，矩阵规模 $M = N = K = 4096$）：

| Kernel | 实测算力 (GFLOP/s) | 相对 cuBLAS 性能 |
| :--- | ---: | ---: |
| 1: Naive（朴素实现） | 309.0 | 1.3% |
| 2: GMEM Coalescing（全局内存合并） | 1986.5 | 8.5% |
| 3: SMEM Caching（共享内存分块缓存） | 2980.3 | 12.8% |
| 4: 1D Blocktiling（一维块分块） | 8474.7 | 36.5% |
| 5: 2D Blocktiling（二维块分块） | 15971.7 | 68.7% |
| 6: Vectorized Mem Access（向量化访存） | 18237.3 | 78.4% |
| 9: Autotuning（自动参数搜索） | 19721.0 | 84.8% |
| 10: Warptiling（Warp 级分块） | 21779.3 | 93.7% |
| 0: cuBLAS（NVIDIA 官方 FP32 基线） | 23249.6 | 100.0% |

---

## 仓库总览与全量基准测试（`README.md`）

在 `siboehm/SGEMM_CUDA` 仓库的 `README.md` 中，作者给出了在 **NVIDIA RTX A6000（Ampere 架构）** 上横跨 128 至 4096 不同矩阵规模的完整基准测试曲线，以及涵盖正文略写或单独实验的 Kernel 7、8、11 的全量 4096 × 4096 实测数据。

![RTX A6000 4096×4096 FP32 SGEMM 12 个 Kernel 与 cuBLAS 性能对比](/assets/images/benchmark_results.png)

### 全量 Kernel 基准性能对比表（$M = N = K = 4096$，FP32）

| Kernel 编号与名称 | 实测算力 (GFLOP/s) | 相对 cuBLAS 性能 | 所属阶段 / 备注 |
| :--- | ---: | ---: | :--- |
| 1: Naive | `309.0` | 1.3% | 基线：每线程计算 1 个输出，非合并访存 |
| 2: GMEM Coalescing | `1986.5` | 8.5% | 交换线程索引实现同 Warp 合并读 B 行 |
| 3: SMEM Caching | `2980.3` | 12.8% | 32×32 分块缓存至片上 Shared Memory |
| 4: 1D Blocktiling | `8474.7` | 36.5% | 单线程沿 $M$ 维计算 8 个输出，削减 SMEM 访存 |
| 5: 2D Blocktiling | `15971.7` | 68.7% | 单线程计算 8×8 外积块，大幅提升算术强度 |
| 7: Avoid Bank Conflicts (Linearize) | `16213.4` | 69.7% | 实验性分支：线性化重写消除 Bank Conflict |
| 8: Avoid Bank Conflicts (Offset) | `16459.2` | 70.8% | 实验性分支：SMEM 列偏移填充（Extra Col Padding） |
| 11: Double Buffering | `17278.3` | 74.3% | 实验性分支：双缓冲计算与加载重叠 |
| 6: Vectorized Mem Access | `18237.3` | 78.4% | `float4` 128-bit 向量化加载与 $A_s$ 转置 |
| 9: Autotuning | `19721.0` | 84.8% | 模板参数化 + 自动化超参空间搜索 |
| 10: Warptiling | `21779.3` | 93.7% | Block → Warp → Thread 三级分层分块 |
| 0: cuBLAS | `23249.6` | 100.0% | NVIDIA 官方 FP32 cuBLAS 参考上限 |

<div markdown="1" class="callout">

**关于 Kernel 编号顺序与 Kernel 12**：`README.md` 表格按 4096×4096 实测 GFLOP/s 升序排列，因此 K7、K8、K11 排在 K6 之前。此外，仓库 `src/runner.cu` 中还包含实验性的 **Kernel 12（`runSgemmDoubleBuffering2`）**，它在 K10 Warptiling 的基础上进一步尝试 `cp.async` 双缓冲流水线，本中文站将在第 12 章（`Part 12`）中独立展开剖析。

</div>

### 编译、运行与 Profiling 环境配置（译自 `README.md`）

1. **安装依赖**：CUDA Toolkit 12、Python（含 Seaborn 用于绘图）、CMake、Ninja（具体版本见仓库 `environment.yml`）。
2. **配置 NVCC 架构目标**：在 [NVIDIA CUDA GPUs](https://developer.nvidia.com/cuda-gpus) 查询所用显卡的 Compute Capability，并在 `CMakeLists.txt` 中修改：
   ```cmake
   set(CUDA_COMPUTE_CAPABILITY 80)
   ```
3. **编译构建**：
   ```bash
   mkdir build && cd build && cmake .. && cmake --build .
   ```
4. **运行指定 Kernel**：
   ```bash
   DEVICE=<device_id> ./sgemm <kernel number>
   ```
5. **使用 NVIDIA Nsight Compute (`ncu`) 进行性能剖析**：
   ```bash
   make profile KERNEL=<kernel number>
   ```

> 致谢：本项目的基准测试框架借鉴自 [`wangzyon/NVIDIA_SGEMM_PRACTICE`](https://github.com/wangzyon/NVIDIA_SGEMM_PRACTICE)。

---

## 实验平台硬件规格：NVIDIA RTX A6000（GA102）

原文所有实测性能与理论下界推演均基于 **NVIDIA RTX A6000**（Ampere 架构 GA102 核心，Compute Capability 8.6）。掌握以下物理约束，是读懂后续所有 Occupancy、Bank Conflict 与 Roofline 计算的前提：

| 硬件参数项 | NVIDIA RTX A6000 (GA102, CC 8.6) 规格 | 与 SGEMM 优化的直接关系 |
| :--- | :--- | :--- |
| 流多处理器数量 (SM) | 84 SMs | 决定整卡并行 Block 吞吐与波次量化（Wave Quantization） |
| FP32 CUDA Core 数 | 10,752（128 / SM；每 SM 4 个 Warp Scheduler） | 决定单周期 FMA 指令发射上限 |
| FP32 算力峰值 | 约 30–30.9 TFLOP/s（标称/持续），最高 Boost 38.7 TFLOP/s | 原文下界推导采用 **30 TFLOP/s**；cuBLAS 实测达 23.25 TFLOP/s |
| 全局显存 (GMEM) | 48 GB GDDR6（384-bit 位宽） | 存放大矩阵 $A, B, C$，4096² FP32 单矩阵占 64 MB |
| GMEM 峰值带宽 | **768 GB/s** | K1/K2 阶段的核心带宽瓶颈 |
| L2 Cache 容量 | 6 MB（全卡共享） | 缓存跨 SM 共享的 $A/B$ 瓦片，128B/32B sector 访问粒度 |
| 片上 L1 / SMEM 统一 SRAM | **128 KB / SM**（最高 100 KB 划归 SMEM，单 Block 静态 48 KB） | K3–K12 共享内存分块大小与双缓冲容量上限 |
| SMEM Bank 结构 | 32 Banks × 4 Bytes / Bank（带宽 128 B/cycle/SM） | 决定 K7/K8 Bank Conflict 模 32 步长规律 |
| 寄存器堆 (Register File) | **65,536 × 32-bit / SM**（256 KB），单线程上限 255 | K5/K9/K10 扩大 `TM × TN` 时的核心占用率与溢出（Spill）红线 |
| 每 SM 最大驻留线程数 | **1,536 线程**（48 Warps / SM；区别于 A100 CC 8.0 的 2,048） | 影响低线程块配置下的理论 Occupancy 上限 |
| 每 SM 最大驻留 Block 数 | 16 Blocks / SM | 限制极小 Block 尺寸的并发调度 |
| Warp 大小 | 32 线程 | SIMT 执行、内存合并与 `LDS.128` 事务合并的基本单位 |

---

## 基准测试框架完整源码与工程注释

为了保证 12 个手写 Kernel 与 cuBLAS 的对比公平、数值正确且计时精确，`siboehm/SGEMM_CUDA` 提供了三个核心驱动文件：`sgemm.cu`、`cuBLAS_sgemm.cu` 与 `src/runner.cu`。以下完整收录上游源码，并逐段剖析关键工程细节。

### 1. 主基准测试驱动：`sgemm.cu`

```cpp
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <runner.cuh>
#include <vector>

#define cudaCheck(err) (cudaCheck(err, __FILE__, __LINE__))

const std::string errLogFile = "matrixValidationFailure.txt";

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "Please select a kernel (range 0 - 12, 0 for NVIDIA cuBLAS)"
              << std::endl;
    exit(EXIT_FAILURE);
  }

  // get kernel number
  int kernel_num = std::stoi(argv[1]);
  if (kernel_num < 0 || kernel_num > 12) {
    std::cerr << "Please enter a valid kernel number (0-12)" << std::endl;
    exit(EXIT_FAILURE);
  }

  // get environment variable for device
  int deviceIdx = 0;
  if (getenv("DEVICE") != NULL) {
    deviceIdx = atoi(getenv("DEVICE"));
  }
  cudaCheck(cudaSetDevice(deviceIdx));

  printf("Running kernel %d on device %d.\n", kernel_num, deviceIdx);

  // print some device info
  // CudaDeviceInfo();

  // Declare the handle, create the handle, cublasCreate will return a value of
  // type cublasStatus_t to determine whether the handle was created
  // successfully (the value is 0)
  cublasHandle_t handle;
  if (cublasCreate(&handle)) {
    std::cerr << "Create cublas handle error." << std::endl;
    exit(EXIT_FAILURE);
  };

  // Using cudaEvent for gpu stream timing, cudaEvent is equivalent to
  // publishing event tasks in the target stream
  float elapsed_time;
  cudaEvent_t beg, end;
  cudaEventCreate(&beg);
  cudaEventCreate(&end);

  // cuBLAS FLOPs ceiling is reached at 8192
  std::vector<int> SIZE = {128, 256, 512, 1024, 2048, 4096};

  long m, n, k, max_size;
  max_size = SIZE[SIZE.size() - 1];
  std::cout << "Max size: " << max_size << std::endl;

  float alpha = 0.5, beta = 3.0; // GEMM input parameters, C=α*AB+β*C

  float *A = nullptr, *B = nullptr, *C = nullptr,
        *C_ref = nullptr; // host matrices
  float *dA = nullptr, *dB = nullptr, *dC = nullptr,
        *dC_ref = nullptr; // device matrices

  A = (float *)malloc(sizeof(float) * max_size * max_size);
  B = (float *)malloc(sizeof(float) * max_size * max_size);
  C = (float *)malloc(sizeof(float) * max_size * max_size);
  C_ref = (float *)malloc(sizeof(float) * max_size * max_size);

  randomize_matrix(A, max_size * max_size);
  randomize_matrix(B, max_size * max_size);
  randomize_matrix(C, max_size * max_size);

  cudaCheck(cudaMalloc((void **)&dA, sizeof(float) * max_size * max_size));
  cudaCheck(cudaMalloc((void **)&dB, sizeof(float) * max_size * max_size));
  cudaCheck(cudaMalloc((void **)&dC, sizeof(float) * max_size * max_size));
  cudaCheck(cudaMalloc((void **)&dC_ref, sizeof(float) * max_size * max_size));

  cudaCheck(cudaMemcpy(dA, A, sizeof(float) * max_size * max_size,
                       cudaMemcpyHostToDevice));
  cudaCheck(cudaMemcpy(dB, B, sizeof(float) * max_size * max_size,
                       cudaMemcpyHostToDevice));
  cudaCheck(cudaMemcpy(dC, C, sizeof(float) * max_size * max_size,
                       cudaMemcpyHostToDevice));
  cudaCheck(cudaMemcpy(dC_ref, C, sizeof(float) * max_size * max_size,
                       cudaMemcpyHostToDevice));

  int repeat_times = 50;
  for (int size : SIZE) {
    m = n = k = size;

    std::cout << "dimensions(m=n=k) " << m << ", alpha: " << alpha
              << ", beta: " << beta << std::endl;
    // Verify the correctness of the calculation, and execute it once before the
    // kernel function timing to avoid cold start errors
    if (kernel_num != 0) {
      run_kernel(0, m, n, k, alpha, dA, dB, beta, dC_ref,
                 handle); // cuBLAS
      run_kernel(kernel_num, m, n, k, alpha, dA, dB, beta, dC,
                 handle); // Executes the kernel, modifies the result matrix
      cudaCheck(cudaDeviceSynchronize());
      cudaCheck(cudaGetLastError()); // Check for async errors during kernel run
      cudaMemcpy(C, dC, sizeof(float) * m * n, cudaMemcpyDeviceToHost);
      cudaMemcpy(C_ref, dC_ref, sizeof(float) * m * n, cudaMemcpyDeviceToHost);

      if (!verify_matrix(C_ref, C, m * n)) {
        std::cout
            << "Failed to pass the correctness verification against NVIDIA "
               "cuBLAS."
            << std::endl;
        if (m <= 128) {
          std::cout << " Logging faulty output into " << errLogFile << "\n";
          std::ofstream fs;
          fs.open(errLogFile);
          fs << "A:\n";
          print_matrix(A, m, n, fs);
          fs << "B:\n";
          print_matrix(B, m, n, fs);
          fs << "C:\n";
          print_matrix(C, m, n, fs);
          fs << "Should:\n";
          print_matrix(C_ref, m, n, fs);
        }
        exit(EXIT_FAILURE);
      }
    }

    cudaEventRecord(beg);
    for (int j = 0; j < repeat_times; j++) {
      // We don't reset dC between runs to save time
      run_kernel(kernel_num, m, n, k, alpha, dA, dB, beta, dC, handle);
    }
    cudaEventRecord(end);
    cudaEventSynchronize(beg);
    cudaEventSynchronize(end);
    cudaEventElapsedTime(&elapsed_time, beg, end);
    elapsed_time /= 1000.; // Convert to seconds

    long flops = 2 * m * n * k;
    printf(
        "Average elapsed time: (%7.6f) s, performance: (%7.1f) GFLOPS. size: "
        "(%ld).\n",
        elapsed_time / repeat_times,
        (repeat_times * flops * 1e-9) / elapsed_time, m);
    fflush(stdout);
    // make dC and dC_ref equal again (we modified dC while calling our kernel
    // for benchmarking)
    cudaCheck(cudaMemcpy(dC, dC_ref, sizeof(float) * m * n,
                         cudaMemcpyDeviceToDevice));
  }

  // Free up CPU and GPU space
  free(A);
  free(B);
  free(C);
  free(C_ref);
  cudaFree(dA);
  cudaFree(dB);
  cudaFree(dC);
  cudaFree(dC_ref);
  cublasDestroy(handle);

  return 0;
};
```

#### `sgemm.cu` 关键工程细节剖析

- **一次性分配最大缓冲区**：程序直接按 `max_size = 4096` 分配 `dA, dB, dC, dC_ref`（每个矩阵 $4096^2 \times 4\text{ B} = 64\text{ MB}$），后续测试 128 至 4096 尺寸时直接复用显存首地址切片，避免反复 `cudaMalloc` 引入抖动。
- **非平凡标量系数**：设置 `alpha = 0.5, beta = 3.0`，专门用于暴露遗漏 $\alpha / \beta$ 缩放或写回覆盖错误（如果设为 `1.0 / 0.0` 则会掩盖大量写回 Bug）。
- **正确性校验兼作预热（Warmup）**：在正式计时循环之前，对所有非 cuBLAS 的 Kernel 先执行一次计算并与 `run_kernel(0, ...)`（cuBLAS FP32）逐元素比对（误差阈值 `0.01`）。这一步既拦截数值错误（且当 $m \le 128$ 时自动把完整矩阵转储至 `matrixValidationFailure.txt` 便于调试），又顺带完成了 CUDA 上下文与指令缓存预热。
- **设备端事件计时与跨次复用 `dC`**：使用 `cudaEventRecord` 在 GPU 流内直接打时间戳，避免把 Host 启动/调度开销混入单次计时；连续执行 `repeat_times = 50` 次后取平均。注意循环内部未重置 `dC`：由于每次迭代相当于 $C_{t+1} = 0.5 AB + 3.0 C_t$，50 次后量级增长约 $3^{50} \approx 7.18 \times 10^{23}$，仍远小于 IEEE-754 FP32 最大正规数 $3.4 \times 10^{38}$，不会溢出为 `Inf`/`NaN`；而在切换下一个 `size` 前，第 250 行会通过 `cudaMemcpyDeviceToDevice` 将 `dC_ref` 拷回 `dC`，保证下一尺寸的正确性校验起点一致。
- **GFLOPS 统计口径**：第 241 行采用行业惯例 `flops = 2 * m * n * k`（即每个输出元素 $K$ 次 FMA 记作 $2K$ 次浮点运算，忽略低阶的 $\alpha, \beta$ 缩放项 $2mn$；在 $m=n=k=4096$ 时误差仅 $0.024\%$）。

---

### 2. cuBLAS 独立调用示例：`cuBLAS_sgemm.cu`

```cpp
#include <cstdio>
#include <cublas_v2.h>
#include <cuda_runtime.h>

/*
 * A stand-alone script to invoke & benchmark standard cuBLAS SGEMM performance
 */

int main(int argc, char *argv[]) {
  int m = 2;
  int k = 3;
  int n = 4;
  int print = 1;
  cudaError_t cudaStat;  // cudaMalloc status
  cublasStatus_t stat;   // cuBLAS functions status
  cublasHandle_t handle; // cuBLAS context

  int i, j;

  float *a, *b, *c;

  // malloc for a,b,c...
  a = (float *)malloc(m * k * sizeof(float));
  b = (float *)malloc(k * n * sizeof(float));
  c = (float *)malloc(m * n * sizeof(float));

  int ind = 11;
  for (j = 0; j < m * k; j++) {
    a[j] = (float)ind++;
  }

  ind = 11;
  for (j = 0; j < k * n; j++) {
    b[j] = (float)ind++;
  }

  ind = 11;
  for (j = 0; j < m * n; j++) {
    c[j] = (float)ind++;
  }

  // DEVICE
  float *d_a, *d_b, *d_c;

  // cudaMalloc for d_a, d_b, d_c...
  cudaMalloc((void **)&d_a, m * k * sizeof(float));
  cudaMalloc((void **)&d_b, k * n * sizeof(float));
  cudaMalloc((void **)&d_c, m * n * sizeof(float));

  stat = cublasCreate(&handle); // initialize CUBLAS context

  cudaMemcpy(d_a, a, m * k * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_b, b, k * n * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_c, c, m * n * sizeof(float), cudaMemcpyHostToDevice);

  float alpha = 1.0f;
  float beta = 0.5f;

  if (print == 1) {
    printf("alpha = %4.0f, beta = %4.0f\n", alpha, beta);
    printf("A = (mxk: %d x %d)\n", m, k);
    for (i = 0; i < m; i++) {
      for (j = 0; j < k; j++) {
        printf("%4.1f ", a[i * m + j]);
      }
      printf("\n");
    }
    printf("B = (kxn: %d x %d)\n", k, n);
    for (i = 0; i < k; i++) {
      for (j = 0; j < n; j++) {
        printf("%4.1f ", b[i * n + j]);
      }
      printf("\n");
    }
    printf("C = (mxn: %d x %d)\n", m, n);
    for (i = 0; i < m; i++) {
      for (j = 0; j < n; j++) {
        printf("%4.1f ", c[i * n + j]);
      }
      printf("\n");
    }
  }

  stat = cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, d_b, n,
                     d_a, k, &beta, d_c, n);

  cudaMemcpy(c, d_c, m * n * sizeof(float), cudaMemcpyDeviceToHost);

  if (print == 1) {
    printf("\nC after SGEMM = \n");
    for (i = 0; i < m; i++) {
      for (j = 0; j < n; j++) {
        printf("%4.1f ", c[i * n + j]);
      }
      printf("\n");
    }
  }

  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);
  cublasDestroy(handle); // destroy CUBLAS context
  free(a);
  free(b);
  free(c);

  return EXIT_SUCCESS;
}
```

#### `cuBLAS_sgemm.cu` 关键细节说明

- **行主序（Row-Major）与列主序（Column-Major）的无转置转换**：cuBLAS 沿袭 Fortran BLAS 传统，假定输入矩阵按列主序存储；而 C/C++ 与本项目所有手写 Kernel 均按行主序存储。一段按行主序存放的 $M \times K$ 矩阵 $A$，在列主序视角下恰好等价于 $K \times M$ 矩阵 $A^T$（Leading Dimension 为 $K$）。利用矩阵转置恒等式：
  $$(A B)^T = B^T A^T$$
  只需将 `d_b` 作为左操作数（$N \times K$，leading dim = $n$）、`d_a` 作为右操作数（$K \times M$，leading dim = $k$）传入 `cublasSgemm(..., n, m, k, &alpha, d_b, n, d_a, k, &beta, d_c, n)`，cuBLAS 计算出的列主序 $C^T$ 落入显存后，按行主序读出恰好就是 $C = \alpha A B + \beta C$，完全无需显式转置。
- **上游打印小瑕疵提示**：第 335 行打印 $m \times k$ 矩阵 $A$ 时写成了 `a[i * m + j]`（由于 $m=2, k=3$，实际行步长应为 `i * k + j`）。该打印仅用于调试展示，不影响第 355 行传给 `cublasSgemm` 的真实显存数据。

---

### 3. Kernel 调度器与工具函数库：`src/runner.cu`

```cpp
#include "kernels.cuh"
#include "runner.cuh"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>

float get_sec() {
  struct timeval time;
  gettimeofday(&time, NULL);
  return (1e6 * time.tv_sec + time.tv_usec);
}

float cpu_elapsed_time(float &beg, float &end) { return 1.0e-6 * (end - beg); }

void cudaCheck(cudaError_t error, const char *file, int line) {
  if (error != cudaSuccess) {
    printf("[CUDA ERROR] at file %s:%d:\n%s\n", file, line,
           cudaGetErrorString(error));
    exit(EXIT_FAILURE);
  }
};

void CudaDeviceInfo() {
  int deviceId;

  cudaGetDevice(&deviceId);

  cudaDeviceProp props{};
  cudaGetDeviceProperties(&props, deviceId);

  printf("Device ID: %d\n\
    Name: %s\n\
    Compute Capability: %d.%d\n\
    memoryBusWidth: %d\n\
    maxThreadsPerBlock: %d\n\
    maxThreadsPerMultiProcessor: %d\n\
    maxRegsPerBlock: %d\n\
    maxRegsPerMultiProcessor: %d\n\
    totalGlobalMem: %zuMB\n\
    sharedMemPerBlock: %zuKB\n\
    sharedMemPerMultiprocessor: %zuKB\n\
    totalConstMem: %zuKB\n\
    multiProcessorCount: %d\n\
    Warp Size: %d\n",
         deviceId, props.name, props.major, props.minor, props.memoryBusWidth,
         props.maxThreadsPerBlock, props.maxThreadsPerMultiProcessor,
         props.regsPerBlock, props.regsPerMultiprocessor,
         props.totalGlobalMem / 1024 / 1024, props.sharedMemPerBlock / 1024,
         props.sharedMemPerMultiprocessor / 1024, props.totalConstMem / 1024,
         props.multiProcessorCount, props.warpSize);
};

void randomize_matrix(float *mat, int N) {
  // NOTICE: Use gettimeofday instead of srand((unsigned)time(NULL)); the time
  // precision is too low and the same random number is generated.
  struct timeval time {};
  gettimeofday(&time, nullptr);
  srand(time.tv_usec);
  for (int i = 0; i < N; i++) {
    float tmp = (float)(rand() % 5) + 0.01 * (rand() % 5);
    tmp = (rand() % 2 == 0) ? tmp : tmp * (-1.);
    mat[i] = tmp;
  }
}

void range_init_matrix(float *mat, int N) {
  for (int i = 0; i < N; i++) {
    mat[i] = i;
  }
}

void zero_init_matrix(float *mat, int N) {
  for (int i = 0; i < N; i++) {
    mat[i] = 0.0;
  }
}

void copy_matrix(const float *src, float *dest, int N) {
  int i;
  for (i = 0; src + i && dest + i && i < N; i++)
    *(dest + i) = *(src + i);
  if (i != N)
    printf("copy failed at %d while there are %d elements in total.\n", i, N);
}

void print_matrix(const float *A, int M, int N, std::ofstream &fs) {
  int i;
  fs << std::setprecision(2)
     << std::fixed; // Set floating-point precision and fixed notation
  fs << "[";
  for (i = 0; i < M * N; i++) {
    if ((i + 1) % N == 0)
      fs << std::setw(5) << A[i]; // Set field width and write the value
    else
      fs << std::setw(5) << A[i] << ", ";
    if ((i + 1) % N == 0) {
      if (i + 1 < M * N)
        fs << ";\n";
    }
  }
  fs << "]\n";
}

bool verify_matrix(float *matRef, float *matOut, int N) {
  double diff = 0.0;
  int i;
  for (i = 0; i < N; i++) {
    diff = std::fabs(matRef[i] - matOut[i]);
    if (isnan(diff) || diff > 0.01) {
      printf("Divergence! Should %5.2f, Is %5.2f (Diff %5.2f) at %d\n",
             matRef[i], matOut[i], diff, i);
      return false;
    }
  }
  return true;
}

int div_ceil(int numerator, int denominator) {
  std::div_t res = std::div(numerator, denominator);
  return res.rem ? (res.quot + 1) : res.quot;
}

void runCublasFP32(cublasHandle_t handle, int M, int N, int K, float alpha,
                   float *A, float *B, float beta, float *C) {
  // cuBLAS uses column-major order. So we change the order of our row-major A &
  // B, since (B^T*A^T)^T = (A*B)
  // This runs cuBLAS in full fp32 mode
  cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_32F,
               N, A, CUDA_R_32F, K, &beta, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
               CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

void runCublasBF16(cublasHandle_t handle, int M, int N, int K, float alpha,
                   float *A, float *B, float beta, float *C) {
  // This runs cuBLAS with mixed precision (performing the mul with operands
  // downcast to bf16), which is ~4x faster
  cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_32F,
               N, A, CUDA_R_32F, K, &beta, C, CUDA_R_32F, N,
               CUBLAS_COMPUTE_32F_FAST_16BF, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

void runCublasTF32(cublasHandle_t handle, int M, int N, int K, float alpha,
                   float *A, float *B, float beta, float *C) {
  // This runs cuBLAS with mixed precision (performing the mul with operands
  // downcast to bf16), which is ~4x faster
  cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_32F,
               N, A, CUDA_R_32F, K, &beta, C, CUDA_R_32F, N,
               CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

void run_sgemm_naive(int M, int N, int K, float alpha, float *A, float *B,
                     float beta, float *C) {
  dim3 gridDim(CEIL_DIV(M, 32), CEIL_DIV(N, 32));
  dim3 blockDim(32, 32);
  sgemm_naive<<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}

void run_sgemm_coalesce(int M, int N, int K, float alpha, float *A, float *B,
                        float beta, float *C) {
  dim3 gridDim(CEIL_DIV(M, 32), CEIL_DIV(N, 32));
  dim3 blockDim(32 * 32);
  sgemm_global_mem_coalesce<32>
      <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}

void run_sgemm_shared_mem_block(int M, int N, int K, float alpha, float *A,
                                float *B, float beta, float *C) {
  dim3 gridDim(CEIL_DIV(M, 32), CEIL_DIV(N, 32));
  dim3 blockDim(32 * 32);
  // L1 cache becomes useless, since we access GMEM only via SMEM, so we carve
  // out all of L1 to SMEM. This doesn't currently make a difference, since
  // occupancy is limited by reg and thread count, but it's good to do anyway.
  cudaFuncSetAttribute(sgemm_shared_mem_block<32>,
                       cudaFuncAttributePreferredSharedMemoryCarveout,
                       cudaSharedmemCarveoutMaxShared);
  sgemm_shared_mem_block<32>
      <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}

void runSgemm1DBlocktiling(int M, int N, int K, float alpha, float *A, float *B,
                           float beta, float *C) {
  const uint BM = 64;
  const uint BN = 64;
  const uint BK = 8;
  const uint TM = 8;
  dim3 gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
  dim3 blockDim((BM * BN) / TM);
  sgemm1DBlocktiling<BM, BN, BK, TM>
      <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}

void runSgemm2DBlocktiling(int M, int N, int K, float alpha, float *A, float *B,
                           float beta, float *C) {
  const uint BK = 8;
  const uint TM = 8;
  const uint TN = 8;
  if (M >= 128 and N >= 128) {
    const uint BM = 128;
    const uint BN = 128;
    dim3 gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
    dim3 blockDim((BM * BN) / (TM * TN));
    sgemm2DBlocktiling<BM, BN, BK, TM, TN>
        <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  } else {
    // this is a hacky solution to the underlying problem
    // of not having proper bounds checking in the kernel
    const uint BM = 64;
    const uint BN = 64;
    dim3 gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
    dim3 blockDim((BM * BN) / (TM * TN));
    sgemm2DBlocktiling<BM, BN, BK, TM, TN>
        <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  }
}

void runSgemmVectorize(int M, int N, int K, float alpha, float *A, float *B,
                       float beta, float *C) {
  const uint BK = 8;
  const uint TM = 8;
  const uint TN = 8;
  if (M >= 128 and N >= 128) {
    const uint BM = 128;
    const uint BN = 128;
    dim3 gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
    dim3 blockDim((BM * BN) / (TM * TN));
    sgemmVectorize<BM, BN, BK, TM, TN>
        <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  } else {
    // this is a hacky solution to the underlying problem
    // of not having proper bounds checking in the kernel
    const uint BM = 64;
    const uint BN = 64;
    dim3 gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
    dim3 blockDim((BM * BN) / (TM * TN));
    sgemmVectorize<BM, BN, BK, TM, TN>
        <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  }
}

void runSgemmResolveBankConflicts(int M, int N, int K, float alpha, float *A,
                                  float *B, float beta, float *C) {
  const uint BK = 8;
  const uint TM = 8;
  const uint TN = 8;
  if (M >= 128 and N >= 128) {
    const uint BM = 128;
    const uint BN = 128;
    dim3 gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
    dim3 blockDim((BM * BN) / (TM * TN));
    sgemmResolveBankConflicts<BM, BN, BK, TM, TN>
        <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  } else {
    // this is a hacky solution to the underlying problem
    // of not having proper bounds checking in the kernel
    const uint BM = 64;
    const uint BN = 64;
    dim3 gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
    dim3 blockDim((BM * BN) / (TM * TN));
    sgemmResolveBankConflicts<BM, BN, BK, TM, TN>
        <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  }
}

void runSgemmResolveBankExtraCol(int M, int N, int K, float alpha, float *A,
                                 float *B, float beta, float *C) {
  const uint BK = 8;
  const uint TM = 8;
  const uint TN = 8;
  if (M >= 128 and N >= 128) {
    const uint BM = 128;
    const uint BN = 128;
    dim3 gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
    dim3 blockDim((BM * BN) / (TM * TN));
    sgemmResolveBankExtraCol<BM, BN, BK, TM, TN>
        <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  } else {
    // this is a hacky solution to the underlying problem
    // of not having proper bounds checking in the kernel
    const uint BM = 64;
    const uint BN = 64;
    dim3 gridDim(CEIL_DIV(N, BN), CEIL_DIV(M, BM));
    dim3 blockDim((BM * BN) / (TM * TN));
    sgemmResolveBankExtraCol<BM, BN, BK, TM, TN>
        <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  }
}

void runSgemmAutotuned(int M, int N, int K, float alpha, float *A, float *B,
                       float beta, float *C) {
  // A100
  // const uint K9_BK = 16;
  // const uint K9_TM = 4;
  // const uint K9_TN = 4;
  // const uint K9_BM = 64;
  // const uint K9_BN = 64;
  // A6000
  const uint K9_BK = 16;
  const uint K9_TM = 8;
  const uint K9_TN = 8;
  const uint K9_BM = 128;
  const uint K9_BN = 128;
  dim3 blockDim(K9_NUM_THREADS);

  static_assert(
      (K9_NUM_THREADS * 4) % K9_BK == 0,
      "NUM_THREADS*4 must be multiple of K9_BK to avoid quantization issues "
      "during GMEM->SMEM tiling (loading only parts of the final row of Bs "
      "during each iteraion)");
  static_assert(
      (K9_NUM_THREADS * 4) % K9_BN == 0,
      "NUM_THREADS*4 must be multiple of K9_BN to avoid quantization issues "
      "during GMEM->SMEM tiling (loading only parts of the final row of As "
      "during each iteration)");
  static_assert(
      K9_BN % (16 * K9_TN) == 0,
      "K9_BN must be a multiple of 16*K9_TN to avoid quantization effects");
  static_assert(
      K9_BM % (16 * K9_TM) == 0,
      "K9_BM must be a multiple of 16*K9_TM to avoid quantization effects");
  static_assert((K9_BM * K9_BK) % (4 * K9_NUM_THREADS) == 0,
                "K9_BM*K9_BK must be a multiple of 4*256 to vectorize loads");
  static_assert((K9_BN * K9_BK) % (4 * K9_NUM_THREADS) == 0,
                "K9_BN*K9_BK must be a multiple of 4*256 to vectorize loads");

  dim3 gridDim(CEIL_DIV(N, K9_BN), CEIL_DIV(M, K9_BM));
  sgemmAutotuned<K9_BM, K9_BN, K9_BK, K9_TM, K9_TN>
      <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}

void runSgemmWarptiling(int M, int N, int K, float alpha, float *A, float *B,
                        float beta, float *C) {
  // Settings for A100
  // const uint K10_NUM_THREADS = 128;
  // const uint K10_BN = 128;
  // const uint K10_BM = 64;
  // const uint K10_BK = 16;
  // const uint K10_WN = 64;
  // const uint K10_WM = 32;
  // const uint K10_WNITER = 1;
  // const uint K10_TN = 4;
  // const uint K10_TM = 4;
  // Settings for A6000
  const uint K10_NUM_THREADS = 128;
  const uint K10_BN = 128;
  const uint K10_BM = 128;
  const uint K10_BK = 16;
  const uint K10_WN = 64;
  const uint K10_WM = 64;
  const uint K10_WNITER = 4;
  const uint K10_TN = 4;
  const uint K10_TM = 8;
  dim3 blockDim(K10_NUM_THREADS);

  constexpr uint NUM_WARPS = K10_NUM_THREADS / 32;

  // warptile in threadblocktile
  static_assert((K10_BN % K10_WN == 0) and (K10_BM % K10_WM == 0));
  static_assert((K10_BN / K10_WN) * (K10_BM / K10_WM) == NUM_WARPS);

  // threads in warpsubtile
  static_assert((K10_WM * K10_WN) % (WARPSIZE * K10_TM * K10_TN * K10_WNITER) ==
                0);
  constexpr uint K10_WMITER =
      (K10_WM * K10_WN) / (32 * K10_TM * K10_TN * K10_WNITER);
  // warpsubtile in warptile
  static_assert((K10_WM % K10_WMITER == 0) and (K10_WN % K10_WNITER == 0));

  static_assert((K10_NUM_THREADS * 4) % K10_BK == 0,
                "NUM_THREADS*4 must be multiple of K9_BK to avoid quantization "
                "issues during GMEM->SMEM tiling (loading only parts of the "
                "final row of Bs during each iteraion)");
  static_assert((K10_NUM_THREADS * 4) % K10_BN == 0,
                "NUM_THREADS*4 must be multiple of K9_BN to avoid quantization "
                "issues during GMEM->SMEM tiling (loading only parts of the "
                "final row of As during each iteration)");
  static_assert(K10_BN % (16 * K10_TN) == 0,
                "BN must be a multiple of 16*TN to avoid quantization effects");
  static_assert(K10_BM % (16 * K10_TM) == 0,
                "BM must be a multiple of 16*TM to avoid quantization effects");
  static_assert((K10_BM * K10_BK) % (4 * K10_NUM_THREADS) == 0,
                "BM*BK must be a multiple of 4*256 to vectorize loads");
  static_assert((K10_BN * K10_BK) % (4 * K10_NUM_THREADS) == 0,
                "BN*BK must be a multiple of 4*256 to vectorize loads");

  dim3 gridDim(CEIL_DIV(N, K10_BN), CEIL_DIV(M, K10_BM));
  sgemmWarptiling<K10_BM, K10_BN, K10_BK, K10_WM, K10_WN, K10_WNITER, K10_TM,
                  K10_TN, K10_NUM_THREADS>
      <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}

void runSgemmDoubleBuffering(int M, int N, int K, float alpha, float *A,
                             float *B, float beta, float *C) {
  // Settings for A100
  // const uint K11_NUM_THREADS = 256;
  // const uint K11_BN = 128;
  // const uint K11_BM = 64;
  // const uint K11_BK = 16;
  // const uint K11_WN = 32;
  // const uint K11_WM = 32;
  // const uint K11_WNITER = 2;
  // const uint K11_TN = 4;
  // const uint K11_TM = 4;
  // Settings for A6000
  const uint K11_NUM_THREADS = 256;
  const uint K11_BN = 256;
  const uint K11_BM = 128;
  const uint K11_BK = 16;
  const uint K11_WN = 32;
  const uint K11_WM = 128;
  const uint K11_WNITER = 1;
  const uint K11_TN = 8;
  const uint K11_TM = 8;
  dim3 blockDim(K11_NUM_THREADS);

  constexpr uint NUM_WARPS = K11_NUM_THREADS / 32;

  // warptile in threadblocktile
  static_assert((K11_BN % K11_WN == 0) and (K11_BM % K11_WM == 0));
  static_assert((K11_BN / K11_WN) * (K11_BM / K11_WM) == NUM_WARPS);

  // threads in warpsubtile
  static_assert((K11_WM * K11_WN) % (WARPSIZE * K11_TM * K11_TN * K11_WNITER) ==
                0);
  constexpr uint K11_WMITER =
      (K11_WM * K11_WN) / (32 * K11_TM * K11_TN * K11_WNITER);
  // warpsubtile in warptile
  static_assert((K11_WM % K11_WMITER == 0) and (K11_WN % K11_WNITER == 0));

  static_assert((K11_NUM_THREADS / 2 * 4) % K11_BK == 0,
                "NUM_THREADS*4 must be multiple of BK to avoid quantization "
                "issues during GMEM->SMEM tiling (loading only parts of the "
                "final row of Bs during each iteraion)");
  static_assert((K11_NUM_THREADS / 2 * 4) % K11_BN == 0,
                "NUM_THREADS*4 must be multiple of BN to avoid quantization "
                "issues during GMEM->SMEM tiling (loading only parts of the "
                "final row of As during each iteration)");
  static_assert(K11_BN % (16 * K11_TN) == 0,
                "BN must be a multiple of 16*TN to avoid quantization effects");
  static_assert(K11_BM % (16 * K11_TM) == 0,
                "BM must be a multiple of 16*TM to avoid quantization effects");
  static_assert((K11_BM * K11_BK) % (4 * K11_NUM_THREADS / 2) == 0,
                "BM*BK must be a multiple of 4*256 to vectorize loads");
  static_assert((K11_BN * K11_BK) % (4 * K11_NUM_THREADS / 2) == 0,
                "BN*BK must be a multiple of 4*256 to vectorize loads");

  dim3 gridDim(CEIL_DIV(N, K11_BN), CEIL_DIV(M, K11_BM));
  sgemmDoubleBuffering<K11_BM, K11_BN, K11_BK, K11_WM, K11_WN, K11_WNITER,
                       K11_TM, K11_TN, K11_NUM_THREADS>
      <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}

void runSgemmDoubleBuffering2(int M, int N, int K, float alpha, float *A,
                              float *B, float beta, float *C) {
  // Settings for A6000
  const uint K12_NUM_THREADS = 128;
  const uint K12_BN = 128;
  const uint K12_BM = 128;
  const uint K12_BK = 16;
  const uint K12_WN = 64;
  const uint K12_WM = 64;
  const uint K12_WNITER = 4;
  const uint K12_TN = 4;
  const uint K12_TM = 8;
  dim3 blockDim(K12_NUM_THREADS);

  constexpr uint NUM_WARPS = K12_NUM_THREADS / 32;

  // warptile in threadblocktile
  static_assert((K12_BN % K12_WN == 0) and (K12_BM % K12_WM == 0));
  static_assert((K12_BN / K12_WN) * (K12_BM / K12_WM) == NUM_WARPS);

  // threads in warpsubtile
  static_assert((K12_WM * K12_WN) % (WARPSIZE * K12_TM * K12_TN * K12_WNITER) ==
                0);
  constexpr uint K12_WMITER =
      (K12_WM * K12_WN) / (32 * K12_TM * K12_TN * K12_WNITER);
  // warpsubtile in warptile
  static_assert((K12_WM % K12_WMITER == 0) and (K12_WN % K12_WNITER == 0));

  static_assert((K12_NUM_THREADS * 4) % K12_BK == 0,
                "NUM_THREADS*4 must be multiple of K9_BK to avoid quantization "
                "issues during GMEM->SMEM tiling (loading only parts of the "
                "final row of Bs during each iteraion)");
  static_assert((K12_NUM_THREADS * 4) % K12_BN == 0,
                "NUM_THREADS*4 must be multiple of K9_BN to avoid quantization "
                "issues during GMEM->SMEM tiling (loading only parts of the "
                "final row of As during each iteration)");
  static_assert(K12_BN % (16 * K12_TN) == 0,
                "BN must be a multiple of 16*TN to avoid quantization effects");
  static_assert(K12_BM % (16 * K12_TM) == 0,
                "BM must be a multiple of 16*TM to avoid quantization effects");
  static_assert((K12_BM * K12_BK) % (4 * K12_NUM_THREADS) == 0,
                "BM*BK must be a multiple of 4*256 to vectorize loads");
  static_assert((K12_BN * K12_BK) % (4 * K12_NUM_THREADS) == 0,
                "BN*BK must be a multiple of 4*256 to vectorize loads");

  dim3 gridDim(CEIL_DIV(N, K12_BN), CEIL_DIV(M, K12_BM));
  runSgemmDoubleBuffering2<K12_BM, K12_BN, K12_BK, K12_WM, K12_WN, K12_WNITER,
                           K12_TM, K12_TN, K12_NUM_THREADS>
      <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}

void run_kernel(int kernel_num, int M, int N, int K, float alpha, float *A,
                float *B, float beta, float *C, cublasHandle_t handle) {
  switch (kernel_num) {
  case 0:
    runCublasFP32(handle, M, N, K, alpha, A, B, beta, C);
    break;
  case 1:
    run_sgemm_naive(M, N, K, alpha, A, B, beta, C);
    break;
  case 2:
    run_sgemm_coalesce(M, N, K, alpha, A, B, beta, C);
    break;
  case 3:
    run_sgemm_shared_mem_block(M, N, K, alpha, A, B, beta, C);
    break;
  case 4:
    runSgemm1DBlocktiling(M, N, K, alpha, A, B, beta, C);
    break;
  case 5:
    runSgemm2DBlocktiling(M, N, K, alpha, A, B, beta, C);
    break;
  case 6:
    runSgemmVectorize(M, N, K, alpha, A, B, beta, C);
    break;
  case 7:
    runSgemmResolveBankConflicts(M, N, K, alpha, A, B, beta, C);
    break;
  case 8:
    runSgemmResolveBankExtraCol(M, N, K, alpha, A, B, beta, C);
    break;
  case 9:
    runSgemmAutotuned(M, N, K, alpha, A, B, beta, C);
    break;
  case 10:
    runSgemmWarptiling(M, N, K, alpha, A, B, beta, C);
    break;
  case 11:
    runSgemmDoubleBuffering(M, N, K, alpha, A, B, beta, C);
    break;
  case 12:
    runSgemmDoubleBuffering2(M, N, K, alpha, A, B, beta, C);
    break;
  default:
    throw std::invalid_argument("Unknown kernel number");
  }
}
```

#### `src/runner.cu` 核心架构要点注解

1. **cuBLAS 精度对照接口（Lines 508–534）**：`runCublasFP32` 使用 `CUBLAS_COMPUTE_32F` 强制全精度 FP32 CUDA Core 计算（作为本文公平基准）；`runCublasTF32` 与 `runCublasBF16` 则通过 `CUBLAS_COMPUTE_32F_FAST_TF32` / `CUBLAS_COMPUTE_32F_FAST_16BF` 解锁 Ampere 第三代 Tensor Core，验证原文脚注中提到的 2.5×–3.5× 混合精度跃升。
2. **Grid 维度映射演变（K1–K3 vs K4–K12）**：
   - K1–K3 的 `gridDim` 写作 `(CEIL_DIV(M, 32), CEIL_DIV(N, 32))`，即 `blockIdx.x` 对应行（$M$）、`blockIdx.y` 对应列（$N$）；
   - 自 K4 起统一切换为更符合行主序局部性的 `(CEIL_DIV(N, BN), CEIL_DIV(M, BM))`，让 `blockIdx.x` 沿 $N$ 方向连续排布。
3. **L1/SMEM 划分配置（K3, Lines 558–560）**：调用 `cudaFuncSetAttribute(..., cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared)`，请求驱动将统一片上 SRAM 尽可能划给 Shared Memory（Ampere GA102 最高 100 KB/SM）。
4. **编译期量化守卫（K9–K12 的 `static_assert`）**：高阶 Kernel 放弃运行期分支边界检查以换取无分支向量化指令（`LDG.E.128`），因此通过一系列 `static_assert` 在编译期强制校验 `BM/BN/BK/WM/WN/TM/TN/NUM_THREADS` 之间的整除关系——尤其注意 K11 中将线程块一分为二（半数线程负责搬运、半数负责计算），因此其整除约束中出现 `K11_NUM_THREADS / 2`。
5. **跨架构调优参数差异**：注意 `runSgemmAutotuned`、`runSgemmWarptiling` 和 `runSgemmDoubleBuffering` 中同时保留了注释掉的 **A100（GA100）** 参数与生效的 **A6000（GA102）** 参数，直观体现同一套分块模板在不同 SM 线程上限与显存带宽配比下的最优超参迁移规律。
