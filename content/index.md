**2022 年 12 月** · 原作：[How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog](https://siboehm.com/articles/22/CUDA-MMM)（Simon Boehm）与上游代码仓库 [`siboehm/SGEMM_CUDA`](https://github.com/siboehm/SGEMM_CUDA)。

## 原文导言：从零优化 CUDA 矩阵乘法至 cuBLAS 级别

在这篇文章中，我将以迭代的方式逐步优化一个用 CUDA 编写的矩阵乘法实现。我的目标并不是去打造一个 cuBLAS 的替代品，而是深入理解现代深度学习所依赖的 GPU（图形处理器）上最核心的性能特征——其中包括全局内存访问合并（Coalescing Global Memory Accesses）、共享内存缓存（Shared Memory Caching）以及占用率优化（Occupancy Optimizations）等。<d-footnote>你可以从 [GitHub](https://github.com/siboehm/SGEMM_CUDA) 下载所有 Kernel 的完整代码。同时也推荐查看 [wangzyon 的仓库](https://github.com/wangzyon/NVIDIA_SGEMM_PRACTICE)，本文的基准测试框架正是借鉴自该仓库。</d-footnote><d-footnote>相比我平时发布的文章，本文在润色上略显粗犷，也包含更多旁注。我在编写这些 Kernel 的过程中将其当作记录灵感与草稿的笔记本——这正是我称之为“工作日志（Worklog）”的原因 :)</d-footnote>

考虑到大规模深度学习模型在训练与推理过程中几乎全部的浮点运算（FLOPs）都来自矩阵乘法，GPU 上的矩阵乘法或许是目前现存最重要的算法。那么，从零开始编写一个高性能的 CUDA SGEMM<d-footnote>SGEMM 以单精度（32-bit）执行广义矩阵乘法：<code>C = αAB + βC</code>。</d-footnote>究竟需要多少工作量？我将从一个最朴素（Naive）的 Kernel 起步，一步一步叠加各项优化，直到性能逼近 NVIDIA 官方矩阵库 cuBLAS 的 95% 左右（在发挥理想的条件下）：<d-footnote>这里特指 FP32 精度的 cuBLAS。在我的实验环境下，若改用 TF32 或 BF16 精度执行矩阵乘法，cuBLAS 会启用 Tensor Core，从而将 FLOPS 吞吐再提升 2.5 倍或 3.5 倍。关于 Tensor Core 与 Warp 级矩阵指令（Warp Matrix Functions），我可能会在后续文章中探讨。</d-footnote>

### 原文正文里程碑性能总览（$4096 \times 4096$，FP32）

下表对应 Simon Boehm 原文开头给出的 8 个核心里程碑 Kernel 与 cuBLAS 的对比（测试平台为 NVIDIA RTX A6000，矩阵维度 $M = N = K = 4096$）：

| Kernel | 实测算力 (GFLOPs/s) | 相对 cuBLAS 性能 | 对应章节 |
| :--- | ---: | :--- | :--- |
| 1: Naive | `309.0` | `1.3%` | [K1：朴素实现与理论下界](k1-naive/) |
| 2: GMEM Coalescing | `1986.5` | `8.5%` | [K2：Global Memory 合并](k2-coalescing/) |
| 3: SMEM Caching | `2980.3` | `12.8%` | [K3：共享内存分块缓存](k3-smem-blocking/) |
| 4: 1D Blocktiling | `8474.7` | `36.5%` | [K4：1D Blocktiling](k4-1d-blocktiling/) |
| 5: 2D Blocktiling | `15971.7` | `68.7%` | [K5：2D Blocktiling](k5-2d-blocktiling/) |
| 6: Vectorized Mem Access | `18237.3` | `78.4%` | [K6：float4 向量化与转置](k6-vectorize/) |
| 9: Autotuning | `19721.0` | `84.8%` | [K9：模板化自动调优](k9-autotuning/) |
| 10: Warptiling | `21779.3` | `93.7%` | [K10：Warptiling 三级分块](k10-warptiling/) |
| 0: cuBLAS | `23249.6` | `100.0%` | NVIDIA 官方 FP32 基线 |

---

## 上游仓库总览与全量基准测试（`README.md`）

上游仓库 [`siboehm/SGEMM_CUDA`](https://github.com/siboehm/SGEMM_CUDA) 的 `README.md` 标题为 *Fast CUDA SGEMM from Scratch*（从零实现高速 CUDA SGEMM）：使用 CUDA 分步优化矩阵乘法；每个 Kernel 的原理解析见 [siboehm.com/CUDA-MMM](https://siboehm.com/articles/22/CUDA-MMM)。

### 性能总览（Overview）

在 NVIDIA RTX A6000（Ampere 架构）上运行全部 Kernel 的实测性能曲线：

![NVIDIA RTX A6000（Ampere）上 128 至 4096 矩阵规模的 12 个 CUDA SGEMM Kernel 与 cuBLAS 实测 GFLOP/s 对比曲线](/assets/images/benchmark_results.png)

矩阵规模为 $4096 \times 4096$ 时的实测 GFLOPs/s 与相对 cuBLAS 性能（含实验分支 Kernel 7、8、11）：

| Kernel | GFLOPs/s | 相对 cuBLAS 性能 | 优化机制与章节入口 |
| :--- | ---: | :--- | :--- |
| 1: Naive | `309.0` | 1.3% | [K1](k1-naive/)：每线程计算 1 个输出，非合并访存基线 |
| 2: GMEM Coalescing | `1986.5` | 8.5% | [K2](k2-coalescing/)：线程索引重排，实现同 Warp 连续读 $B$ 行 |
| 3: SMEM Caching | `2980.3` | 12.8% | [K3](k3-smem-blocking/)：$32 \times 32$ 瓦片缓存至片上 Shared Memory |
| 4: 1D Blocktiling | `8474.7` | 36.5% | [K4](k4-1d-blocktiling/)：单线程沿 $M$ 维计算 8 个输出，降低 SMEM 访存比 |
| 5: 2D Blocktiling | `15971.7` | 68.7% | [K5](k5-2d-blocktiling/)：单线程计算 $8 \times 8$ 外积块，大幅提升算术强度 |
| 7: Avoid Bank Conflicts (Linearize) | `16213.4` | 69.7% | [K7](k7-bank-conflicts/)：实验分支——线性化重排消除 Bank Conflict |
| 8: Avoid Bank Conflicts (Offset) | `16459.2` | 70.8% | [K8](k8-bank-extra-col/)：实验分支——SMEM 额外列填充（Extra Col Padding） |
| 11: Double Buffering | `17278.3` | 74.3% | [K11](k11-double-buffering/)：实验分支——半块分工双缓冲重叠访存与计算 |
| 6: Vectorized Mem Access | `18237.3` | 78.4% | [K6](k6-vectorize/)：`float4` 128-bit 向量化加载与共享内存 $A_s$ 转置 |
| 9: Autotuning | `19721.0` | 84.8% | [K9](k9-autotuning/)：模板参数化与自动化超参网格搜索 |
| 10: Warptiling | `21779.3` | 93.7% | [K10](k10-warptiling/)：Block → Warp → Thread 三级分层分块 |
| 0: cuBLAS | `23249.6` | 100.0% | NVIDIA 官方 FP32 cuBLAS 性能上限 |

<div markdown="1" class="callout">

**关于 Kernel 编号顺序与 Kernel 12**：`README.md` 基准表按 $4096 \times 4096$ 实测算力升序排列，因此实验性分支 K7、K8、K11 排在 K6 之前。此外，仓库 `src/runner.cu` 中还注册了未列入 README 表格的 **Kernel 12**（`runSgemmDoubleBuffering2`），它在 K10 Warptiling 基础上探索了 Ampere 异步拷贝（`cuda::memcpy_async` / `cp.async`）双缓冲流水线，完整代码与深度剖析见 [K12：cp.async 与现代前沿](k12-double-buffering-async/)。

</div>

### 环境配置与运行步骤（Setup）

以下 5 步严格对应上游 `README.md` 的构建、运行与剖析流程：

1. **安装依赖**：CUDA Toolkit 12、Python（含 Seaborn 绘图库）、CMake、Ninja。完整 Conda 依赖列表见仓库 `environment.yml`。
2. **配置 NVCC 编译参数**：在 [NVIDIA CUDA GPUs](https://developer.nvidia.com/cuda-gpus) 查询当前显卡的计算能力（Compute Capability），随后修改 `CMakeLists.txt` 中的目标架构配置：
   ```cmake
   set(CUDA_COMPUTE_CAPABILITY 80)
   ```
   （注：上游仓库实际提交的 `CMakeLists.txt` 默认设为 `86`，对应 RTX A6000 的 `sm_86`。）
3. **编译构建**：
   ```bash
   mkdir build && cd build && cmake .. && cmake --build .
   ```
4. **运行指定 Kernel**：
   ```bash
   DEVICE=<device_id> ./sgemm <kernel number>
   ```
5. **使用 [NVIDIA Nsight Compute](https://developer.nvidia.com/nsight-compute)（`ncu`）进行性能剖析**：
   ```bash
   make profile KERNEL=<kernel number>
   ```

> 致谢：本项目的基准测试框架借鉴自 [wangzyon/NVIDIA_SGEMM_PRACTICE](https://github.com/wangzyon/NVIDIA_SGEMM_PRACTICE)。

---

## 硬件架构、Roofline 模型与 PTX/SASS 剖析基准

### 1. NVIDIA RTX A6000（GA102）核心硬件规格

原文与本系列全部 Occupancy（占用率）、Bank Conflict（存储体冲突）及 Roofline 推演均以 **NVIDIA RTX A6000**（Ampere 架构 GA102 核心，Compute Capability 8.6）为物理基准：

| 硬件参数 | NVIDIA RTX A6000 (GA102, CC 8.6) 规格 | 对 SGEMM 优化的约束意义 |
| :--- | :--- | :--- |
| 流多处理器数量（SM） | 84 SMs | 决定整卡并发 Block 容量与尾波量化（Wave Quantization） |
| FP32 CUDA Core 数 | 10,752（128 / SM；每 SM 4 个 Warp Scheduler） | 决定单周期 `FFMA` 指令发射上限（每 Warp Scheduler 1 条/周期） |
| FP32 算力峰值 | 标称/持续约 30–30.9 TFLOP/s（最高 Boost 38.7 TFLOP/s） | 原文下界推导采用 **30 TFLOP/s**；cuBLAS FP32 实测 23.25 TFLOP/s |
| 全局显存（GMEM） | 48 GB GDDR6（384-bit 总线） | $4096 \times 4096$ 单精度矩阵单份占 64 MB，三矩阵合计 192 MB |
| GMEM 峰值带宽 | **768 GB/s** | K1、K2 阶段的核心性能天花板 |
| L2 Cache 容量 | 6 MB（全卡共享） | 跨 SM 复用 $A, B$ 瓦片；全局访存按 32B sector / 128B cache line 事务合并 |
| 片上 L1 / SMEM 统一 SRAM | **128 KB / SM**（最高 100 KB 划归 SMEM，静态单 Block 上限 48 KB） | 决定 K3–K12 共享内存瓦片尺寸与双缓冲的驻留 Block 数 |
| SMEM Bank 拓扑 | 32 Banks × 4 Bytes / Bank（128 B/cycle/SM） | 决定 K6–K8 的 `LDS.128` 向量化事务合并与 Bank Conflict 模 32 规律 |
| 寄存器堆（Register File） | **65,536 × 32-bit / SM**（256 KB），单线程上限 255 | 决定 K5/K9/K10 扩大 $T_M \times T_N$ 时的 Occupancy 下限与寄存器溢出（Spill）红线 |
| 每 SM 最大驻留线程数 | **1,536 线程**（48 Warps / SM；低于 A100 CC 8.0 的 2,048） | 直接改变 A6000 与 A100 的最优分块超参选择 |
| 每 SM 最大驻留 Block 数 | 16 Blocks / SM | 限制极小 Block 规模下的调度并行度 |
| Warp 大小 | 32 线程 | SIMT 执行、内存合并与 `LDS.128` 事务切分的硬件基本单元 |

### 2. FP32 SGEMM 的 Roofline 理论下界与瓶颈迁移

对单精度矩阵乘法 $C = \alpha A B + \beta C$（维度 $M \times K$ 乘以 $K \times N$），在 $M = N = K = 4096$ 时：

- **总浮点运算量**：每次融合乘加（FMA）计 2 FLOPs，忽略低阶缩放项 $2MN$（占比仅 $0.024\%$），
  $$\text{FLOPs} = 2 M N K = 2 \times 4096^3 \approx 137.44\text{ GFLOPs}$$
- **最低理论全局显存流量**：若矩阵 $A, B$ 各读取一次、$C$ 读改写一次（$\beta \neq 0$），最低流量为
  $$V_{\min} = 4 \times (MK + KN + 2MN) = 4 \times 4 \times 4096^2 = 268.44\text{ MB}$$
  （若不计 $C$ 的初值读取，即原文 K1 中读取 $A, B$ 与写回 $C$ 三矩阵口径，则为 $3 \times 64\text{ MB} = 192\text{ MiB} \approx 201.33\text{ MB}$。）
- **算力受限与访存受限的理论执行时间下界**：
  $$t_{\text{compute}} = \frac{137.44\text{ GFLOPs}}{30{,}000\text{ GFLOP/s}} \approx 4.58\text{ ms}, \qquad t_{\text{mem}} = \frac{0.2684\text{ GB}}{768\text{ GB/s}} \approx 0.35\text{ ms}$$
- **RTX A6000 FP32 Roofline 拐点（Ridge Point）**：
  $$I_{\text{ridge}} = \frac{P_{\text{peak}}}{BW_{\text{GMEM}}} = \frac{30{,}000\text{ GFLOP/s}}{768\text{ GB/s}} \approx 39.06\text{ FLOP/Byte}$$
  在 $M = N = K = 4096$ 下，算法本身的全局理论算术强度高达 $137.44\text{ GFLOPs} / 0.2684\text{ GB} \approx 512\text{ FLOP/Byte} \gg I_{\text{ridge}}$。这意味着 **SGEMM 本质上是高度计算密集（Compute-Bound）问题**；性能落后的根本原因在于未做分块与寄存器复用时，实际访存被反复放大，导致有效算术强度跌落到拐点左侧：

| 优化阶段 | 核心瓶颈 | 有效算术强度变化与硬件根因 |
| :--- | :--- | :--- |
| **K1 Naive → K2 Coalescing** | GMEM 带宽与非合并放大 | K1 沿列步进访问 $A$ 且相邻线程跨行，全局事务利用率暴跌；K2 通过索引重排实现 128B 合并事务，实测从 309 跃升至 1,986.5 GFLOP/s（6.4×） |
| **K3 SMEM Caching** | SMEM 带宽与 MIO 队列停顿 | 引入 $32 \times 32$ 共享内存分块后 GMEM 流量下降 32×，但每 2 FLOPs（1 次 `FFMA`）仍伴随 2 次 `LDS` 共享内存读取，瓶颈转移至 SMEM 吞吐与 MIO 指令队列 |
| **K4 1D → K5 2D Blocktiling** | 跨越 GMEM 与 SMEM 双重 Roofline | 单线程计算 $T_M \times T_N = 8 \times 8$ 外积瓦片：每读取 $T_M + T_N = 16$ 个 SMEM 标量（64 B）即可完成 $T_M T_N = 64$ 次 FMA（128 FLOPs），SMEM 算术强度从 K3 的 0.25 FLOP/Byte 提升 8× 至 2.0 FLOP/Byte（`LDS/FFMA` 比从 2 降至 0.25），算力飙升至 15,971.7 GFLOP/s |
| **K6 Vectorize / K7–K8 Bank** | 访存指令发射密度与 Bank 冲突权衡 | 用 `float4` 触发 `LDG.E.128` / `LDS.128` 将访存指令数压缩 4× 并转置 $A_s$ 实现向量化读取；K7/K8 验证了强行消除 Bank Conflict 若破坏 128-bit 向量化或增加寻址指令反而造成负优化 |
| **K9 Autotuning → K10 Warptiling** | Warp Scheduler 发射槽与 L1/Reg 局部性 | 引入 Warp 级分块（$W_M \times W_N$）匹配每 SM 4 个 Warp Scheduler，减少跨子瓦片寄存器压力与共享内存重读，最终达到 21,779.3 GFLOP/s（93.7% cuBLAS） |
| **K11–K12 Double Buffering** | 屏障同步延迟与流水线气泡 | 尝试软件双缓冲与 Ampere `cp.async` 异步拷贝隐藏 GMEM 延迟，但在 SMEM 容量、寄存器并集膨胀与同步开销下呈现复杂权衡 |

### 3. PTX / SASS 反汇编与 Nsight Compute 剖析工作流

仅凭源码直觉无法确认 NVCC 是否真的生成了 128-bit 向量化加载或触发了寄存器溢出。仓库的 `CMakeLists.txt` 与 `Makefile` 提供了完整的底层指令与性能剖析入口：

- **查看寄存器用量、SMEM 占用与 Local Memory Spill**：取消注释 `CMakeLists.txt` 第 17 行的 `--ptxas-options=-v`，编译期即可直接打印每个 Kernel 的 `Used X registers`、`Y bytes smem` 与 `Z bytes spill stores / spill loads`（任何非零 `spill` 都会在 SASS 中退化为高延迟 `STL`/`LDL` 指令）。
- **导出 PTX 与 SASS 汇编**：执行 `make cuobjdump`，底层调用：
  ```bash
  cuobjdump -arch sm_86 -sass -fun <MANGLED_NAME> build/sgemm | c++filt > build/cuobjdump.sass
  cuobjdump -arch sm_86 -ptx  -fun <MANGLED_NAME> build/sgemm | c++filt > build/cuobjdump.ptx
  ```
- **剖析重点 SASS 指令谱系**：
  - `LDG.E` / `LDG.E.128`：全局内存标量（32-bit）与向量化（128-bit，`float4`）加载；
  - `STS` / `STS.128` 与 `LDS` / `LDS.128`：共享内存读写宽度（K6 及以后需重点核查是否稳定生成 `.128`）；
  - `FFMA`：FP32 融合乘加，高性能 Kernel 内层循环应被密集 `FFMA` 主导且与 `LDS` 交错排布以隐藏延迟；
  - `BAR.SYNC`：块内同步屏障（`__syncthreads()`），观察其在双缓冲与单缓冲中的配比；
  - `LDGSTS`：Ampere 硬件异步搬运指令（对应 PTX `cp.async`，见 K12），绕过寄存器堆直通 GMEM → SMEM；
  - `STL` / `LDL`：本地内存溢出读写，出现即说明寄存器超限，需收缩 `TM`/`TN` 或调整 `__launch_bounds__`。
- **硬件计数器剖析**：执行 `make profile KERNEL=<num>` 运行 `ncu --set full`，重点对比 `SOL Compute (SM) Throughput`、`SOL Memory Throughput`、`Warp State Statistics`（如 `Stall MIO Throttle`、`Stall Long Scoreboard`、`Stall Wait`）与 `Shared Load Bank Conflicts`。

---

## 构建系统与剖析脚本源码（`CMakeLists.txt` & `Makefile`）

### `CMakeLists.txt`

```cmake
cmake_minimum_required(VERSION 3.19)
project(NVIDIA_SGEMM_PRACTICE LANGUAGES CXX CUDA)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(CUDA REQUIRED)

# ensure cuda is available
include(CheckLanguage)
check_language(CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CUDA_COMPUTE_CAPABILITY 86)

# in debug mode, add debug symbols to device code
# this disables most optimizations and kills performance
add_compile_options("$<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CUDA>>:-G;-src-in-ptx>")
# add_compile_options("--ptxas-options=-v")

# Configure header file search paths
include_directories(${CUDA_INCLUDE_DIRS})
include_directories(${PROJECT_SOURCE_DIR}/src)
# Configure the source file path to be compiled
aux_source_directory(${PROJECT_SOURCE_DIR}/src SRC)

# generate executable
add_executable(sgemm sgemm.cu ${SRC})
set_target_properties(sgemm PROPERTIES CUDA_ARCHITECTURES ${CUDA_COMPUTE_CAPABILITY})
target_link_libraries(sgemm ${CUDA_LIBRARIES} ${CUDA_CUBLAS_LIBRARIES})

add_executable(cuBLAS_sgemm cuBLAS_sgemm.cu )
set_target_properties(sgemm PROPERTIES CUDA_ARCHITECTURES ${CUDA_COMPUTE_CAPABILITY})
target_link_libraries(cuBLAS_sgemm ${CUDA_LIBRARIES} ${CUDA_CUBLAS_LIBRARIES})

add_executable(simplest_kernel simplest_kernel.cu)
set_target_properties(sgemm PROPERTIES CUDA_ARCHITECTURES ${CUDA_COMPUTE_CAPABILITY})
target_link_libraries(simplest_kernel ${CUDA_LIBRARIES})
```

### `Makefile`

```makefile
.PHONY: all build debug clean profile bench cuobjdump

CMAKE := cmake

BUILD_DIR := build
BENCHMARK_DIR := benchmark_results

all: build

build:
	@mkdir -p $(BUILD_DIR)
	@cd $(BUILD_DIR) && $(CMAKE) -DCMAKE_BUILD_TYPE=Release ..
	@$(MAKE) -C $(BUILD_DIR)

debug:
	@mkdir -p $(BUILD_DIR)
	@cd $(BUILD_DIR) && $(CMAKE) -DCMAKE_BUILD_TYPE=Debug ..
	@$(MAKE) -C $(BUILD_DIR)

clean:
	@rm -rf $(BUILD_DIR)

FUNCTION := $$(cuobjdump -symbols build/sgemm | grep -i Warptiling | awk '{print $$NF}')

cuobjdump: build
	@cuobjdump -arch sm_86 -sass -fun $(FUNCTION) build/sgemm | c++filt > build/cuobjdump.sass
	@cuobjdump -arch sm_86 -ptx -fun $(FUNCTION) build/sgemm | c++filt > build/cuobjdump.ptx

# Usage: make profile KERNEL=<integer> PREFIX=<optional string>
profile: build
	@ncu --set full --export $(BENCHMARK_DIR)/$(PREFIX)kernel_$(KERNEL) --force-overwrite $(BUILD_DIR)/sgemm $(KERNEL)

bench: build
	@bash gen_benchmark_results.sh
```

---

## 基准测试框架完整源码与工程剖析

为确保全部 12 个手写 Kernel 与 NVIDIA cuBLAS 的比对数值严格一致、计时消除主机侧开销且覆盖 128 至 4096 全尺度，上游仓库由三个核心驱动文件构成：`sgemm.cu`、`cuBLAS_sgemm.cu` 与 `src/runner.cu`。以下逐字保留原始源码并拆解关键工程设计。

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

- **一次性显存预分配（Lines 78–90）**：按最大测试维度 `max_size = 4096` 一次性分配 `dA, dB, dC, dC_ref`（每张矩阵占 $4096^2 \times 4\text{ B} = 64\text{ MB}$），后续遍历 `{128, 256, 512, 1024, 2048, 4096}` 时直接复用缓冲首地址切片，避免循环内反复 `cudaMalloc` 引入显存碎片与时钟抖动。
- **非平凡标量系数（Line 62）**：设置 `alpha = 0.5, beta = 3.0`。若设为 `1.0 / 0.0`，遗漏 $\alpha$ 乘法或直接覆盖 $C$ 的 Bug 会被彻底掩盖；非零非单位的 $\alpha, \beta$ 能立即暴露写回逻辑错误。
- **正确性校验兼作预热（Lines 100–130）**：正式计时前，所有非 cuBLAS Kernel 均先与 `run_kernel(0, ...)`（cuBLAS FP32）逐元素比对（误差阈值 `0.01`，见 `verify_matrix`）。当 $m \le 128$ 校验失败时自动将 $A, B, C, C_{\text{ref}}$ 转储至 `matrixValidationFailure.txt` 辅助定位，同时完成 CUDA 上下文与指令缓存预热（Warmup）。
- **GPU 流事件计时与原地复用 `dC`（Lines 132–153）**：采用 `cudaEventRecord` 在设备端流内记录起止时间，连续跑满 `repeat_times = 50` 次后取均值。循环内部未重置 `dC`：迭代递推 $C_{t+1} = 0.5 AB + 3.0 C_t$ 在 50 步后数值放大约 $3^{50} \approx 7.18 \times 10^{23}$，远低于 IEEE-754 FP32 最大正规数 $3.40 \times 10^{38}$，不会溢出为 `Inf` 或 `NaN`；切到下一个 `size` 前，第 152 行用 `cudaMemcpyDeviceToDevice` 将 `dC_ref` 同步回 `dC`，保证后续尺寸校验初值一致。
- **GFLOPS 统计口径（Line 143）**：按 BLAS 基准惯例取 `flops = 2 * m * n * k`（即每个输出元素 $K$ 次 FMA 计 $2K$ FLOPs），忽略低阶项 $2mn$。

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

#### `cuBLAS_sgemm.cu` 关键细节剖析

- **行主序与列主序的零开销转换（Lines 84–85）**：cuBLAS 沿袭 Fortran BLAS 约定，默认矩阵按列主序（Column-Major）存储；而 C/C++ 与本项目所有手写 Kernel 均采用行主序（Row-Major）。一块按行主序连续存储的 $M \times K$ 矩阵 $A$，按列主序解释时天然等价于 $K \times M$ 矩阵 $A^T$（Leading Dimension 为 $K$）。利用矩阵转置恒等式：
  $$(A B)^T = B^T A^T$$
  只需交换操作数次序，把 `d_b`（列主序视角下的 $N \times K$，leading dim 为 `n`）作为左矩阵、`d_a`（列主序视角下的 $K \times M$，leading dim 为 `k`）作为右矩阵传给 `cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, d_b, n, d_a, k, &beta, d_c, n)`，cuBLAS 写出的列主序 $C^T$ 在行主序视图下恰好就是 $C = \alpha A B + \beta C$，完全避免显式转置开销。
- **上游调试打印小瑕疵（Line 64）**：打印 $m \times k$ 矩阵 $A$ 时源码写成了 `a[i * m + j]`（在 $m=2, k=3$ 时正确行步长应为 `i * k + j`）。该语句仅影响终端打印，不影响第 84 行传入 cuBLAS 的真实数据。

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

1. **cuBLAS 计算模式对照（Lines 124–150）**：`runCublasFP32` 通过 `CUBLAS_COMPUTE_32F` 强制纯 FP32 CUDA Core 计算，确保与手写 FP32 Kernel 处于同一算力基准；同文件保留的 `runCublasBF16`（`CUBLAS_COMPUTE_32F_FAST_16BF`）与 `runCublasTF32`（`CUBLAS_COMPUTE_32F_FAST_TF32`）则触发 Ampere 第三代 Tensor Core，对应原文脚注中 2.5×–3.5× 的混合精度吞吐提升。
2. **Grid 维度排布切换（K1–K3 vs K4–K12）**：
   - K1–K3 的 `gridDim` 为 `(CEIL_DIV(M, 32), CEIL_DIV(N, 32))`，即 `blockIdx.x` 沿 $M$ 维（行）、`blockIdx.y` 沿 $N$ 维（列）；
   - 从 K4（Line 187）起统一改为 `(CEIL_DIV(N, BN), CEIL_DIV(M, BM))`，令 `blockIdx.x` 沿行主序最内层列方向 $N$ 连续调度，更利于 L2 Cache 的跨 Block 空间局部性。
3. **L1 / SMEM 统一片上 SRAM 划界（K3, Lines 174–176）**：通过 `cudaFuncSetAttribute(..., cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared)` 显式提示驱动将片上 SRAM 尽可能划归 Shared Memory（GA102 最高 100 KB/SM），因为全量走 SMEM 分块后 L1 缓存收益极低。
4. **无分支向量化的编译期守卫（K9–K12 的 `static_assert`）**：高阶 Kernel 省略运行期边界判断以保证无分支 `LDG.E.128` 向量加载，因此在宿主启动函数中用密集的 `static_assert` 在编译期锁定 `BM/BN/BK/WM/WN/WNITER/TM/TN/NUM_THREADS` 的整除与对齐约束；其中 K11（Lines 430–445）将线程块半分为“搬运组 / 计算组”，故约束系数写作 `K11_NUM_THREADS / 2`。
5. **跨架构调优参数差异（A100 vs A6000）**：`runSgemmAutotuned`、`runSgemmWarptiling` 与 `runSgemmDoubleBuffering` 同时保留了注释中的 **A100（GA100，CC 8.0）** 参数与启用的 **A6000（GA102，CC 8.6）** 参数。A100 拥有更高显存带宽（1,555–2,039 GB/s）与 2,048 线程/SM，倾向更小的线程瓦片（`TM = TN = 4`、`BM = 64`）以换取更高 Occupancy；而 A6000 带宽受限更紧（768 GB/s）且每 SM 仅 1,536 线程，因此偏爱更大瓦片（`BM = BN = 128`、`TM = 8`）以压低全局流量并最大化寄存器级算术强度。
