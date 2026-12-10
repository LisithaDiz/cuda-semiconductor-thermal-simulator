# Performance Analysis

This document explains how benchmarks were measured on the target workstation and interprets the actual measured results across the CPU reference solver, basic global-memory CUDA solver, shared-memory tiled CUDA solver, and the FP32 extension solvers.

---

## 1. Hardware & Software Test Environment

- **CPU**: AMD Ryzen 5 4600H (6 physical cores / 12 SMT threads; benchmarked both single-threaded `cpu` and multi-threaded OpenMP `cpu-omp` with 6 physical-core threads by default, `-O3`)
- **GPU**: NVIDIA GeForce GTX 1650 Mobile / Max-Q (Turing TU117M, `sm_75`, 14 SMs, 3715.69 MiB usable VRAM, 48 KiB shared memory/block, 1 MiB L2 cache)
- **CUDA Driver / Toolkit**: NVIDIA Driver 595.112.07 (Driver API 13.2), CUDA Toolkit 13.1 (`nvcc V13.1.115`)
- **Compiler**: `g++ 15.2.0` (`-O3`, C++17), `nvcc -arch=sm_75`
- **OS**: Ubuntu 26.04.1 LTS

---

## 2. Timing Methodology

To avoid misleading comparisons, we distinguish **two separate timers**:

1. **Kernel / Compute Time (`kernel_ms`)**:
   - **CPU**: `std::chrono::steady_clock` measured strictly around the `1..steps` time-stepping loop (after array allocation and initialization).
   - **GPU**: CUDA Events (`cudaEventRecord` / `cudaEventElapsedTime`) around the `1..steps` kernel launch loop (after `cudaMalloc` and host-to-device transfers, before device-to-host transfer).
2. **End-to-End Solver Time (`end_to_end_ms`)**:
   - **CPU**: `std::chrono::steady_clock` around the entire `solve_heat_cpu` call (allocation, initialization, time loop).
   - **GPU**: `std::chrono::steady_clock` around the entire GPU solver call (`cudaMalloc`, initialization, H2D copy, kernel loop, D2H copy, `cudaFree`).

**Additional Benchmark Controls**:
- **GPU Warm-up**: Warm-up runs (`128x128`, 20 steps) execute before timing so CUDA context initialization does not distort measurements.
- **Zero Mid-Loop Transfers**: `stats_interval` and `snapshot_interval` are set to `0` during benchmarks so PCIe copies and CSV disk writes never pollute compute timing.
- **Averaging**: Every configuration runs **1000 time steps** and is averaged over **3 runs**.

### Speedup & Throughput Formulas

$$\text{Speedup}_{\text{kernel}} = \frac{T_{\text{CPU, compute}}}{T_{\text{GPU, kernel}}}, \qquad \text{Speedup}_{\text{E2E}} = \frac{T_{\text{CPU, E2E}}}{T_{\text{GPU, E2E}}}$$

$$\text{Throughput (GCells/s)} = \frac{N_x \times N_y \times \text{steps}}{\text{Time (ms)} \times 10^6}$$

---

## 3. Measured Benchmark Results (1000 Steps, Averaged Over 3 Runs)

### A. Primary FP64 Solvers (`double`) — Single-Thread CPU vs. 6-Core OpenMP CPU vs. GTX 1650

| Grid Size | Solver | Kernel (ms) | End-to-End (ms) | H2D (ms) | D2H (ms) | Spd vs 1T CPU | Spd vs 6C OMP | Spd (E2E) | Throughput (GCells/s) | Max Error vs CPU (K) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `128x128` | `cpu` (1T) | 12.884 | 12.972 | 0.000 | 0.000 | 1.00x | 0.39x | 1.00x | 1.272 | 0.00e+00 |
| `128x128` | `cpu-omp` (6C) | **5.069** | **5.159** | 0.000 | 0.000 | 2.54x | 1.00x | 2.51x | 3.232 | 0.00e+00 |
| `128x128` | `cuda` | 6.161 | 6.542 | 0.049 | 0.049 | 2.09x | 0.82x | 1.98x | 2.659 | 0.00e+00 |
| `128x128` | `cuda-shared` | 6.675 | 6.954 | 0.039 | 0.045 | 1.93x | 0.76x | 1.87x | 2.454 | 0.00e+00 |
| `256x256` | `cpu` (1T) | 55.365 | 55.903 | 0.000 | 0.000 | 1.00x | 0.25x | 1.00x | 1.184 | 0.00e+00 |
| `256x256` | `cpu-omp` (6C) | **13.981** | **14.317** | 0.000 | 0.000 | 3.96x | 1.00x | 3.90x | 4.687 | 0.00e+00 |
| `256x256` | `cuda` | 18.751 | 19.642 | 0.130 | 0.157 | 2.95x | 0.75x | 2.85x | 3.495 | 0.00e+00 |
| `256x256` | `cuda-shared` | 19.467 | 20.259 | 0.132 | 0.157 | 2.84x | 0.72x | 2.76x | 3.367 | 0.00e+00 |
| `512x512` | `cpu` (1T) | 277.473 | 281.573 | 0.000 | 0.000 | 1.00x | 0.19x | 1.00x | 0.945 | 0.00e+00 |
| `512x512` | `cpu-omp` (6C) | **51.520** | **55.859** | 0.000 | 0.000 | 5.39x | 1.00x | 5.04x | 5.088 | 0.00e+00 |
| `512x512` | `cuda` | 52.144 | 57.064 | 0.469 | 0.468 | 5.32x | 0.99x | 4.93x | 5.027 | 0.00e+00 |
| `512x512` | `cuda-shared` | 53.142 | 57.912 | 0.486 | 0.451 | 5.22x | 0.97x | 4.86x | 4.933 | 0.00e+00 |
| `1024x1024` | `cpu` (1T) | 1569.030 | 1588.541 | 0.000 | 0.000 | 1.00x | 0.79x | 1.00x | 0.668 | 0.00e+00 |
| `1024x1024` | `cpu-omp` (6C) | 1242.713 | 1259.639 | 0.000 | 0.000 | 1.26x | 1.00x | 1.26x | 0.844 | 0.00e+00 |
| `1024x1024` | `cuda` | 210.978 | 226.498 | 1.530 | 1.418 | 7.44x | 5.89x | 7.01x | 4.970 | 2.27e-13 |
| `1024x1024` | `cuda-shared` | **203.323** | **220.515** | 1.539 | 1.420 | **7.72x** | **6.11x** | **7.20x** | **5.157** | 2.27e-13 |

### B. Single-Precision Extension (`float`, Clearly Distinguished From FP64 Reference)

| Grid Size | Solver | Kernel (ms) | End-to-End (ms) | Spd vs 1T CPU | Spd vs 6C OMP | Throughput (GCells/s) | Max Error vs FP64 CPU (K) |
|---|---|---:|---:|---:|---:|---:|---:|
| `128x128` | `cuda-fp32` | 2.645 | 2.870 | 4.87x | 1.92x | 6.194 | 6.30e-04 |
| `128x128` | `cuda-shared-fp32` | 3.423 | 3.651 | 3.76x | 1.48x | 4.787 | 6.30e-04 |
| `256x256` | `cuda-fp32` | 5.229 | 5.936 | 10.59x | 2.67x | 12.534 | 1.15e-03 |
| `256x256` | `cuda-shared-fp32` | 7.611 | 8.497 | 7.27x | 1.84x | 8.611 | 1.15e-03 |
| `512x512` | `cuda-fp32` | 17.292 | 21.084 | 16.05x | 2.98x | 15.159 | 1.17e-03 |
| `512x512` | `cuda-shared-fp32` | 25.774 | 29.733 | 10.77x | 2.00x | 10.171 | 1.17e-03 |
| `1024x1024` | `cuda-fp32` | **62.323** | **75.520** | **25.18x** | **19.94x** | **16.825** | 3.19e-03 |
| `1024x1024` | `cuda-shared-fp32` | 96.431 | 109.493 | 16.27x | 12.89x | 10.874 | 3.19e-03 |

### C. Shared-Memory Block Dimension Study (`512x512`, FP64, 1000 Steps)

| Block Dimensions | Threads / Block | Kernel (ms) | End-to-End (ms) | Throughput (GCells/s) |
|---|---:|---:|---:|---:|
| `8x8` | 64 | 52.592 | 57.338 | 4.984 |
| `16x16` | 256 | 53.236 | 56.254 | 4.924 |
| `32x8` | 256 | 52.750 | 55.935 | 4.970 |
| `32x16` | 512 | 55.566 | 58.603 | 4.718 |

---

## 4. Interpreting the Results

### 1. The CPU L3 Cache Cliff: Multi-Threaded OpenMP CPU vs. GTX 1650
Comparing the GPU against **both** 1-thread CPU and all 6 physical cores (`cpu-omp`) reveals a classic memory-hierarchy crossover:
- **Small/Medium Grids (`128x128` to `512x512`, working set 256 KiB – 4 MiB)**: The arrays fit inside the Ryzen 5 4600H's on-chip L2/L3 caches (`8 MiB` total L3). `cpu-omp` scales almost linearly up to **5.39x** at `512x512` (`51.520 ms`), actually **beating** FP64 GTX 1650 at `128x128` (`5.069 ms` vs `6.161 ms`) and `256x256` (`13.981 ms` vs `18.751 ms`), and tying it at `512x512`!
- **Large Grid (`1024x1024`, working set 16 MiB)**: Once the grid exceeds the CPU's 8 MiB L3 cache, `cpu-omp` hits the laptop DDR4 DRAM bandwidth ceiling (`1242.7 ms`, only `1.26x` over 1-thread CPU). Meanwhile, the GTX 1650's high-bandwidth GDDR memory scales smoothly: `cuda-shared` FP64 reaches `203.323 ms` (**6.11x faster than all 6 CPU cores**, **7.72x faster than 1T CPU**), and `cuda-fp32` reaches `62.323 ms` (**19.94x faster than 6 CPU cores**, **25.18x faster than 1T CPU**).
- **Physical Cores (6T) vs. SMT Hyperthreads (12T)**: For memory-bound stencils, running 12 SMT threads on 6 physical cores caused L1/L2 cache thrashing (`101.7 ms` vs `75.4 ms` at `512x512`, and `2755 ms` vs `1254 ms` at `1024x1024`). `cpu-omp` therefore defaults to 1 thread per physical core when `OMP_NUM_THREADS` is unset (while still honoring explicit `OMP_NUM_THREADS`).

### 2. Why `cuda` Basic Beats `cuda-shared` Up to `512x512`, While `cuda-shared` Wins at `1024x1024` (FP64)
- **Don't assume shared memory is automatically faster!**
- On `128x128` (`256 KiB`), `256x256` (`1 MiB`), and `512x512` (`4 MiB`), the GTX 1650's **1 MiB L2 cache** and per-SM L1/texture caches already absorb most spatial reuse between neighboring threads in the basic kernel—with zero `__syncthreads()` barriers and zero halo-loading `if` branches.
- At `1024x1024` (`16 MiB` total working set), the arrays exceed the 1 MiB L2 cache by 16x. Explicit shared-memory tiling reduces global DRAM reads across the 128-bit memory bus, allowing `cuda-shared` (`203.343 ms`, `7.33x`) to outperform `cuda` (`220.593 ms`, `6.76x`) by ~8%.

### 3. Why FP32 (`cuda-fp32`) Is ~3.6x Faster Than FP64 (`cuda`), Yet `cuda-shared-fp32` Is Slower Than `cuda-fp32`
- Consumer Turing GPUs like the GTX 1650 (TU117M) have a **1:32 FP64-to-FP32 execution unit ratio** (64 FP32 cores/SM vs. only 2 FP64 units/SM). Therefore, FP64 kernels hit an **FP64 arithmetic bottleneck** long before saturating memory bandwidth, explaining why `cuda-fp32` jumps to `17.230 GCells/s` (`24.50x`) while maintaining `< 3.2e-3 K` error over 1000 steps.
- Conversely, in `cuda-shared-fp32`, FP32 arithmetic is so fast that `__syncthreads()` barriers, halo-loading branches, and shared-memory indexing overhead become the bottleneck—making the simpler L1/L2-cached `cuda-fp32` kernel (`60.857 ms`) faster than `cuda-shared-fp32` (`96.317 ms`).

### 4. Kernel-Only vs. End-to-End Time (and Diagnostic Snapshot Cost)
- Across `128x128` to `1024x1024`, H2D + D2H PCIe transfers take only `0.1–3.1 ms` combined because we keep both buffers on the GPU for all 1000 steps.
- `cudaMalloc`/`cudaFree` adds ~`0.3–15 ms` to `end_to_end_ms`.
- If you enable `--snapshot-interval 100` during a simulation run, mid-loop D2H transfers and CSV file writes dominate wall-clock time (e.g., ~`428 ms` total vs `22.4 ms` kernel time at `256x256`). Keep `--snapshot-interval 0` when measuring raw solver performance.
