# Performance Analysis

This document explains how benchmarks were measured on the target workstation and interprets the actual measured results across the CPU reference solver, basic global-memory CUDA solver, shared-memory tiled CUDA solver, and the FP32 extension solvers.

---

## 1. Hardware & Software Test Environment

- **CPU**: AMD Ryzen 5 4600H (6 cores / 12 threads, single-threaded `-O3` C++ reference solver)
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

### A. Primary FP64 Solvers (`double`)

| Grid Size | Solver | Kernel (ms) | End-to-End (ms) | H2D (ms) | D2H (ms) | Speedup (Kernel) | Speedup (E2E) | Throughput (GCells/s) | Max Error vs CPU (K) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `128x128` | `cpu` | 13.037 | 13.120 | 0.000 | 0.000 | 1.00x | 1.00x | 1.257 | 0.00e+00 |
| `128x128` | `cuda` | 6.148 | 6.565 | 0.050 | 0.050 | 2.12x | 2.00x | 2.665 | 0.00e+00 |
| `128x128` | `cuda-shared` | 6.695 | 7.023 | 0.043 | 0.048 | 1.95x | 1.87x | 2.447 | 0.00e+00 |
| `256x256` | `cpu` | 55.657 | 56.211 | 0.000 | 0.000 | 1.00x | 1.00x | 1.178 | 0.00e+00 |
| `256x256` | `cuda` | 18.595 | 19.692 | 0.156 | 0.169 | 2.99x | 2.85x | 3.524 | 0.00e+00 |
| `256x256` | `cuda-shared` | 19.311 | 20.273 | 0.150 | 0.158 | 2.88x | 2.77x | 3.394 | 0.00e+00 |
| `512x512` | `cpu` | 287.036 | 291.194 | 0.000 | 0.000 | 1.00x | 1.00x | 0.913 | 0.00e+00 |
| `512x512` | `cuda` | 52.313 | 56.738 | 0.485 | 0.454 | 5.49x | 5.13x | 5.011 | 0.00e+00 |
| `512x512` | `cuda-shared` | 53.198 | 58.036 | 0.492 | 0.463 | 5.40x | 5.02x | 4.928 | 0.00e+00 |
| `1024x1024` | `cpu` | 1490.901 | 1510.473 | 0.000 | 0.000 | 1.00x | 1.00x | 0.703 | 0.00e+00 |
| `1024x1024` | `cuda` | 220.593 | 237.017 | 1.531 | 1.378 | 6.76x | 6.37x | 4.753 | 2.27e-13 |
| `1024x1024` | `cuda-shared` | 203.343 | 221.248 | 1.558 | 1.374 | **7.33x** | **6.83x** | **5.157** | 2.27e-13 |

### B. Single-Precision Extension (`float`, Clearly Distinguished From FP64 Reference)

| Grid Size | Solver | Kernel (ms) | End-to-End (ms) | Speedup (Kernel vs FP64 CPU) | Throughput (GCells/s) | Max Error vs FP64 CPU (K) |
|---|---|---:|---:|---:|---:|---:|
| `128x128` | `cuda-fp32` | 2.656 | 2.894 | 4.91x | 6.168 | 6.30e-04 |
| `128x128` | `cuda-shared-fp32` | 3.419 | 3.656 | 3.81x | 4.792 | 6.30e-04 |
| `256x256` | `cuda-fp32` | 4.687 | 5.334 | 11.88x | 13.984 | 1.15e-03 |
| `256x256` | `cuda-shared-fp32` | 6.483 | 7.059 | 8.59x | 10.109 | 1.15e-03 |
| `512x512` | `cuda-fp32` | 16.949 | 20.741 | 16.94x | 15.466 | 1.17e-03 |
| `512x512` | `cuda-shared-fp32` | 25.753 | 29.469 | 11.15x | 10.179 | 1.17e-03 |
| `1024x1024` | `cuda-fp32` | 60.857 | 74.134 | **24.50x** | **17.230** | 3.19e-03 |
| `1024x1024` | `cuda-shared-fp32` | 96.317 | 109.589 | 15.48x | 10.887 | 3.19e-03 |

### C. Shared-Memory Block Dimension Study (`512x512`, FP64, 1000 Steps)

| Block Dimensions | Threads / Block | Kernel (ms) | End-to-End (ms) | Throughput (GCells/s) |
|---|---:|---:|---:|---:|
| `8x8` | 64 | 52.672 | 57.338 | 4.977 |
| `16x16` | 256 | 53.305 | 56.254 | 4.918 |
| `32x8` | 256 | 52.726 | 55.935 | 4.972 |
| `32x16` | 512 | 55.546 | 58.603 | 4.719 |

---

## 4. Interpreting the Results

### 1. Why Small Grids (`128x128`) Show Modest Speedup (~2x) While `1024x1024` Reaches 7.33x (FP64) and 24.50x (FP32)
- At `128x128` (`16,384` cells), two `double` arrays total only `256 KiB`, which fits cleanly inside the Ryzen 5 4600H CPU's L2/L3 caches (`1.257 GCells/s`).
- On the GPU, `128x128` only creates `8 × 8 = 64` blocks of `16x16` threads—barely enough work to saturate 14 SMs, while 1000 kernel launches incur fixed launch-latency overhead (~5–6 µs per launch).
- At `1024x1024` (`1,048,576` cells, `16 MiB` across ping-pong buffers), the CPU spills its L3 cache and drops to `0.703 GCells/s`, whereas the GTX 1650 launches `4,096` blocks per step, saturating all 14 SMs and maintaining `5.157 GCells/s` (FP64) / `17.230 GCells/s` (FP32).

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
