# CUDA Semiconductor Thermal Simulator

A beginner-friendly, scientifically validated **2D transient heat diffusion simulator** written in **C++17** and **CUDA C++**, designed to teach GPU parallel computing through a simplified semiconductor thermal hotspot simulation.

> **Important Scientific Limitation**: This project implements a simplified 2D homogeneous continuum heat diffusion model. It does **not** model a complete fabricated silicon semiconductor chip (which requires 3D multilayer geometries, heterogeneous material stacks, temperature-dependent thermal conductivity, package/heatsink boundary conditions, and coupled electro-thermal carrier physics).

---

## 1. Project Overview

The simulator computes how a localized thermal hotspot diffuses across a 2D silicon-like domain over time, comparing three numerical implementations:

1. **CPU Reference Solver (`cpu`)**: Double-precision (`double`) sequential C++ finite-difference solver used as the numerical ground truth.
2. **Basic CUDA Solver (`cuda`)**: Double-precision (`double`) 2D GPU kernel where each CUDA thread updates one grid cell directly from global memory.
3. **Shared-Memory Tiled CUDA Solver (`cuda-shared`)**: Double-precision (`double`) optimized GPU kernel using per-block `__shared__` memory tiles with a 1-cell halo and `__syncthreads()` barrier synchronization.
4. **FP32 Extension Solvers (`cuda-fp32`, `cuda-shared-fp32`)**: Clearly separated single-precision (`float`) kernels demonstrating Turing FP32 vs. FP64 hardware throughput trade-offs.

---

## 2. Physics and Numerical Method

We solve the 2D transient heat equation:

$$\frac{\partial T}{\partial t} = \alpha \left( \frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} \right) + \frac{Q}{\rho c_p}$$

Using an explicit Forward-Time Central-Space (FTCS) 5-point stencil on a contiguous 1D row-major array (`index = j * nx + i`):

$$T_{i,j}^{n+1} = T_{i,j}^n + r_x (T_{i+1,j}^n - 2T_{i,j}^n + T_{i-1,j}^n) + r_y (T_{i,j+1}^n - 2T_{i,j}^n + T_{i,j-1}^n) + \frac{\Delta t \, Q_{i,j}}{\rho c_p}$$

where $r_x = \frac{\alpha \Delta t}{\Delta x^2}$ and $r_y = \frac{\alpha \Delta t}{\Delta y^2}$. The solver strictly enforces the explicit 2D CFL stability limit $r_x + r_y \le 0.5$ ($\le 0.25$ per axis for $\Delta x = \Delta y$).

See [docs/MATHEMATICAL_MODEL.md](docs/MATHEMATICAL_MODEL.md) and [docs/CUDA_FUNDAMENTALS.md](docs/CUDA_FUNDAMENTALS.md) for full derivations and beginner explanations.

---

## 3. Architecture Diagram

```mermaid
flowchart TD
    CLI["CLI / JSON Config (main.cpp, simulation_config.cpp)"] --> VAL["Config & CFL Stability Validation (rx + ry <= 0.5)"]
    VAL --> INIT["Initialize 1D Fields & Boundary Conditions"]
    INIT --> CPU["CPU Reference Solver (heat_solver_cpu.cpp)"]
    INIT --> CUDA["CUDA Global-Memory Kernel (heat_solver_cuda.cu)"]
    INIT --> SHARED["CUDA Shared-Memory Tiled Kernel (heat_solver_cuda_shared.cu)"]
    CPU --> CSV["CSV Snapshot & Stats Export (results/*.csv)"]
    CUDA --> CSV
    SHARED --> CSV
    CSV --> VIS["Python Visualization (visualize.py -> PNG / GIF)"]
    CPU --> BENCH["Benchmark Suite (benchmark.cpp)"]
    CUDA --> BENCH
    SHARED --> BENCH
    BENCH --> BPLOT["Benchmark Plots (plot_benchmark.py -> PNG)"]
```

---

## 4. Prerequisites

Verified environment used to build and test this project:
- **OS**: Ubuntu 26.04.1 LTS
- **GPU**: NVIDIA GeForce GTX 1650 Mobile / Max-Q (Compute Capability 7.5 / `sm_75`)
- **CUDA Toolkit**: CUDA 13.1 (`/usr/local/cuda-13.1`, Driver 595.112.07)
- **C++ Compiler**: GCC / `g++ 15.2.0` (C++17)
- **Build & Python Tools** (installed in project-local `.venv` if not global): CMake `>= 3.18`, Python 3, `numpy`, `matplotlib`, `pillow`

---

## 5. Build Instructions

```bash
cd cuda-semiconductor-thermal-simulator

# Option A: Use the provided build script (auto-detects .venv and /usr/local/cuda/bin)
./scripts/build.sh

# Option B: Manual CMake build
export PATH="/usr/local/cuda/bin:$PWD/.venv/bin:$PATH"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
```

> Note: On GPUs other than the GTX 1650 (`sm_75`), configure with `-DCMAKE_CUDA_ARCHITECTURES=native` (or your GPU's compute capability, e.g., `86` for RTX 30-series).

---

## 6. Running Simulations

### CPU Reference Simulation
```bash
./build/thermal_sim --solver cpu --nx 256 --ny 256 --steps 1000 --output results/cpu_256.csv
```

### CUDA Basic & Shared-Memory Simulations
```bash
./build/thermal_sim --solver cuda --nx 256 --ny 256 --steps 1000 --output results/cuda_256.csv
./build/thermal_sim --solver cuda-shared --nx 512 --ny 512 --steps 2000 --output results/shared_512.csv
```

### Using Config File + Snapshots + Stats
```bash
./scripts/run.sh
```

---

## 7. Visualization

Generate a 300 DPI temperature heatmap, multi-snapshot evolution grid, animated GIF, and min/max/mean curve:

```bash
.venv/bin/python python/visualize.py \
  --input results/temperature_256.csv \
  --output results/temperature_heatmap.png \
  --snapshot-dir results/snapshots \
  --evolution-output results/temperature_evolution.png \
  --animate results/temperature_diffusion.gif \
  --stats results/temperature_stats.csv \
  --stats-output results/temperature_stats.png
```

| Final Temperature Heatmap (256x256, 1000 steps) | Heat Diffusion Over Time |
|---|---|
| ![Temperature Heatmap](docs/images/temperature_heatmap.png) | ![Temperature Diffusion Animation](docs/images/temperature_diffusion.gif) |

---

## 8. Benchmarking

Run the automated benchmark across `128x128`, `256x256`, `512x512`, and `1024x1024` grids (1000 steps, averaged over 3 runs) and generate comparison plots:

```bash
./build/thermal_sim --benchmark --steps 1000 --output results/benchmark_results.csv
.venv/bin/python python/plot_benchmark.py --input results/benchmark_results.csv --output-dir results
```

### Measured Benchmark Highlights (GTX 1650 vs. AMD Ryzen 5 4600H, FP64, 1000 Steps)

| Grid | CPU Kernel (ms) | CUDA Basic Kernel (ms) | CUDA Shared Kernel (ms) | Best FP64 Kernel Speedup | Best FP64 E2E Speedup | Max Diff vs CPU |
|---|---:|---:|---:|---:|---:|---:|
| `128x128` | 13.037 | 6.148 | 6.695 | 2.12x (`cuda`) | 2.00x | `0.00e+00 K` |
| `256x256` | 55.657 | 18.595 | 19.311 | 2.99x (`cuda`) | 2.85x | `0.00e+00 K` |
| `512x512` | 287.036 | 52.313 | 53.198 | 5.49x (`cuda`) | 5.13x | `0.00e+00 K` |
| `1024x1024` | 1490.901 | 220.593 | 203.343 | **7.33x** (`cuda-shared`) | **6.83x** | `2.27e-13 K` |

In the separate FP32 extension (`cuda-fp32`), `1024x1024` reaches **60.857 ms** (`24.50x` vs. FP64 CPU, `17.23 GCells/s`, max error `3.19e-03 K`) because the GTX 1650 has 32x higher FP32 hardware throughput than FP64. Full details and analysis are in [docs/PERFORMANCE_ANALYSIS.md](docs/PERFORMANCE_ANALYSIS.md).

| FP64 GPU Speedup vs. CPU | FP64 Reference vs. FP32 Extension |
|---|---|
| ![Benchmark Speedup](docs/images/benchmark_speedup.png) | ![FP64 vs FP32 Comparison](docs/images/benchmark_fp64_vs_fp32.png) |

---

## 9. Running Automated Tests

```bash
# Run all C++, CUDA, and Python integration tests via CTest
ctest --test-dir build --output-on-failure

# Or run individual suites
./build/test_cpu
./build/test_cuda
.venv/bin/python tests/test_numerical_correctness.py

# Check GPU memory safety and shared-memory race freedom
/usr/local/cuda/bin/compute-sanitizer --tool memcheck ./build/test_cuda
/usr/local/cuda/bin/compute-sanitizer --tool racecheck ./build/test_cuda
```

Or run the complete build + test + simulation + visualization + benchmark pipeline in one command:

```bash
./scripts/run_all.sh
```

---

## 10. Example Commands

```bash
# Inspect GPU hardware properties
./build/thermal_sim --device-info

# Custom boundary temperatures + insulated Neumann mode
./build/thermal_sim --solver cuda-shared --nx 256 --ny 256 --steps 1500 \
  --boundary neumann --hotspot-temp 400 --heat-source 1.0e9 --output results/neumann.csv

# Temperature-dependent silicon diffusivity alpha(T) = alpha * (T_ref / T)^1.3
./build/thermal_sim --solver cuda-shared --nx 256 --ny 256 --steps 1000 \
  --hotspot-temp 500 --hotspot-radius 20 --temp-dependent --output results/silicon_alphaT.csv

# Compare constant-alpha vs temperature-dependent silicon alpha(T)
.venv/bin/python python/visualize.py \
  --compare-const results/const_alpha_500K.csv \
  --compare-nonlinear results/silicon_alphaT_500K.csv \
  --compare-output results/temp_dependent_comparison.png

# View all CLI options
./build/thermal_sim --help
```

### Nonlinear Silicon $\alpha(T)$ Comparison (256x256, 500 K Hotspot, 1000 Steps)

Because real silicon's thermal conductivity decreases as temperature rises ($\alpha(T) = \alpha_{\text{ref}}(T_{\text{ref}}/T)^{1.3}$), heat escapes hot regions more slowly, retaining a **+24.1 K hotter, sharper core peak** (`411.10 K` vs. `387.01 K`) while conserving total thermal energy identically across CPU, CUDA, and shared-memory CUDA (where shared-memory `alpha_tile` caching delivers **12.1x speedup over CPU** and **1.6x over basic CUDA**).

![Constant alpha vs Temperature-Dependent Silicon alpha(T)](docs/images/temp_dependent_comparison.png)

---

## 11. Known Limitations

- Simplified 2D single-material continuum model (supports constant $\alpha$ and optional nonlinear silicon $\alpha(T)$, with constant $\rho c_p$).
- Explicit FTCS time integration requires small time steps ($\Delta t \propto \Delta x^2$) to satisfy $r_x + r_y \le 0.5$.
- CPU solver is single-threaded (intentional clean reference baseline).
- Single-GPU execution without multi-GPU domain decomposition.

---

## 12. Future Research Directions

- Implicit (ADI / Crank-Nicolson) or multi-GPU solvers to overcome the explicit $\Delta t \propto \Delta x^2$ restriction.
- Multi-region chip floorplans with heterogeneous thermal diffusivities (silicon, $\text{SiO}_2$, copper interconnects).
- Convective (Robin) cooling boundary conditions representing heatsinks and thermal interface materials.
- Temporal blocking / persistent kernels and Nsight Compute (`ncu`) roofline profiling.

---

## 13. Documentation Index

- [docs/CUDA_FUNDAMENTALS.md](docs/CUDA_FUNDAMENTALS.md) — Threads, blocks, grids, global vs. shared memory, synchronization, double buffering.
- [docs/MATHEMATICAL_MODEL.md](docs/MATHEMATICAL_MODEL.md) — Heat equation, finite-difference stencil, BCs, CFL stability proof.
- [docs/PERFORMANCE_ANALYSIS.md](docs/PERFORMANCE_ANALYSIS.md) — Full GTX 1650 benchmark data, block-size study, and architectural analysis.
- [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) — Common CUDA, CMake, and stability diagnostics.
