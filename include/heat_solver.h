#pragma once

#include "simulation_config.h"

#include <cstddef>
#include <string>
#include <vector>

namespace thermal {

/**
 * @brief Convert 2D grid coordinates (i, j) into a contiguous 1D row-major index.
 *
 * @param i X-coordinate (column index, 0 <= i < nx).
 * @param j Y-coordinate (row index, 0 <= j < ny).
 * @param nx Grid width (number of columns).
 * @return Linear array index j * nx + i.
 */
inline std::size_t grid_index(int i, int j, int nx) {
    return static_cast<std::size_t>(j) * static_cast<std::size_t>(nx) +
           static_cast<std::size_t>(i);
}

/**
 * @brief Temperature summary statistics recorded at a simulation time step.
 */
struct StepStats {
    int step = 0;
    double time_s = 0.0;
    double min_temp = 0.0;
    double max_temp = 0.0;
    double mean_temp = 0.0;
};

/**
 * @brief Output data and timing metrics returned by any solver backend.
 */
struct SimulationResult {
    std::vector<double> temperature;
    std::vector<StepStats> history;
    double compute_time_ms = 0.0;     // Kernel/compute loop time (ms)
    double end_to_end_time_ms = 0.0;  // Total solver call including alloc/transfers (ms)
    double h2d_time_ms = 0.0;         // Host-to-device copy time (ms, 0 for CPU)
    double d2h_time_ms = 0.0;         // Device-to-host copy time (ms, 0 for CPU)
    std::string solver_name;
};

/**
 * @brief Hardware metadata queried from CUDA device 0.
 */
struct GpuDeviceInfo {
    bool available = false;
    std::string name;
    int major = 0;
    int minor = 0;
    int sm_count = 0;
    std::size_t total_global_mem_bytes = 0;
    std::size_t shared_mem_per_block = 0;
    int driver_version = 0;
    int runtime_version = 0;
    std::string error_message;
};

/**
 * @brief Populate initial temperature and volumetric heat source arrays.
 */
void initialize_fields(const SimulationConfig& cfg,
                       std::vector<double>& temperature,
                       std::vector<double>& heat_source);

/**
 * @brief Apply fixed-temperature Dirichlet values to all four domain edges.
 */
void enforce_dirichlet_boundaries(const SimulationConfig& cfg,
                                  std::vector<double>& temperature);

/**
 * @brief Compute min, max, and mean temperature over the entire 2D field.
 */
StepStats compute_field_stats(const std::vector<double>& temperature,
                              int step,
                              double time_s);

/**
 * @brief Export a 2D temperature snapshot to a documented CSV file.
 */
void export_temperature_csv(const std::string& filepath,
                            const SimulationConfig& cfg,
                            const std::vector<double>& temperature,
                            int step,
                            double time_s,
                            const std::string& solver_name);

/**
 * @brief Export time-series temperature statistics to CSV.
 */
void export_stats_csv(const std::string& filepath,
                      const std::vector<StepStats>& history);

/**
 * @brief Run the single-threaded double-precision CPU reference solver.
 */
SimulationResult solve_heat_cpu(const SimulationConfig& cfg);

/**
 * @brief Run the multi-threaded OpenMP double-precision CPU solver.
 */
SimulationResult solve_heat_cpu_omp(const SimulationConfig& cfg);

/**
 * @brief Return the number of OpenMP threads available (1 if built without OpenMP).
 */
int get_openmp_max_threads();

/**
 * @brief Run the double-precision basic global-memory CUDA solver.
 */
SimulationResult solve_heat_cuda(const SimulationConfig& cfg);

/**
 * @brief Run the double-precision shared-memory tiled CUDA solver (16x16 block).
 */
SimulationResult solve_heat_cuda_shared(const SimulationConfig& cfg);

/**
 * @brief Run the single-precision (FP32) basic global-memory CUDA solver.
 */
SimulationResult solve_heat_cuda_fp32(const SimulationConfig& cfg);

/**
 * @brief Run the single-precision (FP32) shared-memory tiled CUDA solver.
 */
SimulationResult solve_heat_cuda_shared_fp32(const SimulationConfig& cfg);

/**
 * @brief Run the shared-memory FP64 CUDA solver with explicit block dimensions.
 * Supported block dimensions: (8,8), (16,16), (32,8), (32,16).
 */
SimulationResult solve_heat_cuda_shared_blocksize(const SimulationConfig& cfg,
                                                  int block_x,
                                                  int block_y);

/**
 * @brief Dispatch simulation to the backend selected in cfg.solver.
 */
SimulationResult run_simulation(const SimulationConfig& cfg);

/**
 * @brief Query CUDA device properties safely without throwing if no GPU is found.
 */
GpuDeviceInfo query_gpu_device_info();

/**
 * @brief Print GPU properties and CUDA driver/runtime versions to stdout.
 */
void print_gpu_device_info();

} // namespace thermal
