#pragma once

#include "simulation_config.h"

#include <string>
#include <vector>

namespace thermal {

/**
 * @brief Single benchmark measurement row for a solver and grid dimension.
 */
struct BenchmarkEntry {
    int nx = 0;
    int ny = 0;
    int steps = 0;
    std::string solver;
    std::string precision;
    double kernel_ms = 0.0;
    double end_to_end_ms = 0.0;
    double h2d_ms = 0.0;
    double d2h_ms = 0.0;
    double speedup_kernel_vs_cpu = 0.0;
    double speedup_e2e_vs_cpu = 0.0;
    double speedup_kernel_vs_omp = 0.0;
    double gcells_per_sec_kernel = 0.0;
    double max_abs_err_vs_cpu = 0.0;
    double rmse_vs_cpu = 0.0;
};

/**
 * @brief Run full CPU vs CUDA vs Shared-Memory benchmark suite and export CSV.
 */
std::vector<BenchmarkEntry> run_benchmark_suite(const SimulationConfig& base_cfg,
                                                const std::string& output_csv_path,
                                                int repeats = 3);

} // namespace thermal
