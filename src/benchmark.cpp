#include "benchmark.h"
#include "heat_solver.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace thermal {

namespace {

void compute_error_metrics(const std::vector<double>& ref,
                           const std::vector<double>& test,
                           double& out_max_abs,
                           double& out_rmse) {
    out_max_abs = 0.0;
    double sq_sum = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double diff = std::abs(test[i] - ref[i]);
        if (diff > out_max_abs) out_max_abs = diff;
        sq_sum += diff * diff;
    }
    out_rmse = ref.empty() ? 0.0 : std::sqrt(sq_sum / static_cast<double>(ref.size()));
}

BenchmarkEntry measure_solver(const SimulationConfig& cfg,
                              SolverType solver,
                              const std::string& precision_label,
                              const std::vector<double>& cpu_ref,
                              double cpu_compute_ms,
                              double cpu_e2e_ms,
                              int repeats) {
    SimulationConfig run_cfg = cfg;
    run_cfg.solver = solver;

    double sum_kern = 0.0;
    double sum_e2e = 0.0;
    double sum_h2d = 0.0;
    double sum_d2h = 0.0;
    SimulationResult last_res;

    for (int r = 0; r < repeats; ++r) {
        last_res = run_simulation(run_cfg);
        sum_kern += last_res.compute_time_ms;
        sum_e2e += last_res.end_to_end_time_ms;
        sum_h2d += last_res.h2d_time_ms;
        sum_d2h += last_res.d2h_time_ms;
    }

    const double inv_r = 1.0 / static_cast<double>(repeats);
    BenchmarkEntry entry;
    entry.nx = cfg.nx;
    entry.ny = cfg.ny;
    entry.steps = cfg.steps;
    entry.solver = solver_to_string(solver);
    entry.precision = precision_label;
    entry.kernel_ms = sum_kern * inv_r;
    entry.end_to_end_ms = sum_e2e * inv_r;
    entry.h2d_ms = sum_h2d * inv_r;
    entry.d2h_ms = sum_d2h * inv_r;

    if (solver == SolverType::CPU) {
        entry.speedup_kernel_vs_cpu = 1.0;
        entry.speedup_e2e_vs_cpu = 1.0;
        entry.max_abs_err_vs_cpu = 0.0;
        entry.rmse_vs_cpu = 0.0;
    } else {
        entry.speedup_kernel_vs_cpu = (entry.kernel_ms > 0.0) ? (cpu_compute_ms / entry.kernel_ms) : 0.0;
        entry.speedup_e2e_vs_cpu = (entry.end_to_end_ms > 0.0) ? (cpu_e2e_ms / entry.end_to_end_ms) : 0.0;
        compute_error_metrics(cpu_ref, last_res.temperature,
                              entry.max_abs_err_vs_cpu, entry.rmse_vs_cpu);
    }

    const double total_updates = static_cast<double>(cfg.nx) * static_cast<double>(cfg.ny) *
                                 static_cast<double>(cfg.steps);
    entry.gcells_per_sec_kernel =
        (entry.kernel_ms > 0.0) ? (total_updates / (entry.kernel_ms * 1.0e6)) : 0.0;
    return entry;
}

} // namespace

std::vector<BenchmarkEntry> run_benchmark_suite(const SimulationConfig& base_cfg,
                                                const std::string& output_csv_path,
                                                int repeats) {
    if (repeats < 1) {
        throw std::invalid_argument("Benchmark repeats must be >= 1");
    }

    const GpuDeviceInfo gpu = query_gpu_device_info();
    if (!gpu.available) {
        throw std::runtime_error("Cannot run GPU benchmark suite: " + gpu.error_message);
    }

    std::cout << "=== CUDA Semiconductor Thermal Simulator Benchmark Suite ===\n";
    print_gpu_device_info();
    std::cout << "CPU OpenMP Threads: " << get_openmp_max_threads()
              << " | Steps per run: " << base_cfg.steps
              << " | Averaged over: " << repeats << " runs\n"
              << "Warming up OpenMP thread pool and GPU...\n";

    // OpenMP + GPU warmup (excluded from timed measurements)
    {
        SimulationConfig warm = base_cfg;
        warm.nx = 128;
        warm.ny = 128;
        warm.steps = 20;
        warm.stats_interval = 0;
        warm.snapshot_interval = 0;
        (void)solve_heat_cpu_omp(warm);
        (void)solve_heat_cuda(warm);
        (void)solve_heat_cuda_shared(warm);
        (void)solve_heat_cuda_fp32(warm);
        (void)solve_heat_cuda_shared_fp32(warm);
    }

    const std::vector<int> grid_sizes = {128, 256, 512, 1024};
    std::vector<BenchmarkEntry> results;

    std::cout << "\n"
              << std::left << std::setw(11) << "Grid"
              << std::setw(17) << "Solver"
              << std::setw(6) << "Prec"
              << std::right
              << std::setw(11) << "Kernel(ms)"
              << std::setw(11) << "E2E(ms)"
              << std::setw(9) << "H2D(ms)"
              << std::setw(9) << "D2H(ms)"
              << std::setw(10) << "Spd/1T"
              << std::setw(10) << "Spd/OMP"
              << std::setw(10) << "Spd(E2E)"
              << std::setw(10) << "GCells/s"
              << std::setw(12) << "MaxErr(K)"
              << "\n"
              << std::string(126, '-') << "\n";

    for (int n : grid_sizes) {
        SimulationConfig cfg = base_cfg;
        cfg.nx = n;
        cfg.ny = n;
        cfg.hotspot_radius = static_cast<double>(n) * 0.08;
        cfg.stats_interval = 0;
        cfg.snapshot_interval = 0;

        std::string err;
        if (!validate_config(cfg, err)) {
            throw std::invalid_argument(err);
        }

        // Run CPU reference first to obtain reference output and baseline timings
        SimulationConfig cpu_cfg = cfg;
        cpu_cfg.solver = SolverType::CPU;
        double cpu_kern_sum = 0.0;
        double cpu_e2e_sum = 0.0;
        SimulationResult cpu_res;
        for (int r = 0; r < repeats; ++r) {
            cpu_res = solve_heat_cpu(cpu_cfg);
            cpu_kern_sum += cpu_res.compute_time_ms;
            cpu_e2e_sum += cpu_res.end_to_end_time_ms;
        }
        const double cpu_kern_avg = cpu_kern_sum / static_cast<double>(repeats);
        const double cpu_e2e_avg = cpu_e2e_sum / static_cast<double>(repeats);

        BenchmarkEntry cpu_entry;
        cpu_entry.nx = n;
        cpu_entry.ny = n;
        cpu_entry.steps = cfg.steps;
        cpu_entry.solver = "cpu";
        cpu_entry.precision = "fp64";
        cpu_entry.kernel_ms = cpu_kern_avg;
        cpu_entry.end_to_end_ms = cpu_e2e_avg;
        cpu_entry.h2d_ms = 0.0;
        cpu_entry.d2h_ms = 0.0;
        cpu_entry.speedup_kernel_vs_cpu = 1.0;
        cpu_entry.speedup_e2e_vs_cpu = 1.0;
        cpu_entry.gcells_per_sec_kernel =
            (static_cast<double>(n) * n * cfg.steps) / (cpu_kern_avg * 1.0e6);
        cpu_entry.max_abs_err_vs_cpu = 0.0;
        cpu_entry.rmse_vs_cpu = 0.0;
        // Measure multi-threaded OpenMP CPU baseline next
        BenchmarkEntry omp_entry = measure_solver(
            cfg, SolverType::CPU_OMP, "fp64", cpu_res.temperature, cpu_kern_avg, cpu_e2e_avg, repeats);
        const double omp_kern_avg = omp_entry.kernel_ms;

        cpu_entry.speedup_kernel_vs_omp = (cpu_kern_avg > 0.0) ? (omp_kern_avg / cpu_kern_avg) : 0.0;
        omp_entry.speedup_kernel_vs_omp = 1.0;

        results.push_back(cpu_entry);
        results.push_back(omp_entry);

        const std::vector<std::pair<SolverType, std::string>> gpu_solvers = {
            {SolverType::CUDA, "fp64"},
            {SolverType::CUDA_SHARED, "fp64"},
            {SolverType::CUDA_FP32, "fp32"},
            {SolverType::CUDA_SHARED_FP32, "fp32"},
        };

        std::vector<BenchmarkEntry> grid_entries = {cpu_entry, omp_entry};
        for (const auto& [stype, prec] : gpu_solvers) {
            BenchmarkEntry e = measure_solver(
                cfg, stype, prec, cpu_res.temperature, cpu_kern_avg, cpu_e2e_avg, repeats);
            e.speedup_kernel_vs_omp = (e.kernel_ms > 0.0) ? (omp_kern_avg / e.kernel_ms) : 0.0;
            results.push_back(e);
            grid_entries.push_back(e);
        }

        for (const auto& e : grid_entries) {
            const std::string g_label = std::to_string(e.nx) + "x" + std::to_string(e.ny);
            std::cout << std::left << std::setw(11) << g_label
                      << std::setw(17) << e.solver
                      << std::setw(6) << e.precision
                      << std::right << std::fixed
                      << std::setw(11) << std::setprecision(3) << e.kernel_ms
                      << std::setw(11) << std::setprecision(3) << e.end_to_end_ms
                      << std::setw(9) << std::setprecision(3) << e.h2d_ms
                      << std::setw(9) << std::setprecision(3) << e.d2h_ms
                      << std::setw(9) << std::setprecision(2) << e.speedup_kernel_vs_cpu << "x"
                      << std::setw(9) << std::setprecision(2) << e.speedup_kernel_vs_omp << "x"
                      << std::setw(9) << std::setprecision(2) << e.speedup_e2e_vs_cpu << "x"
                      << std::setw(10) << std::setprecision(3) << e.gcells_per_sec_kernel
                      << std::setw(12) << std::scientific << std::setprecision(2) << e.max_abs_err_vs_cpu
                      << "\n";
        }
        std::cout << std::string(126, '-') << "\n";
    }

    // Save main benchmark CSV
    const std::filesystem::path out_path(output_csv_path);
    if (out_path.has_parent_path()) {
        std::filesystem::create_directories(out_path.parent_path());
    }
    std::ofstream ofs(output_csv_path);
    if (!ofs.is_open()) {
        throw std::runtime_error("Failed to open benchmark output CSV: " + output_csv_path);
    }
    ofs << "# CUDA Semiconductor Thermal Simulator Benchmark Results\n"
        << "# GPU: " << gpu.name << " (sm_" << gpu.major << gpu.minor << ", "
        << gpu.sm_count << " SMs)\n"
        << "# CUDA Driver API: " << (gpu.driver_version / 1000) << "." << ((gpu.driver_version % 100) / 10)
        << " | Runtime API: " << (gpu.runtime_version / 1000) << "." << ((gpu.runtime_version % 100) / 10) << "\n"
        << "# CPU OpenMP Threads: " << get_openmp_max_threads() << "\n"
        << "# Repeats per entry: " << repeats << "\n"
        << "# Timing: kernel_ms = CUDA events (GPU) / compute loop (CPU); end_to_end_ms = full solver incl. alloc+H2D+D2H\n"
        << "grid_size,nx,ny,steps,solver,precision,kernel_ms,end_to_end_ms,h2d_ms,d2h_ms,"
        << "speedup_kernel_vs_cpu,speedup_e2e_vs_cpu,speedup_kernel_vs_omp,gcells_per_sec_kernel,max_abs_err_vs_cpu,rmse_vs_cpu\n";

    for (const auto& e : results) {
        ofs << e.nx << "x" << e.ny << ','
            << e.nx << ','
            << e.ny << ','
            << e.steps << ','
            << e.solver << ','
            << e.precision << ','
            << std::fixed << std::setprecision(6)
            << e.kernel_ms << ','
            << e.end_to_end_ms << ','
            << e.h2d_ms << ','
            << e.d2h_ms << ','
            << e.speedup_kernel_vs_cpu << ','
            << e.speedup_e2e_vs_cpu << ','
            << e.speedup_kernel_vs_omp << ','
            << e.gcells_per_sec_kernel << ','
            << std::scientific << std::setprecision(6)
            << e.max_abs_err_vs_cpu << ','
            << e.rmse_vs_cpu << '\n';
    }

    // Secondary experiment: Shared-memory block-dimension comparison on 512x512 (FP64)
    const std::filesystem::path blk_csv_path =
        out_path.has_parent_path()
            ? (out_path.parent_path() / "block_size_benchmark.csv")
            : std::filesystem::path("block_size_benchmark.csv");

    SimulationConfig blk_cfg = base_cfg;
    blk_cfg.nx = 512;
    blk_cfg.ny = 512;
    blk_cfg.hotspot_radius = 512.0 * 0.08;
    blk_cfg.stats_interval = 0;
    blk_cfg.snapshot_interval = 0;

    std::ofstream blk_ofs(blk_csv_path);
    if (blk_ofs.is_open()) {
        blk_ofs << "block_dim,block_x,block_y,threads_per_block,nx,ny,steps,kernel_ms,end_to_end_ms,gcells_per_sec\n";
        std::cout << "\nShared-Memory Block Size Comparison (512x512, FP64, " << blk_cfg.steps << " steps):\n";
        for (const auto& [bx, by] : std::vector<std::pair<int, int>>{{8, 8}, {16, 16}, {32, 8}, {32, 16}}) {
            double k_sum = 0.0;
            double e_sum = 0.0;
            for (int r = 0; r < repeats; ++r) {
                auto res = solve_heat_cuda_shared_blocksize(blk_cfg, bx, by);
                k_sum += res.compute_time_ms;
                e_sum += res.end_to_end_time_ms;
            }
            const double k_avg = k_sum / static_cast<double>(repeats);
            const double e_avg = e_sum / static_cast<double>(repeats);
            const double gcells = (512.0 * 512.0 * blk_cfg.steps) / (k_avg * 1.0e6);

            blk_ofs << bx << "x" << by << ',' << bx << ',' << by << ',' << (bx * by) << ','
                    << 512 << ',' << 512 << ',' << blk_cfg.steps << ','
                    << std::fixed << std::setprecision(6) << k_avg << ',' << e_avg << ',' << gcells << '\n';
            std::cout << "  Block " << std::setw(5) << (std::to_string(bx) + "x" + std::to_string(by))
                      << " (" << std::setw(3) << (bx * by) << " threads): kernel="
                      << std::fixed << std::setprecision(3) << k_avg << " ms ("
                      << std::setprecision(3) << gcells << " GCells/s)\n";
        }
    }

    std::cout << "\nSaved benchmark results to: " << output_csv_path << "\n";
    return results;
}

} // namespace thermal
