#include "heat_solver.h"
#include "simulation_config.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const std::string& name, const std::string& detail = "") {
    if (cond) {
        std::cout << "[PASS] " << name << "\n";
    } else {
        ++g_failures;
        std::cerr << "[FAIL] " << name;
        if (!detail.empty()) {
            std::cerr << " -- " << detail;
        }
        std::cerr << "\n";
    }
}

thermal::SimulationConfig make_cfg(int nx, int ny, int steps) {
    thermal::SimulationConfig cfg;
    cfg.nx = nx;
    cfg.ny = ny;
    cfg.steps = steps;
    cfg.dx = 1.0e-4;
    cfg.dy = 1.0e-4;
    cfg.dt = 2.0e-5;
    cfg.alpha = 8.8e-5;
    cfg.rho = 2329.0;
    cfg.cp = 700.0;
    cfg.initial_temp = 300.0;
    cfg.hotspot_temp = 380.0;
    cfg.hotspot_radius = std::min(nx, ny) > 20 ? 8.0 : 2.0;
    cfg.heat_source = 0.0;
    cfg.boundary_type = thermal::BoundaryType::Dirichlet;
    thermal::sync_default_boundaries(cfg);
    cfg.stats_interval = 0;
    cfg.snapshot_interval = 0;
    return cfg;
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::abs(a[i] - b[i]));
    }
    return m;
}

void test_uniform_cuda() {
    auto cfg = make_cfg(64, 64, 200);
    cfg.hotspot_radius = 0.0;
    const auto res_basic = thermal::solve_heat_cuda(cfg);
    const auto res_shared = thermal::solve_heat_cuda_shared(cfg);

    double err_b = 0.0;
    double err_s = 0.0;
    for (double v : res_basic.temperature) err_b = std::max(err_b, std::abs(v - 300.0));
    for (double v : res_shared.temperature) err_s = std::max(err_s, std::abs(v - 300.0));

    check(err_b < 1e-12 && err_s < 1e-12,
          "Test A (CUDA & Shared): Uniform 300 K stays constant",
          "err_basic=" + std::to_string(err_b) + " err_shared=" + std::to_string(err_s));
}

void test_dirichlet_boundaries_cuda() {
    auto cfg = make_cfg(50, 40, 250);
    cfg.bc_left = 305.0;
    cfg.bc_left_set = true;
    cfg.bc_right = 315.0;
    cfg.bc_right_set = true;
    cfg.bc_top = 325.0;
    cfg.bc_top_set = true;
    cfg.bc_bottom = 335.0;
    cfg.bc_bottom_set = true;

    const auto res_basic = thermal::solve_heat_cuda(cfg);
    const auto res_shared = thermal::solve_heat_cuda_shared(cfg);

    auto boundary_err = [&](const std::vector<double>& temp) {
        double m = 0.0;
        for (int i = 1; i < cfg.nx - 1; ++i) {
            m = std::max(m, std::abs(temp[thermal::grid_index(i, 0, cfg.nx)] - 335.0));
            m = std::max(m, std::abs(temp[thermal::grid_index(i, cfg.ny - 1, cfg.nx)] - 325.0));
        }
        for (int j = 0; j < cfg.ny; ++j) {
            m = std::max(m, std::abs(temp[thermal::grid_index(0, j, cfg.nx)] - 305.0));
            m = std::max(m, std::abs(temp[thermal::grid_index(cfg.nx - 1, j, cfg.nx)] - 315.0));
        }
        return m;
    };

    const double eb = boundary_err(res_basic.temperature);
    const double es = boundary_err(res_shared.temperature);
    check(eb < 1e-12 && es < 1e-12,
          "Test B (CUDA & Shared): Dirichlet boundaries preserved",
          "err_basic=" + std::to_string(eb) + " err_shared=" + std::to_string(es));
}

void test_cpu_cuda_shared_agreement() {
    struct Case {
        const char* label;
        thermal::BoundaryType bc;
        double q;
    };
    const std::vector<Case> cases = {
        {"Dirichlet hotspot", thermal::BoundaryType::Dirichlet, 0.0},
        {"Dirichlet hotspot + heat source", thermal::BoundaryType::Dirichlet, 2.5e9},
        {"Neumann hotspot", thermal::BoundaryType::Neumann, 0.0},
        {"Neumann hotspot + heat source", thermal::BoundaryType::Neumann, 2.5e9},
    };

    for (const auto& c : cases) {
        auto cfg = make_cfg(96, 80, 200);
        cfg.boundary_type = c.bc;
        cfg.heat_source = c.q;

        const auto res_cpu = thermal::solve_heat_cpu(cfg);
        const auto res_cuda = thermal::solve_heat_cuda(cfg);
        const auto res_shared = thermal::solve_heat_cuda_shared(cfg);

        const double diff_cuda_cpu = max_abs_diff(res_cuda.temperature, res_cpu.temperature);
        const double diff_shared_cpu = max_abs_diff(res_shared.temperature, res_cpu.temperature);
        const double diff_shared_cuda = max_abs_diff(res_shared.temperature, res_cuda.temperature);

        std::ostringstream oss;
        oss << "cuda-cpu=" << diff_cuda_cpu
            << " shared-cpu=" << diff_shared_cpu
            << " shared-cuda=" << diff_shared_cuda;

        check(diff_cuda_cpu < 1e-10 && diff_shared_cpu < 1e-10 && diff_shared_cuda < 1e-10,
              std::string("Test E/F (FP64 Agreement - ") + c.label + ")", oss.str());
    }
}

void test_non_multiple_and_small_grids() {
    const std::vector<std::pair<int, int>> sizes = {
        {3, 3}, {5, 5}, {15, 15}, {17, 23}, {31, 33}, {65, 129}, {128, 128}
    };

    double worst_diff = 0.0;
    for (const auto& [nx, ny] : sizes) {
        for (auto bc : {thermal::BoundaryType::Dirichlet, thermal::BoundaryType::Neumann}) {
            auto cfg = make_cfg(nx, ny, 80);
            cfg.boundary_type = bc;
            cfg.hotspot_radius = std::max(1.0, std::min(nx, ny) * 0.2);

            const auto res_cpu = thermal::solve_heat_cpu(cfg);
            const auto res_cuda = thermal::solve_heat_cuda(cfg);
            const auto res_shared = thermal::solve_heat_cuda_shared(cfg);

            worst_diff = std::max(worst_diff, max_abs_diff(res_cuda.temperature, res_cpu.temperature));
            worst_diff = std::max(worst_diff, max_abs_diff(res_shared.temperature, res_cpu.temperature));
        }
    }

    check(worst_diff < 1e-10,
          "Test G (Grid Bounds): Small & non-multiple-of-16 grids agree across CPU/CUDA/Shared",
          "worst_diff=" + std::to_string(worst_diff));
}

void test_neumann_conservation_cuda() {
    auto cfg = make_cfg(64, 64, 400);
    cfg.boundary_type = thermal::BoundaryType::Neumann;
    cfg.heat_source = 0.0;

    std::vector<double> t0, q0;
    thermal::initialize_fields(cfg, t0, q0);
    const double sum0 = std::accumulate(t0.begin(), t0.end(), 0.0);

    const auto res_cuda = thermal::solve_heat_cuda(cfg);
    const auto res_shared = thermal::solve_heat_cuda_shared(cfg);
    const double sum_c = std::accumulate(res_cuda.temperature.begin(), res_cuda.temperature.end(), 0.0);
    const double sum_s = std::accumulate(res_shared.temperature.begin(), res_shared.temperature.end(), 0.0);

    const double rel_c = std::abs(sum_c - sum0) / sum0;
    const double rel_s = std::abs(sum_s - sum0) / sum0;
    check(rel_c < 1e-12 && rel_s < 1e-12,
          "Test I (CUDA & Shared): Neumann discrete thermal energy conservation",
          "rel_cuda=" + std::to_string(rel_c) + " rel_shared=" + std::to_string(rel_s));
}

void test_block_sizes_and_fp32() {
    auto cfg = make_cfg(100, 75, 150);
    const auto res_cpu = thermal::solve_heat_cpu(cfg);

    double max_block_diff = 0.0;
    for (const auto& [bx, by] : std::vector<std::pair<int, int>>{{8, 8}, {16, 16}, {32, 8}, {32, 16}}) {
        const auto res_blk = thermal::solve_heat_cuda_shared_blocksize(cfg, bx, by);
        max_block_diff = std::max(max_block_diff, max_abs_diff(res_blk.temperature, res_cpu.temperature));
    }
    check(max_block_diff < 1e-10,
          "Shared-memory block sizes (8x8, 16x16, 32x8, 32x16) match CPU FP64",
          "max_diff=" + std::to_string(max_block_diff));

    const auto res_fp32 = thermal::solve_heat_cuda_fp32(cfg);
    const auto res_shared_fp32 = thermal::solve_heat_cuda_shared_fp32(cfg);
    const double diff_fp32 = max_abs_diff(res_fp32.temperature, res_cpu.temperature);
    const double diff_sfp32 = max_abs_diff(res_shared_fp32.temperature, res_cpu.temperature);
    check(diff_fp32 < 1e-2 && diff_sfp32 < 1e-2,
          "FP32 extension kernels agree with FP64 CPU within single-precision tolerance",
          "diff_fp32=" + std::to_string(diff_fp32) + " diff_shared_fp32=" + std::to_string(diff_sfp32));
}

void test_temp_dependent_silicon_cuda() {
    // 1. CPU vs CUDA vs Shared FP64 agreement on Dirichlet & Neumann + non-multiple grids
    const std::vector<std::pair<int, int>> sizes = {{17, 23}, {65, 80}};
    double worst_diff = 0.0;
    for (const auto& [nx, ny] : sizes) {
        for (auto bc : {thermal::BoundaryType::Dirichlet, thermal::BoundaryType::Neumann}) {
            auto cfg = make_cfg(nx, ny, 150);
            cfg.boundary_type = bc;
            cfg.hotspot_temp = 500.0;
            cfg.heat_source = 1.5e9;
            cfg.temp_dependent_alpha = true;
            cfg.alpha_ref_temp = 300.0;
            cfg.alpha_temp_exponent = 1.3;

            const auto r_cpu = thermal::solve_heat_cpu(cfg);
            const auto r_cuda = thermal::solve_heat_cuda(cfg);
            const auto r_shared = thermal::solve_heat_cuda_shared(cfg);

            worst_diff = std::max(worst_diff, max_abs_diff(r_cuda.temperature, r_cpu.temperature));
            worst_diff = std::max(worst_diff, max_abs_diff(r_shared.temperature, r_cpu.temperature));
        }
    }
    check(worst_diff < 1e-10,
          "Nonlinear alpha(T) (CUDA & Shared): Matches CPU FP64 across Dirichlet/Neumann & non-multiple grids",
          "worst_diff=" + std::to_string(worst_diff));

    // 2. Neumann discrete energy conservation on GPU with alpha(T)
    {
        auto cfg = make_cfg(64, 64, 300);
        cfg.boundary_type = thermal::BoundaryType::Neumann;
        cfg.hotspot_temp = 500.0;
        cfg.heat_source = 0.0;
        cfg.temp_dependent_alpha = true;
        cfg.alpha_ref_temp = 300.0;
        cfg.alpha_temp_exponent = 1.3;

        std::vector<double> t0, q0;
        thermal::initialize_fields(cfg, t0, q0);
        const double sum0 = std::accumulate(t0.begin(), t0.end(), 0.0);

        const auto r_cuda = thermal::solve_heat_cuda(cfg);
        const auto r_shared = thermal::solve_heat_cuda_shared(cfg);
        const double sum_c = std::accumulate(r_cuda.temperature.begin(), r_cuda.temperature.end(), 0.0);
        const double sum_s = std::accumulate(r_shared.temperature.begin(), r_shared.temperature.end(), 0.0);
        const double rel_c = std::abs(sum_c - sum0) / sum0;
        const double rel_s = std::abs(sum_s - sum0) / sum0;

        check(rel_c < 1e-12 && rel_s < 1e-12,
              "Nonlinear alpha(T) (CUDA & Shared): Conserves Neumann discrete thermal energy",
              "rel_cuda=" + std::to_string(rel_c) + " rel_shared=" + std::to_string(rel_s));
    }

    // 3. FP32 nonlinear sanity check
    {
        auto cfg = make_cfg(64, 64, 150);
        cfg.hotspot_temp = 500.0;
        cfg.temp_dependent_alpha = true;
        cfg.alpha_ref_temp = 300.0;
        cfg.alpha_temp_exponent = 1.3;
        const auto r_cpu = thermal::solve_heat_cpu(cfg);
        const auto r_fp32 = thermal::solve_heat_cuda_fp32(cfg);
        const auto r_sfp32 = thermal::solve_heat_cuda_shared_fp32(cfg);
        const double d1 = max_abs_diff(r_fp32.temperature, r_cpu.temperature);
        const double d2 = max_abs_diff(r_sfp32.temperature, r_cpu.temperature);
        check(d1 < 5e-2 && d2 < 5e-2,
              "Nonlinear alpha(T) (FP32): Agrees with FP64 CPU within single-precision tolerance",
              "diff_fp32=" + std::to_string(d1) + " diff_shared_fp32=" + std::to_string(d2));
    }
}

} // namespace

int main() {
    std::cout << "=== CUDA GPU Environment ===\n";
    thermal::print_gpu_device_info();
    const auto gpu = thermal::query_gpu_device_info();
    if (!gpu.available) {
        std::cerr << "No CUDA GPU available; skipping CUDA test suite.\n";
        return 1;
    }

    std::cout << "\n=== Running CUDA & Shared-Memory Solver Tests ===\n";
    test_uniform_cuda();
    test_dirichlet_boundaries_cuda();
    test_cpu_cuda_shared_agreement();
    test_non_multiple_and_small_grids();
    test_neumann_conservation_cuda();
    test_block_sizes_and_fp32();
    test_temp_dependent_silicon_cuda();

    std::cout << "\nCUDA test suite summary: "
              << (g_failures == 0 ? "ALL PASSED" : "FAILURES DETECTED")
              << " (" << g_failures << " failures)\n";
    return (g_failures == 0) ? 0 : 1;
}
