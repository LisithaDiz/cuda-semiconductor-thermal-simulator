#include "heat_solver.h"
#include "simulation_config.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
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

thermal::SimulationConfig make_base_config(int nx = 64, int ny = 64, int steps = 200) {
    thermal::SimulationConfig cfg;
    cfg.solver = thermal::SolverType::CPU;
    cfg.nx = nx;
    cfg.ny = ny;
    cfg.steps = steps;
    cfg.dx = 1.0e-4;
    cfg.dy = 1.0e-4;
    cfg.dt = 2.0e-5; // rx = ry = 0.176, rx + ry = 0.352 <= 0.5
    cfg.alpha = 8.8e-5;
    cfg.rho = 2329.0;
    cfg.cp = 700.0;
    cfg.initial_temp = 300.0;
    cfg.hotspot_temp = 380.0;
    cfg.hotspot_radius = 8.0;
    cfg.heat_source = 0.0;
    cfg.boundary_type = thermal::BoundaryType::Dirichlet;
    thermal::sync_default_boundaries(cfg);
    cfg.stats_interval = 50;
    cfg.snapshot_interval = 0;
    return cfg;
}

void test_uniform_temperature() {
    auto cfg = make_base_config(48, 48, 200);
    cfg.hotspot_radius = 0.0;
    const auto res = thermal::solve_heat_cpu(cfg);

    double max_err = 0.0;
    for (double t : res.temperature) {
        max_err = std::max(max_err, std::abs(t - 300.0));
    }
    check(max_err < 1e-12, "Test A: Uniform temperature remains constant at 300 K",
          "max_err=" + std::to_string(max_err));
}

void test_dirichlet_boundaries() {
    auto cfg = make_base_config(40, 32, 200);
    cfg.bc_left = 310.0;
    cfg.bc_left_set = true;
    cfg.bc_right = 320.0;
    cfg.bc_right_set = true;
    cfg.bc_top = 330.0;
    cfg.bc_top_set = true;
    cfg.bc_bottom = 340.0;
    cfg.bc_bottom_set = true;

    const auto res = thermal::solve_heat_cpu(cfg);
    double max_bc_err = 0.0;
    for (int i = 1; i < cfg.nx - 1; ++i) {
        max_bc_err = std::max(max_bc_err,
                              std::abs(res.temperature[thermal::grid_index(i, 0, cfg.nx)] - 340.0));
        max_bc_err = std::max(max_bc_err,
                              std::abs(res.temperature[thermal::grid_index(i, cfg.ny - 1, cfg.nx)] - 330.0));
    }
    for (int j = 0; j < cfg.ny; ++j) {
        max_bc_err = std::max(max_bc_err,
                              std::abs(res.temperature[thermal::grid_index(0, j, cfg.nx)] - 310.0));
        max_bc_err = std::max(max_bc_err,
                              std::abs(res.temperature[thermal::grid_index(cfg.nx - 1, j, cfg.nx)] - 320.0));
    }
    check(max_bc_err < 1e-12, "Test B: Dirichlet fixed boundaries remain unchanged",
          "max_bc_err=" + std::to_string(max_bc_err));
}

void test_hotspot_diffusion() {
    auto cfg = make_base_config(64, 64, 300);
    cfg.hotspot_radius = 6.0;
    cfg.stats_interval = 100;
    const auto res = thermal::solve_heat_cpu(cfg);

    const double init_max = res.history.front().max_temp;
    const double final_max = res.history.back().max_temp;
    const double final_min = res.history.back().min_temp;

    // Check a point just outside the initial hotspot radius (r=8 cells from center) heated up
    const int cx = static_cast<int>(0.5 * (cfg.nx - 1));
    const int cy = static_cast<int>(0.5 * (cfg.ny - 1));
    const double neighbor_temp = res.temperature[thermal::grid_index(cx + 8, cy, cfg.nx)];

    bool ok = (init_max == 380.0) &&
              (final_max < init_max) &&
              (final_max > 300.0) &&
              (final_min >= 300.0 - 1e-12) &&
              (neighbor_temp > 300.05);
    std::ostringstream oss;
    oss << "init_max=" << init_max << " final_max=" << final_max
        << " neighbor=" << neighbor_temp;
    check(ok, "Test C: Hotspot diffuses outward and peak temperature decays", oss.str());
}

void test_stability_rejection() {
    auto cfg = make_base_config(32, 32, 10);
    cfg.dt = 5.0e-5; // rx = ry = 0.44 => rx + ry = 0.88 > 0.5 (unstable)

    std::string err;
    bool valid = thermal::validate_config(cfg, err);
    bool threw = false;
    try {
        (void)thermal::solve_heat_cpu(cfg);
    } catch (const std::invalid_argument&) {
        threw = true;
    }

    const bool has_helpful_msg = (err.find("rx + ry") != std::string::npos) &&
                                 (err.find("0.5") != std::string::npos);
    check(!valid && threw && has_helpful_msg,
          "Test D: Unstable time-step parameters are rejected with clear error", err);
}

void test_small_and_rectangular_grids() {
    const std::vector<std::pair<int, int>> sizes = {{3, 3}, {4, 5}, {17, 23}};
    bool all_ok = true;
    for (const auto& [nx, ny] : sizes) {
        auto cfg = make_base_config(nx, ny, 25);
        cfg.hotspot_radius = 1.0;
        const auto res = thermal::solve_heat_cpu(cfg);
        if (res.temperature.size() != static_cast<std::size_t>(nx * ny)) {
            all_ok = false;
        }
        for (double v : res.temperature) {
            if (!std::isfinite(v) || v < 299.9 || v > 380.1) {
                all_ok = false;
            }
        }
    }
    check(all_ok, "Test G (CPU): Small and non-square grid dimensions run safely");
}

void test_input_validation() {
    std::string err;
    bool all_ok = true;

    // 1. Invalid grid dimension
    {
        auto cfg = make_base_config(2, 10, 10);
        if (thermal::validate_config(cfg, err)) all_ok = false;
    }
    // 2. Negative step count
    {
        auto cfg = make_base_config(16, 16, -5);
        if (thermal::validate_config(cfg, err)) all_ok = false;
    }
    // 3. Invalid temperature (<= 0 K)
    {
        auto cfg = make_base_config(16, 16, 10);
        cfg.initial_temp = -10.0;
        thermal::sync_default_boundaries(cfg);
        if (thermal::validate_config(cfg, err)) all_ok = false;
    }
    // 4. Malformed CLI args
    {
        thermal::SimulationConfig cfg;
        bool h = false, d = false, b = false;
        const char* argv[] = {"thermal_sim", "--nx", "abc"};
        if (thermal::parse_cli_args(3, const_cast<char**>(argv), cfg, err, h, d, b)) {
            all_ok = false;
        }
    }
    // 5. Unknown CLI flag
    {
        thermal::SimulationConfig cfg;
        bool h = false, d = false, b = false;
        const char* argv[] = {"thermal_sim", "--not-a-flag"};
        if (thermal::parse_cli_args(2, const_cast<char**>(argv), cfg, err, h, d, b)) {
            all_ok = false;
        }
    }
    // 6. Missing config file
    {
        thermal::SimulationConfig cfg;
        if (thermal::load_config_json("nonexistent_config_12345.json", cfg, err)) {
            all_ok = false;
        }
    }

    check(all_ok, "Test H: Invalid inputs, temperatures, and malformed CLI/config rejected");
}

void test_neumann_energy_conservation() {
    auto cfg = make_base_config(48, 48, 400);
    cfg.boundary_type = thermal::BoundaryType::Neumann;
    cfg.hotspot_radius = 7.0;
    cfg.heat_source = 0.0;

    std::vector<double> t0, q0;
    thermal::initialize_fields(cfg, t0, q0);
    const double sum0 = std::accumulate(t0.begin(), t0.end(), 0.0);

    const auto res = thermal::solve_heat_cpu(cfg);
    const double sum1 = std::accumulate(res.temperature.begin(), res.temperature.end(), 0.0);
    const double rel_err = std::abs(sum1 - sum0) / sum0;

    check(rel_err < 1e-12, "Test I: Insulated (Neumann) domain conserves total thermal energy",
          "rel_err=" + std::to_string(rel_err));
}

void test_uniform_heat_source_analytical() {
    auto cfg = make_base_config(24, 24, 100);
    cfg.boundary_type = thermal::BoundaryType::Neumann;
    cfg.hotspot_radius = 0.0;
    cfg.heat_source = 5.0e9; // 5 GW/m^3 uniform generation

    const auto res = thermal::solve_heat_cpu(cfg);
    const double total_time = static_cast<double>(cfg.steps) * cfg.dt;
    const double expected_temp = cfg.initial_temp + (cfg.heat_source / (cfg.rho * cfg.cp)) * total_time;

    double max_err = 0.0;
    for (double t : res.temperature) {
        max_err = std::max(max_err, std::abs(t - expected_temp));
    }
    check(max_err < 1e-10, "Analytical Check: Uniform volumetric heat source matches exact solution",
          "expected=" + std::to_string(expected_temp) + " max_err=" + std::to_string(max_err));
}

void test_temp_dependent_silicon_cpu() {
    // 1. Zero-exponent equivalence: alpha(T) with gamma = 0 matches constant-alpha
    {
        auto cfg_const = make_base_config(48, 48, 150);
        cfg_const.hotspot_temp = 480.0;
        auto cfg_g0 = cfg_const;
        cfg_g0.temp_dependent_alpha = true;
        cfg_g0.alpha_temp_exponent = 0.0;

        const auto r_const = thermal::solve_heat_cpu(cfg_const);
        const auto r_g0 = thermal::solve_heat_cpu(cfg_g0);
        double max_diff = 0.0;
        for (std::size_t i = 0; i < r_const.temperature.size(); ++i) {
            max_diff = std::max(max_diff, std::abs(r_const.temperature[i] - r_g0.temperature[i]));
        }
        check(max_diff < 1e-12,
              "Nonlinear alpha(T): gamma=0 reduces exactly to constant-alpha model",
              "max_diff=" + std::to_string(max_diff));
    }

    // 2. Sharper hotspot check: lower k(T) at high T keeps hotspot peak strictly hotter
    {
        auto cfg_const = make_base_config(64, 64, 300);
        cfg_const.hotspot_temp = 500.0;
        cfg_const.hotspot_radius = 8.0;
        auto cfg_nl = cfg_const;
        cfg_nl.temp_dependent_alpha = true;
        cfg_nl.alpha_ref_temp = 300.0;
        cfg_nl.alpha_temp_exponent = 1.3;

        const auto r_const = thermal::solve_heat_cpu(cfg_const);
        const auto r_nl = thermal::solve_heat_cpu(cfg_nl);
        const double peak_const = *std::max_element(r_const.temperature.begin(), r_const.temperature.end());
        const double peak_nl = *std::max_element(r_nl.temperature.begin(), r_nl.temperature.end());

        std::ostringstream oss;
        oss << "peak_const=" << peak_const << " K, peak_alpha(T)=" << peak_nl << " K";
        check(peak_nl > peak_const + 5.0 && peak_nl < 500.0,
              "Nonlinear alpha(T): Decreasing silicon conductivity produces sharper/hotter hotspot",
              oss.str());
    }

    // 3. Conservative Neumann energy conservation with nonlinear alpha(T)
    {
        auto cfg = make_base_config(48, 48, 300);
        cfg.boundary_type = thermal::BoundaryType::Neumann;
        cfg.hotspot_temp = 500.0;
        cfg.temp_dependent_alpha = true;
        cfg.alpha_ref_temp = 300.0;
        cfg.alpha_temp_exponent = 1.3;

        std::vector<double> t0, q0;
        thermal::initialize_fields(cfg, t0, q0);
        const double sum0 = std::accumulate(t0.begin(), t0.end(), 0.0);

        const auto res = thermal::solve_heat_cpu(cfg);
        const double sum1 = std::accumulate(res.temperature.begin(), res.temperature.end(), 0.0);
        const double rel_err = std::abs(sum1 - sum0) / sum0;
        check(rel_err < 1e-12,
              "Nonlinear alpha(T): Conservative divergence stencil preserves Neumann thermal energy",
              "rel_err=" + std::to_string(rel_err));
    }

    // 4. Cold-temperature stability guard: T_min < T_ref increases alpha_max and tightens CFL
    {
        auto cfg = make_base_config(32, 32, 10);
        cfg.initial_temp = 200.0; // Below T_ref = 300 K => alpha(200 K) ~ 1.69x alpha_ref
        cfg.bc_left = cfg.bc_right = cfg.bc_top = cfg.bc_bottom = 200.0;
        cfg.dt = 2.0e-5; // Stable for constant alpha (rx+ry=0.352), unstable for alpha(200 K) (~0.596 > 0.5)
        cfg.temp_dependent_alpha = true;
        cfg.alpha_ref_temp = 300.0;
        cfg.alpha_temp_exponent = 1.3;

        std::string err;
        const bool ok_reject = !thermal::validate_config(cfg, err);
        check(ok_reject, "Nonlinear alpha(T): Cold-domain alpha_max CFL violation rejected", err);
    }
}

void test_openmp_cpu_agreement() {
    std::cout << "  (OpenMP max threads available: " << thermal::get_openmp_max_threads() << ")\n";
    double worst_diff = 0.0;

    for (auto bc : {thermal::BoundaryType::Dirichlet, thermal::BoundaryType::Neumann}) {
        for (bool temp_dep : {false, true}) {
            auto cfg = make_base_config(65, 53, 150);
            cfg.boundary_type = bc;
            cfg.hotspot_temp = 480.0;
            cfg.heat_source = 1.5e9;
            cfg.temp_dependent_alpha = temp_dep;

            const auto r_cpu = thermal::solve_heat_cpu(cfg);
            const auto r_omp = thermal::solve_heat_cpu_omp(cfg);

            for (std::size_t i = 0; i < r_cpu.temperature.size(); ++i) {
                worst_diff = std::max(worst_diff, std::abs(r_cpu.temperature[i] - r_omp.temperature[i]));
            }
        }
    }

    check(worst_diff < 1e-12,
          "OpenMP CPU (cpu-omp): Matches 1-thread CPU across Dirichlet/Neumann & constant/alpha(T)",
          "worst_diff=" + std::to_string(worst_diff));
}

} // namespace

int main() {
    std::cout << "=== Running CPU Reference Solver Tests ===\n";
    test_uniform_temperature();
    test_dirichlet_boundaries();
    test_hotspot_diffusion();
    test_stability_rejection();
    test_small_and_rectangular_grids();
    test_input_validation();
    test_neumann_energy_conservation();
    test_uniform_heat_source_analytical();
    test_temp_dependent_silicon_cpu();
    test_openmp_cpu_agreement();

    std::cout << "\nCPU test suite summary: "
              << (g_failures == 0 ? "ALL PASSED" : "FAILURES DETECTED")
              << " (" << g_failures << " failures)\n";
    return (g_failures == 0) ? 0 : 1;
}
