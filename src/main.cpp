#include "benchmark.h"
#include "heat_solver.h"
#include "simulation_config.h"

#include <exception>
#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    try {
        thermal::SimulationConfig cfg;
        std::string err_msg;
        bool show_help = false;
        bool show_device_info = false;
        bool run_benchmark = false;

        if (!thermal::parse_cli_args(
                argc, argv, cfg, err_msg, show_help, show_device_info, run_benchmark)) {
            std::cerr << "Argument error: " << err_msg << "\n";
            return 1;
        }

        if (show_help) {
            thermal::print_usage(argv[0]);
            return 0;
        }

        if (show_device_info) {
            thermal::print_gpu_device_info();
            return 0;
        }

        if (!thermal::validate_config(cfg, err_msg)) {
            std::cerr << "Configuration error: " << err_msg << "\n";
            return 1;
        }

        if (run_benchmark) {
            std::string bench_csv = cfg.output_file;
            if (bench_csv == "results/temperature.csv") {
                bench_csv = "results/benchmark_results.csv";
            }
            (void)thermal::run_benchmark_suite(cfg, bench_csv, 3);
            return 0;
        }

        const double rx = cfg.alpha * cfg.dt / (cfg.dx * cfg.dx);
        const double ry = cfg.alpha * cfg.dt / (cfg.dy * cfg.dy);

        std::cout << "Running 2D Semiconductor Heat Diffusion Simulation\n"
                  << "  Solver   : " << thermal::solver_to_string(cfg.solver)
                  << (cfg.solver == thermal::SolverType::CPU_OMP
                          ? (" (" + std::to_string(thermal::get_openmp_max_threads()) + " OpenMP threads)")
                          : "")
                  << "\n"
                  << "  Grid     : " << cfg.nx << " x " << cfg.ny << " ("
                  << (static_cast<std::size_t>(cfg.nx) * cfg.ny) << " cells)\n"
                  << "  Steps    : " << cfg.steps
                  << " (total time = " << std::scientific << std::setprecision(4)
                  << (static_cast<double>(cfg.steps) * cfg.dt) << " s)\n"
                  << "  Stability: rx=" << rx << ", ry=" << ry
                  << ", rx+ry=" << std::fixed << std::setprecision(4) << (rx + ry)
                  << " <= 0.5000 (OK)\n"
                  << "  Boundary : " << thermal::boundary_to_string(cfg.boundary_type) << "\n"
                  << "  Material : "
                  << (cfg.temp_dependent_alpha
                          ? ("nonlinear silicon alpha(T) = alpha * (T_ref/T)^" +
                             std::to_string(cfg.alpha_temp_exponent) +
                             " (T_ref=" + std::to_string(cfg.alpha_ref_temp) + " K)")
                          : "constant thermal diffusivity alpha")
                  << "\n";

        const thermal::SimulationResult result = thermal::run_simulation(cfg);

        thermal::export_temperature_csv(
            cfg.output_file,
            cfg,
            result.temperature,
            cfg.steps,
            static_cast<double>(cfg.steps) * cfg.dt,
            result.solver_name);

        if (!cfg.stats_file.empty() && !result.history.empty()) {
            thermal::export_stats_csv(cfg.stats_file, result.history);
        }

        const thermal::StepStats final_stats = thermal::compute_field_stats(
            result.temperature, cfg.steps, static_cast<double>(cfg.steps) * cfg.dt);

        if (!result.history.empty()) {
            std::cout << "\nTemperature History:\n";
            for (const auto& s : result.history) {
                std::cout << "  step " << std::setw(6) << s.step
                          << " (t=" << std::scientific << std::setprecision(3) << s.time_s << " s): "
                          << std::fixed << std::setprecision(3)
                          << "min=" << s.min_temp << " K, "
                          << "max=" << s.max_temp << " K, "
                          << "mean=" << s.mean_temp << " K\n";
            }
        }

        std::cout << "\nSummary (" << result.solver_name << "):\n"
                  << "  Final T_min / T_max / T_mean : "
                  << std::fixed << std::setprecision(4)
                  << final_stats.min_temp << " K / "
                  << final_stats.max_temp << " K / "
                  << final_stats.mean_temp << " K\n"
                  << "  Compute / Kernel time        : "
                  << std::setprecision(3) << result.compute_time_ms << " ms\n"
                  << "  End-to-end solver time       : "
                  << result.end_to_end_time_ms << " ms\n";
        if (result.h2d_time_ms > 0.0 || result.d2h_time_ms > 0.0) {
            std::cout << "  H2D / D2H transfer time      : "
                      << result.h2d_time_ms << " ms / " << result.d2h_time_ms << " ms\n";
        }
        std::cout << "  Saved temperature CSV        : " << cfg.output_file << "\n";
        if (!cfg.stats_file.empty()) {
            std::cout << "  Saved stats CSV              : " << cfg.stats_file << "\n";
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
