#include "heat_solver.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace thermal {

namespace {

void apply_circular_hotspot(int nx,
                            int ny,
                            const HotspotSpec& hs,
                            std::vector<double>& temperature,
                            std::vector<double>& heat_source) {
    if (hs.radius_cells <= 0.0) {
        return;
    }
    const double cx = hs.cx_frac * static_cast<double>(nx - 1);
    const double cy = hs.cy_frac * static_cast<double>(ny - 1);
    const double r2 = hs.radius_cells * hs.radius_cells;

    for (int j = 0; j < ny; ++j) {
        const double dy_cell = static_cast<double>(j) - cy;
        for (int i = 0; i < nx; ++i) {
            const double dx_cell = static_cast<double>(i) - cx;
            if (dx_cell * dx_cell + dy_cell * dy_cell <= r2) {
                const std::size_t idx = grid_index(i, j, nx);
                temperature[idx] = hs.temp_k;
                if (hs.heat_source_w_m3 != 0.0) {
                    heat_source[idx] = hs.heat_source_w_m3;
                }
            }
        }
    }
}

std::string make_snapshot_path(const std::string& dir, int step) {
    std::ostringstream oss;
    oss << dir << "/step_" << std::setw(6) << std::setfill('0') << step << ".csv";
    return oss.str();
}

inline double eval_alpha_cpu(double temp_k, double alpha_ref, double t_ref, double gamma) {
    const double t_safe = (temp_k > 1.0) ? temp_k : 1.0;
    return alpha_ref * std::pow(t_ref / t_safe, gamma);
}

} // namespace

void enforce_dirichlet_boundaries(const SimulationConfig& cfg,
                                  std::vector<double>& temperature) {
    const int nx = cfg.nx;
    const int ny = cfg.ny;
    for (int i = 0; i < nx; ++i) {
        temperature[grid_index(i, 0, nx)] = cfg.bc_bottom;
        temperature[grid_index(i, ny - 1, nx)] = cfg.bc_top;
    }
    for (int j = 0; j < ny; ++j) {
        temperature[grid_index(0, j, nx)] = cfg.bc_left;
        temperature[grid_index(nx - 1, j, nx)] = cfg.bc_right;
    }
}

void initialize_fields(const SimulationConfig& cfg,
                       std::vector<double>& temperature,
                       std::vector<double>& heat_source) {
    const std::size_t total = static_cast<std::size_t>(cfg.nx) * static_cast<std::size_t>(cfg.ny);
    temperature.assign(total, cfg.initial_temp);
    heat_source.assign(total, 0.0);

    if (cfg.hotspot_radius > 0.0) {
        HotspotSpec primary;
        primary.cx_frac = cfg.hotspot_cx_frac;
        primary.cy_frac = cfg.hotspot_cy_frac;
        primary.radius_cells = cfg.hotspot_radius;
        primary.temp_k = cfg.hotspot_temp;
        primary.heat_source_w_m3 = cfg.heat_source;
        apply_circular_hotspot(cfg.nx, cfg.ny, primary, temperature, heat_source);
    } else if (cfg.heat_source != 0.0) {
        // Uniform volumetric heating across the domain when hotspot_radius == 0
        std::fill(heat_source.begin(), heat_source.end(), cfg.heat_source);
    }

    for (const auto& extra : cfg.extra_hotspots) {
        apply_circular_hotspot(cfg.nx, cfg.ny, extra, temperature, heat_source);
    }

    if (cfg.boundary_type == BoundaryType::Dirichlet) {
        enforce_dirichlet_boundaries(cfg, temperature);
    }
}

StepStats compute_field_stats(const std::vector<double>& temperature,
                              int step,
                              double time_s) {
    StepStats stats;
    stats.step = step;
    stats.time_s = time_s;
    if (temperature.empty()) {
        return stats;
    }

    double min_val = std::numeric_limits<double>::infinity();
    double max_val = -std::numeric_limits<double>::infinity();
    double sum = 0.0;
    for (double v : temperature) {
        if (v < min_val) min_val = v;
        if (v > max_val) max_val = v;
        sum += v;
    }
    stats.min_temp = min_val;
    stats.max_temp = max_val;
    stats.mean_temp = sum / static_cast<double>(temperature.size());
    return stats;
}

void export_temperature_csv(const std::string& filepath,
                            const SimulationConfig& cfg,
                            const std::vector<double>& temperature,
                            int step,
                            double time_s,
                            const std::string& solver_name) {
    const std::filesystem::path p(filepath);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }

    std::ofstream ofs(filepath);
    if (!ofs.is_open()) {
        throw std::runtime_error("Failed to open output CSV file for writing: " + filepath);
    }

    ofs << "# CUDA Semiconductor Thermal Simulator Temperature Snapshot\n"
        << "# solver: " << solver_name << "\n"
        << "# nx: " << cfg.nx << "\n"
        << "# ny: " << cfg.ny << "\n"
        << std::scientific << std::setprecision(6)
        << "# dx_m: " << cfg.dx << "\n"
        << "# dy_m: " << cfg.dy << "\n"
        << "# dt_s: " << cfg.dt << "\n"
        << "# alpha_m2_s: " << cfg.alpha << "\n"
        << "# temp_dependent_alpha: " << (cfg.temp_dependent_alpha ? "true" : "false") << "\n"
        << "# alpha_ref_temp_K: " << std::fixed << std::setprecision(4) << cfg.alpha_ref_temp << "\n"
        << "# alpha_exponent: " << std::fixed << std::setprecision(4) << cfg.alpha_temp_exponent << "\n"
        << std::scientific << std::setprecision(6)
        << "# step: " << step << "\n"
        << "# time_s: " << time_s << "\n"
        << "# boundary: " << boundary_to_string(cfg.boundary_type) << "\n"
        << "# unit: K\n";

    ofs << std::fixed << std::setprecision(10);
    for (int j = 0; j < cfg.ny; ++j) {
        for (int i = 0; i < cfg.nx; ++i) {
            if (i > 0) ofs << ',';
            ofs << temperature[grid_index(i, j, cfg.nx)];
        }
        ofs << '\n';
    }
    if (!ofs.good()) {
        throw std::runtime_error("Write error while saving CSV file: " + filepath);
    }
}

void export_stats_csv(const std::string& filepath,
                      const std::vector<StepStats>& history) {
    const std::filesystem::path p(filepath);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }

    std::ofstream ofs(filepath);
    if (!ofs.is_open()) {
        throw std::runtime_error("Failed to open stats CSV file for writing: " + filepath);
    }

    ofs << "step,time_s,min_temp_K,max_temp_K,mean_temp_K\n";
    ofs << std::setprecision(10);
    for (const auto& s : history) {
        ofs << s.step << ','
            << std::scientific << s.time_s << ','
            << std::fixed << s.min_temp << ','
            << s.max_temp << ','
            << s.mean_temp << '\n';
    }
}

SimulationResult solve_heat_cpu(const SimulationConfig& cfg) {
    std::string err;
    if (!validate_config(cfg, err)) {
        throw std::invalid_argument(err);
    }

    const auto e2e_start = std::chrono::steady_clock::now();

    const int nx = cfg.nx;
    const int ny = cfg.ny;
    const std::size_t total = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);

    // Pre-allocate ping-pong buffers and heat source before entering time loop
    std::vector<double> t_curr(total);
    std::vector<double> t_next(total);
    std::vector<double> heat_source(total);
    initialize_fields(cfg, t_curr, heat_source);
    t_next = t_curr; // Preserve identical Dirichlet boundaries in both buffers

    bool has_heat_source = false;
    for (double q : heat_source) {
        if (q != 0.0) {
            has_heat_source = true;
            break;
        }
    }

    const double rx = cfg.alpha * cfg.dt / (cfg.dx * cfg.dx);
    const double ry = cfg.alpha * cfg.dt / (cfg.dy * cfg.dy);
    const double dt_over_dx2 = cfg.dt / (cfg.dx * cfg.dx);
    const double dt_over_dy2 = cfg.dt / (cfg.dy * cfg.dy);
    const double dt_over_rho_cp = cfg.dt / (cfg.rho * cfg.cp);
    const bool temp_dep = cfg.temp_dependent_alpha;
    const double alpha_ref = cfg.alpha;
    const double t_ref = cfg.alpha_ref_temp;
    const double gamma = cfg.alpha_temp_exponent;

    auto compute_cell = [&](double center, double left, double right, double down, double up,
                            std::size_t c) -> double {
        double val = 0.0;
        if (!temp_dep) {
            val = center
                + rx * (right - 2.0 * center + left)
                + ry * (up - 2.0 * center + down);
        } else {
            // Conservative finite-volume divergence form: div(alpha(T) * grad(T))
            const double a_c = eval_alpha_cpu(center, alpha_ref, t_ref, gamma);
            const double a_e = 0.5 * (a_c + eval_alpha_cpu(right, alpha_ref, t_ref, gamma));
            const double a_w = 0.5 * (a_c + eval_alpha_cpu(left, alpha_ref, t_ref, gamma));
            const double a_n = 0.5 * (a_c + eval_alpha_cpu(up, alpha_ref, t_ref, gamma));
            const double a_s = 0.5 * (a_c + eval_alpha_cpu(down, alpha_ref, t_ref, gamma));
            val = center
                + dt_over_dx2 * (a_e * (right - center) - a_w * (center - left))
                + dt_over_dy2 * (a_n * (up - center) - a_s * (center - down));
        }
        if (has_heat_source) {
            val += dt_over_rho_cp * heat_source[c];
        }
        return val;
    };

    SimulationResult result;
    result.solver_name = "cpu";

    if (cfg.stats_interval > 0) {
        result.history.push_back(compute_field_stats(t_curr, 0, 0.0));
    }
    if (cfg.snapshot_interval > 0) {
        export_temperature_csv(make_snapshot_path(cfg.snapshot_dir, 0),
                               cfg, t_curr, 0, 0.0, result.solver_name);
    }

    const auto compute_start = std::chrono::steady_clock::now();

    for (int step = 1; step <= cfg.steps; ++step) {
        const double* __restrict__ src = t_curr.data();
        double* __restrict__ dst = t_next.data();

        if (cfg.boundary_type == BoundaryType::Dirichlet && !temp_dep && !has_heat_source) {
            for (int j = 1; j < ny - 1; ++j) {
                const std::size_t row = static_cast<std::size_t>(j) * static_cast<std::size_t>(nx);
                for (int i = 1; i < nx - 1; ++i) {
                    const std::size_t c = row + static_cast<std::size_t>(i);
                    const double center = src[c];
                    dst[c] = center
                           + rx * (src[c + 1] - 2.0 * center + src[c - 1])
                           + ry * (src[c + static_cast<std::size_t>(nx)] - 2.0 * center +
                                   src[c - static_cast<std::size_t>(nx)]);
                }
            }
        } else if (cfg.boundary_type == BoundaryType::Dirichlet) {
            for (int j = 1; j < ny - 1; ++j) {
                const std::size_t row = static_cast<std::size_t>(j) * static_cast<std::size_t>(nx);
                for (int i = 1; i < nx - 1; ++i) {
                    const std::size_t c = row + static_cast<std::size_t>(i);
                    const double center = src[c];
                    const double left = src[c - 1];
                    const double right = src[c + 1];
                    const double down = src[c - static_cast<std::size_t>(nx)];
                    const double up = src[c + static_cast<std::size_t>(nx)];

                    dst[c] = compute_cell(center, left, right, down, up, c);
                }
            }
        } else {
            // Neumann (insulated zero-flux): clamp neighbor indices at domain edges
            for (int j = 0; j < ny; ++j) {
                const int j_down = (j > 0) ? (j - 1) : 0;
                const int j_up = (j + 1 < ny) ? (j + 1) : (ny - 1);
                for (int i = 0; i < nx; ++i) {
                    const int i_left = (i > 0) ? (i - 1) : 0;
                    const int i_right = (i + 1 < nx) ? (i + 1) : (nx - 1);

                    const std::size_t c = grid_index(i, j, nx);
                    const double center = src[c];
                    const double left = src[grid_index(i_left, j, nx)];
                    const double right = src[grid_index(i_right, j, nx)];
                    const double down = src[grid_index(i, j_down, nx)];
                    const double up = src[grid_index(i, j_up, nx)];

                    dst[c] = compute_cell(center, left, right, down, up, c);
                }
            }
        }

        t_curr.swap(t_next);

        if (cfg.stats_interval > 0 && (step % cfg.stats_interval == 0 || step == cfg.steps)) {
            result.history.push_back(
                compute_field_stats(t_curr, step, static_cast<double>(step) * cfg.dt));
        }
        if (cfg.snapshot_interval > 0 && (step % cfg.snapshot_interval == 0 || step == cfg.steps)) {
            export_temperature_csv(make_snapshot_path(cfg.snapshot_dir, step),
                                   cfg, t_curr, step, static_cast<double>(step) * cfg.dt,
                                   result.solver_name);
        }
    }

    const auto compute_end = std::chrono::steady_clock::now();
    const auto e2e_end = std::chrono::steady_clock::now();

    result.compute_time_ms =
        std::chrono::duration<double, std::milli>(compute_end - compute_start).count();
    result.end_to_end_time_ms =
        std::chrono::duration<double, std::milli>(e2e_end - e2e_start).count();
    result.temperature = std::move(t_curr);
    return result;
}

int get_openmp_max_threads() {
#ifdef _OPENMP
    const int max_t = omp_get_max_threads();
    // Respect explicit OMP_NUM_THREADS whenever the user sets it.
    if (std::getenv("OMP_NUM_THREADS") != nullptr) {
        return max_t;
    }
    // For memory-bandwidth-bound 2D stencils, 1 thread per physical core avoids
    // SMT L1/L2 cache thrashing. Parse Linux cpulist format (e.g. "0-1" or "0,6").
    std::ifstream sib("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list");
    if (sib.is_open()) {
        std::string line;
        if (std::getline(sib, line) && !line.empty()) {
            int smt_ways = 0;
            std::stringstream ss(line);
            std::string token;
            while (std::getline(ss, token, ',')) {
                const auto dash = token.find('-');
                if (dash != std::string::npos) {
                    const int lo = std::atoi(token.substr(0, dash).c_str());
                    const int hi = std::atoi(token.substr(dash + 1).c_str());
                    smt_ways += std::max(1, hi - lo + 1);
                } else if (!token.empty()) {
                    ++smt_ways;
                }
            }
            if (smt_ways > 1 && max_t >= smt_ways) {
                return max_t / smt_ways;
            }
        }
    }
    return max_t;
#else
    return 1;
#endif
}

SimulationResult solve_heat_cpu_omp(const SimulationConfig& cfg) {
    std::string err;
    if (!validate_config(cfg, err)) {
        throw std::invalid_argument(err);
    }

    const auto e2e_start = std::chrono::steady_clock::now();

    const int nx = cfg.nx;
    const int ny = cfg.ny;
    const std::size_t total = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);

    std::vector<double> t_curr(total);
    std::vector<double> t_next(total);
    std::vector<double> heat_source(total);
    initialize_fields(cfg, t_curr, heat_source);
    t_next = t_curr;

    bool has_heat_source = false;
    for (double q : heat_source) {
        if (q != 0.0) {
            has_heat_source = true;
            break;
        }
    }

    const double rx = cfg.alpha * cfg.dt / (cfg.dx * cfg.dx);
    const double ry = cfg.alpha * cfg.dt / (cfg.dy * cfg.dy);
    const double dt_over_dx2 = cfg.dt / (cfg.dx * cfg.dx);
    const double dt_over_dy2 = cfg.dt / (cfg.dy * cfg.dy);
    const double dt_over_rho_cp = cfg.dt / (cfg.rho * cfg.cp);
    const bool temp_dep = cfg.temp_dependent_alpha;
    const double alpha_ref = cfg.alpha;
    const double t_ref = cfg.alpha_ref_temp;
    const double gamma = cfg.alpha_temp_exponent;

    auto compute_cell = [&](double center, double left, double right, double down, double up,
                            std::size_t c) -> double {
        double val = 0.0;
        if (!temp_dep) {
            val = center
                + rx * (right - 2.0 * center + left)
                + ry * (up - 2.0 * center + down);
        } else {
            const double a_c = eval_alpha_cpu(center, alpha_ref, t_ref, gamma);
            const double a_e = 0.5 * (a_c + eval_alpha_cpu(right, alpha_ref, t_ref, gamma));
            const double a_w = 0.5 * (a_c + eval_alpha_cpu(left, alpha_ref, t_ref, gamma));
            const double a_n = 0.5 * (a_c + eval_alpha_cpu(up, alpha_ref, t_ref, gamma));
            const double a_s = 0.5 * (a_c + eval_alpha_cpu(down, alpha_ref, t_ref, gamma));
            val = center
                + dt_over_dx2 * (a_e * (right - center) - a_w * (center - left))
                + dt_over_dy2 * (a_n * (up - center) - a_s * (center - down));
        }
        if (has_heat_source) {
            val += dt_over_rho_cp * heat_source[c];
        }
        return val;
    };

    SimulationResult result;
    result.solver_name = "cpu-omp";

    if (cfg.stats_interval > 0) {
        result.history.push_back(compute_field_stats(t_curr, 0, 0.0));
    }
    if (cfg.snapshot_interval > 0) {
        export_temperature_csv(make_snapshot_path(cfg.snapshot_dir, 0),
                               cfg, t_curr, 0, 0.0, result.solver_name);
    }

    const auto compute_start = std::chrono::steady_clock::now();

    const int num_threads = get_openmp_max_threads();

    // Keep one persistent OpenMP parallel region across all steps to avoid
    // repeated thread fork/join overhead and preserve per-thread cache locality.
#ifdef _OPENMP
#pragma omp parallel num_threads(num_threads)
#endif
    {
        for (int step = 1; step <= cfg.steps; ++step) {
            const double* __restrict__ src = t_curr.data();
            double* __restrict__ dst = t_next.data();

            if (cfg.boundary_type == BoundaryType::Dirichlet && !temp_dep && !has_heat_source) {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (int j = 1; j < ny - 1; ++j) {
                    const std::size_t row = static_cast<std::size_t>(j) * static_cast<std::size_t>(nx);
                    for (int i = 1; i < nx - 1; ++i) {
                        const std::size_t c = row + static_cast<std::size_t>(i);
                        const double center = src[c];
                        dst[c] = center
                               + rx * (src[c + 1] - 2.0 * center + src[c - 1])
                               + ry * (src[c + static_cast<std::size_t>(nx)] - 2.0 * center +
                                       src[c - static_cast<std::size_t>(nx)]);
                    }
                }
            } else if (cfg.boundary_type == BoundaryType::Dirichlet) {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (int j = 1; j < ny - 1; ++j) {
                    const std::size_t row = static_cast<std::size_t>(j) * static_cast<std::size_t>(nx);
                    for (int i = 1; i < nx - 1; ++i) {
                        const std::size_t c = row + static_cast<std::size_t>(i);
                        const double center = src[c];
                        const double left = src[c - 1];
                        const double right = src[c + 1];
                        const double down = src[c - static_cast<std::size_t>(nx)];
                        const double up = src[c + static_cast<std::size_t>(nx)];
                        dst[c] = compute_cell(center, left, right, down, up, c);
                    }
                }
            } else {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (int j = 0; j < ny; ++j) {
                    const int j_down = (j > 0) ? (j - 1) : 0;
                    const int j_up = (j + 1 < ny) ? (j + 1) : (ny - 1);
                    for (int i = 0; i < nx; ++i) {
                        const int i_left = (i > 0) ? (i - 1) : 0;
                        const int i_right = (i + 1 < nx) ? (i + 1) : (nx - 1);
                        const std::size_t c = grid_index(i, j, nx);
                        const double center = src[c];
                        const double left = src[grid_index(i_left, j, nx)];
                        const double right = src[grid_index(i_right, j, nx)];
                        const double down = src[grid_index(i, j_down, nx)];
                        const double up = src[grid_index(i, j_up, nx)];
                        dst[c] = compute_cell(center, left, right, down, up, c);
                    }
                }
            }

#ifdef _OPENMP
#pragma omp single
#endif
            {
                t_curr.swap(t_next);
                if (cfg.stats_interval > 0 && (step % cfg.stats_interval == 0 || step == cfg.steps)) {
                    result.history.push_back(
                        compute_field_stats(t_curr, step, static_cast<double>(step) * cfg.dt));
                }
                if (cfg.snapshot_interval > 0 && (step % cfg.snapshot_interval == 0 || step == cfg.steps)) {
                    export_temperature_csv(make_snapshot_path(cfg.snapshot_dir, step),
                                           cfg, t_curr, step, static_cast<double>(step) * cfg.dt,
                                           result.solver_name);
                }
            }
        }
    }

    const auto compute_end = std::chrono::steady_clock::now();
    const auto e2e_end = std::chrono::steady_clock::now();

    result.compute_time_ms =
        std::chrono::duration<double, std::milli>(compute_end - compute_start).count();
    result.end_to_end_time_ms =
        std::chrono::duration<double, std::milli>(e2e_end - e2e_start).count();
    result.temperature = std::move(t_curr);
    return result;
}

} // namespace thermal
