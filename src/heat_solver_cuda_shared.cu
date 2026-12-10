#include "cuda_utils.cuh"
#include "heat_solver.h"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace thermal {

namespace {

__device__ __forceinline__ int clamp_coord(int val, int lo, int hi) {
    return (val < lo) ? lo : ((val > hi) ? hi : val);
}

std::string make_snapshot_path(const std::string& dir, int step) {
    std::ostringstream oss;
    oss << dir << "/step_" << std::setw(6) << std::setfill('0') << step << ".csv";
    return oss.str();
}

template <typename Real>
__device__ __forceinline__ Real eval_alpha_shared_device(Real temp_k,
                                                         Real alpha_ref,
                                                         Real t_ref,
                                                         Real gamma) {
    const Real t_safe = (temp_k > static_cast<Real>(1.0)) ? temp_k : static_cast<Real>(1.0);
    const Real ratio = t_ref / t_safe;
    if constexpr (std::is_same_v<Real, float>) {
        return alpha_ref * powf(ratio, gamma);
    } else {
        return alpha_ref * pow(ratio, gamma);
    }
}

template <typename Real, int BLOCK_X, int BLOCK_Y, bool TempDependent>
__global__ void heat_step_shared_kernel(const Real* __restrict__ t_curr,
                                        Real* __restrict__ t_next,
                                        const Real* __restrict__ heat_source,
                                        int nx,
                                        int ny,
                                        Real rx,
                                        Real ry,
                                        Real dt_over_dx2,
                                        Real dt_over_dy2,
                                        Real alpha_ref,
                                        Real t_ref,
                                        Real gamma,
                                        Real dt_over_rho_cp,
                                        bool is_dirichlet,
                                        bool has_heat_source) {
    // 2D shared-memory tile padded with a 1-cell halo on all four sides
    __shared__ Real tile[BLOCK_Y + 2][BLOCK_X + 2];
    // For nonlinear alpha(T), cache alpha(T) in shared memory so each cell computes
    // pow() once instead of 5 times per stencil evaluation.
    __shared__ Real alpha_tile[TempDependent ? (BLOCK_Y + 2) : 1][TempDependent ? (BLOCK_X + 2) : 1];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int gx = static_cast<int>(blockIdx.x) * BLOCK_X + tx;
    const int gy = static_cast<int>(blockIdx.y) * BLOCK_Y + ty;

    const int sx = tx + 1;
    const int sy = ty + 1;

    // Clamped global coordinates prevent out-of-bounds loads on partial edge blocks
    // and naturally implement zero-flux Neumann neighbor clamping on domain borders.
    const int cgx = clamp_coord(gx, 0, nx - 1);
    const int cgy = clamp_coord(gy, 0, ny - 1);

    // Every thread unconditionally loads its center cell before barrier synchronization
    const Real c_val = t_curr[static_cast<std::size_t>(cgy) * static_cast<std::size_t>(nx) +
                              static_cast<std::size_t>(cgx)];
    tile[sy][sx] = c_val;
    if constexpr (TempDependent) {
        alpha_tile[sy][sx] = eval_alpha_shared_device(c_val, alpha_ref, t_ref, gamma);
    }

    // Edge threads load the 1-cell halo surrounding the block tile
    if (tx == 0) {
        const int hx = clamp_coord(gx - 1, 0, nx - 1);
        const Real h_val = t_curr[static_cast<std::size_t>(cgy) * static_cast<std::size_t>(nx) +
                                  static_cast<std::size_t>(hx)];
        tile[sy][0] = h_val;
        if constexpr (TempDependent) {
            alpha_tile[sy][0] = eval_alpha_shared_device(h_val, alpha_ref, t_ref, gamma);
        }
    }
    if (tx == BLOCK_X - 1) {
        const int hx = clamp_coord(gx + 1, 0, nx - 1);
        const Real h_val = t_curr[static_cast<std::size_t>(cgy) * static_cast<std::size_t>(nx) +
                                  static_cast<std::size_t>(hx)];
        tile[sy][BLOCK_X + 1] = h_val;
        if constexpr (TempDependent) {
            alpha_tile[sy][BLOCK_X + 1] = eval_alpha_shared_device(h_val, alpha_ref, t_ref, gamma);
        }
    }
    if (ty == 0) {
        const int hy = clamp_coord(gy - 1, 0, ny - 1);
        const Real h_val = t_curr[static_cast<std::size_t>(hy) * static_cast<std::size_t>(nx) +
                                  static_cast<std::size_t>(cgx)];
        tile[0][sx] = h_val;
        if constexpr (TempDependent) {
            alpha_tile[0][sx] = eval_alpha_shared_device(h_val, alpha_ref, t_ref, gamma);
        }
    }
    if (ty == BLOCK_Y - 1) {
        const int hy = clamp_coord(gy + 1, 0, ny - 1);
        const Real h_val = t_curr[static_cast<std::size_t>(hy) * static_cast<std::size_t>(nx) +
                                  static_cast<std::size_t>(cgx)];
        tile[BLOCK_Y + 1][sx] = h_val;
        if constexpr (TempDependent) {
            alpha_tile[BLOCK_Y + 1][sx] = eval_alpha_shared_device(h_val, alpha_ref, t_ref, gamma);
        }
    }

    // All threads in the block must reach this barrier before reading neighbor cells
    __syncthreads();

    if (gx >= nx || gy >= ny) {
        return;
    }
    if (is_dirichlet && (gx == 0 || gx == nx - 1 || gy == 0 || gy == ny - 1)) {
        return;
    }

    const Real center = tile[sy][sx];
    const Real left   = tile[sy][sx - 1];
    const Real right  = tile[sy][sx + 1];
    const Real down   = tile[sy - 1][sx];
    const Real up     = tile[sy + 1][sx];

    const std::size_t out_idx = static_cast<std::size_t>(gy) * static_cast<std::size_t>(nx) +
                                static_cast<std::size_t>(gx);
    Real val;
    if constexpr (!TempDependent) {
        val = center
            + rx * (right - static_cast<Real>(2.0) * center + left)
            + ry * (up - static_cast<Real>(2.0) * center + down);
    } else {
        // Conservative divergence form reusing precomputed shared-memory alpha_tile
        const Real a_c = alpha_tile[sy][sx];
        const Real a_e = static_cast<Real>(0.5) * (a_c + alpha_tile[sy][sx + 1]);
        const Real a_w = static_cast<Real>(0.5) * (a_c + alpha_tile[sy][sx - 1]);
        const Real a_n = static_cast<Real>(0.5) * (a_c + alpha_tile[sy + 1][sx]);
        const Real a_s = static_cast<Real>(0.5) * (a_c + alpha_tile[sy - 1][sx]);
        val = center
            + dt_over_dx2 * (a_e * (right - center) - a_w * (center - left))
            + dt_over_dy2 * (a_n * (up - center) - a_s * (center - down));
    }
    if (has_heat_source) {
        val += dt_over_rho_cp * heat_source[out_idx];
    }
    t_next[out_idx] = val;
}

template <typename Real, int BLOCK_X, int BLOCK_Y>
SimulationResult solve_heat_cuda_shared_impl(const SimulationConfig& cfg,
                                             const std::string& solver_name) {
    std::string err;
    if (!validate_config(cfg, err)) {
        throw std::invalid_argument(err);
    }

    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count <= 0) {
        throw std::runtime_error("No CUDA-capable GPU detected");
    }
    CUDA_CHECK(cudaSetDevice(0));

    const auto e2e_start = std::chrono::steady_clock::now();

    const int nx = cfg.nx;
    const int ny = cfg.ny;
    const std::size_t total = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);

    std::vector<double> h_init_double;
    std::vector<double> h_q_double;
    initialize_fields(cfg, h_init_double, h_q_double);

    bool has_heat_source = false;
    for (double q : h_q_double) {
        if (q != 0.0) {
            has_heat_source = true;
            break;
        }
    }

    std::vector<Real> h_buf(total);
    std::vector<Real> h_q;
    for (std::size_t idx = 0; idx < total; ++idx) {
        h_buf[idx] = static_cast<Real>(h_init_double[idx]);
    }
    if (has_heat_source) {
        h_q.resize(total);
        for (std::size_t idx = 0; idx < total; ++idx) {
            h_q[idx] = static_cast<Real>(h_q_double[idx]);
        }
    }

    DeviceBuffer<Real> d_curr(total);
    DeviceBuffer<Real> d_next(total);
    DeviceBuffer<Real> d_q(has_heat_source ? total : 0);

    CudaEvent h2d_start;
    CudaEvent h2d_stop;
    h2d_start.record();
    d_curr.copy_from_host(h_buf.data(), total);
    CUDA_CHECK(cudaMemcpy(d_next.data(), d_curr.data(), d_curr.bytes(), cudaMemcpyDeviceToDevice));
    if (has_heat_source) {
        d_q.copy_from_host(h_q.data(), total);
    }
    h2d_stop.record();
    h2d_stop.synchronize();

    SimulationResult result;
    result.solver_name = solver_name;
    result.h2d_time_ms = static_cast<double>(h2d_stop.elapsed_ms_since(h2d_start));

    if (cfg.stats_interval > 0) {
        result.history.push_back(compute_field_stats(h_init_double, 0, 0.0));
    }
    if (cfg.snapshot_interval > 0) {
        export_temperature_csv(make_snapshot_path(cfg.snapshot_dir, 0),
                               cfg, h_init_double, 0, 0.0, result.solver_name);
    }

    const Real rx = static_cast<Real>(cfg.alpha * cfg.dt / (cfg.dx * cfg.dx));
    const Real ry = static_cast<Real>(cfg.alpha * cfg.dt / (cfg.dy * cfg.dy));
    const Real dt_over_dx2 = static_cast<Real>(cfg.dt / (cfg.dx * cfg.dx));
    const Real dt_over_dy2 = static_cast<Real>(cfg.dt / (cfg.dy * cfg.dy));
    const Real alpha_ref = static_cast<Real>(cfg.alpha);
    const Real t_ref = static_cast<Real>(cfg.alpha_ref_temp);
    const Real gamma = static_cast<Real>(cfg.alpha_temp_exponent);
    const Real dt_over_rho_cp = static_cast<Real>(cfg.dt / (cfg.rho * cfg.cp));
    const bool is_dirichlet = (cfg.boundary_type == BoundaryType::Dirichlet);
    const bool temp_dep = cfg.temp_dependent_alpha;

    const dim3 block_dim(BLOCK_X, BLOCK_Y);
    const dim3 grid_dim(static_cast<unsigned int>((nx + BLOCK_X - 1) / BLOCK_X),
                        static_cast<unsigned int>((ny + BLOCK_Y - 1) / BLOCK_Y));

    double kernel_time_ms = 0.0;
    double extra_d2h_ms = 0.0;
    const bool need_mid_transfers = (cfg.stats_interval > 0 || cfg.snapshot_interval > 0);
    std::vector<double> h_diag;
    if (need_mid_transfers) {
        h_diag.resize(total);
    }

    CudaEvent kern_start;
    CudaEvent kern_stop;
    if (!need_mid_transfers && cfg.steps > 0) {
        kern_start.record();
    }

    for (int step = 1; step <= cfg.steps; ++step) {
        if (need_mid_transfers) {
            kern_start.record();
        }

        if (!temp_dep) {
            heat_step_shared_kernel<Real, BLOCK_X, BLOCK_Y, false><<<grid_dim, block_dim>>>(
                d_curr.data(),
                d_next.data(),
                has_heat_source ? d_q.data() : nullptr,
                nx,
                ny,
                rx,
                ry,
                dt_over_dx2,
                dt_over_dy2,
                alpha_ref,
                t_ref,
                gamma,
                dt_over_rho_cp,
                is_dirichlet,
                has_heat_source);
        } else {
            heat_step_shared_kernel<Real, BLOCK_X, BLOCK_Y, true><<<grid_dim, block_dim>>>(
                d_curr.data(),
                d_next.data(),
                has_heat_source ? d_q.data() : nullptr,
                nx,
                ny,
                rx,
                ry,
                dt_over_dx2,
                dt_over_dy2,
                alpha_ref,
                t_ref,
                gamma,
                dt_over_rho_cp,
                is_dirichlet,
                has_heat_source);
        }
        CUDA_CHECK_LAST_ERROR();

        if (need_mid_transfers) {
            kern_stop.record();
            kern_stop.synchronize();
            kernel_time_ms += static_cast<double>(kern_stop.elapsed_ms_since(kern_start));
        }

        d_curr.swap(d_next);

        const bool want_stats =
            (cfg.stats_interval > 0) && (step % cfg.stats_interval == 0 || step == cfg.steps);
        const bool want_snapshot =
            (cfg.snapshot_interval > 0) && (step % cfg.snapshot_interval == 0 || step == cfg.steps);

        if (want_stats || want_snapshot) {
            CudaEvent mid_start;
            CudaEvent mid_stop;
            mid_start.record();
            d_curr.copy_to_host(h_buf.data(), total);
            mid_stop.record();
            mid_stop.synchronize();
            extra_d2h_ms += static_cast<double>(mid_stop.elapsed_ms_since(mid_start));

            for (std::size_t idx = 0; idx < total; ++idx) {
                h_diag[idx] = static_cast<double>(h_buf[idx]);
            }
            const double t_sim = static_cast<double>(step) * cfg.dt;
            if (want_stats) {
                result.history.push_back(compute_field_stats(h_diag, step, t_sim));
            }
            if (want_snapshot) {
                export_temperature_csv(make_snapshot_path(cfg.snapshot_dir, step),
                                       cfg, h_diag, step, t_sim, result.solver_name);
            }
        }
    }

    if (!need_mid_transfers && cfg.steps > 0) {
        kern_stop.record();
        kern_stop.synchronize();
        kernel_time_ms = static_cast<double>(kern_stop.elapsed_ms_since(kern_start));
    }

    CudaEvent d2h_start;
    CudaEvent d2h_stop;
    d2h_start.record();
    d_curr.copy_to_host(h_buf.data(), total);
    d2h_stop.record();
    d2h_stop.synchronize();

    result.temperature.resize(total);
    for (std::size_t idx = 0; idx < total; ++idx) {
        result.temperature[idx] = static_cast<double>(h_buf[idx]);
    }

    const auto e2e_end = std::chrono::steady_clock::now();

    result.compute_time_ms = kernel_time_ms;
    result.d2h_time_ms = static_cast<double>(d2h_stop.elapsed_ms_since(d2h_start)) + extra_d2h_ms;
    result.end_to_end_time_ms =
        std::chrono::duration<double, std::milli>(e2e_end - e2e_start).count();
    return result;
}

} // namespace

SimulationResult solve_heat_cuda_shared(const SimulationConfig& cfg) {
    return solve_heat_cuda_shared_impl<double, 16, 16>(cfg, "cuda-shared");
}

SimulationResult solve_heat_cuda_shared_fp32(const SimulationConfig& cfg) {
    return solve_heat_cuda_shared_impl<float, 16, 16>(cfg, "cuda-shared-fp32");
}

SimulationResult solve_heat_cuda_shared_blocksize(const SimulationConfig& cfg,
                                                  int block_x,
                                                  int block_y) {
    if (block_x == 8 && block_y == 8) {
        return solve_heat_cuda_shared_impl<double, 8, 8>(cfg, "cuda-shared-8x8");
    }
    if (block_x == 16 && block_y == 16) {
        return solve_heat_cuda_shared_impl<double, 16, 16>(cfg, "cuda-shared-16x16");
    }
    if (block_x == 32 && block_y == 8) {
        return solve_heat_cuda_shared_impl<double, 32, 8>(cfg, "cuda-shared-32x8");
    }
    if (block_x == 32 && block_y == 16) {
        return solve_heat_cuda_shared_impl<double, 32, 16>(cfg, "cuda-shared-32x16");
    }
    throw std::invalid_argument("Unsupported block dimensions for shared-memory solver");
}

} // namespace thermal
