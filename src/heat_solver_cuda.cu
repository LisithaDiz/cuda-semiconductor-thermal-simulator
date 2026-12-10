#include "cuda_utils.cuh"
#include "heat_solver.h"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace thermal {

namespace {

std::string make_snapshot_path(const std::string& dir, int step) {
    std::ostringstream oss;
    oss << dir << "/step_" << std::setw(6) << std::setfill('0') << step << ".csv";
    return oss.str();
}

template <typename Real>
__device__ __forceinline__ Real eval_alpha_device(Real temp_k,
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

template <typename Real, bool TempDependent>
__global__ void heat_step_basic_kernel(const Real* __restrict__ t_curr,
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
    // Map 2D CUDA thread coordinates to 2D grid cell (i = x, j = y)
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int j = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);

    if (i >= nx || j >= ny) {
        return;
    }

    if (is_dirichlet && (i == 0 || i == nx - 1 || j == 0 || j == ny - 1)) {
        // Fixed-temperature boundary cells are never overwritten
        return;
    }

    const std::size_t idx = static_cast<std::size_t>(j) * static_cast<std::size_t>(nx) +
                            static_cast<std::size_t>(i);
    const Real center = t_curr[idx];
    Real left, right, down, up;

    if (is_dirichlet) {
        left = t_curr[idx - 1];
        right = t_curr[idx + 1];
        down = t_curr[idx - static_cast<std::size_t>(nx)];
        up = t_curr[idx + static_cast<std::size_t>(nx)];
    } else {
        // Insulated Neumann boundary: clamp neighbor indices at domain edges
        const int i_left = (i > 0) ? (i - 1) : 0;
        const int i_right = (i + 1 < nx) ? (i + 1) : (nx - 1);
        const int j_down = (j > 0) ? (j - 1) : 0;
        const int j_up = (j + 1 < ny) ? (j + 1) : (ny - 1);

        left = t_curr[static_cast<std::size_t>(j) * static_cast<std::size_t>(nx) +
                      static_cast<std::size_t>(i_left)];
        right = t_curr[static_cast<std::size_t>(j) * static_cast<std::size_t>(nx) +
                       static_cast<std::size_t>(i_right)];
        down = t_curr[static_cast<std::size_t>(j_down) * static_cast<std::size_t>(nx) +
                      static_cast<std::size_t>(i)];
        up = t_curr[static_cast<std::size_t>(j_up) * static_cast<std::size_t>(nx) +
                    static_cast<std::size_t>(i)];
    }

    Real val;
    if constexpr (!TempDependent) {
        val = center
            + rx * (right - static_cast<Real>(2.0) * center + left)
            + ry * (up - static_cast<Real>(2.0) * center + down);
    } else {
        // Conservative divergence form: div(alpha(T) * grad(T))
        const Real a_c = eval_alpha_device(center, alpha_ref, t_ref, gamma);
        const Real a_e = static_cast<Real>(0.5) * (a_c + eval_alpha_device(right, alpha_ref, t_ref, gamma));
        const Real a_w = static_cast<Real>(0.5) * (a_c + eval_alpha_device(left, alpha_ref, t_ref, gamma));
        const Real a_n = static_cast<Real>(0.5) * (a_c + eval_alpha_device(up, alpha_ref, t_ref, gamma));
        const Real a_s = static_cast<Real>(0.5) * (a_c + eval_alpha_device(down, alpha_ref, t_ref, gamma));
        val = center
            + dt_over_dx2 * (a_e * (right - center) - a_w * (center - left))
            + dt_over_dy2 * (a_n * (up - center) - a_s * (center - down));
    }

    if (has_heat_source) {
        val += dt_over_rho_cp * heat_source[idx];
    }
    t_next[idx] = val;
}

template <typename Real>
SimulationResult solve_heat_cuda_impl(const SimulationConfig& cfg,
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

    // Allocate two ping-pong buffers on GPU global memory
    DeviceBuffer<Real> d_curr(total);
    DeviceBuffer<Real> d_next(total);
    DeviceBuffer<Real> d_q(has_heat_source ? total : 0);

    CudaEvent h2d_start;
    CudaEvent h2d_stop;
    h2d_start.record();
    d_curr.copy_from_host(h_buf.data(), total);
    // Copy initial boundaries into d_next as well so fixed boundary cells stay valid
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

    constexpr int BLOCK_X = 16;
    constexpr int BLOCK_Y = 16;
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
            heat_step_basic_kernel<Real, false><<<grid_dim, block_dim>>>(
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
            heat_step_basic_kernel<Real, true><<<grid_dim, block_dim>>>(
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

GpuDeviceInfo query_gpu_device_info() {
    GpuDeviceInfo info;
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        info.available = false;
        info.error_message = (err != cudaSuccess)
            ? std::string(cudaGetErrorString(err))
            : "No CUDA-capable GPU detected";
        return info;
    }

    cudaDeviceProp props{};
    err = cudaGetDeviceProperties(&props, 0);
    if (err != cudaSuccess) {
        info.available = false;
        info.error_message = cudaGetErrorString(err);
        return info;
    }

    cudaDriverGetVersion(&info.driver_version);
    cudaRuntimeGetVersion(&info.runtime_version);

    info.available = true;
    info.name = props.name;
    info.major = props.major;
    info.minor = props.minor;
    info.sm_count = props.multiProcessorCount;
    info.total_global_mem_bytes = props.totalGlobalMem;
    info.shared_mem_per_block = props.sharedMemPerBlock;
    return info;
}

void print_gpu_device_info() {
    const GpuDeviceInfo info = query_gpu_device_info();
    if (!info.available) {
        std::cout << "CUDA GPU: unavailable (" << info.error_message << ")\n";
        return;
    }
    std::cout << "CUDA Device 0: " << info.name << "\n"
              << "  Compute Capability : " << info.major << "." << info.minor
              << " (sm_" << info.major << info.minor << ")\n"
              << "  Streaming Multiprocessors (SMs): " << info.sm_count << "\n"
              << "  Global Memory      : " << std::fixed << std::setprecision(2)
              << (static_cast<double>(info.total_global_mem_bytes) / (1024.0 * 1024.0))
              << " MiB\n"
              << "  Shared Mem / Block : " << info.shared_mem_per_block << " bytes\n"
              << "  CUDA Driver API    : " << (info.driver_version / 1000) << "."
              << ((info.driver_version % 100) / 10) << "\n"
              << "  CUDA Runtime API   : " << (info.runtime_version / 1000) << "."
              << ((info.runtime_version % 100) / 10) << "\n";
}

SimulationResult solve_heat_cuda(const SimulationConfig& cfg) {
    return solve_heat_cuda_impl<double>(cfg, "cuda");
}

SimulationResult solve_heat_cuda_fp32(const SimulationConfig& cfg) {
    return solve_heat_cuda_impl<float>(cfg, "cuda-fp32");
}

SimulationResult run_simulation(const SimulationConfig& cfg) {
    switch (cfg.solver) {
        case SolverType::CPU:
            return solve_heat_cpu(cfg);
        case SolverType::CPU_OMP:
            return solve_heat_cpu_omp(cfg);
        case SolverType::CUDA:
            return solve_heat_cuda(cfg);
        case SolverType::CUDA_SHARED:
            return solve_heat_cuda_shared(cfg);
        case SolverType::CUDA_FP32:
            return solve_heat_cuda_fp32(cfg);
        case SolverType::CUDA_SHARED_FP32:
            return solve_heat_cuda_shared_fp32(cfg);
    }
    throw std::invalid_argument("Unsupported solver type");
}

} // namespace thermal
