#pragma once

#include <string>
#include <vector>

namespace thermal {

/**
 * @brief Supported numerical solver backends.
 */
enum class SolverType {
    CPU,
    CPU_OMP,
    CUDA,
    CUDA_SHARED,
    CUDA_FP32,
    CUDA_SHARED_FP32
};

/**
 * @brief Supported boundary condition types for the 2D domain edges.
 */
enum class BoundaryType {
    Dirichlet, // Fixed temperature on domain boundaries
    Neumann    // Insulated (zero heat flux) boundaries
};

/**
 * @brief Specification for a circular thermal hotspot and optional heat source.
 */
struct HotspotSpec {
    double cx_frac = 0.5;        // X center as fraction of domain width [0, 1]
    double cy_frac = 0.5;        // Y center as fraction of domain height [0, 1]
    double radius_cells = 20.0;  // Radius in grid cells (<= 0 disables hotspot)
    double temp_k = 380.0;       // Initial temperature inside hotspot (K)
    double heat_source_w_m3 = 0.0; // Volumetric heat generation Q inside hotspot (W/m^3)
};

/**
 * @brief Complete configuration for a 2D semiconductor heat diffusion run.
 */
struct SimulationConfig {
    SolverType solver = SolverType::CPU;

    // Grid dimensions (number of grid points along X and Y)
    int nx = 256;
    int ny = 256;
    int steps = 1000;

    // Spatial and temporal step sizes (SI units: meters, seconds)
    double dx = 1.0e-4;
    double dy = 1.0e-4;
    double dt = 2.0e-5;

    // Simplified silicon thermal properties at ~300 K (SI units)
    double alpha = 8.8e-5;  // Reference thermal diffusivity at alpha_ref_temp (m^2/s)
    double rho = 2329.0;    // Density (kg/m^3)
    double cp = 700.0;      // Specific heat capacity (J/(kg*K))

    // Optional nonlinear temperature-dependent silicon diffusivity:
    // alpha(T) = alpha * (alpha_ref_temp / T)^alpha_temp_exponent
    bool temp_dependent_alpha = false;
    double alpha_ref_temp = 300.0;      // Reference temperature T_ref (K)
    double alpha_temp_exponent = 1.3;   // Silicon power-law exponent gamma (>= 0)

    // Initial conditions
    double initial_temp = 300.0;   // Background temperature (K)
    double hotspot_temp = 380.0;   // Central hotspot temperature (K)
    double hotspot_radius = 20.0;  // Central hotspot radius (grid cells)
    double hotspot_cx_frac = 0.5;  // Central hotspot X center fraction
    double hotspot_cy_frac = 0.5;  // Central hotspot Y center fraction
    double heat_source = 0.0;      // Volumetric heat source Q (W/m^3)
    std::vector<HotspotSpec> extra_hotspots;

    // Boundary conditions
    BoundaryType boundary_type = BoundaryType::Dirichlet;
    double bc_left = 300.0;
    double bc_right = 300.0;
    double bc_top = 300.0;
    double bc_bottom = 300.0;
    bool bc_left_set = false;
    bool bc_right_set = false;
    bool bc_top_set = false;
    bool bc_bottom_set = false;

    // Output, diagnostics, and snapshot intervals
    int stats_interval = 100;
    int snapshot_interval = 0;
    std::string snapshot_dir = "results/snapshots";
    std::string output_file = "results/temperature.csv";
    std::string stats_file;
};

/**
 * @brief Convert SolverType enum to CLI/display string.
 */
std::string solver_to_string(SolverType solver);

/**
 * @brief Parse solver name string to SolverType. Returns false if invalid.
 */
bool parse_solver_type(const std::string& text, SolverType& out_solver);

/**
 * @brief Convert BoundaryType enum to CLI/display string.
 */
std::string boundary_to_string(BoundaryType bc);

/**
 * @brief Parse boundary name string to BoundaryType. Returns false if invalid.
 */
bool parse_boundary_type(const std::string& text, BoundaryType& out_bc);

/**
 * @brief Synchronize unset boundary temperatures to match initial_temp.
 */
void sync_default_boundaries(SimulationConfig& cfg);

/**
 * @brief Load simulation settings from a flat JSON config file.
 */
bool load_config_json(const std::string& path, SimulationConfig& cfg, std::string& error_msg);

/**
 * @brief Parse command-line arguments into SimulationConfig and mode flags.
 */
bool parse_cli_args(int argc,
                    char** argv,
                    SimulationConfig& cfg,
                    std::string& error_msg,
                    bool& show_help,
                    bool& show_device_info,
                    bool& run_benchmark);

/**
 * @brief Validate grid, material, temperature, and explicit CFL stability criteria.
 */
bool validate_config(const SimulationConfig& cfg, std::string& error_msg);

/**
 * @brief Print command-line help message to stdout.
 */
void print_usage(const char* program_name);

} // namespace thermal
