#include "simulation_config.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace thermal {

namespace {

bool parse_strict_int(const std::string& text, int& out) {
    if (text.empty()) {
        return false;
    }
    char* endptr = nullptr;
    long val = std::strtol(text.c_str(), &endptr, 10);
    if (endptr == text.c_str() || *endptr != '\0') {
        return false;
    }
    if (val < -2147483648L || val > 2147483647L) {
        return false;
    }
    out = static_cast<int>(val);
    return true;
}

bool parse_strict_double(const std::string& text, double& out) {
    if (text.empty()) {
        return false;
    }
    char* endptr = nullptr;
    double val = std::strtod(text.c_str(), &endptr);
    if (endptr == text.c_str() || *endptr != '\0' || !std::isfinite(val)) {
        return false;
    }
    out = val;
    return true;
}

std::string to_lower(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

// Lightweight recursive-descent JSON parser (zero external dependencies)
struct JsonValue;
using JsonObject = std::map<std::string, JsonValue>;
using JsonArray = std::vector<JsonValue>;

struct JsonValue {
    using Storage = std::variant<std::nullptr_t, bool, double, std::string, JsonArray, JsonObject>;
    Storage data;
};

class JsonParser {
public:
    explicit JsonParser(std::string src) : src_(std::move(src)) {}

    JsonValue parse() {
        skip_ws();
        JsonValue val = parse_value();
        skip_ws();
        if (pos_ != src_.size()) {
            throw std::runtime_error("Unexpected trailing characters in JSON");
        }
        return val;
    }

private:
    std::string src_;
    std::size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < src_.size() && std::isspace(static_cast<unsigned char>(src_[pos_]))) {
            ++pos_;
        }
    }

    char peek() const {
        if (pos_ >= src_.size()) {
            throw std::runtime_error("Unexpected end of JSON input");
        }
        return src_[pos_];
    }

    char get() {
        char c = peek();
        ++pos_;
        return c;
    }

    JsonValue parse_value() {
        skip_ws();
        char c = peek();
        if (c == '{') return JsonValue{parse_object()};
        if (c == '[') return JsonValue{parse_array()};
        if (c == '"') return JsonValue{parse_string()};
        if (c == 't') {
            expect_literal("true");
            return JsonValue{true};
        }
        if (c == 'f') {
            expect_literal("false");
            return JsonValue{false};
        }
        if (c == 'n') {
            expect_literal("null");
            return JsonValue{nullptr};
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return JsonValue{parse_number()};
        }
        throw std::runtime_error(std::string("Unexpected JSON token: '") + c + "'");
    }

    void expect_literal(const char* lit) {
        for (const char* p = lit; *p != '\0'; ++p) {
            if (get() != *p) {
                throw std::runtime_error(std::string("Expected literal ") + lit);
            }
        }
    }

    std::string parse_string() {
        if (get() != '"') {
            throw std::runtime_error("Expected '\"'");
        }
        std::string out;
        while (true) {
            char c = get();
            if (c == '"') break;
            if (c == '\\') {
                char esc = get();
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(esc); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return out;
    }

    double parse_number() {
        std::size_t start = pos_;
        if (src_[pos_] == '-') ++pos_;
        while (pos_ < src_.size()) {
            char c = src_[pos_];
            if (std::isdigit(static_cast<unsigned char>(c)) || c == '.' ||
                c == 'e' || c == 'E' || c == '+' || c == '-') {
                if ((c == '+' || c == '-') && pos_ > start &&
                    src_[pos_ - 1] != 'e' && src_[pos_ - 1] != 'E') {
                    break;
                }
                ++pos_;
            } else {
                break;
            }
        }
        std::string token = src_.substr(start, pos_ - start);
        double val = 0.0;
        if (!parse_strict_double(token, val)) {
            throw std::runtime_error("Invalid JSON number: " + token);
        }
        return val;
    }

    JsonArray parse_array() {
        get(); // '['
        JsonArray arr;
        skip_ws();
        if (peek() == ']') {
            get();
            return arr;
        }
        while (true) {
            arr.push_back(parse_value());
            skip_ws();
            char c = get();
            if (c == ']') break;
            if (c != ',') {
                throw std::runtime_error("Expected ',' or ']' in JSON array");
            }
        }
        return arr;
    }

    JsonObject parse_object() {
        get(); // '{'
        JsonObject obj;
        skip_ws();
        if (peek() == '}') {
            get();
            return obj;
        }
        while (true) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            if (get() != ':') {
                throw std::runtime_error("Expected ':' after JSON key '" + key + "'");
            }
            obj[key] = parse_value();
            skip_ws();
            char c = get();
            if (c == '}') break;
            if (c != ',') {
                throw std::runtime_error("Expected ',' or '}' in JSON object");
            }
        }
        return obj;
    }
};

double as_double(const JsonValue& v, const std::string& key) {
    if (auto* d = std::get_if<double>(&v.data)) {
        return *d;
    }
    throw std::runtime_error("JSON key '" + key + "' must be numeric");
}

int as_int(const JsonValue& v, const std::string& key) {
    double d = as_double(v, key);
    if (std::floor(d) != d) {
        throw std::runtime_error("JSON key '" + key + "' must be an integer");
    }
    return static_cast<int>(d);
}

std::string as_string(const JsonValue& v, const std::string& key) {
    if (auto* s = std::get_if<std::string>(&v.data)) {
        return *s;
    }
    throw std::runtime_error("JSON key '" + key + "' must be a string");
}

bool as_bool(const JsonValue& v, const std::string& key) {
    if (auto* b = std::get_if<bool>(&v.data)) {
        return *b;
    }
    throw std::runtime_error("JSON key '" + key + "' must be a boolean");
}

} // namespace

std::string solver_to_string(SolverType solver) {
    switch (solver) {
        case SolverType::CPU: return "cpu";
        case SolverType::CPU_OMP: return "cpu-omp";
        case SolverType::CUDA: return "cuda";
        case SolverType::CUDA_SHARED: return "cuda-shared";
        case SolverType::CUDA_FP32: return "cuda-fp32";
        case SolverType::CUDA_SHARED_FP32: return "cuda-shared-fp32";
    }
    return "unknown";
}

bool parse_solver_type(const std::string& text, SolverType& out_solver) {
    const std::string s = to_lower(text);
    if (s == "cpu") {
        out_solver = SolverType::CPU;
        return true;
    }
    if (s == "cpu-omp" || s == "openmp") {
        out_solver = SolverType::CPU_OMP;
        return true;
    }
    if (s == "cuda") {
        out_solver = SolverType::CUDA;
        return true;
    }
    if (s == "cuda-shared") {
        out_solver = SolverType::CUDA_SHARED;
        return true;
    }
    if (s == "cuda-fp32") {
        out_solver = SolverType::CUDA_FP32;
        return true;
    }
    if (s == "cuda-shared-fp32") {
        out_solver = SolverType::CUDA_SHARED_FP32;
        return true;
    }
    return false;
}

std::string boundary_to_string(BoundaryType bc) {
    switch (bc) {
        case BoundaryType::Dirichlet: return "dirichlet";
        case BoundaryType::Neumann: return "neumann";
    }
    return "unknown";
}

bool parse_boundary_type(const std::string& text, BoundaryType& out_bc) {
    const std::string s = to_lower(text);
    if (s == "dirichlet" || s == "fixed") {
        out_bc = BoundaryType::Dirichlet;
        return true;
    }
    if (s == "neumann" || s == "insulated") {
        out_bc = BoundaryType::Neumann;
        return true;
    }
    return false;
}

void sync_default_boundaries(SimulationConfig& cfg) {
    if (!cfg.bc_left_set) cfg.bc_left = cfg.initial_temp;
    if (!cfg.bc_right_set) cfg.bc_right = cfg.initial_temp;
    if (!cfg.bc_top_set) cfg.bc_top = cfg.initial_temp;
    if (!cfg.bc_bottom_set) cfg.bc_bottom = cfg.initial_temp;
}

bool load_config_json(const std::string& path, SimulationConfig& cfg, std::string& error_msg) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        error_msg = "Unable to open config file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();

    try {
        JsonParser parser(ss.str());
        JsonValue root = parser.parse();
        auto* obj = std::get_if<JsonObject>(&root.data);
        if (obj == nullptr) {
            error_msg = "JSON config root must be an object";
            return false;
        }

        for (const auto& [key, val] : *obj) {
            if (key == "solver") {
                SolverType s{};
                if (!parse_solver_type(as_string(val, key), s)) {
                    error_msg = "Unknown solver in JSON: " + as_string(val, key);
                    return false;
                }
                cfg.solver = s;
            } else if (key == "nx") {
                cfg.nx = as_int(val, key);
            } else if (key == "ny") {
                cfg.ny = as_int(val, key);
            } else if (key == "steps") {
                cfg.steps = as_int(val, key);
            } else if (key == "dx") {
                cfg.dx = as_double(val, key);
            } else if (key == "dy") {
                cfg.dy = as_double(val, key);
            } else if (key == "dt") {
                cfg.dt = as_double(val, key);
            } else if (key == "alpha") {
                cfg.alpha = as_double(val, key);
            } else if (key == "temp_dependent_alpha") {
                cfg.temp_dependent_alpha = as_bool(val, key);
            } else if (key == "alpha_ref_temp") {
                cfg.alpha_ref_temp = as_double(val, key);
            } else if (key == "alpha_temp_exponent") {
                cfg.alpha_temp_exponent = as_double(val, key);
            } else if (key == "rho") {
                cfg.rho = as_double(val, key);
            } else if (key == "cp") {
                cfg.cp = as_double(val, key);
            } else if (key == "initial_temp") {
                cfg.initial_temp = as_double(val, key);
            } else if (key == "hotspot_temp") {
                cfg.hotspot_temp = as_double(val, key);
            } else if (key == "hotspot_radius") {
                cfg.hotspot_radius = as_double(val, key);
            } else if (key == "hotspot_cx_frac") {
                cfg.hotspot_cx_frac = as_double(val, key);
            } else if (key == "hotspot_cy_frac") {
                cfg.hotspot_cy_frac = as_double(val, key);
            } else if (key == "heat_source") {
                cfg.heat_source = as_double(val, key);
            } else if (key == "boundary_type") {
                BoundaryType bc{};
                if (!parse_boundary_type(as_string(val, key), bc)) {
                    error_msg = "Unknown boundary_type in JSON: " + as_string(val, key);
                    return false;
                }
                cfg.boundary_type = bc;
            } else if (key == "bc_left") {
                cfg.bc_left = as_double(val, key);
                cfg.bc_left_set = true;
            } else if (key == "bc_right") {
                cfg.bc_right = as_double(val, key);
                cfg.bc_right_set = true;
            } else if (key == "bc_top") {
                cfg.bc_top = as_double(val, key);
                cfg.bc_top_set = true;
            } else if (key == "bc_bottom") {
                cfg.bc_bottom = as_double(val, key);
                cfg.bc_bottom_set = true;
            } else if (key == "stats_interval") {
                cfg.stats_interval = as_int(val, key);
            } else if (key == "snapshot_interval") {
                cfg.snapshot_interval = as_int(val, key);
            } else if (key == "snapshot_dir") {
                cfg.snapshot_dir = as_string(val, key);
            } else if (key == "output") {
                cfg.output_file = as_string(val, key);
            } else if (key == "stats_output") {
                cfg.stats_file = as_string(val, key);
            } else if (key == "extra_hotspots") {
                auto* arr = std::get_if<JsonArray>(&val.data);
                if (arr == nullptr) {
                    error_msg = "JSON key 'extra_hotspots' must be an array";
                    return false;
                }
                cfg.extra_hotspots.clear();
                for (const JsonValue& item : *arr) {
                    auto* hs_obj = std::get_if<JsonObject>(&item.data);
                    if (hs_obj == nullptr) {
                        error_msg = "Each element of 'extra_hotspots' must be a JSON object";
                        return false;
                    }
                    HotspotSpec hs;
                    if (hs_obj->count("cx_frac")) hs.cx_frac = as_double(hs_obj->at("cx_frac"), "cx_frac");
                    if (hs_obj->count("cy_frac")) hs.cy_frac = as_double(hs_obj->at("cy_frac"), "cy_frac");
                    if (hs_obj->count("radius_cells")) hs.radius_cells = as_double(hs_obj->at("radius_cells"), "radius_cells");
                    if (hs_obj->count("temp_k")) hs.temp_k = as_double(hs_obj->at("temp_k"), "temp_k");
                    if (hs_obj->count("heat_source_w_m3")) hs.heat_source_w_m3 = as_double(hs_obj->at("heat_source_w_m3"), "heat_source_w_m3");
                    cfg.extra_hotspots.push_back(hs);
                }
            } else {
                error_msg = "Unknown configuration key in JSON: '" + key + "'";
                return false;
            }
        }
        sync_default_boundaries(cfg);
    } catch (const std::exception& ex) {
        error_msg = std::string("Failed to parse JSON config '") + path + "': " + ex.what();
        return false;
    }
    return true;
}

bool parse_cli_args(int argc,
                    char** argv,
                    SimulationConfig& cfg,
                    std::string& error_msg,
                    bool& show_help,
                    bool& show_device_info,
                    bool& run_benchmark) {
    show_help = false;
    show_device_info = false;
    run_benchmark = false;

    // Pre-scan for --config or --help so CLI flags always override config file values
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            show_help = true;
            return true;
        }
        if (arg == "--config") {
            if (i + 1 >= argc) {
                error_msg = "Missing path after --config";
                return false;
            }
            if (!load_config_json(argv[++i], cfg, error_msg)) {
                return false;
            }
        }
    }

    auto require_value = [&](int& idx, const std::string& flag, std::string& val_out) -> bool {
        if (idx + 1 >= argc) {
            error_msg = "Missing value for argument: " + flag;
            return false;
        }
        val_out = argv[++idx];
        return true;
    };

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        std::string val;

        if (arg == "--help" || arg == "-h") {
            show_help = true;
            return true;
        } else if (arg == "--config") {
            ++i; // Already processed in pre-scan
        } else if (arg == "--device-info") {
            show_device_info = true;
        } else if (arg == "--benchmark") {
            run_benchmark = true;
        } else if (arg == "--solver") {
            if (!require_value(i, arg, val)) return false;
            if (!parse_solver_type(val, cfg.solver)) {
                error_msg = "Invalid solver '" + val + "'. Expected one of: cpu, cpu-omp, cuda, cuda-shared, cuda-fp32, cuda-shared-fp32";
                return false;
            }
        } else if (arg == "--nx") {
            if (!require_value(i, arg, val)) return false;
            if (!parse_strict_int(val, cfg.nx)) {
                error_msg = "Invalid integer for --nx: '" + val + "'";
                return false;
            }
        } else if (arg == "--ny") {
            if (!require_value(i, arg, val)) return false;
            if (!parse_strict_int(val, cfg.ny)) {
                error_msg = "Invalid integer for --ny: '" + val + "'";
                return false;
            }
        } else if (arg == "--steps") {
            if (!require_value(i, arg, val)) return false;
            if (!parse_strict_int(val, cfg.steps)) {
                error_msg = "Invalid integer for --steps: '" + val + "'";
                return false;
            }
        } else if (arg == "--dx") {
            if (!require_value(i, arg, val)) return false;
            if (!parse_strict_double(val, cfg.dx)) {
                error_msg = "Invalid floating-point value for --dx: '" + val + "'";
                return false;
            }
        } else if (arg == "--dy") {
            if (!require_value(i, arg, val)) return false;
            if (!parse_strict_double(val, cfg.dy)) {
                error_msg = "Invalid floating-point value for --dy: '" + val + "'";
                return false;
            }
        } else if (arg == "--dt") {
            if (!require_value(i, arg, val)) return false;
            if (!parse_strict_double(val, cfg.dt)) {
                error_msg = "Invalid floating-point value for --dt: '" + val + "'";
                return false;
            }
        } else if (arg == "--alpha") {
            if (!require_value(i, arg, val)) return false;
            if (!parse_strict_double(val, cfg.alpha)) {
                error_msg = "Invalid floating-point value for --alpha: '" + val + "'";
                return false;
            }
        } else if (arg == "--temp-dependent") {
            cfg.temp_dependent_alpha = true;
        } else if (arg == "--alpha-ref-temp") {
            if (!require_value(i, arg, val)) return false;
            if (!parse_strict_double(val, cfg.alpha_ref_temp)) {
                error_msg = "Invalid floating-point value for --alpha-ref-temp: '" + val + "'";
                return false;
            }
        } else if (arg == "--alpha-exponent") {
            if (!require_value(i, arg, val)) return false;
            if (!parse_strict_double(val, cfg.alpha_temp_exponent)) {
                error_msg = "Invalid floating-point value for --alpha-exponent: '" + val + "'";
                return false;
            }
        } else if (arg == "--rho") {
            if (!require_value(i, arg, val)) return false;
            if (!parse_strict_double(val, cfg.rho)) {
                error_msg = "Invalid floating-point value for --rho: '" + val + "'";
                return false;
            }
        } else if (arg == "--cp") {
            if (!require_value(i, arg, val)) return false;
            if (!parse_strict_double(val, cfg.cp)) {
                error_msg = "Invalid floating-point value for --cp: '" + val + "'";
                return false;
            }
        } else if (arg == "--initial-temp") {
            if (!require_value(i, arg, val)) return false;
            if (!parse_strict_double(val, cfg.initial_temp)) {
                error_msg = "Invalid floating-point value for --initial-temp: '" + val + "'";
                return false;
            }
        } else if (arg == "--hotspot-temp") {
            if (!require_value(i, arg, val)) return false;
            if (!parse_strict_double(val, cfg.hotspot_temp)) {
                error_msg = "Invalid floating-point value for --hotspot-temp: '" + val + "'";
                return false;
            }
        } else if (arg == "--hotspot-radius") {
            if (!require_value(i, arg, val)) return false;
            if (!parse_strict_double(val, cfg.hotspot_radius)) {
                error_msg = "Invalid floating-point value for --hotspot-radius: '" + val + "'";
                return false;
            }
        } else if (arg == "--hotspot-cx") {
            if (!require_value(i, arg, val)) return false;
            if (!parse_strict_double(val, cfg.hotspot_cx_frac)) {
                error_msg = "Invalid floating-point value for --hotspot-cx: '" + val + "'";
                return false;
            }
        } else if (arg == "--hotspot-cy") {
            if (!require_value(i, arg, val)) return false;
            if (!parse_strict_double(val, cfg.hotspot_cy_frac)) {
                error_msg = "Invalid floating-point value for --hotspot-cy: '" + val + "'";
                return false;
            }
        } else if (arg == "--heat-source") {
            if (!require_value(i, arg, val)) return false;
            if (!parse_strict_double(val, cfg.heat_source)) {
                error_msg = "Invalid floating-point value for --heat-source: '" + val + "'";
                return false;
            }
        } else if (arg == "--boundary") {
            if (!require_value(i, arg, val)) return false;
            if (!parse_boundary_type(val, cfg.boundary_type)) {
                error_msg = "Invalid boundary type '" + val + "'. Expected: dirichlet or neumann";
                return false;
            }
        } else if (arg == "--bc-left") {
            if (!require_value(i, arg, val)) return false;
            if (!parse_strict_double(val, cfg.bc_left)) {
                error_msg = "Invalid floating-point value for --bc-left: '" + val + "'";
                return false;
            }
            cfg.bc_left_set = true;
        } else if (arg == "--bc-right") {
            if (!require_value(i, arg, val)) return false;
            if (!parse_strict_double(val, cfg.bc_right)) {
                error_msg = "Invalid floating-point value for --bc-right: '" + val + "'";
                return false;
            }
            cfg.bc_right_set = true;
        } else if (arg == "--bc-top") {
            if (!require_value(i, arg, val)) return false;
            if (!parse_strict_double(val, cfg.bc_top)) {
                error_msg = "Invalid floating-point value for --bc-top: '" + val + "'";
                return false;
            }
            cfg.bc_top_set = true;
        } else if (arg == "--bc-bottom") {
            if (!require_value(i, arg, val)) return false;
            if (!parse_strict_double(val, cfg.bc_bottom)) {
                error_msg = "Invalid floating-point value for --bc-bottom: '" + val + "'";
                return false;
            }
            cfg.bc_bottom_set = true;
        } else if (arg == "--stats-interval") {
            if (!require_value(i, arg, val)) return false;
            if (!parse_strict_int(val, cfg.stats_interval)) {
                error_msg = "Invalid integer for --stats-interval: '" + val + "'";
                return false;
            }
        } else if (arg == "--snapshot-interval") {
            if (!require_value(i, arg, val)) return false;
            if (!parse_strict_int(val, cfg.snapshot_interval)) {
                error_msg = "Invalid integer for --snapshot-interval: '" + val + "'";
                return false;
            }
        } else if (arg == "--snapshot-dir") {
            if (!require_value(i, arg, cfg.snapshot_dir)) return false;
        } else if (arg == "--stats-output") {
            if (!require_value(i, arg, cfg.stats_file)) return false;
        } else if (arg == "--output") {
            if (!require_value(i, arg, cfg.output_file)) return false;
        } else {
            error_msg = "Unknown command-line argument: '" + arg + "'. Run with --help for usage.";
            return false;
        }
    }

    sync_default_boundaries(cfg);
    return true;
}

bool validate_config(const SimulationConfig& cfg, std::string& error_msg) {
    if (cfg.nx < 3 || cfg.ny < 3) {
        error_msg = "Invalid grid dimensions: nx and ny must both be >= 3 (got " +
                    std::to_string(cfg.nx) + "x" + std::to_string(cfg.ny) + ")";
        return false;
    }
    if (cfg.nx > 16384 || cfg.ny > 16384) {
        error_msg = "Grid dimensions exceed safe single-GPU limit (16384x16384)";
        return false;
    }
    if (cfg.steps < 0) {
        error_msg = "Invalid step count: --steps must be >= 0 (got " +
                    std::to_string(cfg.steps) + ")";
        return false;
    }
    if (!std::isfinite(cfg.dx) || cfg.dx <= 0.0 ||
        !std::isfinite(cfg.dy) || cfg.dy <= 0.0) {
        error_msg = "Spatial step sizes dx and dy must be finite and > 0";
        return false;
    }
    if (!std::isfinite(cfg.dt) || cfg.dt <= 0.0) {
        error_msg = "Time step dt must be finite and > 0";
        return false;
    }
    if (!std::isfinite(cfg.alpha) || cfg.alpha <= 0.0 ||
        !std::isfinite(cfg.rho) || cfg.rho <= 0.0 ||
        !std::isfinite(cfg.cp) || cfg.cp <= 0.0) {
        error_msg = "Material properties alpha, rho, and cp must be finite and > 0";
        return false;
    }
    if (!std::isfinite(cfg.alpha_ref_temp) || cfg.alpha_ref_temp <= 0.0) {
        error_msg = "Reference temperature --alpha-ref-temp must be finite and > 0 K";
        return false;
    }
    if (!std::isfinite(cfg.alpha_temp_exponent) || cfg.alpha_temp_exponent < 0.0) {
        error_msg = "Power-law exponent --alpha-exponent must be finite and >= 0";
        return false;
    }
    if (!std::isfinite(cfg.initial_temp) || cfg.initial_temp <= 0.0) {
        error_msg = "Invalid initial temperature: must be > 0 K (got " +
                    std::to_string(cfg.initial_temp) + " K)";
        return false;
    }
    if (!std::isfinite(cfg.hotspot_temp) || cfg.hotspot_temp <= 0.0) {
        error_msg = "Invalid hotspot temperature: must be > 0 K (got " +
                    std::to_string(cfg.hotspot_temp) + " K)";
        return false;
    }
    if (!std::isfinite(cfg.hotspot_radius) || cfg.hotspot_radius < 0.0) {
        error_msg = "Hotspot radius must be finite and >= 0";
        return false;
    }
    if (!std::isfinite(cfg.heat_source)) {
        error_msg = "Heat source must be finite";
        return false;
    }
    if (!std::isfinite(cfg.bc_left) || cfg.bc_left <= 0.0 ||
        !std::isfinite(cfg.bc_right) || cfg.bc_right <= 0.0 ||
        !std::isfinite(cfg.bc_top) || cfg.bc_top <= 0.0 ||
        !std::isfinite(cfg.bc_bottom) || cfg.bc_bottom <= 0.0) {
        error_msg = "All boundary temperatures must be finite and > 0 K";
        return false;
    }
    for (std::size_t k = 0; k < cfg.extra_hotspots.size(); ++k) {
        const auto& hs = cfg.extra_hotspots[k];
        if (!std::isfinite(hs.temp_k) || hs.temp_k <= 0.0 ||
            !std::isfinite(hs.radius_cells) || hs.radius_cells < 0.0 ||
            !std::isfinite(hs.heat_source_w_m3)) {
            error_msg = "Invalid extra_hotspots entry at index " + std::to_string(k);
            return false;
        }
    }
    if (cfg.stats_interval < 0 || cfg.snapshot_interval < 0) {
        error_msg = "stats_interval and snapshot_interval must be >= 0";
        return false;
    }

    // Explicit 2D finite-difference CFL stability check: rx + ry <= 0.5
    // For temperature-dependent alpha(T) = alpha * (T_ref / T)^gamma (gamma >= 0),
    // the maximum diffusivity occurs at the minimum temperature in the domain.
    double alpha_max = cfg.alpha;
    if (cfg.temp_dependent_alpha && cfg.alpha_temp_exponent > 0.0) {
        double t_min_bound = cfg.initial_temp;
        if (cfg.hotspot_radius > 0.0) {
            t_min_bound = std::min(t_min_bound, cfg.hotspot_temp);
        }
        if (cfg.boundary_type == BoundaryType::Dirichlet) {
            t_min_bound = std::min({t_min_bound, cfg.bc_left, cfg.bc_right, cfg.bc_top, cfg.bc_bottom});
        }
        for (const auto& hs : cfg.extra_hotspots) {
            if (hs.radius_cells > 0.0) {
                t_min_bound = std::min(t_min_bound, hs.temp_k);
            }
        }
        alpha_max = cfg.alpha * std::pow(cfg.alpha_ref_temp / t_min_bound, cfg.alpha_temp_exponent);
    }

    const double rx = alpha_max * cfg.dt / (cfg.dx * cfg.dx);
    const double ry = alpha_max * cfg.dt / (cfg.dy * cfg.dy);
    const double stability_sum = rx + ry;
    if (stability_sum > 0.5) {
        const double dt_max = 0.5 / (alpha_max * (1.0 / (cfg.dx * cfg.dx) + 1.0 / (cfg.dy * cfg.dy)));
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(4)
            << "Numerical stability condition violated: rx + ry = "
            << rx << " + " << ry << " = " << std::fixed << std::setprecision(6) << stability_sum
            << " > 0.5 (explicit 2D diffusion limit";
        if (cfg.temp_dependent_alpha) {
            oss << " using worst-case alpha_max=" << std::scientific << std::setprecision(4) << alpha_max;
        }
        oss << ").\n"
            << "  Reduce --dt to <= " << std::scientific << std::setprecision(4) << dt_max
            << " s (or increase dx/dy, or reduce alpha).";
        error_msg = oss.str();
        return false;
    }

    return true;
}

void print_usage(const char* program_name) {
    std::cout
        << "CUDA Semiconductor Thermal Simulator (2D Transient Heat Diffusion)\n"
        << "Usage: " << program_name << " [options]\n\n"
        << "Modes:\n"
        << "  --solver <name>           Solver backend: cpu | cpu-omp | cuda | cuda-shared | cuda-fp32 | cuda-shared-fp32 (default: cpu)\n"
        << "  --benchmark               Run CPU vs CUDA vs Shared-Memory benchmark suite (128..1024)\n"
        << "  --device-info             Print CUDA GPU device properties and exit\n"
        << "  --config <path>           Load base settings from a JSON file\n"
        << "  -h, --help                Show this help message\n\n"
        << "Grid & Time Stepping:\n"
        << "  --nx <int>                Grid width in cells (default: 256, >= 3)\n"
        << "  --ny <int>                Grid height in cells (default: 256, >= 3)\n"
        << "  --steps <int>             Number of time steps (default: 1000)\n"
        << "  --dx <double>             Grid spacing in X in meters (default: 1.0e-4)\n"
        << "  --dy <double>             Grid spacing in Y in meters (default: 1.0e-4)\n"
        << "  --dt <double>             Time step in seconds (default: 2.0e-5)\n\n"
        << "Material & Thermal Conditions (default: simplified Si at 300 K):\n"
        << "  --alpha <double>          Reference thermal diffusivity in m^2/s (default: 8.8e-5)\n"
        << "  --temp-dependent          Enable nonlinear silicon alpha(T) = alpha * (T_ref / T)^gamma\n"
        << "  --alpha-ref-temp <double> Reference temperature T_ref in K for alpha(T) (default: 300.0)\n"
        << "  --alpha-exponent <double> Power-law exponent gamma for silicon alpha(T) (default: 1.3)\n"
        << "  --rho <double>            Density in kg/m^3 (default: 2329.0)\n"
        << "  --cp <double>             Specific heat capacity in J/(kg*K) (default: 700.0)\n"
        << "  --initial-temp <double>   Background temperature in K (default: 300.0)\n"
        << "  --hotspot-temp <double>   Central hotspot temperature in K (default: 380.0)\n"
        << "  --hotspot-radius <double> Hotspot radius in grid cells, 0 disables (default: 20.0)\n"
        << "  --hotspot-cx <double>     Hotspot X center fraction [0,1] (default: 0.5)\n"
        << "  --hotspot-cy <double>     Hotspot Y center fraction [0,1] (default: 0.5)\n"
        << "  --heat-source <double>    Volumetric heat source Q in W/m^3 inside hotspot (default: 0.0)\n\n"
        << "Boundary Conditions:\n"
        << "  --boundary <type>         dirichlet (fixed T) or neumann (insulated) (default: dirichlet)\n"
        << "  --bc-left <double>        Left edge fixed temperature in K\n"
        << "  --bc-right <double>       Right edge fixed temperature in K\n"
        << "  --bc-top <double>         Top edge fixed temperature in K\n"
        << "  --bc-bottom <double>      Bottom edge fixed temperature in K\n\n"
        << "Output & Diagnostics:\n"
        << "  --output <path>           Output CSV path (default: results/temperature.csv)\n"
        << "  --stats-interval <int>    Record min/max/mean every N steps, 0=off (default: 100)\n"
        << "  --stats-output <path>     Optional CSV path for time-series temperature stats\n"
        << "  --snapshot-interval <int> Export snapshot CSVs every N steps, 0=off (default: 0)\n"
        << "  --snapshot-dir <path>     Directory for snapshot CSVs (default: results/snapshots)\n";
}

} // namespace thermal
