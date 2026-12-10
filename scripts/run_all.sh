#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -d "${PROJECT_ROOT}/.venv/bin" ]]; then
    export PATH="${PROJECT_ROOT}/.venv/bin:${PATH}"
fi
if [[ -d "/usr/local/cuda/bin" ]]; then
    export PATH="/usr/local/cuda/bin:${PATH}"
fi

cd "${PROJECT_ROOT}"

echo "=== 1. Build Project ==="
"${SCRIPT_DIR}/build.sh"

echo ""
echo "=== 2. Run C++ and CUDA Tests ==="
ctest --test-dir build --output-on-failure

echo ""
echo "=== 3. Run Python Numerical & Visualization Integration Tests ==="
python3 tests/test_numerical_correctness.py

echo ""
echo "=== 4. Run Simulation & Generate Visualizations ==="
"${SCRIPT_DIR}/run.sh"

echo ""
echo "=== 5. Run CPU vs CUDA Benchmark Suite & Generate Plots ==="
./build/thermal_sim --benchmark --steps 1000 --output results/benchmark_results.csv
python3 python/plot_benchmark.py --input results/benchmark_results.csv --output-dir results

echo ""
echo "All build, test, simulation, visualization, and benchmark steps completed successfully!"
