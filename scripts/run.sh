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

if [[ ! -x "${PROJECT_ROOT}/build/thermal_sim" ]]; then
    "${SCRIPT_DIR}/build.sh"
fi

echo "Running default 2D thermal diffusion simulation (cuda-shared, 256x256, 1000 steps)..."
./build/thermal_sim \
    --config config/default.json \
    --solver cuda-shared \
    --stats-interval 50 \
    --stats-output results/temperature_stats.csv \
    --snapshot-interval 100 \
    --snapshot-dir results/snapshots \
    --output results/temperature_256.csv

echo "Generating visualizations..."
python3 python/visualize.py \
    --input results/temperature_256.csv \
    --output results/temperature_heatmap.png \
    --snapshot-dir results/snapshots \
    --evolution-output results/temperature_evolution.png \
    --animate results/temperature_diffusion.gif \
    --stats results/temperature_stats.csv \
    --stats-output results/temperature_stats.png

echo "Simulation and visualization complete. Outputs saved in results/."
