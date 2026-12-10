#!/usr/bin/env python3
"""Plot CPU vs CUDA vs Shared-Memory benchmark results from benchmark_results.csv."""

import argparse
import csv
import os
import sys
from collections import defaultdict
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REQUIRED_COLS = {
    "grid_size",
    "nx",
    "ny",
    "steps",
    "solver",
    "precision",
    "kernel_ms",
    "end_to_end_ms",
    "h2d_ms",
    "d2h_ms",
    "speedup_kernel_vs_cpu",
    "speedup_e2e_vs_cpu",
    "gcells_per_sec_kernel",
    "max_abs_err_vs_cpu",
}


def load_benchmark_csv(filepath: str) -> List[Dict[str, str]]:
    """Read benchmark CSV rows skipping '#' metadata comment lines."""
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Benchmark CSV file not found: {filepath}")

    lines: List[str] = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip() and not line.lstrip().startswith("#"):
                lines.append(line)

    if len(lines) < 2:
        raise ValueError(f"Benchmark CSV '{filepath}' has no data rows")

    reader = csv.DictReader(lines)
    if reader.fieldnames is None or not REQUIRED_COLS.issubset(set(reader.fieldnames)):
        raise ValueError(f"Benchmark CSV '{filepath}' is missing required columns")

    return list(reader)


def plot_benchmarks(rows: List[Dict[str, str]], output_dir: str) -> None:
    """Generate runtime, speedup, and FP64-vs-FP32 comparison figures."""
    os.makedirs(output_dir, exist_ok=True)

    # Group rows by solver
    by_solver: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_solver[row["solver"]].append(row)
    for s in by_solver:
        by_solver[s].sort(key=lambda r: int(r["nx"]))

    grid_labels = [r["grid_size"] for r in by_solver["cpu"]]
    x = np.arange(len(grid_labels))

    # 1. FP64 Runtime comparison (CPU 1T vs CPU OpenMP vs CUDA Basic vs CUDA Shared)
    fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=150)
    fp64_solvers = [
        ("cpu", "CPU 1-Thread (FP64)", "o-", "#2ca02c"),
        ("cpu-omp", "CPU OpenMP Multi-Thread (FP64)", "D-", "#ff7f0e"),
        ("cuda", "CUDA Basic Kernel (FP64)", "s-", "#1f77b4"),
        ("cuda", "CUDA Basic End-to-End (FP64)", "s--", "#6baed6"),
        ("cuda-shared", "CUDA Shared Kernel (FP64)", "^-", "#d62728"),
        ("cuda-shared", "CUDA Shared End-to-End (FP64)", "^--", "#fb6a4a"),
    ]
    for solver_key, label, fmt, color in fp64_solvers:
        if solver_key not in by_solver:
            continue
        col = "end_to_end_ms" if "End-to-End" in label else "kernel_ms"
        vals = [float(r[col]) for r in by_solver[solver_key]]
        ax.plot(x, vals, fmt, label=label, color=color, linewidth=2.0, markersize=7)

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(grid_labels, fontsize=10)
    ax.set_xlabel("Grid Size (nx x ny)", fontsize=11)
    ax.set_ylabel("Execution Time (ms, log scale)", fontsize=11)
    ax.set_title("FP64 Execution Time: CPU (1T & OpenMP) vs CUDA Basic vs CUDA Shared", fontsize=12, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(fontsize=9)
    fig.tight_layout()
    runtime_png = os.path.join(output_dir, "benchmark_runtime.png")
    fig.savefig(runtime_png, dpi=300)
    plt.close(fig)
    print(f"Saved runtime plot: {runtime_png}")

    # 2. Speedup vs Single-Thread CPU (OpenMP CPU, CUDA Basic, CUDA Shared)
    fig, ax = plt.subplots(figsize=(9.0, 5.4), dpi=150)
    omp_kern = [float(r["speedup_kernel_vs_cpu"]) for r in by_solver.get("cpu-omp", [])]
    cuda_kern = [float(r["speedup_kernel_vs_cpu"]) for r in by_solver.get("cuda", [])]
    cuda_e2e = [float(r["speedup_e2e_vs_cpu"]) for r in by_solver.get("cuda", [])]
    shared_kern = [float(r["speedup_kernel_vs_cpu"]) for r in by_solver.get("cuda-shared", [])]
    shared_e2e = [float(r["speedup_e2e_vs_cpu"]) for r in by_solver.get("cuda-shared", [])]

    width = 0.16 if omp_kern else 0.2
    if omp_kern:
        ax.bar(x - 2.0 * width, omp_kern, width, label="CPU OpenMP (Multi-Thread)", color="#ff7f0e")
        ax.bar(x - 1.0 * width, cuda_kern, width, label="CUDA Basic (Kernel)", color="#1f77b4")
        ax.bar(x + 0.0 * width, cuda_e2e, width, label="CUDA Basic (End-to-End)", color="#6baed6")
        ax.bar(x + 1.0 * width, shared_kern, width, label="CUDA Shared (Kernel)", color="#d62728")
        ax.bar(x + 2.0 * width, shared_e2e, width, label="CUDA Shared (End-to-End)", color="#fb6a4a")
    else:
        if cuda_kern:
            ax.bar(x - 1.5 * width, cuda_kern, width, label="CUDA Basic (Kernel)", color="#1f77b4")
            ax.bar(x - 0.5 * width, cuda_e2e, width, label="CUDA Basic (End-to-End)", color="#6baed6")
        if shared_kern:
            ax.bar(x + 0.5 * width, shared_kern, width, label="CUDA Shared (Kernel)", color="#d62728")
            ax.bar(x + 1.5 * width, shared_e2e, width, label="CUDA Shared (End-to-End)", color="#fb6a4a")

    ax.axhline(1.0, color="black", linestyle=":", linewidth=1.2, label="CPU 1-Thread Baseline (1.0x)")
    ax.set_xticks(x)
    ax.set_xticklabels(grid_labels, fontsize=10)
    ax.set_xlabel("Grid Size (nx x ny)", fontsize=11)
    ax.set_ylabel("Speedup vs 1-Thread CPU (x)", fontsize=11)
    ax.set_title("FP64 Speedup vs 1-Thread CPU: OpenMP Multi-Thread vs GTX 1650 GPU", fontsize=12, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=9)
    fig.tight_layout()
    speedup_png = os.path.join(output_dir, "benchmark_speedup.png")
    fig.savefig(speedup_png, dpi=300)
    plt.close(fig)
    print(f"Saved speedup plot: {speedup_png}")

    # 3. FP64 vs FP32 GPU Kernel Comparison (clearly distinguished from FP64 reference)
    if "cuda-fp32" in by_solver and "cuda-shared-fp32" in by_solver:
        fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=150)
        series = [
            ("cpu", "CPU 1-Thread (FP64)", "o-", "#2ca02c"),
            ("cpu-omp", "CPU OpenMP Multi-Thread (FP64)", "D-", "#ff7f0e"),
            ("cuda", "CUDA Basic (FP64)", "s-", "#1f77b4"),
            ("cuda-shared", "CUDA Shared (FP64)", "^-", "#d62728"),
            ("cuda-fp32", "CUDA Basic (FP32 Extension)", "s--", "#9467bd"),
            ("cuda-shared-fp32", "CUDA Shared (FP32 Extension)", "^--", "#e377c2"),
        ]
        for key, label, fmt, color in series:
            if key in by_solver:
                vals = [float(r["kernel_ms"]) for r in by_solver[key]]
                ax.plot(x, vals, fmt, label=label, color=color, linewidth=2.0, markersize=7)

        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(grid_labels, fontsize=10)
        ax.set_xlabel("Grid Size (nx x ny)", fontsize=11)
        ax.set_ylabel("Kernel / Compute Time (ms, log scale)", fontsize=11)
        ax.set_title("Precision Study: FP64 Reference vs FP32 Extension on GTX 1650", fontsize=12, fontweight="bold")
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.legend(fontsize=9)
        fig.tight_layout()
        prec_png = os.path.join(output_dir, "benchmark_fp64_vs_fp32.png")
        fig.savefig(prec_png, dpi=300)
        plt.close(fig)
        print(f"Saved FP64 vs FP32 plot: {prec_png}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate benchmark comparison plots from CSV.")
    parser.add_argument("--input", default="results/benchmark_results.csv",
                        help="Path to benchmark_results.csv")
    parser.add_argument("--output-dir", default="results",
                        help="Directory to write benchmark PNG plots")
    args = parser.parse_args()

    try:
        rows = load_benchmark_csv(args.input)
        plot_benchmarks(rows, args.output_dir)
    except Exception as exc:
        print(f"Benchmark plotting error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
