#!/usr/bin/env python3
"""Visualize 2D temperature fields, evolution snapshots, and statistics."""

import argparse
import csv
import glob
import os
import sys
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np


def load_temperature_csv(filepath: str) -> Tuple[Dict[str, str], np.ndarray]:
    """Load temperature CSV with '# key: value' metadata header and 2D grid."""
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Temperature CSV file not found: {filepath}")

    metadata: Dict[str, str] = {}
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                body = stripped[1:].strip()
                if ":" in body:
                    key, val = body.split(":", 1)
                    metadata[key.strip()] = val.strip()
            else:
                break

    try:
        data = np.loadtxt(filepath, delimiter=",", comments="#", dtype=np.float64)
    except Exception as exc:
        raise ValueError(f"Malformed CSV temperature data in '{filepath}': {exc}") from exc

    if data.ndim != 2 or data.shape[0] < 3 or data.shape[1] < 3:
        raise ValueError(
            f"Expected a 2D temperature grid (>= 3x3) in '{filepath}', got shape {data.shape}"
        )

    if not np.all(np.isfinite(data)):
        raise ValueError(f"Non-finite temperature values detected in '{filepath}'")

    if "nx" in metadata and "ny" in metadata:
        try:
            exp_nx = int(metadata["nx"])
            exp_ny = int(metadata["ny"])
        except ValueError as exc:
            raise ValueError(f"Invalid nx/ny metadata in '{filepath}': {exc}") from exc
        if data.shape != (exp_ny, exp_nx):
            raise ValueError(
                f"Grid shape mismatch in '{filepath}': header says ({exp_ny}, {exp_nx}), "
                f"data has {data.shape}"
            )

    return metadata, data


def physical_extent_mm(metadata: Dict[str, str], shape: Tuple[int, int]) -> List[float]:
    """Compute [xmin, xmax, ymin, ymax] in millimeters from grid spacing metadata."""
    ny, nx = shape
    dx_m = float(metadata.get("dx_m", "1e-4"))
    dy_m = float(metadata.get("dy_m", "1e-4"))
    width_mm = nx * dx_m * 1e3
    height_mm = ny * dy_m * 1e3
    return [0.0, width_mm, 0.0, height_mm]


def plot_single_heatmap(filepath: str, output_png: str) -> None:
    """Render and save a high-resolution 2D temperature heatmap PNG."""
    metadata, grid = load_temperature_csv(filepath)
    extent = physical_extent_mm(metadata, grid.shape)

    t_min = float(np.min(grid))
    t_max = float(np.max(grid))
    t_mean = float(np.mean(grid))
    solver = metadata.get("solver", "unknown")
    step = metadata.get("step", "?")
    time_ms = float(metadata.get("time_s", "0")) * 1e3

    fig, ax = plt.subplots(figsize=(8, 6.5), dpi=150)
    im = ax.imshow(
        grid,
        origin="lower",
        extent=extent,
        cmap="inferno",
        aspect="equal",
        interpolation="bilinear",
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.03)
    cbar.set_label("Temperature (K)", fontsize=11)

    ax.set_xlabel("X Position (mm)", fontsize=11)
    ax.set_ylabel("Y Position (mm)", fontsize=11)
    ax.set_title(
        f"2D Semiconductor Heat Diffusion ({solver})\n"
        f"Grid: {grid.shape[1]}x{grid.shape[0]} | Step {step} | t = {time_ms:.2f} ms",
        fontsize=12,
        fontweight="bold",
    )

    stats_text = f"Min: {t_min:.2f} K\nMax: {t_max:.2f} K\nMean: {t_mean:.2f} K"
    ax.text(
        0.02,
        0.98,
        stats_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9.5,
        color="white",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="black", alpha=0.65, edgecolor="none"),
    )

    os.makedirs(os.path.dirname(output_png) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_png, dpi=300)
    plt.close(fig)
    print(f"Saved heatmap: {output_png}")


def load_snapshots(snapshot_dir: str) -> List[Tuple[Dict[str, str], np.ndarray]]:
    """Load sorted snapshot CSV files from snapshot_dir."""
    if not os.path.isdir(snapshot_dir):
        raise FileNotFoundError(f"Snapshot directory not found: {snapshot_dir}")
    files = sorted(glob.glob(os.path.join(snapshot_dir, "step_*.csv")))
    if not files:
        files = sorted(glob.glob(os.path.join(snapshot_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(f"No snapshot CSV files found in: {snapshot_dir}")
    return [load_temperature_csv(fp) for fp in files]


def plot_snapshot_evolution(snapshot_dir: str, output_png: str) -> None:
    """Create a multi-panel figure showing thermal diffusion over time."""
    snapshots = load_snapshots(snapshot_dir)
    if len(snapshots) > 6:
        indices = np.linspace(0, len(snapshots) - 1, 6, dtype=int)
        chosen = [snapshots[i] for i in indices]
    else:
        chosen = snapshots

    vmin = min(float(np.min(g)) for _, g in chosen)
    vmax = max(float(np.max(g)) for _, g in chosen)

    ncols = min(3, len(chosen))
    nrows = (len(chosen) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4.0 * nrows), squeeze=False)

    last_im = None
    for idx, (meta, grid) in enumerate(chosen):
        r, c = divmod(idx, ncols)
        ax = axes[r][c]
        extent = physical_extent_mm(meta, grid.shape)
        last_im = ax.imshow(
            grid,
            origin="lower",
            extent=extent,
            cmap="inferno",
            vmin=vmin,
            vmax=vmax,
            aspect="equal",
        )
        step = meta.get("step", "?")
        time_ms = float(meta.get("time_s", "0")) * 1e3
        ax.set_title(f"Step {step} (t = {time_ms:.2f} ms)\nMax = {np.max(grid):.1f} K", fontsize=10)
        ax.set_xlabel("X (mm)", fontsize=9)
        ax.set_ylabel("Y (mm)", fontsize=9)

    for idx in range(len(chosen), nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r][c].axis("off")

    fig.subplots_adjust(right=0.88, hspace=0.35, wspace=0.25)
    cbar_ax = fig.add_axes([0.91, 0.15, 0.025, 0.7])
    cbar = fig.colorbar(last_im, cax=cbar_ax)
    cbar.set_label("Temperature (K)", fontsize=11)

    solver = chosen[0][0].get("solver", "unknown")
    fig.suptitle(f"Thermal Diffusion Time Evolution ({solver})", fontsize=13, fontweight="bold")

    os.makedirs(os.path.dirname(output_png) or ".", exist_ok=True)
    fig.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved multi-snapshot evolution plot: {output_png}")


def create_diffusion_animation(snapshot_dir: str, output_gif: str, fps: int = 4) -> None:
    """Generate an animated GIF of the 2D temperature field over time."""
    snapshots = load_snapshots(snapshot_dir)
    vmin = min(float(np.min(g)) for _, g in snapshots)
    vmax = max(float(np.max(g)) for _, g in snapshots)

    meta0, grid0 = snapshots[0]
    extent = physical_extent_mm(meta0, grid0.shape)

    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=120)
    im = ax.imshow(
        grid0,
        origin="lower",
        extent=extent,
        cmap="inferno",
        vmin=vmin,
        vmax=vmax,
        aspect="equal",
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.03)
    cbar.set_label("Temperature (K)", fontsize=10)
    ax.set_xlabel("X Position (mm)", fontsize=10)
    ax.set_ylabel("Y Position (mm)", fontsize=10)
    title = ax.set_title("", fontsize=11, fontweight="bold")

    def update(frame_idx: int):
        meta, grid = snapshots[frame_idx]
        im.set_data(grid)
        step = meta.get("step", str(frame_idx))
        time_ms = float(meta.get("time_s", "0")) * 1e3
        title.set_text(
            f"Heat Diffusion | Step {step} | t = {time_ms:.2f} ms | Max = {np.max(grid):.2f} K"
        )
        return [im, title]

    anim = animation.FuncAnimation(
        fig, update, frames=len(snapshots), interval=int(1000 / max(1, fps)), blit=False
    )
    os.makedirs(os.path.dirname(output_gif) or ".", exist_ok=True)
    anim.save(output_gif, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    print(f"Saved diffusion animation: {output_gif}")


def plot_stats_history(stats_csv: str, output_png: str) -> None:
    """Plot min, max, and mean temperature trajectories from stats CSV."""
    if not os.path.isfile(stats_csv):
        raise FileNotFoundError(f"Stats CSV file not found: {stats_csv}")

    steps: List[int] = []
    times_ms: List[float] = []
    t_min: List[float] = []
    t_max: List[float] = []
    t_mean: List[float] = []

    with open(stats_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"step", "time_s", "min_temp_K", "max_temp_K", "mean_temp_K"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"Malformed stats CSV header in '{stats_csv}'")
        for row in reader:
            steps.append(int(row["step"]))
            times_ms.append(float(row["time_s"]) * 1e3)
            t_min.append(float(row["min_temp_K"]))
            t_max.append(float(row["max_temp_K"]))
            t_mean.append(float(row["mean_temp_K"]))

    if not steps:
        raise ValueError(f"No data rows found in stats CSV '{stats_csv}'")

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    ax.plot(times_ms, t_max, label="Max Temperature (Hotspot)", linewidth=2.2, color="#d62728")
    ax.plot(times_ms, t_mean, label="Mean Temperature", linewidth=2.0, color="#ff7f0e")
    ax.plot(times_ms, t_min, label="Min Temperature", linewidth=2.0, color="#1f77b4")

    ax.set_xlabel("Simulation Time (ms)", fontsize=11)
    ax.set_ylabel("Temperature (K)", fontsize=11)
    ax.set_title("Thermal Hotspot Relaxation Over Time", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=10)

    os.makedirs(os.path.dirname(output_png) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_png, dpi=300)
    plt.close(fig)
    print(f"Saved stats plot: {output_png}")


def plot_model_comparison(const_csv: str, nl_csv: str, output_png: str) -> None:
    """Compare constant-alpha vs temperature-dependent silicon alpha(T) fields."""
    meta_c, grid_c = load_temperature_csv(const_csv)
    meta_n, grid_n = load_temperature_csv(nl_csv)
    if grid_c.shape != grid_n.shape:
        raise ValueError(
            f"Comparison grid shapes differ: {grid_c.shape} vs {grid_n.shape}"
        )

    extent = physical_extent_mm(meta_n, grid_n.shape)
    vmin = min(float(np.min(grid_c)), float(np.min(grid_n)))
    vmax = max(float(np.max(grid_c)), float(np.max(grid_n)))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0), dpi=150)

    # Panel 1: Constant alpha
    im0 = axes[0].imshow(
        grid_c, origin="lower", extent=extent, cmap="inferno", vmin=vmin, vmax=vmax, aspect="equal"
    )
    axes[0].set_title(
        f"Constant Diffusivity α\nPeak = {np.max(grid_c):.2f} K",
        fontsize=11,
        fontweight="bold",
    )
    axes[0].set_xlabel("X Position (mm)", fontsize=10)
    axes[0].set_ylabel("Y Position (mm)", fontsize=10)
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04).set_label("T (K)")

    # Panel 2: Temperature-dependent silicon alpha(T)
    gamma = meta_n.get("alpha_exponent", "1.3")
    im1 = axes[1].imshow(
        grid_n, origin="lower", extent=extent, cmap="inferno", vmin=vmin, vmax=vmax, aspect="equal"
    )
    axes[1].set_title(
        f"Silicon α(T) ∝ (T_ref/T)^{gamma}\nPeak = {np.max(grid_n):.2f} K "
        f"(+{np.max(grid_n) - np.max(grid_c):.2f} K)",
        fontsize=11,
        fontweight="bold",
    )
    axes[1].set_xlabel("X Position (mm)", fontsize=10)
    axes[1].set_ylabel("Y Position (mm)", fontsize=10)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04).set_label("T (K)")

    # Panel 3: 1D Centerline cross-section
    mid_y = grid_c.shape[0] // 2
    x_mm = np.linspace(extent[0], extent[1], grid_c.shape[1])
    axes[2].plot(x_mm, grid_c[mid_y, :], "--", color="#1f77b4", linewidth=2.0, label="Constant α")
    axes[2].plot(x_mm, grid_n[mid_y, :], "-", color="#d62728", linewidth=2.2, label=f"Silicon α(T) (γ={gamma})")
    axes[2].fill_between(
        x_mm,
        grid_c[mid_y, :],
        grid_n[mid_y, :],
        where=(grid_n[mid_y, :] >= grid_c[mid_y, :]),
        color="#d62728",
        alpha=0.15,
        label="Hotter core (lower k(T))",
    )
    axes[2].set_title("Centerline Profile (Sharper Hotspot)", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("X Position (mm)", fontsize=10)
    axes[2].set_ylabel("Temperature (K)", fontsize=10)
    axes[2].grid(True, linestyle="--", alpha=0.4)
    axes[2].legend(fontsize=9)

    step = meta_n.get("step", "?")
    time_ms = float(meta_n.get("time_s", "0")) * 1e3
    fig.suptitle(
        f"Effect of Temperature-Dependent Silicon Thermal Conductivity (Step {step}, t = {time_ms:.2f} ms)",
        fontsize=13,
        fontweight="bold",
    )

    os.makedirs(os.path.dirname(output_png) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_png, dpi=300)
    plt.close(fig)
    print(f"Saved model comparison plot: {output_png}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Visualize 2D semiconductor heat diffusion simulation outputs."
    )
    parser.add_argument("--input", help="Path to a single temperature snapshot CSV")
    parser.add_argument("--output", default="results/temperature_heatmap.png",
                        help="Output PNG path for single heatmap")
    parser.add_argument("--snapshot-dir", help="Directory containing step_*.csv snapshots")
    parser.add_argument("--evolution-output", default="results/temperature_evolution.png",
                        help="Output PNG path for multi-snapshot panel")
    parser.add_argument("--animate", help="Optional output GIF path for time-evolution animation")
    parser.add_argument("--fps", type=int, default=4, help="Animation frame rate (default: 4)")
    parser.add_argument("--stats", help="Optional path to time-series stats CSV")
    parser.add_argument("--stats-output", default="results/temperature_stats.png",
                        help="Output PNG path for temperature-vs-time plot")
    parser.add_argument("--compare-const", help="Constant-alpha CSV for side-by-side comparison")
    parser.add_argument("--compare-nonlinear", help="Temperature-dependent alpha(T) CSV for comparison")
    parser.add_argument("--compare-output", default="results/temp_dependent_comparison.png",
                        help="Output PNG path for constant-vs-alpha(T) comparison")

    args = parser.parse_args()
    has_compare = bool(args.compare_const and args.compare_nonlinear)
    if bool(args.compare_const) != bool(args.compare_nonlinear):
        parser.error("Provide both --compare-const and --compare-nonlinear together")
    if not args.input and not args.snapshot_dir and not args.stats and not has_compare:
        parser.error("Provide at least one of --input, --snapshot-dir, --stats, or --compare-*")

    try:
        if args.input:
            plot_single_heatmap(args.input, args.output)
        if args.snapshot_dir:
            plot_snapshot_evolution(args.snapshot_dir, args.evolution_output)
            if args.animate:
                create_diffusion_animation(args.snapshot_dir, args.animate, fps=args.fps)
        if args.stats:
            plot_stats_history(args.stats, args.stats_output)
        if has_compare:
            plot_model_comparison(args.compare_const, args.compare_nonlinear, args.compare_output)
    except Exception as exc:
        print(f"Visualization error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
