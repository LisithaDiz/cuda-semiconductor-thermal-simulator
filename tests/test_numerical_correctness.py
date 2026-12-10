#!/usr/bin/env python3
"""End-to-end CLI, numerical CSV agreement, and visualization validation tests."""

import os
import subprocess
import sys
import tempfile

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THERMAL_SIM = os.path.join(PROJECT_ROOT, "build", "thermal_sim")
VISUALIZE_PY = os.path.join(PROJECT_ROOT, "python", "visualize.py")


def load_csv_grid(path: str) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", comments="#", dtype=np.float64)


def run_cmd(cmd, expect_ok=True):
    res = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
    if expect_ok and res.returncode != 0:
        raise AssertionError(
            f"Command failed unexpectedly ({res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    if not expect_ok and res.returncode == 0:
        raise AssertionError(
            f"Command succeeded when failure was expected: {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout}"
        )
    return res


def main() -> int:
    assert os.path.isfile(THERMAL_SIM), f"Missing binary: {THERMAL_SIM}"

    with tempfile.TemporaryDirectory() as tmp:
        cpu_csv = os.path.join(tmp, "cpu.csv")
        cuda_csv = os.path.join(tmp, "cuda.csv")
        shared_csv = os.path.join(tmp, "shared.csv")
        stats_csv = os.path.join(tmp, "stats.csv")
        snap_dir = os.path.join(tmp, "snaps")

        # 1. Run CPU, CPU-OMP, CUDA, and CUDA-Shared CLI simulations with identical inputs
        common = ["--nx", "96", "--ny", "80", "--steps", "200", "--stats-interval", "50"]
        omp_csv = os.path.join(tmp, "omp.csv")
        run_cmd([THERMAL_SIM, "--solver", "cpu", *common, "--output", cpu_csv, "--stats-output", stats_csv])
        run_cmd([THERMAL_SIM, "--solver", "cpu-omp", *common, "--output", omp_csv])
        run_cmd([THERMAL_SIM, "--solver", "cuda", *common, "--output", cuda_csv])
        run_cmd([
            THERMAL_SIM, "--solver", "cuda-shared", *common,
            "--snapshot-interval", "100", "--snapshot-dir", snap_dir,
            "--output", shared_csv,
        ])

        g_cpu = load_csv_grid(cpu_csv)
        g_omp = load_csv_grid(omp_csv)
        g_cuda = load_csv_grid(cuda_csv)
        g_shared = load_csv_grid(shared_csv)

        assert g_cpu.shape == (80, 96), f"Unexpected CSV shape: {g_cpu.shape}"
        diff_omp = float(np.max(np.abs(g_cpu - g_omp)))
        diff_cuda = float(np.max(np.abs(g_cpu - g_cuda)))
        diff_shared = float(np.max(np.abs(g_cpu - g_shared)))
        assert diff_omp < 1e-9, f"CPU vs CPU-OMP CSV diff too large: {diff_omp}"
        assert diff_cuda < 1e-9, f"CPU vs CUDA CSV diff too large: {diff_cuda}"
        assert diff_shared < 1e-9, f"CPU vs CUDA-shared CSV diff too large: {diff_shared}"
        print(
            f"[PASS] CLI CSV agreement: max|CPU-OMP|={diff_omp:.3e} K, "
            f"max|CPU-CUDA|={diff_cuda:.3e} K, max|CPU-Shared|={diff_shared:.3e} K"
        )

        # 1b. Verify nonlinear temperature-dependent silicon alpha(T) CLI agreement & sharper hotspot
        nl_cpu_csv = os.path.join(tmp, "nl_cpu.csv")
        nl_cuda_csv = os.path.join(tmp, "nl_cuda.csv")
        nl_shared_csv = os.path.join(tmp, "nl_shared.csv")
        const_hot_csv = os.path.join(tmp, "const_hot.csv")
        nl_args = ["--nx", "80", "--ny", "80", "--steps", "250", "--hotspot-temp", "500", "--hotspot-radius", "10"]
        run_cmd([THERMAL_SIM, "--solver", "cpu", *nl_args, "--output", const_hot_csv])
        run_cmd([THERMAL_SIM, "--solver", "cpu", *nl_args, "--temp-dependent", "--output", nl_cpu_csv])
        run_cmd([THERMAL_SIM, "--solver", "cuda", *nl_args, "--temp-dependent", "--output", nl_cuda_csv])
        run_cmd([THERMAL_SIM, "--solver", "cuda-shared", *nl_args, "--temp-dependent", "--output", nl_shared_csv])

        g_const_hot = load_csv_grid(const_hot_csv)
        g_nl_cpu = load_csv_grid(nl_cpu_csv)
        g_nl_cuda = load_csv_grid(nl_cuda_csv)
        g_nl_shared = load_csv_grid(nl_shared_csv)
        assert float(np.max(np.abs(g_nl_cpu - g_nl_cuda))) < 1e-9
        assert float(np.max(np.abs(g_nl_cpu - g_nl_shared))) < 1e-9
        assert float(np.max(g_nl_shared)) > float(np.max(g_const_hot)) + 5.0
        print(
            f"[PASS] Nonlinear alpha(T) CLI agreement & sharper hotspot: "
            f"const_max={np.max(g_const_hot):.2f} K vs alpha(T)_max={np.max(g_nl_shared):.2f} K"
        )

        # 2. Verify CLI stability rejection & invalid input rejection
        bad_dt = run_cmd([THERMAL_SIM, "--solver", "cpu", "--nx", "32", "--ny", "32", "--dt", "1.0"], expect_ok=False)
        assert "stability" in bad_dt.stderr.lower(), f"Expected stability error, got: {bad_dt.stderr}"
        run_cmd([THERMAL_SIM, "--solver", "cpu", "--nx", "2", "--ny", "32"], expect_ok=False)
        run_cmd([THERMAL_SIM, "--solver", "cpu", "--steps", "-1"], expect_ok=False)
        run_cmd([THERMAL_SIM, "--solver", "cpu", "--initial-temp", "-50"], expect_ok=False)
        run_cmd([THERMAL_SIM, "--unknown-flag"], expect_ok=False)
        print("[PASS] CLI stability and invalid-argument rejection")

        # 3. Verify visualization script on valid outputs & error handling on bad files
        heatmap_png = os.path.join(tmp, "heatmap.png")
        evo_png = os.path.join(tmp, "evolution.png")
        gif_path = os.path.join(tmp, "diffusion.gif")
        stats_png = os.path.join(tmp, "stats.png")

        run_cmd([
            sys.executable, VISUALIZE_PY,
            "--input", shared_csv,
            "--output", heatmap_png,
            "--snapshot-dir", snap_dir,
            "--evolution-output", evo_png,
            "--animate", gif_path,
            "--stats", stats_csv,
            "--stats-output", stats_png,
        ])
        for artifact in [heatmap_png, evo_png, gif_path, stats_png]:
            assert os.path.isfile(artifact) and os.path.getsize(artifact) > 1000, f"Missing/empty plot: {artifact}"
        print("[PASS] Python visualization generated heatmap, evolution panel, GIF, and stats plot")

        # Malformed & missing CSV tests for visualize.py
        run_cmd([sys.executable, VISUALIZE_PY, "--input", os.path.join(tmp, "missing.csv")], expect_ok=False)
        bad_csv = os.path.join(tmp, "bad.csv")
        with open(bad_csv, "w", encoding="utf-8") as f:
            f.write("not,a,number\n1,2,bad\n")
        run_cmd([sys.executable, VISUALIZE_PY, "--input", bad_csv], expect_ok=False)
        print("[PASS] Python visualization rejects missing/malformed CSV cleanly")

    print("\nAll Python integration and numerical validation tests PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
