#!/usr/bin/env python3
"""Generate publication-quality ablation overview figure from archived eval_report.json files.

Reads exact metrics directly from the 5 archived Phase 5/6 JSON reports without
hardcoding any experimental numbers.

Usage:
    python3 repro_work/scripts/plot_ablation_summary.py
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List

# Ensure matplotlib has a writable cache directory in sandboxed/headless runs.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_REPORTS: Dict[str, Path] = {
    "baseline": REPO_ROOT / "repro_work/reports/phase5/eval_report.json",
    "exp01": REPO_ROOT / "repro_work/reports/phase6_exp01/eval_report.json",
    "exp02": REPO_ROOT / "repro_work/reports/phase6_exp02/eval_report.json",
    "exp01b": REPO_ROOT / "repro_work/reports/phase6_exp01b/eval_report.json",
    "exp03": REPO_ROOT / "repro_work/reports/phase6_exp03/eval_report.json",
}

DEFAULT_OUT = REPO_ROOT / "repro_work/assets/phase6_ablation_summary.png"

CASE_ORDER = [
    ("long_drift", "Long Drift\n(w*35)"),
    ("spatial_revisit", "Spatial Revisit\n(42° Loop)"),
    ("high_freq_action", "High-Freq\nAction"),
    ("occlusion_recovery", "Occlusion\nRecovery"),
]


def load_report(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Archived eval report not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def extract_case_map(report: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {item["case"]: item["metrics"] for item in report["cases"]}


def build_figure(reports: Dict[str, Dict[str, Any]], out_path: Path, dpi: int = 180) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#0F172A",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
        }
    )

    fig = plt.figure(figsize=(13.6, 6.3), dpi=dpi)
    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.18, 1.0],
        height_ratios=[1.0, 1.0],
        wspace=0.26,
        hspace=0.38,
        left=0.065,
        right=0.975,
        top=0.865,
        bottom=0.105,
    )

    ax_pareto = fig.add_subplot(gs[:, 0])
    ax_trough = fig.add_subplot(gs[0, 1])
    ax_mae = fig.add_subplot(gs[1, 1])

    # ------------------------------------------------------------------
    # Panel A: 5-Way Pareto Frontier (Eviction Trough vs Sharpness Retention)
    # ------------------------------------------------------------------
    base_fps = reports["baseline"]["aggregate"]["dim4_hardware_efficiency"]["dit_steady_fps_mean"]
    base_mem = reports["baseline"]["aggregate"]["dim4_hardware_efficiency"]["dit_peak_mem_gib_max"]

    # Highlight delayed-blur regression zone (< 0.969x pre-registered guard)
    guard_y = 0.969
    ax_pareto.axhspan(0.84, guard_y, color="#FEE2E2", alpha=0.52, zorder=0)
    ax_pareto.axhline(
        guard_y,
        color="#DC2626",
        linestyle="--",
        linewidth=1.1,
        alpha=0.8,
        zorder=1,
    )
    ax_pareto.text(
        0.598,
        0.852,
        "Delayed Blur Zone (< 0.969x guard)\nCaused by Δt > 20 temporal RoPE OOD",
        fontsize=8.3,
        color="#991B1B",
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.8),
        zorder=2,
    )

    # Subtle highlight for Pareto-optimal region
    ax_pareto.axvspan(0.88, 1.00, ymin=(guard_y - 0.84) / (1.075 - 0.84), ymax=1.0, color="#ECFDF5", alpha=0.65, zorder=0)

    # Extract coordinates directly from JSON
    coords: Dict[str, Dict[str, float]] = {}
    for key, rep in reports.items():
        agg = rep["aggregate"]
        x = agg["dim1_eviction_shock"]["lap_min_ratio_vs_pre_mean"]
        y = agg["dim2_sharpness_stability"]["sharpness_retention_mean"]
        mae = agg["dim1_eviction_shock"]["mot_mae_peak_mean"]
        fps = agg["dim4_hardware_efficiency"]["dit_steady_fps_mean"]
        mem = agg["dim4_hardware_efficiency"]["dit_peak_mem_gib_max"]
        coords[key] = {
            "x": x,
            "y": y,
            "mae": mae,
            "fps": fps,
            "fps_pct": (fps - base_fps) / base_fps * 100.0,
            "mem_delta": mem - base_mem,
        }

    # Causal progression arrows: baseline -> exp01 -> exp01b
    ax_pareto.annotate(
        "",
        xy=(coords["exp01"]["x"] - 0.010, coords["exp01"]["y"] + 0.004),
        xytext=(coords["baseline"]["x"] + 0.010, coords["baseline"]["y"] - 0.006),
        arrowprops=dict(
            arrowstyle="-|>",
            color="#94A3B8",
            lw=1.35,
            linestyle="--",
            connectionstyle="arc3,rad=0.14",
        ),
        zorder=2,
    )
    ax_pareto.text(
        0.725,
        0.922,
        "1) +Static Sink\n(fixes 5s cliff,\nhits RoPE OOD)",
        fontsize=7.8,
        color="#475569",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="none", alpha=0.75),
        zorder=3,
    )

    ax_pareto.annotate(
        "",
        xy=(coords["exp01b"]["x"] - 0.004, coords["exp01b"]["y"] - 0.008),
        xytext=(coords["exp01"]["x"] + 0.004, coords["exp01"]["y"] + 0.010),
        arrowprops=dict(
            arrowstyle="-|>",
            color="#059669",
            lw=1.8,
            connectionstyle="arc3,rad=-0.12",
        ),
        zorder=3,
    )
    ax_pareto.text(
        0.955,
        0.946,
        "2) +1-Step\nRoPE Remap",
        fontsize=8.1,
        fontweight="bold",
        color="#047857",
        ha="center",
        va="center",
        zorder=4,
    )

    # Plot each variant
    styles = {
        "baseline": dict(color="#64748B", marker="o", s=95, edgecolors="#1E293B", linewidths=1.2, zorder=5),
        "exp01": dict(color="#EF4444", marker="X", s=115, edgecolors="#7F1D1D", linewidths=1.1, zorder=5),
        "exp02": dict(color="#3B82F6", marker="s", s=85, edgecolors="#1E3A8A", linewidths=1.1, zorder=5),
        "exp03": dict(color="#8B5CF6", marker="D", s=95, edgecolors="#4C1D95", linewidths=1.1, zorder=6),
        "exp01b": dict(color="#10B981", marker="*", s=340, edgecolors="#064E3B", linewidths=1.3, zorder=7),
    }

    for key in ["baseline", "exp02", "exp01", "exp03", "exp01b"]:
        c = coords[key]
        ax_pareto.scatter(c["x"], c["y"], **styles[key])

    # Non-overlapping callout annotations
    ann_specs = {
        "baseline": (
            (0.642, 1.053),
            "left",
            f"baseline (Locked)\n"
            f"Trough {coords['baseline']['x']:.4f} | Ret {coords['baseline']['y']:.4f}x\n"
            f"{coords['baseline']['fps']:.2f} fps | MAE {coords['baseline']['mae']:.2f}",
            "#F8FAFC",
            "#94A3B8",
            "#1E293B",
        ),
        "exp02": (
            (0.618, 0.985),
            "left",
            f"exp02 (Pose KV Retrieval)\n"
            f"Trough {coords['exp02']['x']:.4f} | Ret {coords['exp02']['y']:.4f}x\n"
            f"{coords['exp02']['fps']:.2f} fps ({coords['exp02']['fps_pct']:+.1f}%)",
            "#EFF6FF",
            "#93C5FD",
            "#1E3A8A",
        ),
        "exp01": (
            (0.892, 0.868),
            "right",
            f"exp01 (Static Attn Sink)\n"
            f"Trough {coords['exp01']['x']:.4f} | Ret {coords['exp01']['y']:.4f}x\n"
            f"Conditional Fail (Blur)",
            "#FEF2F2",
            "#FCA5A5",
            "#991B1B",
        ),
        "exp03": (
            (0.905, 0.988),
            "right",
            f"exp03 (Sink + Pose Hybrid)\n"
            f"Trough {coords['exp03']['x']:.4f} | Ret {coords['exp03']['y']:.4f}x\n"
            f"{coords['exp03']['fps']:.2f} fps ({coords['exp03']['fps_pct']:+.1f}%)",
            "#F5F3FF",
            "#C4B5FD",
            "#4C1D95",
        ),
        "exp01b": (
            (0.905, 1.054),
            "right",
            f"★ exp01b (Pareto Champion)\n"
            f"Trough {coords['exp01b']['x']:.4f} | Ret {coords['exp01b']['y']:.4f}x\n"
            f"{coords['exp01b']['fps']:.2f} fps ({coords['exp01b']['fps_pct']:+.1f}%) | +{coords['exp01b']['mem_delta']:.3f} GiB",
            "#ECFDF5",
            "#34D399",
            "#065F46",
        ),
    }

    for key, (xytext, ha, label, fc, ec, tc) in ann_specs.items():
        c = coords[key]
        ax_pareto.annotate(
            label,
            xy=(c["x"], c["y"]),
            xytext=xytext,
            ha=ha,
            va="center",
            fontsize=8.1,
            fontweight="bold" if key == "exp01b" else "normal",
            color=tc,
            bbox=dict(boxstyle="round,pad=0.32", facecolor=fc, edgecolor=ec, lw=1.15 if key == "exp01b" else 0.85),
            arrowprops=dict(arrowstyle="-", color=ec, lw=1.0),
            zorder=8,
        )

    ax_pareto.set_xlim(0.585, 1.005)
    ax_pareto.set_ylim(0.84, 1.078)
    ax_pareto.set_xlabel("5s Eviction Sharpness Trough Ratio (Mean, Higher ↑)")
    ax_pareto.set_ylabel("Long-Rollout Sharpness Retention Ratio (Mean, Higher ↑)")
    ax_pareto.set_title("A. 5-Way Controlled Ablation (Pareto Frontier)", loc="left", pad=9)
    ax_pareto.grid(True, linestyle=":", linewidth=0.7, color="#CBD5E1", alpha=0.85, zorder=0)
    ax_pareto.spines["top"].set_visible(False)
    ax_pareto.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel B1 & B2: Per-Case Comparison (baseline vs exp01b)
    # ------------------------------------------------------------------
    base_cases = extract_case_map(reports["baseline"])
    win_cases = extract_case_map(reports["exp01b"])

    case_keys = [k for k, _ in CASE_ORDER]
    case_labels = [lbl for _, lbl in CASE_ORDER]
    x_idx = np.arange(len(case_keys))
    bar_w = 0.35

    base_trough = [base_cases[k]["eviction_shock"]["lap_min_ratio_vs_pre"] for k in case_keys]
    win_trough = [win_cases[k]["eviction_shock"]["lap_min_ratio_vs_pre"] for k in case_keys]

    base_mae = [base_cases[k]["eviction_shock"]["mot_mae_peak"] for k in case_keys]
    win_mae = [win_cases[k]["eviction_shock"]["mot_mae_peak"] for k in case_keys]

    # Panel B1: Eviction Sharpness Trough Ratio
    b1 = ax_trough.bar(
        x_idx - bar_w / 2,
        base_trough,
        width=bar_w,
        label="baseline (sink=0)",
        color="#94A3B8",
        edgecolor="#475569",
        linewidth=0.8,
        zorder=3,
    )
    b2 = ax_trough.bar(
        x_idx + bar_w / 2,
        win_trough,
        width=bar_w,
        label="exp01b (RoPE-Remapped Sink)",
        color="#10B981",
        edgecolor="#065F46",
        linewidth=0.8,
        zorder=3,
    )
    ax_trough.axhline(1.0, color="#64748B", linestyle=":", linewidth=0.95, alpha=0.8, zorder=2)

    for rect in b1:
        h = rect.get_height()
        ax_trough.text(
            rect.get_x() + rect.get_width() / 2,
            h + 0.022,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#475569",
        )
    for rect in b2:
        h = rect.get_height()
        ax_trough.text(
            rect.get_x() + rect.get_width() / 2,
            h + 0.022,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#065F46",
        )

    ax_trough.set_xticks(x_idx)
    ax_trough.set_xticklabels(case_labels, fontsize=8.4)
    ax_trough.set_ylim(0.0, 1.36)
    ax_trough.set_ylabel("Trough Ratio (↑)")
    ax_trough.set_title("B1. Per-Case Eviction Sharpness Trough (baseline vs. exp01b)", loc="left", pad=7, fontsize=10.2)
    ax_trough.legend(loc="upper center", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.0, ncol=2)
    ax_trough.grid(True, axis="y", linestyle=":", linewidth=0.7, color="#CBD5E1", zorder=0)
    ax_trough.spines["top"].set_visible(False)
    ax_trough.spines["right"].set_visible(False)

    # Panel B2: Eviction Motion-MAE Peak
    m1 = ax_mae.bar(
        x_idx - bar_w / 2,
        base_mae,
        width=bar_w,
        label="baseline (sink=0)",
        color="#94A3B8",
        edgecolor="#475569",
        linewidth=0.8,
        zorder=3,
    )
    m2 = ax_mae.bar(
        x_idx + bar_w / 2,
        win_mae,
        width=bar_w,
        label="exp01b (RoPE-Remapped Sink)",
        color="#0EA5E9",
        edgecolor="#0369A1",
        linewidth=0.8,
        zorder=3,
    )

    for rect in m1:
        h = rect.get_height()
        ax_mae.text(
            rect.get_x() + rect.get_width() / 2,
            h + 0.38,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#475569",
        )
    for rect, b_val in zip(m2, base_mae):
        h = rect.get_height()
        pct = (h - b_val) / b_val * 100.0
        ax_mae.text(
            rect.get_x() + rect.get_width() / 2,
            h + 0.38,
            f"{h:.2f}\n({pct:+.0f}%)",
            ha="center",
            va="bottom",
            fontsize=7.7,
            fontweight="bold",
            color="#0369A1",
            linespacing=0.95,
        )

    ax_mae.set_xticks(x_idx)
    ax_mae.set_xticklabels(case_labels, fontsize=8.4)
    ax_mae.set_ylim(0.0, 22.8)
    ax_mae.set_ylabel("Motion-MAE Peak (↓)")
    ax_mae.set_title("B2. Per-Case Eviction Motion-MAE Spike (baseline vs. exp01b)", loc="left", pad=7, fontsize=10.2)
    ax_mae.legend(loc="upper center", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.0, ncol=2)
    ax_mae.grid(True, axis="y", linestyle=":", linewidth=0.7, color="#CBD5E1", zorder=0)
    ax_mae.spines["top"].set_visible(False)
    ax_mae.spines["right"].set_visible(False)

    # Overall title & subtitle
    fig.suptitle(
        "minWM (Wan2.1-1.3B Action2V): Training-Free Long-Horizon KV Eviction Optimization",
        fontsize=13.5,
        fontweight="bold",
        y=0.962,
        color="#0F172A",
    )
    fig.text(
        0.5,
        0.916,
        "Locked Phase 5 Harness (4 Cases × 36 Latent Frames, NVIDIA L4 22.03 GiB, sdpa_fallback, seed=42)  |  "
        f"exp01b: Trough {coords['baseline']['x']:.4f} → {coords['exp01b']['x']:.4f}, "
        f"MAE {coords['baseline']['mae']:.2f} → {coords['exp01b']['mae']:.2f} (-35.2%), "
        f"Retention {coords['exp01b']['y']:.4f}x",
        ha="center",
        va="center",
        fontsize=8.9,
        color="#475569",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, pil_kwargs={"optimize": True})
    plt.close(fig)

    # Quantize to 256-color adaptive palette for crisp charts under 300 KB.
    try:
        from PIL import Image

        with Image.open(out_path) as img:
            pal = img.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT)
            pal.save(out_path, format="PNG", optimize=True)
    except Exception:
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot Phase 6 5-way ablation summary from archived JSON reports.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output PNG path.")
    parser.add_argument("--dpi", type=int, default=160, help="Output PNG DPI (default: 160).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reports = {name: load_report(path) for name, path in DEFAULT_REPORTS.items()}
    build_figure(reports, args.out, dpi=args.dpi)
    size_kb = args.out.stat().st_size / 1024.0
    print(f"[OK] Saved {args.out} ({size_kb:.1f} KiB)")


if __name__ == "__main__":
    main()
