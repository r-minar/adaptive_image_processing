#!/usr/bin/env python3
"""
Cost-vs-accuracy Pareto plots over any number of run folders.
Generalizes the pareto.png panel from
scripts/analyze_two_runs.py to N runs and produces three plots:
mean CPU (ms), mean peak RSS (MB), and mean ops (M) -- each on the
x-axis against RMSE position error (m) on the y-axis.

Inputs
* one or more run directories via --run DIR (repeatable) or
  positional args, OR
* a parent directory via --runs-dir DIR whose immediate
  subdirectories are each treated as a run.

Each run directory contains per-mode per-step CSVs from run.py
(adaptive.csv, 0.csv/lvl0.csv, etc.). Modes are
auto-discovered as the union across folders.

Outputs (all written under --out-dir):

* metrics.csv       One row per (run, mode) with mean total
                        cpu_ms, mean pipeline_cpu_ms, mean
                        detection_cpu_ms, mean peak_rss_mb, mean
                        ops_M, RMSE, mean level.
* pareto_<axis>.png Per-mode mean +/- std cross over runs, for
                        axis in {cpu, cpu_pipeline,
                        cpu_detection, rss, ops}.
* scatter_<axis>.pngPer-(run, mode) markers; adaptive as a star,
                        fixed-level modes as circles.
* bar_cpu_stacked.png  Stacked bar per mode: pipeline CPU
                           segment + detection CPU segment summing to
                           total mean CPU. Error bar marks std of the
                           total across runs.
* bar_cpu_grouped.png  Grouped bar per mode: pipeline bar beside
                           detection bar with per-run dot overlay.

The CPU axis is split because cpu_ms from run.py sums
pipeline-stage CPU and downstream detector CPU. Pipeline CPU is
monotonic in mode (mode N runs strictly more stages than mode N-1).
Detection CPU is not monotonic -- a noisy or contrast-enhanced
intermediate image can produce many spurious blob candidates,
inflating detector cost. cpu_pipeline and cpu_detection
isolate those two effects.

Modes follow a nested-stage convention: mode N runs pipeline stages
1..N, so mode 2 includes mode 1's work plus stage 2. adaptive
chooses across modes per-step.

Usage:
    python3 scripts/pareto_plots.py \\
        --runs-dir output \\
        --out-dir output/pareto

    python3 scripts/pareto_plots.py \\
        --run output/seed_42 --run output/seed_44 --run output/seed_48 \\
        --out-dir output/pareto

Schema expected on each per-step CSV: at minimum true_x, true_y,
est_x, est_y. Plots that depend on a missing column (e.g. no
cpu_ms) are skipped with a warning.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


_RC_PARAMS: dict = {
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.4,
    "lines.linewidth": 1.2,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "figure.constrained_layout.use": True,
}

_PALETTE = {
    "adaptive": "#d62728",
    "0": "#7f7f7f",
    "1": "#1f77b4",
    "2": "#2ca02c",
    "3": "#ff7f0e",
    "4": "#9467bd",
    "5": "#8c564b",
}


def _apply_style() -> None:
    sns.set_theme(
        context="paper",
        style="whitegrid",
        palette="colorblind",
        font_scale=0.85,
    )
    plt.rcParams.update(_RC_PARAMS)


def _color_for(mode: str):
    if mode in _PALETTE:
        return _PALETTE[mode]
    if mode.isdigit():
        idx = int(mode) % 10
        return plt.get_cmap("tab10")(idx)
    return "#444444"


def _discover_modes(folder: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for csv in sorted(folder.glob("*.csv")):
        stem = csv.stem
        if stem in {"summary", "summary_per_seed", "metrics"} \
                or stem.endswith("_per_seed") \
                or stem.startswith("comparison_summary"):
            continue
        key = stem[3:] if stem.startswith("lvl") else stem
        found[key] = csv
    return found


def _ordered_modes(modes: set[str]) -> list[str]:
    # adaptive first, then numeric levels ascending.
    out: list[str] = []
    if "adaptive" in modes:
        out.append("adaptive")
    rest = sorted((m for m in modes if m != "adaptive"),
                  key=lambda x: (0, int(x)) if x.isdigit() else (1, x),)
    out.extend(rest)
    return out


def _label_for(mode: str, mean_level: float | None) -> str:
    if mode == "adaptive":
        if mean_level is not None and np.isfinite(mean_level):
            return (f"adaptive "
                    f"($\\overline{{\\mathcal{{L}}}}={mean_level:.2f}$)")
        return "adaptive"
    if mode.isdigit():
        return f"$\\mathcal{{L}}{{=}}{mode}$"
    return mode


def _discover_runs(folders: list[Path], parent: Path | None) -> list[Path]:
    runs = list(folders)
    if parent is not None:
        for child in sorted(parent.iterdir()):
            if not child.is_dir():
                continue
            if not _discover_modes(child):
                continue
            runs.append(child)
    # De-dup while preserving order.
    seen: set[Path] = set()
    unique: list[Path] = []
    for r in runs:
        rp = r.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        unique.append(r)
    return unique


def _per_run_metrics(folders: list[Path]) -> pd.DataFrame:
    rows = []
    for folder in folders:
        mode_paths = _discover_modes(folder)
        if not mode_paths:
            print(f"  ! no per-mode CSVs found in {folder}",
                  file=sys.stderr)
            continue
        for mode, path in mode_paths.items():
            df = pd.read_csv(path)
            dx = (df["true_x"] - df["est_x"]).to_numpy()
            dy = (df["true_y"] - df["est_y"]).to_numpy()
            err = np.sqrt(dx ** 2 + dy ** 2)
            rows.append({
                "run": folder.name,
                "mode": mode,
                "rmse_xy_m": float(np.sqrt(np.mean(err ** 2))),
                "mean_cpu_ms": (float(df["cpu_ms"].mean())
                                if "cpu_ms" in df.columns
                                else float("nan")),
                "mean_pipeline_cpu_ms":
                    (float(df["pipeline_cpu_ms"].mean())
                     if "pipeline_cpu_ms" in df.columns
                     else float("nan")),
                "mean_detection_cpu_ms":
                    (float(df["detection_cpu_ms"].mean())
                     if "detection_cpu_ms" in df.columns
                     else float("nan")),
                "mean_rss_mb": (float(df["peak_rss_kb"].mean()) / 1024.0
                                if "peak_rss_kb" in df.columns
                                else float("nan")),
                "mean_ops_M": (float(df["total_ops"].mean()) / 1.0e6
                               if "total_ops" in df.columns
                               else float("nan")),
                "mean_level": (float(df["level"].mean())
                               if "level" in df.columns
                               else float("nan")),
            })
    return pd.DataFrame(rows)


def plot_pareto(metrics: pd.DataFrame, x_col: str, x_label: str,
                title: str, out: Path) -> bool:
    """Generic Pareto: x_col vs rmse_xy_m, one marker per (mode, run).

    Returns True if a plot was written, False if the metric column is
    entirely missing.
    """
    if metrics.empty or x_col not in metrics.columns:
        return False
    sub_all = metrics.dropna(subset=[x_col])
    if sub_all.empty:
        print(f"  ! no data for {x_col}; skipping {out.name}",
              file=sys.stderr)
        return False

    modes = _ordered_modes(set(sub_all["mode"].unique()))
    fig, ax = plt.subplots(figsize=(4.6, 3.2))

    for mode in modes:
        sub = sub_all[sub_all["mode"] == mode]
        if sub.empty:
            continue
        color = _color_for(str(mode))

        ax.scatter(
            sub[x_col], sub["rmse_xy_m"],
            s=18, color=color, alpha=0.45, edgecolor="none",
            zorder=2,
        )

        x_mean = float(sub[x_col].mean())
        y_mean = float(sub["rmse_xy_m"].mean())
        x_err = (float(sub[x_col].std(ddof=0))
                 if len(sub) > 1 else None)
        y_err = (float(sub["rmse_xy_m"].std(ddof=0))
                 if len(sub) > 1 else None)
        ax.errorbar(
            x_mean, y_mean,
            xerr=x_err, yerr=y_err,
            marker="o", ms=7, color=color, ecolor=color,
            elinewidth=0.9, capsize=2.5, lw=0,
            zorder=3,
        )

        mean_level = (float(sub["mean_level"].mean())
                      if mode == "adaptive" else None)
        ax.annotate(
            _label_for(str(mode), mean_level),
            (x_mean, y_mean),
            xytext=(5, 5), textcoords="offset points",
            fontsize=8, color=color,
        )

    ax.set_xlabel(x_label)
    ax.set_ylabel("RMSE position error (m)")
    ax.set_title(title)

    fig.savefig(out)
    plt.close(fig)
    return True


def plot_scatter(metrics: pd.DataFrame, x_col: str, x_label: str,
                 title: str, out: Path) -> bool:
    """Per-(run, mode) scatter of x_col vs RMSE.

    Adaptive is drawn as a star; fixed-level modes as circles.

    Returns True if a plot was written, False otherwise.
    """
    if metrics.empty or x_col not in metrics.columns:
        return False
    sub_all = metrics.dropna(subset=[x_col])
    if sub_all.empty:
        print(f"  ! no data for {x_col}; skipping {out.name}",
              file=sys.stderr)
        return False

    fig, ax = plt.subplots(figsize=(4.6, 3.2))

    # Per-(run, mode) markers, colored by mode.
    for mode in _ordered_modes(set(sub_all["mode"].unique())):
        sub = sub_all[sub_all["mode"] == mode]
        if sub.empty:
            continue
        color = _color_for(str(mode))
        is_adaptive = mode == "adaptive"
        ax.scatter(
            sub[x_col], sub["rmse_xy_m"],
            s=110 if is_adaptive else 45,
            marker="*" if is_adaptive else "o",
            color=color,
            edgecolor="black", linewidths=0.6,
            alpha=0.9, zorder=3,
            label=_label_for(str(mode), None),
        )

    ax.set_xlabel(x_label)
    ax.set_ylabel("RMSE position error (m)")
    ax.set_title(title)
    handles, labels = ax.get_legend_handles_labels()
    if len(handles) > 1:
        ax.legend(handles, labels, loc="upper center",
                  bbox_to_anchor=(0.5, -0.22), ncol=len(handles),
                  frameon=False, fontsize=7)

    fig.savefig(out)
    plt.close(fig)
    return True


def plot_cpu_bar_stacked(metrics: pd.DataFrame, out: Path) -> bool:
    """Stacked bar per mode: pipeline CPU (bottom) + detection CPU (top).

    Heights are mean across runs; an error bar on the total marks std
    of total CPU across runs. Reveals which modes are dominated by
    pipeline cost vs detector cost.
    """
    needed = ["mean_pipeline_cpu_ms", "mean_detection_cpu_ms"]
    if any(c not in metrics.columns for c in needed):
        return False
    sub = metrics.dropna(subset=needed)
    if sub.empty:
        print(f"  ! no pipeline/detection data; skipping {out.name}",
              file=sys.stderr)
        return False

    modes = _ordered_modes(set(sub["mode"].unique()))
    pipe_means = [float(sub[sub["mode"] == m]["mean_pipeline_cpu_ms"].mean())
                  for m in modes]
    det_means = [float(sub[sub["mode"] == m]["mean_detection_cpu_ms"].mean())
                 for m in modes]
    total_stds = [float((sub[sub["mode"] == m]["mean_pipeline_cpu_ms"]
                         + sub[sub["mode"] == m]["mean_detection_cpu_ms"]
                         ).std(ddof=0))
                  if (sub["mode"] == m).sum() > 1 else 0.0
                  for m in modes]
    totals = [p + d for p, d in zip(pipe_means, det_means, strict=False)]

    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    x = np.arange(len(modes))
    ax.bar(x, pipe_means, color="#4C72B0",
           edgecolor="black", linewidth=0.4, label="pipeline")
    ax.bar(x, det_means, bottom=pipe_means, color="#DD8452",
           edgecolor="black", linewidth=0.4, label="detection")
    ax.errorbar(x, totals, yerr=total_stds,
                fmt="none", ecolor="black", elinewidth=0.7,
                capsize=2.5, zorder=4)

    ax.set_xticks(x)
    ax.set_xticklabels([_label_for(m, None) for m in modes])
    ax.set_ylabel("mean CPU per step (ms)")
    ax.set_title("CPU breakdown by mode (pipeline vs detection)")
    handles, labels = ax.get_legend_handles_labels()
    if len(handles) > 1:
        ax.legend(handles, labels, loc="upper center",
                  bbox_to_anchor=(0.5, -0.18), ncol=len(handles),
                  frameon=False)

    fig.savefig(out)
    plt.close(fig)
    return True


def plot_cpu_bar_grouped(metrics: pd.DataFrame, out: Path) -> bool:
    """Grouped bar per mode: pipeline CPU beside detection CPU.

    Easier than the stacked view for directly comparing the pipeline
    bar vs the detection bar within a single mode. Faint per-run dots
    overlaid for variability.
    """
    needed = ["mean_pipeline_cpu_ms", "mean_detection_cpu_ms"]
    if any(c not in metrics.columns for c in needed):
        return False
    sub = metrics.dropna(subset=needed)
    if sub.empty:
        print(f"  ! no pipeline/detection data; skipping {out.name}",
              file=sys.stderr)
        return False

    modes = _ordered_modes(set(sub["mode"].unique()))
    width = 0.38
    x = np.arange(len(modes))

    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for offset, col, color, label in (
        (-width / 2, "mean_pipeline_cpu_ms", "#4C72B0", "pipeline"),
        (+width / 2, "mean_detection_cpu_ms", "#DD8452", "detection"),
    ):
        means = [float(sub[sub["mode"] == m][col].mean()) for m in modes]
        stds = [float(sub[sub["mode"] == m][col].std(ddof=0))
                if (sub["mode"] == m).sum() > 1 else 0.0
                for m in modes]
        ax.bar(x + offset, means, width=width, color=color,
               edgecolor="black", linewidth=0.4, label=label,
               yerr=stds, ecolor="black",
               error_kw={"elinewidth": 0.7, "capsize": 2.0})
        # Per-run dots over each bar.
        for i, m in enumerate(modes):
            vals = sub[sub["mode"] == m][col].to_numpy()
            ax.scatter(np.full_like(vals, x[i] + offset, dtype=float),
                       vals, s=10, color="black", alpha=0.4,
                       edgecolor="none", zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels([_label_for(m, None) for m in modes])
    ax.set_ylabel("mean CPU per step (ms)")
    ax.set_title("Pipeline vs detection CPU, side by side")
    handles, labels = ax.get_legend_handles_labels()
    if len(handles) > 1:
        ax.legend(handles, labels, loc="upper center",
                  bbox_to_anchor=(0.5, -0.18), ncol=len(handles),
                  frameon=False)

    fig.savefig(out)
    plt.close(fig)
    return True


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="CPU / RSS / ops Pareto plots over N run folders."
    )
    p.add_argument(
        "--run", action="append", type=Path, default=[],
        metavar="DIR",
        help="Run directory (repeatable). Each contains per-mode CSVs.",
    )
    p.add_argument(
        "--runs-dir", type=Path, default=None, metavar="DIR",
        help="Parent directory whose immediate subdirectories are runs.",
    )
    p.add_argument(
        "runs", nargs="*", type=Path,
        help="Additional run directories (positional, optional).",
    )
    p.add_argument(
        "--out-dir", type=Path, required=True,
        help="Directory to write metrics.csv and the three Pareto PNGs.",
    )
    args = p.parse_args(argv)

    if args.runs_dir is not None and not args.runs_dir.is_dir():
        print(f"--runs-dir is not a directory: {args.runs_dir}",
              file=sys.stderr)
        return 2
    folders = _discover_runs(list(args.run) + list(args.runs),
                             args.runs_dir)
    if not folders:
        p.error(
            "no run folders found. Provide --run, positional dirs, "
            "or --runs-dir."
        )
    bad = [f for f in folders if not f.is_dir()]
    if bad:
        for f in bad:
            print(f"not a directory: {f}", file=sys.stderr)
        return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _apply_style()

    metrics = _per_run_metrics(folders)
    if metrics.empty:
        print("No usable per-mode CSVs found.", file=sys.stderr)
        return 1

    print(f"Folders ({len(folders)}): "
          f"{', '.join(f.name for f in folders)}")
    print(f"Modes: "
          f"{', '.join(_ordered_modes(set(metrics['mode'].unique())))}")

    metrics_path = args.out_dir / "metrics.csv"
    metrics.to_csv(metrics_path, index=False, float_format="%.4f")
    print(f"Wrote {metrics_path}")

    n_runs = metrics["run"].nunique()
    cost_specs = [
        ("cpu", "mean_cpu_ms",
         "mean total CPU per step (pipeline + detection, ms)",
         "total CPU"),
        ("cpu_pipeline", "mean_pipeline_cpu_ms",
         "mean pipeline CPU per step (ms)", "pipeline CPU"),
        ("cpu_detection", "mean_detection_cpu_ms",
         "mean detection CPU per step (ms)", "detection CPU"),
        ("rss", "mean_rss_mb", "mean peak RSS (MB)", "RSS"),
        ("ops", "mean_ops_M", "mean ops per step (M)", "ops"),
    ]
    for tag, x_col, x_label, axis_name in cost_specs:
        pareto_out = args.out_dir / f"pareto_{tag}.png"
        if plot_pareto(metrics, x_col, x_label,
                       f"Cost vs accuracy ({axis_name} axis, "
                       f"{n_runs} runs)",
                       pareto_out):
            print(f"Wrote {pareto_out}")
        scatter_out = args.out_dir / f"scatter_{tag}.png"
        if plot_scatter(metrics, x_col, x_label,
                        f"Per-run scatter ({axis_name} axis, "
                        f"{n_runs} runs)",
                        scatter_out):
            print(f"Wrote {scatter_out}")

    bar_stacked = args.out_dir / "bar_cpu_stacked.png"
    if plot_cpu_bar_stacked(metrics, bar_stacked):
        print(f"Wrote {bar_stacked}")
    bar_grouped = args.out_dir / "bar_cpu_grouped.png"
    if plot_cpu_bar_grouped(metrics, bar_grouped):
        print(f"Wrote {bar_grouped}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
