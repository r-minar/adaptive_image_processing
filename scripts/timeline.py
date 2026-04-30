#!/usr/bin/env python3
"""
Per-step timeline plots for a single run's metrics CSV.

Reads one or more per-step CSVs produced by run.py (the
_METRICS_COLUMNS schema in sim/simulation.py) and writes one PNG
per metric panel against the step index t. The pipeline level
panel is drawn as a step plot so escalation / de-escalation
events are visible at a glance.

Inputs
* one or more CSV paths, OR
* a directory containing per-mode CSVs (adaptive.csv, lvl0.csv,
  ...) — every CSV is overlaid in each panel with a distinct
  color and label.

Output
* one PNG per panel under --out-dir (default:
  <csv_stem>_timeline/ next to a single CSV input, or
  <dir>/timeline/ for a directory input). Filenames are slugified
  panel titles (e.g. pose_error.png, pipeline_level.png).

Usage
    python3 scripts/timeline.py output/monotonic/seed_78/adaptive.csv
    python3 scripts/timeline.py output/monotonic/seed_78
    python3 scripts/timeline.py run_a/adaptive.csv run_b/adaptive.csv \\
        --out-dir compare_timeline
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
    "lines.linewidth": 1.1,
    "savefig.dpi": 200,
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
    sns.set_theme(context="paper", style="whitegrid",
                  palette="colorblind", font_scale=0.85)
    plt.rcParams.update(_RC_PARAMS)


def _label_for(csv_path: Path) -> str:
    stem = csv_path.stem
    return stem[3:] if stem.startswith("lvl") and stem[3:].isdigit() else stem


def _color_for(label: str):
    if label in _PALETTE:
        return _PALETTE[label]
    if label.isdigit():
        return plt.get_cmap("tab10")(int(label) % 10)
    return None


def _expand_inputs(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        if p.is_dir():
            for csv in sorted(p.glob("*.csv")):
                if csv.stem in {"summary", "metrics"} \
                        or csv.stem.endswith("_per_seed"):
                    continue
                out.append(csv)
        else:
            out.append(p)
    return out


def _wrap(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _load(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "true_x" in df and "est_x" in df:
        df["pos_err"] = np.hypot(df["true_x"] - df["est_x"],
                                 df["true_y"] - df["est_y"])
    if "true_theta" in df and "est_theta" in df:
        df["heading_err"] = _wrap(
            df["est_theta"].to_numpy() - df["true_theta"].to_numpy())
    if "peak_rss_kb" in df:
        df["peak_rss_mb"] = df["peak_rss_kb"] / 1024.0
    if "total_ops" in df:
        df["total_ops_m"] = df["total_ops"] / 1e6
    return df


# (slug, descriptive title, axis label, [(col, legend label, kind), ...])
# kind is "line" for plt.plot, "step" for a where="post" step plot.
_PANELS: list[tuple[str, str, str, list[tuple[str, str, str]]]] = [
    ("pose_error", "Localization error over time", "m / rad",
     [("pos_err", "position error (m)", "line"),
      ("heading_err", "heading error (rad)", "line")]),
    ("posterior_uncertainty",
     "Filter posterior uncertainty over time", "trace cov",
     [("uncertainty_pre", "pre-update", "line"),
      ("uncertainty_post", "post-update", "line")]),
    ("pipeline_level", "Pipeline level chosen per step", "level",
     [("level", "level", "step")]),
    ("observations",
     "Detection counts per step (assigned / missed / false)", "count",
     [("obs_visible_assigned", "assigned (good)", "line"),
      ("obs_missed_visible", "missed visible", "line"),
      ("obs_false_assignments", "false assignments", "line")]),
    ("compute_cost", "Pipeline CPU cost per step", "ms",
     [("pipeline_cpu_ms", "pipeline", "line")]),
    ("memory_ops", "Peak RSS and analytical ops per step",
     "MB / Mops",
     [("peak_rss_mb", "peak RSS (MB)", "line"),
      ("total_ops_m", "ops (M)", "line")]),
    ("sensor_noise", "Sensor shot-noise level over time", "noise_a",
     [("noise_a", "noise_a", "line")]),
]


_LINESTYLES = ("-", "--", ":", "-.")


def _series_style(flabel: str, col_label: str, multi: bool,
                  n_cols: int, col_idx: int) -> tuple[str, object, str]:
    base_color = _color_for(flabel)
    if multi and n_cols == 1:
        return flabel, base_color, "-"
    if multi:
        ls = _LINESTYLES[col_idx % len(_LINESTYLES)]
        return f"{flabel} · {col_label}", base_color, ls
    return col_label, None, "-"


def _draw_panel(ax, frames, panel_title: str, ylabel: str,
                cols: list[tuple[str, str, str]]) -> None:
    multi = len(frames) > 1
    ax.set_title(panel_title)
    ax.set_ylabel(ylabel)
    for flabel, df in frames:
        t = df["t"].to_numpy()
        for ci, (col, col_label, kind) in enumerate(cols):
            if col not in df.columns:
                continue
            label, color, ls = _series_style(flabel, col_label, multi,
                                             len(cols), ci)
            if kind == "step":
                ax.step(t, df[col].to_numpy(), where="post",
                        color=color, label=label, linestyle=ls)
            else:
                ax.plot(t, df[col].to_numpy(),
                        color=color, label=label, linestyle=ls)
    if any(c[0] == "level" for c in cols):
        ymax = max((int(df["level"].max()) for _, df in frames
                    if "level" in df.columns), default=0)
        ax.set_yticks(range(0, ymax + 1))
    ax.set_xlabel("step t")
    handles, labels = ax.get_legend_handles_labels()
    if len(handles) > 1:
        ax.legend(handles, labels, loc="upper center",
                  bbox_to_anchor=(0.5, -0.22), ncol=len(handles),
                  framealpha=0.9, borderpad=0.3)


def render_panels(frames: list[tuple[str, pd.DataFrame]],
                  out_dir: Path,
                  suptitle: str | None = None) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for slug, panel_title, ylabel, cols in _PANELS:
        fig, ax = plt.subplots(figsize=(10, 3.2))
        _draw_panel(ax, frames, panel_title, ylabel, cols)
        if suptitle:
            fig.suptitle(suptitle, fontsize=9)
        path = out_dir / f"{slug}.png"
        fig.savefig(path)
        plt.close(fig)
        written.append(path)
    return written


def _default_out_dir(inputs: list[Path], csvs: list[Path]) -> Path:
    if len(inputs) == 1 and inputs[0].is_dir():
        return inputs[0] / "timeline"
    if len(csvs) == 1:
        return csvs[0].with_name(csvs[0].stem + "_timeline")
    return Path("timeline")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: parse args, load CSVs, render per-panel PNGs."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", type=Path,
                        help="CSV paths or run directories.")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Directory for the per-panel PNGs.")
    parser.add_argument("--suptitle", type=str, default=None,
                        help=("Optional figure suptitle drawn above the "
                              "panel title (e.g. a run identifier). "
                              "Off by default."))
    args = parser.parse_args(argv)

    csvs = _expand_inputs(args.inputs)
    if not csvs:
        print("No CSVs found in inputs.", file=sys.stderr)
        return 1

    _apply_style()
    frames = [(_label_for(p), _load(p)) for p in csvs]

    out_dir = args.out_dir or _default_out_dir(args.inputs, csvs)
    written = render_panels(frames, out_dir, suptitle=args.suptitle)
    for p in written:
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
