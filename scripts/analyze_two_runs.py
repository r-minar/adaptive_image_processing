"""
Cross-seed analyzer for two simulator runs. A deeper alternative to
scripts/pareto_plots.py, which aggregates across N runs into
Pareto + bar charts; this script focuses on two specific seeds and
shows posterior consistency, detection-quality timelines, and paired
error traces.

Inputs:

Two run directories, each containing per-mode per-step CSVs produced by
run.py (one CSV per mode, named adaptive.csv, 0.csv,
1.csv, 2.csv, etc., or with the lvl<N> prefix). The script
auto-discovers which modes are present in both folders and analyzes
the intersection.

Outputs:

All written under --out-dir:

  summary.csv                    Phase-stratified summary (rows are
                                     (mode, seed, phase); phases are
                                     all, low_noise, and
                                     high_noise based on the median
                                     of noise_a over each run).

  posterior_consistency.png      Per-mode scatter of sqrt(U_pre) vs
                                     |position error|. Diagnoses whether
                                     the filter's reported uncertainty
                                     tracks its actual error.

  detection_quality.png          Per-mode timeline of
                                     obs_visible_assigned (good),
                                     obs_missed_visible (bad), and
                                     obs_false_assignments (worse), with
                                     the noise_a envelope underlaid.

  snr_level_scatter.png          For adaptive runs only: scatter of
                                     (effective SNR, pipeline level)
                                     across timesteps; reveals which
                                     SNR regimes the policy chose each
                                     level for.

  paired_seed_traces.png         For each mode, the position-error
                                     time series with seed A and seed B
                                     overlaid, plus the noise_a envelope.

  pareto.png                     Cost (mean analytical ops) vs RMSE
                                     position error, one point per
                                     (mode, seed), with adaptive points
                                     annotated by mean level.

Only PNGs and a single summary CSV are produced; no PDF, no HTML.

Usage:

    python3 scripts/analyze_two_runs.py \
        --run-a /path/to/output_seed12  \
        --run-b /path/to/output_seed42  \
        --out-dir /path/to/analysis

Schema expected on each per-step CSV: t, seed, true_x, true_y,
true_theta, est_x, est_y, est_theta, uncertainty_pre,
uncertainty_post, level, level_name, obs_keypoints, obs_assigned,
obs_rejected_gate, obs_unassigned, obs_visible_landmarks,
obs_visible_assigned, obs_missed_visible, obs_false_assignments,
obs_mean_assoc_cost, cpu_ms, peak_rss_kb, total_ops, noise_a
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# ----------------------------------------------------------------------
# Style: paper-tuned matplotlib + seaborn defaults.
# ----------------------------------------------------------------------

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
    "adaptive": "#d62728",  # red, draws the eye
    "0": "#7f7f7f",         # mid gray
    "1": "#1f77b4",         # blue
    "2": "#2ca02c",         # green
    "lvl0": "#7f7f7f",
    "lvl1": "#1f77b4",
    "lvl2": "#2ca02c",
}

_SEED_MARKERS = ["o", "s"]   # seed A, seed B
_SEED_ALPHA = [0.85, 0.55]   # seed A more saturated, B lighter


def _apply_style() -> None:
    sns.set_theme(
        context="paper",
        style="whitegrid",
        palette="colorblind",
        font_scale=0.85,
    )
    plt.rcParams.update(_RC_PARAMS)


def _color_for(mode: str) -> str:
    return _PALETTE.get(mode, "#444444")


# ----------------------------------------------------------------------
# Helpers: SNR derivation, run discovery, phase labelling.
# ----------------------------------------------------------------------


def _snr_max(noise_a: np.ndarray, noise_b: float = 20.0,
             peak: float = 255.0) -> np.ndarray:
    return peak / np.sqrt(noise_a * peak + noise_b)


@dataclass
class Run:
    """Container for one mode of one run."""
    seed_label: str          # 'A' or 'B'
    mode: str                # 'adaptive', '0', '1', '2', etc.
    df: pd.DataFrame         # the per-step CSV, sorted by t

    @property
    def err(self) -> np.ndarray:
        d = self.df
        return np.sqrt((d["true_x"] - d["est_x"]) ** 2
                       + (d["true_y"] - d["est_y"]) ** 2).to_numpy()

    @property
    def sqrt_u_pre(self) -> np.ndarray:
        return np.sqrt(self.df["uncertainty_pre"].to_numpy().clip(min=0))


def _discover_modes(folder: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for csv in sorted(folder.glob("*.csv")):
        stem = csv.stem
        if stem in {"summary", "summary_per_seed"} \
                or stem.endswith("_per_seed"):
            continue
        key = stem[3:] if stem.startswith("lvl") else stem
        found[key] = csv
    return found


def _load_run(folder: Path, seed_label: str) -> dict[str, Run]:
    runs: dict[str, Run] = {}
    for mode, path in _discover_modes(folder).items():
        df = pd.read_csv(path).sort_values("t").reset_index(drop=True)
        runs[mode] = Run(seed_label=seed_label, mode=mode, df=df)
    return runs


def _phase_mask(df: pd.DataFrame) -> dict[str, np.ndarray]:
    # Split a run by noise_a: low (<median) vs high (>=median).
    if "noise_a" not in df.columns:
        n = len(df)
        return {"all": np.ones(n, bool),
                "low_noise": np.ones(n, bool),
                "high_noise": np.zeros(n, bool)}
    a = df["noise_a"].to_numpy()
    median = float(np.median(a))
    low = a < median
    high = ~low
    return {"all": np.ones(len(a), bool),
            "low_noise": low,
            "high_noise": high}


# ----------------------------------------------------------------------
# Summary CSV.
# ----------------------------------------------------------------------


def _summarize(runs_a: dict[str, Run],
               runs_b: dict[str, Run],
               tolerance_m: float = 0.5) -> pd.DataFrame:
    rows = []
    for seed_label, runs in (("A", runs_a), ("B", runs_b)):
        for mode, run in runs.items():
            err = run.err
            phases = _phase_mask(run.df)
            for phase_name, mask in phases.items():
                if not mask.any():
                    continue
                d = run.df.loc[mask]
                e = err[mask]
                rmse = float(np.sqrt(np.mean(e ** 2)))
                row = {
                    "mode": mode,
                    "seed": seed_label,
                    "seed_value": (int(d["seed"].iloc[0])
                                    if "seed" in d.columns
                                       and not d["seed"].isna().all()
                                    else None),
                    "phase": phase_name,
                    "n_steps": int(mask.sum()),
                    "rmse_xy_m": rmse,
                    "mean_err_m": float(np.mean(e)),
                    "p95_err_m": float(np.percentile(e, 95)),
                    "max_err_m": float(np.max(e)),
                    "coverage_le_tol":
                        float(np.mean(e <= tolerance_m)),
                    "mean_cpu_ms":
                        float(d["cpu_ms"].mean())
                            if "cpu_ms" in d else float("nan"),
                    "mean_ops_M":
                        float(d["total_ops"].mean()) / 1.0e6
                            if "total_ops" in d else float("nan"),
                    "mean_rss_mb":
                        float(d["peak_rss_kb"].mean()) / 1024.0
                            if "peak_rss_kb" in d else float("nan"),
                    "mean_level":
                        float(d["level"].mean())
                            if "level" in d else float("nan"),
                    "obs_assigned_per_frame":
                        float(d["obs_assigned"].mean())
                            if "obs_assigned" in d else float("nan"),
                    "obs_missed_per_frame":
                        float(d["obs_missed_visible"].mean())
                            if "obs_missed_visible" in d
                            else float("nan"),
                    "obs_false_per_frame":
                        float(d["obs_false_assignments"].mean())
                            if "obs_false_assignments" in d
                            else float("nan"),
                }
                rows.append(row)
    df = pd.DataFrame(rows)
    df = df.sort_values(
        ["mode", "seed", "phase"],
        key=lambda c: c.map(
            {"all": 0, "low_noise": 1, "high_noise": 2}.get
        ) if c.name == "phase" else c
    ).reset_index(drop=True)
    return df


# ----------------------------------------------------------------------
# Plotters.
# ----------------------------------------------------------------------


def _ordered_modes(modes: set[str]) -> list[str]:
    out = []
    if "adaptive" in modes:
        out.append("adaptive")
    rest = sorted(
        (m for m in modes if m != "adaptive"),
        key=lambda x: (0, int(x)) if x.isdigit() else (1, x)
    )
    out.extend(rest)
    return out


def plot_posterior_consistency(runs_a: dict[str, Run],
                                runs_b: dict[str, Run],
                                out: Path) -> None:
    """sqrt(U_pre) vs |error| per mode, one panel per mode.

    Diagonal y=x reference line. Filter is consistent if points cluster
    around y=x; chronically below means overconfident.
    """
    modes = _ordered_modes(set(runs_a) & set(runs_b))
    n = len(modes)
    fig, axes = plt.subplots(1, n, figsize=(2.4 * n, 2.6),
                             sharey=True, sharex=True)
    if n == 1:
        axes = [axes]
    for ax, mode in zip(axes, modes, strict=False):
        for runs, marker, alpha, label in zip(
            (runs_a, runs_b), _SEED_MARKERS, _SEED_ALPHA, ("A", "B"), strict=False
        ):
            r = runs.get(mode)
            if r is None:
                continue
            ax.scatter(r.sqrt_u_pre, r.err, s=4, marker=marker,
                       alpha=alpha, color=_color_for(mode),
                       label=f"seed {label}", edgecolor="none")
        # y = x reference.
        lim_lo = 0.0
        lim_hi = max(
            ax.get_xlim()[1] if ax.get_xlim()[1] > 0 else 1.0,
            ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 1.0,
        )
        ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi],
                ls="--", color="black", lw=0.6, alpha=0.6,
                label="y = x")
        ax.set_title(f"mode {mode}")
        ax.set_xlabel(r"$\sqrt{U_{pre}}$ (m)")
    axes[0].set_ylabel(r"$\|\mathbf{p}_{err}\|$ (m)")
    handles, labels = axes[-1].get_legend_handles_labels()
    if len(handles) > 1:
        fig.legend(handles, labels, loc="outside lower center",
                   ncol=len(handles), frameon=False)
    fig.suptitle("Posterior consistency check", y=1.02)
    fig.savefig(out)
    plt.close(fig)


def plot_detection_quality(runs_a: dict[str, Run],
                            runs_b: dict[str, Run],
                            out: Path) -> None:
    """Per-mode timeline of detection-quality metrics with noise envelope."""
    modes = _ordered_modes(set(runs_a) & set(runs_b))
    n = len(modes)
    fig, axes = plt.subplots(n, 1, figsize=(7.0, 1.6 * n),
                             sharex=True)
    if n == 1:
        axes = [axes]
    for ax, mode in zip(axes, modes, strict=False):
        for runs, ls, label in zip(
            (runs_a, runs_b), ("-", "--"), ("A", "B"), strict=False
        ):
            r = runs.get(mode)
            if r is None:
                continue
            t = r.df["t"].to_numpy()
            ax.plot(t, r.df.get("obs_visible_assigned",
                                pd.Series(np.zeros(len(t)))),
                    color="#2ca02c", ls=ls, lw=0.9,
                    label=f"assigned {label}" if mode == modes[0]
                          else None)
            ax.plot(t, r.df.get("obs_missed_visible",
                                pd.Series(np.zeros(len(t)))),
                    color="#d62728", ls=ls, lw=0.9,
                    label=f"missed {label}" if mode == modes[0]
                          else None)
            ax.plot(t, r.df.get("obs_false_assignments",
                                pd.Series(np.zeros(len(t)))),
                    color="#9467bd", ls=ls, lw=0.9,
                    label=f"false {label}" if mode == modes[0]
                          else None)
        # Noise envelope (right-axis), gray band.
        ax2 = ax.twinx()
        ax2.grid(False)
        ax2.spines["right"].set_visible(True)
        if "noise_a" in (runs_a.get(mode).df.columns if runs_a.get(mode)
                          is not None else []):
            r0 = runs_a[mode]
            ax2.fill_between(r0.df["t"], 0,
                             r0.df["noise_a"], color="black",
                             alpha=0.06, lw=0)
            ax2.set_ylabel(r"$a$ (shot)", fontsize=8)
        ax.set_ylabel(f"mode {mode}\n(per frame)")
        ax.margins(x=0)
    axes[-1].set_xlabel("timestep")
    handles, labels = axes[0].get_legend_handles_labels()
    if len(handles) > 1:
        fig.legend(handles, labels, loc="outside lower center",
                   ncol=len(handles), frameon=False, fontsize=7)
    fig.suptitle("Detection-quality timeline (assigned / missed / false)",
                 y=1.01)
    fig.savefig(out)
    plt.close(fig)


def plot_snr_level_scatter(runs_a: dict[str, Run],
                            runs_b: dict[str, Run],
                            out: Path) -> None:
    """For adaptive only: (effective SNR, level) scatter + jitter.

    Reveals the SNR regimes where the policy holds each level.
    """
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    drew = False
    for runs, marker, alpha, label in zip(
        (runs_a, runs_b), _SEED_MARKERS, _SEED_ALPHA, ("A", "B"), strict=False
    ):
        r = runs.get("adaptive")
        if r is None or "noise_a" not in r.df.columns \
                or "level" not in r.df.columns:
            continue
        snr = _snr_max(r.df["noise_a"].to_numpy())
        # Vertical jitter on level for legibility.
        rng = np.random.default_rng(42 if label == "A" else 4242)
        lvl_jit = (r.df["level"].to_numpy()
                   + rng.uniform(-0.12, 0.12, size=len(snr)))
        ax.scatter(snr, lvl_jit, s=4, marker=marker, alpha=alpha,
                   color=_color_for("adaptive"),
                   edgecolor="none", label=f"seed {label}")
        drew = True
    if not drew:
        plt.close(fig)
        return
    ax.set_xlabel(r"per-pixel SNR$_{\max}$")
    ax.set_ylabel(r"pipeline level $\ell$")
    ax.set_yticks([0, 1, 2])
    ax.set_title("Adaptive policy: where does each level live?")
    handles, labels = ax.get_legend_handles_labels()
    if len(handles) > 1:
        ax.legend(handles, labels, loc="upper center",
                  bbox_to_anchor=(0.5, -0.22), ncol=len(handles),
                  frameon=False)
    fig.savefig(out)
    plt.close(fig)


def plot_paired_seed_traces(runs_a: dict[str, Run],
                             runs_b: dict[str, Run],
                             out: Path) -> None:
    """Per-mode error timeline with seed A and B overlaid."""
    modes = _ordered_modes(set(runs_a) & set(runs_b))
    n = len(modes)
    fig, axes = plt.subplots(n, 1, figsize=(7.0, 1.5 * n),
                             sharex=True)
    if n == 1:
        axes = [axes]
    for ax, mode in zip(axes, modes, strict=False):
        for runs, ls, alpha, label in zip(
            (runs_a, runs_b), ("-", "-"), (0.85, 0.55), ("A", "B"), strict=False
        ):
            r = runs.get(mode)
            if r is None:
                continue
            ax.plot(r.df["t"], r.err,
                    color=_color_for(mode), ls=ls, lw=0.9, alpha=alpha,
                    label=f"seed {label}" if mode == modes[0] else None)
        # Light noise envelope.
        r0 = runs_a.get(mode)
        if r0 is not None and "noise_a" in r0.df.columns:
            ax2 = ax.twinx()
            ax2.grid(False)
            ax2.fill_between(r0.df["t"], 0,
                             r0.df["noise_a"], color="black",
                             alpha=0.05, lw=0)
            ax2.set_yticks([])
        ax.set_ylabel(f"|err| (m)\nmode {mode}")
        ax.margins(x=0)
    axes[-1].set_xlabel("timestep")
    handles, labels = axes[0].get_legend_handles_labels()
    if len(handles) > 1:
        fig.legend(handles, labels, loc="outside lower center",
                   ncol=len(handles), frameon=False)
    fig.suptitle("Per-step position error, paired across seeds",
                 y=1.01)
    fig.savefig(out)
    plt.close(fig)


def plot_pareto(summary: pd.DataFrame, out: Path) -> None:
    """Pareto: mean ops (M) vs RMSE position error.

    One point per (mode, seed) in the 'all' phase. Adaptive points
    annotated with mean level.
    """
    df = summary[summary["phase"] == "all"].copy()
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for mode, sub in df.groupby("mode", sort=False):
        ax.errorbar(
            sub["mean_ops_M"].mean(),
            sub["rmse_xy_m"].mean(),
            xerr=sub["mean_ops_M"].std(ddof=0)
                 if len(sub) > 1 else None,
            yerr=sub["rmse_xy_m"].std(ddof=0)
                 if len(sub) > 1 else None,
            marker="o",
            ms=6,
            color=_color_for(str(mode)),
            ecolor=_color_for(str(mode)),
            elinewidth=0.8,
            capsize=2,
            lw=0,
        )
        # Annotate with mode name + (mean level if adaptive).
        x = float(sub["mean_ops_M"].mean())
        y = float(sub["rmse_xy_m"].mean())
        if mode == "adaptive":
            label = (f"adaptive "
                     f"($\\bar\\ell={sub['mean_level'].mean():.2f}$)")
        else:
            label = f"$\\ell{{=}}{mode}$"
        ax.annotate(label, (x, y), xytext=(5, 5),
                    textcoords="offset points", fontsize=8)
    ax.set_xlabel("mean ops per step (M)")
    ax.set_ylabel("RMSE position error (m)")
    ax.set_title("Cost vs accuracy (analytical-ops axis, both seeds)")
    fig.savefig(out)
    plt.close(fig)


# ----------------------------------------------------------------------
# Main.
# ----------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Cross-seed analysis of two simulator runs."
    )
    p.add_argument("--run-a", required=True, type=Path,
                   help="Output directory for run A (one seed).")
    p.add_argument("--run-b", required=True, type=Path,
                   help="Output directory for run B (other seed).")
    p.add_argument("--out-dir", required=True, type=Path,
                   help="Directory to write PNGs and summary CSV.")
    p.add_argument("--tolerance", type=float, default=0.5,
                   help="Coverage tolerance in meters (default 0.5).")
    args = p.parse_args(argv)

    if not args.run_a.is_dir():
        print(f"--run-a is not a directory: {args.run_a}",
              file=sys.stderr)
        return 2
    if not args.run_b.is_dir():
        print(f"--run-b is not a directory: {args.run_b}",
              file=sys.stderr)
        return 2
    args.out_dir.mkdir(parents=True, exist_ok=True)

    runs_a = _load_run(args.run_a, "A")
    runs_b = _load_run(args.run_b, "B")
    common = sorted(set(runs_a) & set(runs_b))
    if not common:
        print("No overlapping modes between the two run directories.",
              file=sys.stderr)
        return 1
    print(f"Modes analyzed: {', '.join(common)}")

    _apply_style()

    # Phase-stratified summary.
    summary = _summarize(runs_a, runs_b, tolerance_m=args.tolerance)
    summary_path = args.out_dir / "summary.csv"
    summary.to_csv(summary_path, index=False, float_format="%.4f")
    print(f"Wrote {summary_path} ({len(summary)} rows)")

    # Plots, all PNG.
    plots = [
        ("posterior_consistency.png", plot_posterior_consistency,
         (runs_a, runs_b)),
        ("detection_quality.png", plot_detection_quality,
         (runs_a, runs_b)),
        ("snr_level_scatter.png", plot_snr_level_scatter,
         (runs_a, runs_b)),
        ("paired_seed_traces.png", plot_paired_seed_traces,
         (runs_a, runs_b)),
        ("pareto.png", plot_pareto, (summary,)),
    ]
    for name, fn, args_tuple in plots:
        target = args.out_dir / name
        try:
            fn(*args_tuple, target)
            if target.exists():
                print(f"Wrote {target}")
        except Exception as exc:           # noqa: BLE001
            print(f"  ! {name} failed: {exc}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
