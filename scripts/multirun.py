"""
Run a multi-seed sweep across the adaptive policy + every fixed
processing level for one config. Per-seed output goes to
<out-root>/seed_<S>/<mode>.csv (matching the layout
scripts/pareto_plots.py --runs-dir expects).

Inside one seed, every mode shares the same simulation.seed so
the SyntheticCamera.env_rng stream (camera trajectory + noise
frames) is paired across modes; the np.random global stream
diverges as soon as resampling cadences differ.

Usage:

    python3 scripts/multirun.py
    python3 scripts/multirun.py --config configs/config.heavy_rung.json --n-seeds 20
    python3 scripts/multirun.py --start-seed 1000 --out-root output/heavy
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Allow `python3 scripts/multirun.py ...` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sim.config import load_config  # noqa: E402
from sim.simulation import setup, simulate  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description=__doc__.splitlines()[1],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--config", default="configs/config.monotonic_rung.json",
        help="Base config (default: configs/config.monotonic_rung.json).")
    p.add_argument(
        "--n-seeds", type=int, default=50,
        help="Number of seeds to sweep (default: 50).")
    p.add_argument(
        "--start-seed", type=int, default=None,
        help=("First seed; subsequent seeds are start_seed + 1, "
              "start_seed + 2, ... Defaults to the config's "
              "simulation.seed (or 100 if unset)."))
    p.add_argument(
        "--out-root", type=Path, default=Path("output/monotonic"),
        help=("Per-seed CSVs land at <out-root>/seed_<S>/<mode>.csv "
              "(default: output/monotonic)."))
    args = p.parse_args(argv)

    config = load_config(args.config)
    n_levels = len(config.policy.pipeline)
    start_seed = (args.start_seed
                  if args.start_seed is not None
                  else (config.simulation.seed
                        if config.simulation.seed is not None
                        else 100))

    for offset in range(args.n_seeds):
        seed = start_seed + offset
        # Re-seed numpy global so the PF prior + resampling stream
        # restarts deterministically per seed (camera env_rng is
        # re-seeded inside setup() from config.simulation.seed).
        np.random.seed(seed)
        config.simulation.seed = seed
        for level in range(n_levels + 1):
            mode = None if level == 0 else level
            tag = "adaptive" if level == 0 else f"lvl{mode}"
            config.output.csv_path = str(
                args.out_root / f"seed_{seed}" / f"{tag}.csv")
            print(config.output.csv_path)
            policy, _pf, init_state, landmarks, obstacles = setup(
                config, mode)
            simulate(policy, init_state, config, landmarks,
                     obstacles, tag)


if __name__ == "__main__":
    main()
