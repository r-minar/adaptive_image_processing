"""Demo entry point: adaptive-sensing localization in low light.

Loads all knobs from a JSON config (default
configs/config.default.json, override with --config), then runs
one episode: the robot drives a slow arc around a landmark map and
the adaptive policy escalates one pipeline layer each time
position uncertainty exceeds the configured threshold. Output
sinks (videos, photos_path, csv_path) all live under config.output
and any of them can be omitted.

This file is intentionally thin — CLI plumbing only. The world
build, filter/policy setup, and motion->sense->update loop live in
sim.simulation. The np.random global is seeded here so the
particle filter's prior/predict/resample stream is reproducible;
the camera's env_rng is seeded inside setup() so it stays paired
across modes sharing a seed.
"""

import argparse

import numpy as np

from sim.config import load_config
from sim.simulation import setup, simulate


def _discover_config_path(argv: list[str] | None = None) -> str:
    # First-pass parse that only resolves --config so the real parser
    # can size --mode against the resolved pipeline depth.
    pre = argparse.ArgumentParser(add_help=False,
                                  allow_abbrev=False)
    pre.add_argument("--config",
                     default="configs/config.default.json")
    partial, _ = pre.parse_known_args(argv)
    return partial.config


def main(argv: list[str] | None = None) -> None:
    """
    Parse CLI, load config, seed numpy, and run the simulation.

    Builds the --mode choice list from config.policy.pipeline so
    fixed-level modes are validated against the actual pipeline
    depth instead of a hard-coded range.
    """
    config_path = _discover_config_path(argv)
    config = load_config(config_path)
    n_levels = len(config.policy.pipeline)
    level_choices = [str(i) for i in range(n_levels + 1)]

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",
                        default=config_path,
                        help=("Path to JSON config "
                              "(default: configs/config.default.json)."))
    parser.add_argument("--mode",
                        choices=["adaptive", *level_choices],
                        default="adaptive",
                        help=("'adaptive' uses hysteresis; integers 0.."
                              f"{n_levels} pin the processing level."))
    parser.add_argument("--verbose", action="store_true", default=False,
                        help=("Print the per-stage cost table after "
                              "every step (noisy; useful for debugging "
                              "individual stage costs)."))
    args = parser.parse_args(argv)

    fixed_level = (None if args.mode == "adaptive"
                   else int(args.mode))
    mode_tag = (args.mode if args.mode == "adaptive"
                else f"lvl{args.mode}")

    # Seed numpy before setup so particle init, motion noise,
    # sensor noise, and resampling draws are all reproducible
    # against this run.
    if config.simulation.seed is not None:
        np.random.seed(config.simulation.seed)

    policy, pf, init_state, landmarks, obstacles = setup(
        config, fixed_level=fixed_level)
    simulate(policy, init_state, config, landmarks, obstacles,
             mode_tag, verbose=args.verbose)


if __name__ == "__main__":
    main()
