"""
Benchmark every stage in PIPELINE_REGISTRY on one SyntheticCamera frame.

Reports CPU time, peak Python heap, RSS delta, and analytical ops per
stage. Each stage gets one warm-up call so import / LUT-init costs
don't land on the timed run.
"""
import argparse
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sim.config import load_config
from sim.pipeline import read_rss_kb
from sim.processing import PIPELINE_REGISTRY
from sim.sensor import SyntheticCamera
from sim.simulation import Map, RobotState, _build_world


def render_sample(config_path: str, img_size: int | None) -> np.ndarray:
    cfg = load_config(config_path)
    if img_size is not None:
        cfg.sensor.img_size = img_size
    np.random.seed(0)
    landmarks, obstacles = _build_world(cfg.world)
    world_map = Map(landmarks=landmarks, obstacles=obstacles,
                    width=cfg.world.width, height=cfg.world.height)
    cam = SyntheticCamera(world_map,
                          img_size=cfg.sensor.img_size,
                          max_range=cfg.sensor.max_range,
                          noise_a=cfg.sensor.noise_a,
                          noise_b=cfg.sensor.noise_b)
    robot = RobotState(cfg.robot.init_x, cfg.robot.init_y,
                       cfg.robot.init_theta)
    return cam.render(robot)


def time_stage(fn, image: np.ndarray, repeats: int) -> dict:
    fn(image.copy())  # warm-up

    rss_before = read_rss_kb()
    tracemalloc.start()
    samples_ms = []
    for _ in range(repeats):
        tracemalloc.reset_peak()
        buf = image.copy()
        t0 = time.process_time_ns()
        fn(buf)
        t1 = time.process_time_ns()
        samples_ms.append((t1 - t0) / 1e6)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = read_rss_kb()

    ops_fn = getattr(fn, "ops_count", None)
    ops = int(ops_fn(image.shape)) if ops_fn is not None else 0

    return {
        "median_ms": statistics.median(samples_ms),
        "min_ms": min(samples_ms),
        "max_ms": max(samples_ms),
        "peak_heap_kb": peak_bytes / 1024,
        "rss_delta_kb": max(0.0, rss_after - rss_before),
        "ops": ops,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/config.default.json")
    p.add_argument("--img-size", type=int, default=None,
                   help="Override sensor.img_size for the benchmark.")
    p.add_argument("--repeats", type=int, default=15)
    p.add_argument("--skip", default="",
                   help="Comma-separated stage names to skip (e.g. for "
                        "isolating expensive denoisers).")
    args = p.parse_args()

    image = render_sample(args.config, args.img_size)
    skip = {s for s in args.skip.split(",") if s}
    print(f"# image shape: {image.shape}, dtype: {image.dtype}, "
          f"repeats: {args.repeats}\n")

    results: dict[str, dict] = {}
    for name, factory in PIPELINE_REGISTRY.items():
        if name in skip:
            continue
        fn = factory()
        try:
            results[name] = time_stage(fn, image, args.repeats)
        except Exception as e:  # noqa: BLE001
            results[name] = {"error": str(e)}

    header = (f"{'stage':<22} {'median_ms':>10} {'min_ms':>9} {'max_ms':>9} "
              f"{'peak_heap_kb':>13} {'rss_delta_kb':>13} {'ops_M':>10}")
    print(header)
    print("-" * len(header))
    base = results.get("gaussian_denoise", {}).get("median_ms")
    for name, r in results.items():
        if "error" in r:
            print(f"{name:<22} ERROR: {r['error']}")
            continue
        rel = (r["median_ms"] / base) if base else float("nan")
        print(f"{name:<22} {r['median_ms']:>10.3f} {r['min_ms']:>9.3f} "
              f"{r['max_ms']:>9.3f} {r['peak_heap_kb']:>13.1f} "
              f"{r['rss_delta_kb']:>13.1f} {r['ops'] / 1e6:>10.2f}  "
              f"({rel:.1f}x)")


if __name__ == "__main__":
    main()
