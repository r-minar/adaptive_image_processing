"""Typed configuration objects backing configs/*.json.

load_config(path) parses a JSON file into a fully-typed Config
object and runs the range checks in _validate_*. Missing sections
and unknown keys both fail loudly so a malformed config never
silently falls back to defaults partway through a run. The JSON
layout mirrors the dataclass layout exactly: every top-level key
listed in _EXPECTED_SECTIONS must be present plus an "output"
object.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class WorldConfig:
    """Static layout (extents in m, landmarks, interior obstacles).

    obstacles holds interior rectangles only; perimeter walls are
    auto-generated in sim.simulation._build_world.
    """
    width: float
    height: float
    landmarks: list[list[float]]
    obstacles: list[list[float]]


@dataclass
class RobotConfig:
    """Initial pose and nominal drive commands."""
    init_x: float
    init_y: float
    init_theta: float
    v: float       # m/s; avoid_obstacles can slow but never reverses.
    omega: float   # rad/s; constant v + omega traces a circle of radius v/omega.


@dataclass
class SensorConfig:
    """Camera geometry plus the Foi noise model (var = a*intensity + b).

    noise_a_schedule, when set, ramps noise_a within a run via
    [step, noise_a] waypoints (linearly interpolated, endpoint-clamped).
    Useful for probing whether the adaptive policy beats a fixed
    level when imaging conditions change mid-trajectory.
    """
    img_size: int
    max_range: float
    noise_a: float
    noise_b: float
    noise_a_schedule: list[list[float]] | None = None


@dataclass
class FilterConfig:
    """Particle filter and observation-model parameters.

    sigma_v_predict / sigma_omega_predict are the *filter-assumed*
    motion noise; typically larger than the ground-truth
    simulation.sigma_* so the filter stays responsive to un-modeled
    disturbances. n_particles much beyond ~200 buys no accuracy and
    cost scales linearly.
    """
    n_particles: int
    sigma_xy: float
    sigma_theta: float
    sigma_bearing: float
    sigma_distance: float
    sigma_v_predict: float = 0.05
    sigma_omega_predict: float = 0.02


@dataclass
class PolicyConfig:
    """Hysteresis parameters and the pipeline stage list.

    With level L and uncertainty U: escalate when U > tau_up for
    dwell_steps consecutive frames; de-escalate when U <
    deescalate_ratio * tau_up for dwell_steps in a row. dwell_steps=1
    is "change on first trigger"; higher dampens flicker. pipeline
    is the ordered stage list from sim.processing; at level L the
    first L stages run.
    """
    uncertainty_threshold: float
    deescalate_ratio: float
    pipeline: list[str]
    dwell_steps: int = 1


@dataclass
class SimulationConfig:
    """Run length, ground-truth motion noise, and the seed.

    sigma_v / sigma_omega here are the true motion noise driving
    the ground-truth state and are independent of the filter's
    predict-noise sigmas. seed=null means nondeterministic.
    """
    steps: int
    dt: float
    sigma_v: float
    sigma_omega: float
    seed: int | None = None


@dataclass
class VideoPanel:
    """One panel in a video layout (always rendered world-aligned).

    source is "image" (noiseless), "sensor" (noisy), or "processed"
    (pipeline output; falls back to sensor at level 0). annotate
    overlays paths / landmarks / obstacles / heading.
    """
    source: str
    annotate: bool = False


@dataclass
class VideoConfig:
    """One video output: framerate, panel layout, file path.

    Panels tile row-major into an auto-sized grid; path supports a
    literal {mode} substitution and is null to disable.
    """
    fps: float
    panels: list[VideoPanel]
    path: str | None = None


@dataclass
class OutputConfig:
    """Run-time output sinks (each field is independent and optional).

    photos_path and csv_path support {mode} substitution; null
    disables that sink.
    """
    videos: list[VideoConfig] = field(default_factory=list)
    photos_path: str | None = None
    csv_path: str | None = None


@dataclass
class Config:
    world: WorldConfig
    robot: RobotConfig
    sensor: SensorConfig
    filter: FilterConfig
    policy: PolicyConfig
    simulation: SimulationConfig
    output: OutputConfig


_EXPECTED_SECTIONS = {
    "world":      WorldConfig,
    "robot":      RobotConfig,
    "sensor":     SensorConfig,
    "filter":     FilterConfig,
    "policy":     PolicyConfig,
    "simulation": SimulationConfig}


def load_config(path: str | Path) -> Config:
    """
    Parse a JSON config file into a fully-typed Config object.

    Validates that every top-level section required by
    _EXPECTED_SECTIONS plus "output" is present, that each section
    has exactly the keys its dataclass expects (missing or unknown
    keys raise TypeError from the constructor), and that the
    physical-range checks in _validate_* all pass.

    Raises:
        FileNotFoundError: if the file is missing.
        json.JSONDecodeError: if the file is not valid JSON.
        KeyError: if a top-level section is missing.
        TypeError: if a section is missing required keys or has
            unknown ones (propagated from the dataclass ctor).
        ValueError: if any _validate_* range check fails.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))

    missing = [name for name in _EXPECTED_SECTIONS
        if name not in raw]
    if "output" not in raw:
        missing.append("output")
    if missing:
        raise KeyError(f"config missing section(s): {missing}")

    output_raw = dict(raw["output"])
    videos_raw = output_raw.pop("videos", []) or []
    if not isinstance(videos_raw, list):
        raise TypeError(
            f"config.output.videos must be a list, "
            f"got {type(videos_raw).__name__}")

    videos: list[VideoConfig] = []
    for i, v_raw in enumerate(videos_raw):
        v_raw = dict(v_raw)
        if "panels" in v_raw:
            v_raw["panels"] = [VideoPanel(**p)
                for p in v_raw["panels"]]
        try:
            videos.append(VideoConfig(**v_raw))
        except TypeError as e:
            raise TypeError(
                f"config.output.videos[{i}]: {e}") from e

    try:
        output = OutputConfig(videos=videos, **output_raw)
    except TypeError as e:
        raise TypeError(f"config.output: {e}") from e

    kwargs = {name: cls(**raw[name])
        for name, cls in _EXPECTED_SECTIONS.items()}
    cfg = Config(output=output, **kwargs)

    _validate_world(cfg.world)
    _validate_sensor(cfg.sensor)
    _validate_filter(cfg.filter)
    _validate_policy(cfg.policy)
    _validate_simulation(cfg.simulation)
    _validate_robot(cfg.robot, cfg.world)

    return cfg


def _validate_world(w: WorldConfig) -> None:
    if w.width <= 0 or w.height <= 0:
        raise ValueError(
            f"world.width and world.height must be positive, "
            f"got ({w.width}, {w.height})")
    for i, lm in enumerate(w.landmarks):
        if len(lm) != 2:
            raise ValueError(
                f"world.landmarks[{i}] must be [x, y] (2 floats), "
                f"got {lm!r}")
    for i, obs in enumerate(w.obstacles):
        if len(obs) != 4:
            raise ValueError(
                f"world.obstacles[{i}] must be "
                f"[x_min, y_min, x_max, y_max] (4 floats), "
                f"got {obs!r}")
        if obs[0] > obs[2] or obs[1] > obs[3]:
            raise ValueError(
                f"world.obstacles[{i}] has x_min > x_max or "
                f"y_min > y_max: {obs!r}")


def _validate_sensor(s: SensorConfig) -> None:
    if s.img_size <= 0:
        raise ValueError(
            f"sensor.img_size must be positive, got {s.img_size}")

    if s.max_range <= 0:
        raise ValueError(
            f"sensor.max_range must be positive, "
            f"got {s.max_range}")

    if s.noise_a < 0:
        raise ValueError(
            f"sensor.noise_a must be non-negative, "
            f"got {s.noise_a}")

    if s.noise_b < 0:
        raise ValueError(
            f"sensor.noise_b must be non-negative, "
            f"got {s.noise_b}")

    if s.noise_a_schedule is not None:
        if len(s.noise_a_schedule) < 2:
            raise ValueError(
                f"sensor.noise_a_schedule needs at least two "
                f"waypoints, got {len(s.noise_a_schedule)}")
        last_t = -1
        for i, wp in enumerate(s.noise_a_schedule):
            if len(wp) != 2:
                raise ValueError(
                    f"sensor.noise_a_schedule[{i}] must be "
                    f"[step, noise_a], got {wp!r}")
            t, val = wp
            if t <= last_t:
                raise ValueError(
                    f"sensor.noise_a_schedule step indexes must "
                    f"strictly increase; entry {i} has step={t} "
                    f"after step={last_t}")
            if val < 0:
                raise ValueError(
                    f"sensor.noise_a_schedule[{i}] noise_a={val} "
                    f"must be non-negative")
            last_t = t


def _validate_filter(f: FilterConfig) -> None:
    if f.n_particles <= 0:
        raise ValueError(
            f"filter.n_particles must be positive, "
            f"got {f.n_particles}")

    for name in ("sigma_xy",
                 "sigma_theta",
                 "sigma_bearing",
                 "sigma_distance",
                 "sigma_v_predict",
                 "sigma_omega_predict"):
        val = getattr(f, name)
        if val <= 0:
            raise ValueError(
                f"filter.{name} must be positive, got {val}")


def _validate_policy(p: PolicyConfig) -> None:
    if p.uncertainty_threshold <= 0:
        raise ValueError(
            f"policy.uncertainty_threshold must be positive, "
            f"got {p.uncertainty_threshold}")

    if not 0.0 < p.deescalate_ratio <= 1.0:
        raise ValueError(
            f"policy.deescalate_ratio must be in (0, 1], "
            f"got {p.deescalate_ratio}")

    if p.dwell_steps < 1:
        raise ValueError(
            f"policy.dwell_steps must be >= 1, "
            f"got {p.dwell_steps}")

    if not p.pipeline:
        raise ValueError(
            "policy.pipeline must contain at least one step name")


def _validate_simulation(s: SimulationConfig) -> None:
    if s.steps <= 0:
        raise ValueError(
            f"simulation.steps must be positive, got {s.steps}")

    if s.dt <= 0:
        raise ValueError(
            f"simulation.dt must be positive, got {s.dt}")

    if s.sigma_v < 0 or s.sigma_omega < 0:
        raise ValueError(
            f"simulation.sigma_v / sigma_omega must be "
            f"non-negative, got ({s.sigma_v}, {s.sigma_omega})")

    # numpy RandomState accepts seeds in [0, 2^32 - 1].
    if s.seed is not None and not 0 <= s.seed <= (2**32 - 1):
        raise ValueError(
            f"simulation.seed must be in [0, 2^32 - 1] or null, "
            f"got {s.seed}")


def _validate_robot(r: RobotConfig, w: WorldConfig) -> None:
    if not 0.0 <= r.init_x <= w.width:
        raise ValueError(
            f"robot.init_x={r.init_x} outside world "
            f"[0, {w.width}]")

    if not 0.0 <= r.init_y <= w.height:
        raise ValueError(
            f"robot.init_y={r.init_y} outside world "
            f"[0, {w.height}]")

    # v and omega can be zero or negative (reverse), but sanity-
    # check against speed runaway; values much greater than expected
    # break the obstacle-avoidance assumption that safe_dist = 1 m.
    if abs(r.v) > 100.0 or abs(r.omega) > 100.0:
        raise ValueError(
            f"robot.v / omega look pathological "
            f"(|v|={abs(r.v)}, |omega|={abs(r.omega)}); "
            f"check units.")
