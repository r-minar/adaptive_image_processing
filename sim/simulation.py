"""World model and the main simulation loop.

The leaf data types (RobotState, Obstacle, Map) and motion helpers
live up top and stay dependency-free; every other sim/* module
imports from here, so the downstream imports inside setup() and
simulate() are deferred to avoid the cycle.

A few invariants worth knowing:

- Coordinates are meters; the world is [0, width] x [0, height]
  with perimeter walls auto-synthesized so the robot is always
  enclosed.
- Obstacles are axis-aligned rectangles (the free-space projector
  relies on this).
- RobotState.theta is stored unwrapped; wrap explicitly when you
  need a (-pi, pi] value.
- Two RNG streams share simulation.seed: np.random drives the
  particle filter, and a dedicated SyntheticCamera.env_rng drives
  sensor noise and the ground-truth motion advance. The split is
  what keeps the camera trajectory paired across modes (see run.py).
- Particles inside an obstacle are soft-invalidated by a 1e-6
  weight multiplier instead of being dropped, so the filter never
  collapses.
"""

import csv
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

@dataclass
class RobotState:
    """Robot pose: x, y in meters; theta in radians (unwrapped)."""
    x: float
    y: float
    theta: float


@dataclass
class Obstacle:
    """Axis-aligned rectangle in world coordinates (meters)."""
    x_min: float
    y_min: float
    x_max: float
    y_max: float


@dataclass
class Map:
    """Landmarks (N, 2 float array), obstacles, and world bounds."""
    landmarks: np.ndarray
    obstacles: list[Obstacle] = field(default_factory=list)
    width: float = 10.0
    height: float = 10.0


def clamp_to_world(state: RobotState, width: float, height: float,
                   margin: float = 0.0) -> RobotState:
    """
    Clip state into [margin, width - margin] x [margin, height -
    margin].

    avoid_obstacles normally keeps the robot away from the perimeter,
    but large motion-noise spikes can still push it past a wall in a
    single step; this is a hard backstop. Theta is preserved.
    """
    return RobotState(
        x=float(np.clip(state.x, margin, width - margin)),
        y=float(np.clip(state.y, margin, height - margin)),
        theta=state.theta)


def apply_motion(state: RobotState, v: float, omega: float,
                 dt: float, sigma_v: float = 0.05,
                 sigma_omega: float = 0.02,
                 rng: np.random.Generator | None = None) -> RobotState:
    """Velocity motion model with midpoint integration.

    Midpoint reduces curvature error at high omega; equivalent to
    Euler at small omega*dt.

    rng, when given, supplies both noise draws; otherwise pulls from
    np.random global. The simulator passes its env Generator here for
    true-state advances (see run.py for the two-stream model).
    """
    if rng is None:
        v_n = v + np.random.normal(0.0, sigma_v)
        omega_n = omega + np.random.normal(0.0, sigma_omega)
    else:
        v_n = v + rng.normal(0.0, sigma_v)
        omega_n = omega + rng.normal(0.0, sigma_omega)
    theta_mid = state.theta + 0.5 * omega_n * dt
    theta = state.theta + omega_n * dt
    x = state.x + v_n * np.cos(theta_mid) * dt
    y = state.y + v_n * np.sin(theta_mid) * dt
    return RobotState(x, y, theta)


# ---------------------------------------------------------------------
# Simulation loop
# ---------------------------------------------------------------------
# Below this line, imports of downstream sim.* modules happen lazily
# inside function bodies because those modules all import the data
# types above from this file (a module-level import would cycle).

# Filter selection. Both estimators track stably at the default
# 1600-step run length (UKF runs at ~1.8 m mean position error, the
# particle filter at ~1.2 m), but the UKF is constant-time per step
# and gives a covariance matrix that is easier to inspect than a
# 500-particle cloud. Flip to True to use the UKF in
# experimental/ukf.py. Both estimators depend on the sensor-space
# Hungarian data association in sim/sensor.py; before that was in
# place the UKF diverged over long runs.
USE_UKF_FILTER = False

_PERIMETER_WALL_THICKNESS = 0.2  # meters; intrudes inward each edge
_FREE_SPACE_EPS = 1e-3


def wrap_angle(angle):
    """Wrap an angle (or array of angles) to (-pi, pi]."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _build_world(cfg_world) -> tuple[np.ndarray, list[Obstacle]]:
    """Landmarks + obstacle list with auto-generated perimeter walls.

    cfg_world.obstacles holds only interior features; the four
    perimeter walls are synthesized here so the robot is always
    enclosed regardless of what the config author included.
    """
    landmarks = np.asarray(cfg_world.landmarks, dtype=np.float64)
    w, h = cfg_world.width, cfg_world.height
    t = _PERIMETER_WALL_THICKNESS
    perimeter = [
        Obstacle(0.0,   0.0,   w,   t  ),
        Obstacle(0.0,   h - t, w,   h  ),
        Obstacle(0.0,   0.0,   t,   h  ),
        Obstacle(w - t, 0.0,   w,   h  )]
    interior = [Obstacle(*row) for row in cfg_world.obstacles]
    return landmarks, perimeter + interior


def _inside_obstacle(x: float, y: float, obs: Obstacle) -> bool:
    return (obs.x_min <= x <= obs.x_max
            and obs.y_min <= y <= obs.y_max)


def _project_xy_to_free_space(x: float, y: float, obstacles: list[Obstacle],
                              width: float, height: float,
                              eps: float = _FREE_SPACE_EPS) -> tuple[float, float]:
    """Slide a point to the nearest free face of any obstacle it's in.

    For each rectangle the candidate escapes are the four faces
    offset by eps and clipped to the world; we pick the closest.
    The outer loop iterates because one projection can land in a
    neighboring obstacle; bounded by len(obstacles)+1 for
    termination on pathological arrangements.
    """
    x = float(np.clip(x, 0.0, width))
    y = float(np.clip(y, 0.0, height))

    for _ in range(len(obstacles) + 1):
        moved = False
        for obs in obstacles:
            if not _inside_obstacle(x, y, obs):
                continue

            candidates = [(obs.x_min - eps, y), (obs.x_max + eps, y),
                (x, obs.y_min - eps), (x, obs.y_max + eps)]

            best = None
            best_dist = float("inf")
            for cx, cy in candidates:
                cx = float(np.clip(cx, 0.0, width))
                cy = float(np.clip(cy, 0.0, height))
                if _inside_obstacle(cx, cy, obs):
                    continue
                dist = (cx - x) ** 2 + (cy - y) ** 2
                if dist < best_dist:
                    best_dist = dist
                    best = (cx, cy)

            if best is None:
                best = (
                    float(np.clip(obs.x_max + eps, 0.0, width)), y)

            x, y = best
            moved = True
            break

        if not moved:
            break
    return x, y


def setup(config, fixed_level: int | None = None):
    """
    Build policy, filter, initial state, and world arrays from config.

    Returns a tuple

        (policy, pf, init_state, landmarks, obstacles)

    where policy is an AdaptivePolicy, pf is either a ParticleFilter
    or a UKFLocalizer (selected by USE_UKF_FILTER), init_state is the
    configured starting pose, landmarks is the (N, 2) array, and
    obstacles is the list including perimeter walls.
    """
    from sim.sensor import SyntheticCamera
    from sim.particle import ParticleFilter
    from sim.policy import AdaptivePolicy
    from sim.processing import resolve_pipeline
    from experimental.ukf import UKFLocalizer

    landmarks, obstacles = _build_world(config.world)
    world_map = Map(landmarks=landmarks, obstacles=obstacles,
                    width=config.world.width, height=config.world.height)
    # Env stream for sensor noise + true-state motion (see run.py for
    # why this is split off from np.random global).
    env_rng = np.random.default_rng(config.simulation.seed)
    camera = SyntheticCamera(world_map,
                             img_size=config.sensor.img_size,
                             max_range=config.sensor.max_range,
                             sigma_bearing=config.filter.sigma_bearing,
                             sigma_distance=config.filter.sigma_distance,
                             noise_a=config.sensor.noise_a,
                             noise_b=config.sensor.noise_b,
                             noise_rng=env_rng)
    init_state = RobotState(x=config.robot.init_x,
                            y=config.robot.init_y,
                            theta=config.robot.init_theta)

    def prior_fn(n_particles: int) -> np.ndarray:
        return np.stack((
            np.random.normal(init_state.x, config.filter.sigma_xy, size=n_particles),
            np.random.normal(init_state.y, config.filter.sigma_xy, size=n_particles),
            np.random.normal(init_state.theta, config.filter.sigma_theta, size=n_particles)),
            axis=1)

    def dynamics_fn(particles: np.ndarray, **kwargs) -> np.ndarray:
        """Advance every particle one motion step and project out of
        obstacles. Kwargs carries v, omega, dt, sigma_v, sigma_omega.
        """
        if particles.size == 0:
            return particles
        v = float(kwargs.get("v", 0.0))
        omega = float(kwargs.get("omega", 0.0))
        dt = float(kwargs.get("dt", 0.0))
        sigma_v = float(kwargs.get("sigma_v", 0.0))
        sigma_omega = float(kwargs.get("sigma_omega", 0.0))

        v_n = v + np.random.normal(
            0.0, sigma_v, size=particles.shape[0])
        omega_n = omega + np.random.normal(
            0.0, sigma_omega, size=particles.shape[0])

        theta = particles[:, 2]
        theta_mid = theta + 0.5 * omega_n * dt

        updated = particles.copy()
        updated[:, 0] += v_n * np.cos(theta_mid) * dt
        updated[:, 1] += v_n * np.sin(theta_mid) * dt
        updated[:, 2] = theta + omega_n * dt
        for i in range(updated.shape[0]):
            updated[i, 0], updated[i, 1] = _project_xy_to_free_space(
                float(updated[i, 0]),
                float(updated[i, 1]),
                world_map.obstacles,
                world_map.width,
                world_map.height)
        return updated

    def internal_weight_fn(particles: np.ndarray, _observed, **kwargs) -> np.ndarray:
        """Score particles against this frame's observations.

        Particles inside an obstacle are soft-invalidated by a 1e-6
        multiplier so the filter never collapses. Log-weights are
        max-shifted before exp for numerical stability. With no
        observations every particle gets unit weight (no penalty for
        missing-detection frames).
        """
        n_particles = particles.shape[0]
        if n_particles == 0:
            return np.ones(0, dtype=np.float64)
        observations = kwargs.get("observations") or []

        xs = particles[:, 0]
        ys = particles[:, 1]
        thetas = particles[:, 2]
        log_w = np.zeros(n_particles, dtype=np.float64)

        for obs in observations:
            lm = world_map.landmarks[obs.landmark_id]
            dx = lm[0] - xs
            dy = lm[1] - ys
            pred_range = np.hypot(dx, dy)
            pred_bearing = wrap_angle(np.arctan2(dy, dx) - thetas)

            b_err = wrap_angle(obs.bearing - pred_bearing)
            d_err = obs.distance - pred_range

            log_w += (
                -0.5 * (b_err / config.filter.sigma_bearing) ** 2
                -0.5 * (d_err / config.filter.sigma_distance) ** 2)

        validity = np.ones(n_particles, dtype=np.float64)
        for obs in world_map.obstacles:
            inside = ((xs >= obs.x_min) & (xs <= obs.x_max)
                      & (ys >= obs.y_min) & (ys <= obs.y_max))
            validity *= np.where(inside, 1e-6, 1.0)

        log_w -= float(np.max(log_w))
        return np.exp(log_w) * validity

    if USE_UKF_FILTER:
        pf = UKFLocalizer(init_state=init_state,
                          landmarks=landmarks,
                          sigma_xy=config.filter.sigma_xy,
                          sigma_theta=config.filter.sigma_theta,
                          sigma_v_predict=config.filter.sigma_v_predict,
                          sigma_omega_predict=config.filter.sigma_omega_predict,
                          sigma_bearing=config.filter.sigma_bearing,
                          sigma_distance=config.filter.sigma_distance)
    else:
        pf = ParticleFilter(prior_fn=prior_fn,
                            n_particles=config.filter.n_particles,
                            observe_fn=lambda states, **kwargs: states,
                            dynamics_fn=dynamics_fn,
                            noise_fn=lambda states, **kwargs: states,
                            internal_weight_fn=internal_weight_fn,
                            n_eff_threshold=0.5,
                            resample_proportion=0.0)

    policy = AdaptivePolicy(
        camera=camera, pf=pf,
        pipeline_steps=resolve_pipeline(config.policy.pipeline),
        uncertainty_threshold=config.policy.uncertainty_threshold,
        deescalate_ratio=config.policy.deescalate_ratio,
        fixed_level=fixed_level,
        dwell_steps=config.policy.dwell_steps,
        sigma_v_predict=config.filter.sigma_v_predict,
        sigma_omega_predict=config.filter.sigma_omega_predict)
    return policy, pf, init_state, landmarks, obstacles


def _panel_label(source: str, level: int) -> str:
    return {
        "image":     "True (noiseless)",
        "sensor":    "Sensor",
        "processed": f"Processed (lvl {level})"}[source]


def _resolve_path(path_template: str, mode_tag: str) -> Path:
    # str.replace, not str.format, so other braces pass through.
    return Path(path_template.replace("{mode}", mode_tag))


def _open_video(video_cfg, mode_tag: str, stack: ExitStack):
    from sim.visualization import PanelVideo

    return stack.enter_context(PanelVideo(
        _resolve_path(video_cfg.path, mode_tag),
        video_cfg.fps))


def _open_all_outputs(videos_cfg: list, mode_tag: str, stack: ExitStack) -> list:
    """
    Open a writer for every VideoConfig in videos_cfg.

    Returns a list of (video_cfg, writer) pairs; the writers are
    registered with stack so they close when the simulate context
    exits.
    """
    return [(vcfg, _open_video(vcfg, mode_tag, stack))
        for vcfg in videos_cfg]

# Per-step metrics CSV schema. Observation-quality columns live
# between the policy state (uncertainty, level) and the resource
# metrics so downstream analysis can line up "what the detector saw"
# with both localization error and compute cost.
_METRICS_COLUMNS = ("t", "seed", "true_x", "true_y", "true_theta",
                    "est_x", "est_y", "est_theta",
                    "uncertainty_pre", "uncertainty_post",
                    "level", "level_name",
                    "obs_keypoints", "obs_assigned",
                    "obs_rejected_gate", "obs_unassigned",
                    "obs_visible_landmarks", "obs_visible_assigned",
                    "obs_missed_visible", "obs_false_assignments",
                    "obs_mean_assoc_cost",
                    "cpu_ms", "pipeline_cpu_ms", "detection_cpu_ms",
                    "peak_rss_kb", "total_ops",
                    "noise_a")


def _build_noise_a_schedule(raw_schedule: list[list[float]] | None,
                            default_noise_a: float) -> callable:
    """Compile a (t, noise_a) waypoint list into noise_a(t).

    Linearly interpolated, clamped at the endpoints. Returns a
    constant function when no schedule is configured so the main
    loop doesn't branch every step.
    """
    if not raw_schedule:
        return lambda t: default_noise_a

    ts = np.asarray([wp[0] for wp in raw_schedule], dtype=np.float64)
    vals = np.asarray([wp[1] for wp in raw_schedule],
                      dtype=np.float64)

    def _at(t: int) -> float:
        return float(np.interp(float(t), ts, vals))
    return _at


def _open_csv_writer(csv_path: str | None, mode_tag: str,
                     stack: ExitStack) -> "csv.DictWriter | None":
    if not csv_path:
        return None
    path = _resolve_path(csv_path, mode_tag)
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = stack.enter_context(open(path, "w", newline="", encoding="utf-8"))
    writer = csv.DictWriter(fh, fieldnames=_METRICS_COLUMNS)
    writer.writeheader()
    return writer


def _resolve_photos_dir(photos_path: str | None, mode_tag: str) -> Path | None:
    if not photos_path:
        return None
    path = _resolve_path(photos_path, mode_tag)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _build_base_images(policy, sense_state: RobotState,
                       sources_needed: set[str]) -> dict[str, np.ndarray]:
    """Render one world-frame base image per requested source.

    sensor and processed share a natively world-aligned render so
    their orientations match without any warpAffine.
    """
    base: dict[str, np.ndarray] = {}

    if "image" in sources_needed:
        base["image"] = policy.camera.render_clean(sense_state,
                                                   frame="world")

    raw_world = None
    if ("sensor" in sources_needed
        or "processed" in sources_needed):
        raw_world = policy.camera.render(sense_state, frame="world")

    if "sensor" in sources_needed:
        base["sensor"] = raw_world

    if "processed" in sources_needed:
        base["processed"] = policy.process_world_for_display(raw_world)

    return base


def simulate(policy, init_state: RobotState, config, landmarks: np.ndarray,
             obstacles: list[Obstacle], mode_tag: str, verbose: bool = False) -> None:
    """Run the motion -> sense -> update loop and write outputs.

    Outputs are config-driven (videos, per-step photos, metrics CSV);
    all writers share an ExitStack so nothing leaks if the loop
    raises. Each iteration advances the ground-truth pose first and
    then runs the filter's sense/update cycle so the filter's
    internal predict step and the observation it weights against
    refer to the same moment in time.
    """
    from sim.avoidance import avoid_obstacles
    from sim.visualization import Panel, render_overlay

    dt = config.simulation.dt
    v_nom = config.robot.v
    omega_nom = config.robot.omega
    steps = config.simulation.steps
    world_w = config.world.width
    world_h = config.world.height
    videos_cfg = config.output.videos
    noise_a_at = _build_noise_a_schedule(
        config.sensor.noise_a_schedule,
        config.sensor.noise_a)

    seed_str = ("" if config.simulation.seed is None
                else str(config.simulation.seed))

    level_names = ["raw"] + [
        "+".join(name for name, _ in policy.pipeline_steps[:k])
        for k in range(1, len(policy.pipeline_steps) + 1)]

    # De-dup across all video outputs so each (source, annotate)
    # pair is rendered once per step and shared.
    needed: set[tuple[str, bool]] = {
        (p.source, p.annotate)
        for vcfg in videos_cfg for p in vcfg.panels}
    sources_needed = {src for src, _ in needed}

    true_state = init_state
    true_path: list[tuple[float, float]] = []
    est_path: list[tuple[float, float]] = []

    header = (f"{'t':>4}  {'true_x':>7} {'true_y':>7}  "
              f"{'est_x':>7} {'est_y':>7}  "
              f"{'uncert':>8}  {'lvl':>3}  {'cpu_ms':>8}")
    print(header)
    print("-" * len(header))

    with ExitStack() as stack:
        outputs = _open_all_outputs(videos_cfg, mode_tag, stack)
        csv_writer = _open_csv_writer(config.output.csv_path, mode_tag, stack)
        photos_dir = _resolve_photos_dir(config.output.photos_path, mode_tag)

        if photos_dir is not None:
            policy.camera.save_image(policy.camera.render_map(),
                                     photos_dir / "map.png")

        for t in range(steps):
            v_cmd, omega_cmd = avoid_obstacles(
                true_state, obstacles, v_nom, omega_nom)

            true_state = apply_motion(true_state, v_cmd, omega_cmd, dt,
                                      sigma_v=config.simulation.sigma_v,
                                      sigma_omega=config.simulation.sigma_omega,
                                      rng=policy.camera.env_rng)
            # Clamp to world bounds as a backstop against motion-noise
            # spikes that briefly punch through avoid_obstacles.
            true_state = clamp_to_world(true_state, world_w, world_h)

            # noise_b is intentionally not updated: the blob detector
            # thresholds off it, so changing noise_b would require
            # rebuilding the detector.
            current_noise_a = noise_a_at(t)
            policy.camera.noise_a = current_noise_a

            estimate, pipe_result = policy.step(
                true_state, v_cmd, omega_cmd, dt, out_dir=photos_dir, step_idx=t)

            true_path.append((true_state.x, true_state.y))
            est_path.append((estimate.x, estimate.y))

            uncert_pre = policy.last_check_uncertainty
            uncert = policy.last_posterior_uncertainty
            cpu_ms = pipe_result.total_cpu_ms
            pipeline_cpu_ms = sum(s.cost.cpu_ms
                                  for s in pipe_result.steps)
            detection_cpu_ms = (pipe_result.detection_cost.cpu_ms
                                if pipe_result.detection_cost is not None
                                else 0.0)
            peak_rss_kb = pipe_result.peak_rss_kb
            total_ops = pipe_result.total_ops
            level = policy.processing_level
            obs_stats = policy.last_observation_stats

            print(f"{t:>4}  {true_state.x:>7.2f} {true_state.y:>7.2f}  "
                  f"{estimate.x:>7.2f} {estimate.y:>7.2f}  "
                  f"{uncert:>8.4f}  {level:>3}  {cpu_ms:>8.2f}")
            if verbose:
                print(pipe_result.summary())
                print()

            info_str = (f"t={t:03d}  "
                        f"true=({true_state.x:.2f},{true_state.y:.2f})  "
                        f"est=({estimate.x:.2f},{estimate.y:.2f})  "
                        f"uncert={uncert:.3f}  lvl={level}  "
                        f"cpu={cpu_ms:.1f}ms")

            base_imgs = _build_base_images(policy, true_state, sources_needed)

            panel_imgs: dict[tuple[str, bool], np.ndarray] = {}
            for src, annotate in needed:
                base = base_imgs[src]
                panel_imgs[(src, annotate)] = (
                    render_overlay(base, true_state, true_path, est_path, landmarks, obstacles)
                    if annotate else base)

            for vcfg, writer in outputs:
                panels = [
                    Panel(image=panel_imgs[(p.source, p.annotate)],
                          label=_panel_label(p.source, level),
                          annotated=p.annotate)
                    for p in vcfg.panels]
                writer.add_frame(panels, info=info_str)

            if csv_writer is not None:
                csv_writer.writerow({
                                    "t":                t,
                                    "seed":             seed_str,
                                    "true_x":           f"{true_state.x:.6f}",
                                    "true_y":           f"{true_state.y:.6f}",
                                    "true_theta":       f"{true_state.theta:.6f}",
                                    "est_x":            f"{estimate.x:.6f}",
                                    "est_y":            f"{estimate.y:.6f}",
                                    "est_theta":        f"{estimate.theta:.6f}",
                                    "uncertainty_pre":  f"{uncert_pre:.6f}",
                                    "uncertainty_post": f"{uncert:.6f}",
                                    "level":            level,
                                    "level_name":       level_names[level],
                                    "obs_keypoints":    obs_stats.n_keypoints,
                                    "obs_assigned":     obs_stats.n_assigned,
                                    "obs_rejected_gate": (
                                        obs_stats.n_rejected_gate),
                                    "obs_unassigned": (
                                        obs_stats.n_unassigned),
                                    "obs_visible_landmarks": (
                                        obs_stats.n_visible_landmarks),
                                    "obs_visible_assigned": (
                                        obs_stats.n_visible_assigned),
                                    "obs_missed_visible": (
                                        obs_stats.n_missed_visible),
                                    "obs_false_assignments": (
                                        obs_stats.n_false_assignments),
                                    "obs_mean_assoc_cost": (
                                        f"{obs_stats.mean_assoc_cost:.6f}"),
                                    "cpu_ms":           f"{cpu_ms:.3f}",
                                    "pipeline_cpu_ms":  f"{pipeline_cpu_ms:.3f}",
                                    "detection_cpu_ms": f"{detection_cpu_ms:.3f}",
                                    "peak_rss_kb":      f"{peak_rss_kb:.3f}",
                                    "total_ops":        f"{total_ops:d}",
                                    "noise_a":          f"{current_noise_a:.3f}"})
