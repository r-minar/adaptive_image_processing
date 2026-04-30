"""Adaptive image-processing policy.

AdaptivePolicy wires the synthetic camera (sim.sensor), the
particle filter (sim.particle), and a prefix-escalating pipeline of
image-processing stages (sim.pipeline + sim.processing) together
into a single per-step cycle. The pipeline is monotonic: level L
runs the first L stages in order, and level 0 bypasses processing
and feeds the raw render straight to the observer.

The scalar uncertainty driving level changes is the trace of the
weighted (x, y) covariance (m^2). Level changes use hysteresis
with up/down thresholds and a dwell counter; the published pose is
the weighted mean (circular mean on theta), projected out of any
obstacle so the reported pose is always in free space.
"""

from __future__ import annotations
import time
import tracemalloc
from pathlib import Path

import cv2
import numpy as np

from sim.particle import ParticleFilter
from sim.pipeline import ComputeCost, Pipeline, PipelineResult, read_rss_kb
from sim.simulation import Obstacle
from sim.simulation import RobotState
from sim.sensor import ObservationStats, SyntheticCamera


class AdaptivePolicy:
    """
    Uncertainty-gated pipeline-depth policy.

    At each timestep the policy:

        1. Predicts the filter forward with the motion model.
        2. Renders a noisy image from the true robot pose.
        3. Adjusts processing level L using hysteresis plus a
           dwell-time counter D:
             i)  escalate    if U > tau_up for D steps in a row,
             ii) de-escalate if U < rho_down * tau_up for D steps in
                 a row.
        4. Runs the pipeline up to level L.
        5. Extracts observations from the processed image and updates
           the filter.

    Processing levels:

        L = 0        raw image, no enhancement
        L = 1        first pipeline stage only
        L = 2        first two stages
        ...          and so on up to len(pipeline_steps)

    dwell_steps (D) is the minimum number of consecutive timesteps U
    must stay above (or below) a threshold before the level changes.
    D = 1 reproduces the "change on first trigger" behavior; higher
    D values let each level demonstrate whether it is sufficient
    before the policy bumps up.
    """

    def __init__(self, camera: SyntheticCamera,
                 pf: ParticleFilter,
                 pipeline_steps: list[tuple[str, callable]],
                 uncertainty_threshold: float = 0.1,
                 deescalate_ratio: float = 0.2,
                 fixed_level: int | None = None,
                 dwell_steps: int = 1,
                 sigma_v_predict: float = 0.05,
                 sigma_omega_predict: float = 0.02) -> None:
        """
        Wire up the camera, filter, and pipeline for one experiment
        run.

        Args:
            camera: Sensor that renders body-frame images and extracts
                blob observations from the processed image.
            pf: Particle filter driving the posterior. Its prior_fn,
                dynamics_fn, and internal_weight_fn hooks are wired
                in sim.simulation.setup; this class only drives it.
            pipeline_steps: Ordered (name, callable) stages. The
                policy builds prefix pipelines of length 1..L and
                treats level 0 as raw-image passthrough, so switching
                between levels is allocation-free at runtime.
            uncertainty_threshold: tau_up - the U value above which
                the policy accumulates escalate votes.
            deescalate_ratio: rho_down in (0, 1]. The policy
                de-escalates when U stays below rho_down * tau_up,
                giving the hysteresis band its width.
            fixed_level: If provided, pin L to this value and bypass
                the hysteresis logic entirely. Used by --mode 0..L
                to run fixed-level baselines against the adaptive
                policy on the same seed.
            dwell_steps: D - minimum consecutive steps the policy
                must stay on one side of the threshold before the
                level actually changes. 1 reproduces "change on
                first trigger".
            sigma_v_predict, sigma_omega_predict: The filter's
                assumed motion-noise scales. Usually larger than the
                ground-truth sigmas so the filter stays responsive to
                un-modeled disturbances.

        Raises:
            ValueError: if dwell_steps < 1 or fixed_level falls
                outside [0, len(pipeline_steps)].
        """
        if dwell_steps < 1:
            raise ValueError(
                f"dwell_steps must be >= 1, got {dwell_steps}")

        self.camera = camera
        self.pf = pf
        self.pipeline_steps = pipeline_steps
        self.uncertainty_threshold = uncertainty_threshold
        self.deescalate_ratio = deescalate_ratio
        self.dwell_steps = dwell_steps
        self.sigma_v_predict = sigma_v_predict
        self.sigma_omega_predict = sigma_omega_predict

        if (fixed_level is not None
            and not 0 <= fixed_level <= len(pipeline_steps)):
            raise ValueError(
                f"fixed_level must be in [0, {len(pipeline_steps)}],"
                f" got {fixed_level}")

        self.fixed_level = fixed_level
        self._level = fixed_level if fixed_level is not None else 0
        # Uncertainty the policy *saw* when making its level
        # decision, i.e. the post-predict, pre-measurement-update
        # value.
        self.last_check_uncertainty: float = 0.0
        # Posterior uncertainty after incorporating the current
        # frame's observations. This is the quantity that should
        # contract when landmark updates are informative.
        self.last_posterior_uncertainty: float = 0.0
        # Per-frame detection / association summary from the most
        # recent call to camera.extract_observations. Exposed here so
        # the simulate loop can log observation quality alongside pose
        # error and compute cost.
        self.last_observation_stats: ObservationStats = (
            ObservationStats())
        # Dwell counters - reset whenever uncertainty crosses into
        # the hysteresis band or switches sides. Only the relevant
        # side increments.
        self._above_count: int = 0
        self._below_count: int = 0
        # Pre-build one Pipeline per level so we don't re-instantiate
        # per step. Index 0 is unused (level 0 skips the pipeline
        # entirely).
        self._pipelines: list[Pipeline | None] = [None] + [
            Pipeline(pipeline_steps[:k])
            for k in range(1, len(pipeline_steps) + 1)]
        # World-frame visualization pipeline. Kept separate from the
        # body-frame pipeline the filter uses so display processing
        # can be world-aligned without perturbing filter-facing
        # stateful stages.
        self._world_pipelines: list[Pipeline | None] = [None] + [
            Pipeline(pipeline_steps[:k])
            for k in range(1, len(pipeline_steps) + 1)]

    @property
    def processing_level(self) -> int:
        """Current pipeline depth L in [0, L_max]."""
        return self._level

    @staticmethod
    def _inside_obstacle(x: float, y: float, obs: Obstacle) -> bool:
        return (obs.x_min <= x <= obs.x_max
                and obs.y_min <= y <= obs.y_max)

    def _project_xy_to_free_space(self, x: float, y: float,
                                  eps: float = 1e-3) -> tuple[float, float]:
        """Slide (x, y) to the nearest free face of any obstacle it's in.

        The weighted-mean estimate can land inside a narrow obstacle
        when particles cluster on both sides; this projects it back
        to free space so the published pose is physically valid.
        """
        world_map = self.camera.map
        x = float(np.clip(x, 0.0, world_map.width))
        y = float(np.clip(y, 0.0, world_map.height))

        for _ in range(len(world_map.obstacles) + 1):
            moved = False

            for obs in world_map.obstacles:
                if not self._inside_obstacle(x, y, obs):
                    continue

                candidates = [(obs.x_min - eps, y),
                    (obs.x_max + eps, y),
                    (x, obs.y_min - eps),
                    (x, obs.y_max + eps)]

                best = None
                best_dist = float("inf")
                for cx, cy in candidates:
                    cx = float(np.clip(cx, 0.0, world_map.width))
                    cy = float(np.clip(cy, 0.0, world_map.height))

                    if self._inside_obstacle(cx, cy, obs):
                        continue

                    dist = (cx - x) ** 2 + (cy - y) ** 2
                    if dist < best_dist:
                        best_dist = dist
                        best = (cx, cy)

                if best is None:
                    best = (float(np.clip(obs.x_max + eps, 0.0,
                                          world_map.width)), y)

                x, y = best
                moved = True
                break

            if not moved:
                break

        return x, y

    def _particle_snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        """Particles + normalized weights, with uniform fallback.

        Falls back to uniform weights when the sum is non-finite or
        zero so downstream mean/variance stays well-defined.
        """
        particles = np.asarray(self.pf.particles, dtype=np.float64)
        weights = np.asarray(self.pf.weights, dtype=np.float64)

        if particles.ndim != 2 or particles.shape[0] == 0:
            return particles, weights

        total = float(np.sum(weights))

        if not np.isfinite(total) or total <= 0.0:
            n = particles.shape[0]
            weights = np.ones(n, dtype=np.float64) / n
        else:
            weights = weights / total

        return particles, weights

    def _estimate_state(self) -> RobotState:
        """Weighted-mean pose, with circular mean for theta and obstacle-projected.

        Falls back to pf.mean_state when the particle array is empty
        (e.g. UKF backend).
        """
        particles, weights = self._particle_snapshot()

        if particles.ndim != 2 or particles.shape[0] == 0:
            mean_state = np.asarray(self.pf.mean_state,
                                    dtype=np.float64)
            px, py = self._project_xy_to_free_space(
                float(mean_state[0]), float(mean_state[1]))
            return RobotState(px, py, float(mean_state[2]))

        xs = particles[:, 0]
        ys = particles[:, 1]
        thetas = particles[:, 2]
        sin_mean = float(np.dot(weights, np.sin(thetas)))
        cos_mean = float(np.dot(weights, np.cos(thetas)))

        px, py = self._project_xy_to_free_space(
            float(np.dot(weights, xs)), float(np.dot(weights, ys)))

        return RobotState(px, py, float(np.arctan2(sin_mean,
                                                   cos_mean)))

    def _uncertainty_trace(self) -> float:
        """Trace of the weighted (x, y) covariance, in m^2.

        This is the scalar uncertainty signal U that drives
        escalation; uncertainty_threshold is in the same units.
        Falls back to trace(pf.cov_state) when the particle array
        is empty (UKF backend).
        """
        particles, weights = self._particle_snapshot()

        if particles.ndim != 2 or particles.shape[0] == 0:
            cov = np.asarray(self.pf.cov_state, dtype=np.float64)

            if cov.ndim == 0:
                return float(cov)

            if cov.ndim == 1:
                return float(np.sum(cov[:2]))

            return float(cov[0, 0] + cov[1, 1])

        xs = particles[:, 0]
        ys = particles[:, 1]
        mx = float(np.dot(weights, xs))
        my = float(np.dot(weights, ys))
        var_x = float(np.dot(weights, (xs - mx) ** 2))
        var_y = float(np.dot(weights, (ys - my) ** 2))

        return var_x + var_y

    def step(self, true_state: RobotState, v: float, omega: float,
             dt: float, out_dir: str | Path | None = None,
             step_idx: int = 0) -> tuple[RobotState, PipelineResult]:
        """
        Run one full predict-sense-update cycle.

        Returns the updated pose estimate and a PipelineResult
        carrying per-stage costs plus the always-on blob detection
        cost. At level 0 the steps list is empty but detection_cost
        is still populated, so the level-0 baseline's per-frame CPU
        is honest in budget comparisons.
        """
        self.pf.update(observed=None, v=v, omega=omega, dt=dt,
                       sigma_v=self.sigma_v_predict,
                       sigma_omega=self.sigma_omega_predict,
                       observations=None)

        image = self.camera.render(true_state)

        # Hysteresis + dwell: the level only changes after the
        # uncertainty has been above (or below) the threshold for
        # dwell_steps consecutive frames; any frame in the hysteresis
        # band resets both counters.
        u = self._uncertainty_trace()
        self.last_check_uncertainty = u
        if self.fixed_level is None:
            tau_up = self.uncertainty_threshold
            tau_down = tau_up * self.deescalate_ratio
            if u > tau_up:
                self._above_count += 1
                self._below_count = 0
                if self._above_count >= self.dwell_steps:
                    self._level = min(
                        self._level + 1, len(self.pipeline_steps))
                    self._above_count = 0
            elif u < tau_down and self._level > 0:
                self._below_count += 1
                self._above_count = 0
                if self._below_count >= self.dwell_steps:
                    self._level -= 1
                    self._below_count = 0
            else:
                self._above_count = 0
                self._below_count = 0

        if self._level > 0:
            pipeline = self._pipelines[self._level]
            assert pipeline is not None, (
                "_pipelines[level] must be non-None for level > 0")
            pipeline.configure_sensor_model(self.camera.noise_a,
                                            self.camera.noise_b)
            pipe_result = pipeline.run(image)
            processed = pipe_result.steps[-1].image
        else:
            pipe_result = PipelineResult()
            processed = image

        if out_dir is not None:
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            prefix = f"t{step_idx:03d}_"
            cv2.imwrite(
                str(out_dir / f"{prefix}00_sensor.png"), image)
            pipe_result.save_images(out_dir, prefix=prefix)

        estimate = self._estimate_state()

        # Detection is always-on; measure it with the same
        # process_time_ns + tracemalloc machinery Pipeline.run uses so
        # mode 0 vs adaptive vs fixed-L comparisons include the same
        # detector cost. ops stays 0 (SimpleBlobDetector has no clean
        # closed-form ops count).
        we_own_trace = not tracemalloc.is_tracing()
        if we_own_trace:
            tracemalloc.start()
        try:
            t0 = time.process_time_ns()
            observations, self.last_observation_stats = (
                self.camera.extract_observations(
                    processed,
                    estimate,
                    true_state=true_state))
            t1 = time.process_time_ns()
            if we_own_trace:
                _, peak_bytes = tracemalloc.get_traced_memory()
                peak_kb = peak_bytes / 1024
            else:
                peak_kb = 0.0
        finally:
            if we_own_trace:
                tracemalloc.stop()
        pipe_result.detection_cost = ComputeCost(
            cpu_ms=(t1 - t0) / 1e6, py_peak_heap_kb=peak_kb,
            rss_kb=read_rss_kb())

        self.pf.update(observed=None, v=0.0, omega=0.0, dt=0.0,
                       sigma_v=0.0, sigma_omega=0.0,
                       observations=observations)
        self.last_posterior_uncertainty = self._uncertainty_trace()

        # Re-estimate after the measurement update; the earlier call
        # produced the pre-update pose used for data association.
        return self._estimate_state(), pipe_result

    def process_world_for_display(
        self, world_image: np.ndarray) -> np.ndarray:
        """Apply the current processing level to a world-frame image.

        Level 0 passes through unchanged; otherwise runs the first L
        stages of the pre-built world-frame pipeline. Used by the
        visualization layer so the world-view video tracks what the
        policy is showing the filter.
        """
        if self._level == 0:
            return world_image
        pipeline = self._world_pipelines[self._level]
        assert pipeline is not None, (
            "_world_pipelines[level] must be non-None for level > 0")
        pipeline.configure_sensor_model(self.camera.noise_a,
                                        self.camera.noise_b)
        return pipeline.run(world_image).steps[-1].image
