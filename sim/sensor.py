"""Synthetic camera: renders low-light images and extracts observations.

SyntheticCamera.render produces a top-down grayscale view of the
world from the robot's perspective with Poissonian-Gaussian (Foi)
noise; SyntheticCamera.extract_observations runs OpenCV's
SimpleBlobDetector, converts each blob to a (bearing, distance)
reading in the body frame, and matches detections to known
landmarks via Hungarian assignment in sensor space with a chi^2
gate.

The world map is shared with the filter — both sides know the
landmark catalog. SCALE (pixels per meter) is the single source of
truth for world <-> image conversion and is also imported by the
visualization module so overlays line up with sensor renders.
noise_b floors the blob detector's minThreshold; noise_a does not,
because the threshold scan is about intensity, not noise.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from sim.simulation import Map, RobotState, wrap_angle

# Pixels per meter. Controls how large the rendered view is for a
# given world extent; the visualization module imports this constant
# so overlays line up with sensor renders.
SCALE: float = 20.0


@dataclass
class Observation:
    """One landmark reading: bearing (rad, body frame, wrapped) and
    distance (m, recovered from pixel offset via SCALE).
    """
    landmark_id: int
    bearing: float
    # meters; named "distance" to avoid shadowing the Python builtin range.
    distance: float


@dataclass
class ObservationStats:
    """Per-frame detection / association summary.

    n_false_assignments > 0 indicates an association failure (a
    blob accepted against a landmark that was not actually
    visible), not a detector miss.
    """
    n_keypoints: int = 0
    n_assigned: int = 0
    n_rejected_gate: int = 0
    n_unassigned: int = 0
    n_visible_landmarks: int = 0
    n_visible_assigned: int = 0
    n_missed_visible: int = 0
    n_false_assignments: int = 0
    mean_assoc_cost: float = 0.0


class SyntheticCamera:
    """
    Renders a top-down, robot-centered grayscale image and extracts
    landmark observations from it.

    Rendering uses the true robot state (simulation physics).
    Observation extraction uses the filter's estimated state for
    data association; no ground-truth state is required at that
    stage.
    """

    # Landmark marker geometry (pixels). The rendered disk + ring
    # pair drives the blob detector's area bounds; changing these
    # rescales the detector automatically.
    _LANDMARK_DISK_R_PX = 5
    _LANDMARK_RING_R_PX = 8

    # Per-landmark brightness range before vignetting:
    #
    #     B(r) = _LANDMARK_B_MIN
    #          + (_LANDMARK_B_MAX - _LANDMARK_B_MIN)
    #            * (1 - r / max_range)
    _LANDMARK_B_MIN = 55.0   # at r = max_range
    _LANDMARK_B_MAX = 255.0  # at r = 0

    # Vignette width:
    #
    #     sigma_px = max_range * SCALE / _VIGNETTE_SIGMA_FACTOR
    #
    # _VIGNETTE_SIGMA_FACTOR ~ 2.15 makes brightness drop to ~10% at
    # r = max_range since exp(-factor^2 / 2) ~ 0.1.
    _VIGNETTE_SIGMA_FACTOR = 2.15

    # Shape priors for SimpleBlobDetector. Kept permissive because
    # noise deforms the binary-thresholded contour at high noise_a;
    # tightening these silently drops real landmarks under noise.
    # Rendered landmarks are perfect disks, so these values are not
    # derivable from sensor config.
    _BLOB_MIN_CIRCULARITY = 0.5
    _BLOB_MIN_CONVEXITY = 0.7

    def __init__(self, world_map: Map,
                 img_size: int = 256,
                 max_range: float = 8.0,
                 sigma_bearing: float = 0.15,
                 sigma_distance: float = 0.4,
                 noise_a: float = 30.0,
                 noise_b: float = 25.0,
                 noise_rng: np.random.Generator | None = None) -> None:
        """
        Store config and eagerly build the blob detector.

        Args:
            world_map: The Map the camera renders (landmarks +
                obstacles + world bounds). Held by reference, so
                mutating the map in place will be visible on the
                next render call.
            img_size: Side length of the square output image in
                pixels.
            max_range: Landmark visibility cutoff in meters;
                landmarks beyond this range are not drawn and their
                brightness model uses this as the distance
                normalizer.
            sigma_bearing, sigma_distance: Measurement noise sigmas
                used in the Mahalanobis sensor-space data
                association gate. Also stored so the particle
                filter's weight function can reuse them.
            noise_a: Shot-noise slope in the Foi noise model
                (variance per unit pixel intensity, DN^2 / DN).
            noise_b: Read-noise variance floor (DN^2).

        The blob detector is built eagerly because it is stateless
        across frames; building once and reusing saves ~15 ms per
        step over a typical 1600-step run.

        Raises:
            ValueError: if noise_a or noise_b is negative.
        """
        if noise_a < 0.0 or noise_b < 0.0:
            raise ValueError(f"noise_a, noise_b must be non-negative, "
                             f"got {noise_a}, {noise_b}")
        self.map = world_map
        self.img_size = img_size
        self.max_range = max_range
        self.sigma_bearing = float(sigma_bearing)
        self.sigma_distance = float(sigma_distance)
        self.noise_a = float(noise_a)
        self.noise_b = float(noise_b)
        # Sensor noise + the true-state motion advance share this
        # generator (kept distinct from np.random global, which the
        # PF uses; see run.py). Defaults to a fresh unseeded
        # Generator for ad-hoc callers that don't pass one in.
        self.env_rng = (noise_rng if noise_rng is not None
                        else np.random.default_rng())
        # Detector is stateless w.r.t. image content; build once and
        # reuse across the thousands of frames of a typical run.
        self._blob_detector = self._make_blob_detector()
        # Vignette depends only on img_size, max_range, and SCALE,
        # all fixed at construction. Cache the (img_size, img_size)
        # multiplier once instead of recomputing it per render call.
        self._vignette = self._build_vignette()

    def _build_vignette(self) -> np.ndarray:
        s = self.img_size
        cx = cy = s // 2
        sigma_px = self.max_range * SCALE / self._VIGNETTE_SIGMA_FACTOR
        y, x = np.ogrid[:s, :s]
        return np.exp(
            -((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * sigma_px ** 2))

    @property
    def snr(self) -> float:
        """Peak SNR (intensity 255) under the Foi noise model."""
        peak = 255.0
        return peak / float(np.sqrt(self.noise_a * peak + self.noise_b))

    def _make_blob_detector(self) -> cv2.SimpleBlobDetector:
        """Build a SimpleBlobDetector tuned to this camera's geometry.

        SimpleBlobDetector scans binary thresholds and keeps blobs
        that persist across the scan (MSER-style).
        """
        params = cv2.SimpleBlobDetector_Params()

        # Threshold scan. Lower bound = 2-sigma of read noise (the
        # floor we trust as not-noise when signal is zero); upper
        # bound = just below saturation so saturated cores still
        # persist across the scan.
        min_thr = 2.0 * float(np.sqrt(self.noise_b))
        max_thr = 240.0
        n_levels = 15
        params.minThreshold = float(min_thr)
        params.maxThreshold = float(max_thr)
        params.thresholdStep = float((max_thr - min_thr) / n_levels)

        # Area - the filled disk is the floor (with headroom for
        # threshold-shrunk dim blobs); the disk + ring extent is the
        # ceiling (allows a merged contour when both shells cross
        # the same threshold level).
        disk_area = np.pi * self._LANDMARK_DISK_R_PX ** 2
        ring_area = np.pi * (self._LANDMARK_RING_R_PX + 1) ** 2
        params.filterByArea = True
        params.minArea = float(0.25 * disk_area)
        params.maxArea = float(1.5 * ring_area)

        # Circularity / convexity: "looks like an isotropic blob".
        # These filters reject merged or edge-like artifacts that a
        # pure-threshold approach would otherwise back-project as
        # phantom observations.
        params.filterByCircularity = True
        params.minCircularity = self._BLOB_MIN_CIRCULARITY
        params.filterByConvexity = True
        params.minConvexity = self._BLOB_MIN_CONVEXITY

        # Inertia (eccentricity) is redundant with circularity here;
        # skip.
        params.filterByInertia = False
        # filterByColor checks the pixel value at keypoint centers
        # against blobColor. The multi-threshold scan already
        # constrains polarity, and this flag can be flaky after
        # pipeline stretching (e.g. retinex), so leave it off.
        params.filterByColor = False

        return cv2.SimpleBlobDetector_create(params)

    def render(self, true_state: RobotState,
               noise_a: float | None = None,
               noise_b: float | None = None,
               frame: str = "body") -> np.ndarray:
        """
        Render a robot-centered top-down view of the environment.

        Five layers back to front: dark floor + 1 m grid, obstacles,
        landmark disks (range-falloff brightness), radial vignette,
        Foi noise.

        frame selects orientation:

            "body"  (default, used by the filter) rotates the scene
                    with the robot's heading so bearing is observable.
            "world" uses identity rotation; stable world-axis-aligned
                    view for visualization, avoiding the warpAffine
                    artifacts of post-hoc rotation.
        """
        # Default noise to the camera's configured values; callers
        # (e.g. render_clean) can override to zero or any explicit
        # level.
        if noise_a is None:
            noise_a = self.noise_a
        if noise_b is None:
            noise_b = self.noise_b
        if noise_a < 0.0 or noise_b < 0.0:
            raise ValueError(
                f"noise_a, noise_b must be non-negative, "
                f"got {noise_a}, {noise_b}")
        if frame not in ("body", "world"):
            raise ValueError(
                f"frame must be 'body' or 'world', got {frame!r}")
        s = self.img_size
        cx = cy = s // 2
        if frame == "body":
            cos_t = float(np.cos(true_state.theta))
            sin_t = float(np.sin(true_state.theta))
        else:
            cos_t, sin_t = 1.0, 0.0

        def to_px(wx: float, wy: float) -> tuple[int, int]:
            dx = wx - true_state.x
            dy = wy - true_state.y
            bx =  cos_t * dx + sin_t * dy
            by = -sin_t * dx + cos_t * dy
            return (int(cx + bx * SCALE), int(cy - by * SCALE))

        img = np.full((s, s), 70.0, dtype=np.float32)

        # Grid every 1 m. Rotated lines aren't axis-aligned in pixel
        # space, so draw via two world endpoints and let cv2.line
        # clip; span covers the image diagonal plus a margin.
        span = int(np.ceil(s * np.sqrt(2) / (2 * SCALE))) + 1
        rx, ry = true_state.x, true_state.y
        for gx in range(int(np.floor(rx - span)),
                        int(np.ceil(rx + span)) + 1):
            cv2.line(img, to_px(gx, ry - span), to_px(gx, ry + span), 50.0, 1)
        for gy in range(int(np.floor(ry - span)),
                        int(np.ceil(ry + span)) + 1):
            cv2.line(img, to_px(rx - span, gy), to_px(rx + span, gy), 50.0, 1)

        for obs in self.map.obstacles:
            corners = np.array([
                               to_px(obs.x_min, obs.y_min),
                               to_px(obs.x_max, obs.y_min),
                               to_px(obs.x_max, obs.y_max),
                               to_px(obs.x_min, obs.y_max)], dtype=np.int32)
            cv2.fillPoly(img, [corners], 15.0)

        for lm in self.map.landmarks:
            dx = lm[0] - true_state.x
            dy = lm[1] - true_state.y
            dist = float(np.hypot(dx, dy))
            if dist > self.max_range:
                continue
            px, py = to_px(float(lm[0]), float(lm[1]))
            brightness = (self._LANDMARK_B_MIN
                          + (self._LANDMARK_B_MAX - self._LANDMARK_B_MIN)
                          * (1.0 - dist / self.max_range))
            cv2.circle(img, (px, py), self._LANDMARK_DISK_R_PX, brightness, -1)
            cv2.circle(img, (px, py), self._LANDMARK_RING_R_PX, brightness, 1)

        img *= self._vignette

        # Foi noise + saturation clip; the clip reproduces sensor
        # saturation / under-exposure.
        var = noise_a * img + noise_b
        std = np.sqrt(np.maximum(var, 0.0))
        noise = self.env_rng.normal(0.0, std).astype(np.float32)
        return np.clip(img + noise, 0, 255).astype(np.uint8)

    # Mahalanobis^2 cutoff in sensor space (bearing, distance). A
    # chi-squared(2) distribution with 0.999 quantile is ~13.82, so
    # a detection must be within ~3.7 sigma (combined) of a
    # predicted landmark. Chosen permissive enough to tolerate a
    # temporarily-off filter estimate without starving the filter
    # of real observations, while still rejecting the
    # mis-associations the old 2 m world-space gate let through.
    # The optimal Hungarian assignment then pairs each detection
    # with its best landmark instead of the greedy "nearest".
    _ASSOC_GATE = 13.82

    def extract_observations(self, image: np.ndarray, estimated_state: RobotState,
                             true_state: RobotState | None = None
                             ) -> tuple[list[Observation], ObservationStats]:
        """Detect bright blobs and build per-landmark observations + stats.

        Observations themselves are pose-independent; estimated_state
        only enters data association (Hungarian + chi^2 gate in
        sensor space).

        Warning: image must be the body-frame render. Passing a
        world-frame image silently produces garbage observations -
        the pixel-offset to body-frame mapping assumes the sensor
        already rotated the scene into the body frame.

        true_state is used only for ObservationStats bookkeeping
        (counting truly-in-range landmarks); observations themselves
        depend only on the processed image and estimated_state.

        Returns:
            observations: Accepted landmark observations for the filter.
            stats: Per-frame detector / association summary.
        """
        landmarks = self.map.landmarks
        visible_mask = np.zeros(landmarks.shape[0], dtype=bool)
        if true_state is not None:
            true_dx = landmarks[:, 0] - true_state.x
            true_dy = landmarks[:, 1] - true_state.y
            visible_mask = np.hypot(true_dx, true_dy) <= self.max_range

        keypoints = self._blob_detector.detect(image)
        stats = ObservationStats(n_keypoints=len(keypoints),
                                 n_visible_landmarks=int(np.count_nonzero(visible_mask)))
        if not keypoints:
            stats.n_missed_visible = stats.n_visible_landmarks
            return [], stats

        cx = cy = self.img_size // 2
        n_kp = len(keypoints)

        obs_bearings = np.empty(n_kp, dtype=np.float64)
        obs_distances = np.empty(n_kp, dtype=np.float64)
        for i, kp in enumerate(keypoints):
            px, py = kp.pt
            body_x = (px - cx) / SCALE
            body_y = -(py - cy) / SCALE
            obs_bearings[i] = np.arctan2(body_y, body_x)
            obs_distances[i] = np.hypot(body_x, body_y)

        ex = estimated_state.x
        ey = estimated_state.y
        eth = estimated_state.theta
        dx = landmarks[:, 0] - ex
        dy = landmarks[:, 1] - ey
        pred_distances = np.hypot(dx, dy)
        pred_bearings = wrap_angle(np.arctan2(dy, dx) - eth)
        n_lm = landmarks.shape[0]

        b_err = wrap_angle(
            obs_bearings[:, None] - pred_bearings[None, :])
        d_err = obs_distances[:, None] - pred_distances[None, :]
        cost = ((b_err / self.sigma_bearing) ** 2
                + (d_err / self.sigma_distance) ** 2)

        # Landmarks beyond sensor range cannot be the source.
        out_of_range = pred_distances > self.max_range
        cost[:, out_of_range] = 1e9

        # Pad to square so linear_sum_assignment handles unequal counts.
        k = max(n_kp, n_lm)
        padded = np.full((k, k), 1e9, dtype=np.float64)
        padded[:n_kp, :n_lm] = cost
        row_ind, col_ind = linear_sum_assignment(padded)

        obs: list[Observation] = []
        accepted_costs: list[float] = []
        for i, j in zip(row_ind, col_ind, strict=False):
            if i >= n_kp:
                continue
            if j >= n_lm:
                stats.n_unassigned += 1
                continue
            if cost[i, j] > self._ASSOC_GATE:
                stats.n_rejected_gate += 1
                continue
            assoc_cost = float(cost[i, j])
            accepted_costs.append(assoc_cost)
            obs.append(Observation(int(j),float(obs_bearings[i]), float(obs_distances[i])))
            if visible_mask[j]:
                stats.n_visible_assigned += 1
            else:
                stats.n_false_assignments += 1

        stats.n_assigned = len(obs)
        stats.n_missed_visible = max(
            0, stats.n_visible_landmarks - stats.n_visible_assigned)
        if accepted_costs:
            stats.mean_assoc_cost = float(np.mean(accepted_costs))
        return obs, stats

    def render_clean(self, true_state: RobotState,
                     frame: str = "body") -> np.ndarray:
        """Noiseless render; both noise terms zeroed."""
        return self.render(true_state, noise_a=0.0, noise_b=0.0, frame=frame)

    def render_map(self) -> np.ndarray:
        """Noiseless world-scale top-down view of the full map.

        Drops the per-landmark range falloff and radial vignette:
        neither is meaningful without a robot pose.
        """
        w_px = max(1, int(round(self.map.width * SCALE)))
        h_px = max(1, int(round(self.map.height * SCALE)))

        def to_px(wx: float, wy: float) -> tuple[int, int]:
            return (int(wx * SCALE), int(h_px - 1 - wy * SCALE))

        img = np.full((h_px, w_px), 70.0, dtype=np.float32)
        for gx in range(int(np.ceil(self.map.width)) + 1):
            cv2.line(img, to_px(gx, 0.0), to_px(gx, self.map.height), 50.0, 1)
        for gy in range(int(np.ceil(self.map.height)) + 1):
            cv2.line(img, to_px(0.0, gy), to_px(self.map.width, gy), 50.0, 1)

        for obs in self.map.obstacles:
            corners = np.array([
                               to_px(obs.x_min, obs.y_min),
                               to_px(obs.x_max, obs.y_min),
                               to_px(obs.x_max, obs.y_max),
                               to_px(obs.x_min, obs.y_max)], dtype=np.int32)
            cv2.fillPoly(img, [corners], 15.0)

        for lm in self.map.landmarks:
            px, py = to_px(float(lm[0]), float(lm[1]))
            cv2.circle(img, (px, py), self._LANDMARK_DISK_R_PX, self._LANDMARK_B_MAX, -1)
            cv2.circle(img, (px, py), self._LANDMARK_RING_R_PX, self._LANDMARK_B_MAX, 1)

        return np.clip(img, 0, 255).astype(np.uint8)

    def save_image(self, image: np.ndarray,
                   path: str | Path) -> None:
        cv2.imwrite(str(path), image)
