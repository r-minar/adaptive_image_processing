"""
UKF localizer with a pfilter-compatible shim.

Drop-in replacement for sim.particle.ParticleFilter as consumed by sim.policy.AdaptivePolicy and
run.py. Exposes the subset of the PF's surface that the policy actually reads (particles, weights,
mean_state, cov_state) plus an update(observed=None, **kwargs) method that accepts the same v /
omega / dt / sigma_v / sigma_omega / observations kwargs the policy already passes.

particles is deliberately a (0, 3) empty array so the policy's existing _estimate_state /
_uncertainty_trace fall through to the mean_state / cov_state path. That keeps sim/policy.py
unchanged.
"""

from __future__ import annotations

import numpy as np
from filterpy.kalman import MerweScaledSigmaPoints, UnscentedKalmanFilter

from sim.simulation import RobotState, wrap_angle


def _fx(x: np.ndarray, dt: float, u: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """Midpoint-integrated velocity dynamics; matches apply_motion."""
    v, omega = u
    theta = x[2]
    theta_mid = theta + 0.5 * omega * dt
    return np.array([
        x[0] + v * np.cos(theta_mid) * dt,
        x[1] + v * np.sin(theta_mid) * dt,
        wrap_angle(x[2] + omega * dt)])


def _hx_landmark(x: np.ndarray, lm: np.ndarray = None) -> np.ndarray:
    """Predicted (bearing, distance) for a single landmark from pose x."""
    dx = lm[0] - x[0]
    dy = lm[1] - x[1]
    return np.array([
        wrap_angle(np.arctan2(dy, dx) - x[2]),
        np.hypot(dx, dy)])


def _residual_z(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # Wrap bearing so a residual across +/-pi doesn't dwarf the innovation.
    r = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    r[0] = wrap_angle(r[0])
    return r


def _residual_x(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    r = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    r[2] = wrap_angle(r[2])
    return r


def _x_mean(sigmas: np.ndarray, Wm: np.ndarray) -> np.ndarray:
    # Circular mean for theta to keep the +/-pi wrap from collapsing the mean.
    x = np.empty(3)
    x[0] = np.dot(sigmas[:, 0], Wm)
    x[1] = np.dot(sigmas[:, 1], Wm)
    x[2] = np.arctan2(np.dot(np.sin(sigmas[:, 2]), Wm),
        np.dot(np.cos(sigmas[:, 2]), Wm))
    return x


def _z_mean(sigmas: np.ndarray, Wm: np.ndarray) -> np.ndarray:
    z = np.empty(2)
    z[0] = np.arctan2(np.dot(np.sin(sigmas[:, 0]), Wm),
        np.dot(np.cos(sigmas[:, 0]), Wm))
    z[1] = np.dot(sigmas[:, 1], Wm)
    return z


def _enforce_pd(P: np.ndarray, min_eig: np.ndarray) -> np.ndarray:
    """Symmetrise P and floor its eigenvalues at min_eig.

    Without the floor, tight landmark measurements can shrink P so
    far that real innovations look like outliers to the Mahalanobis
    gate and the filter stops accepting useful updates.
    """
    P = 0.5 * (P + P.T)
    eigvals, eigvecs = np.linalg.eigh(P)
    eigvals = np.maximum(eigvals, min_eig)
    return (eigvecs * eigvals) @ eigvecs.T


class UKFLocalizer:
    """
    Unscented Kalman filter over pose (x, y, theta) with bearing/range landmark updates. Facade
    matches the subset of ParticleFilter that AdaptivePolicy consumes.
    """

    def __init__(self,
        init_state: RobotState,
        landmarks: np.ndarray,
        sigma_xy: float,
        sigma_theta: float,
        sigma_v_predict: float,
        sigma_omega_predict: float,
        sigma_bearing: float,
        sigma_distance: float) -> None:
        """
        Build a Merwe-scaled UKF at init_state with the given priors.

        Args:
            init_state: Starting pose. The filter's mean x is seeded from this; the prior
                covariance is diagonal with sigmas from sigma_xy / sigma_theta.
            landmarks: (N, 2) world-frame landmark positions. Held by reference; mutating after
                construction is undefined.
            sigma_xy, sigma_theta: Prior stddevs on initial pose.
            sigma_v_predict, sigma_omega_predict: Motion-noise stddevs used to build the
                process-noise Q matrix each step.
            sigma_bearing, sigma_distance: Measurement-noise stddevs used to build R (with a 4x
                variance inflation to absorb blob-detector centroid bias the Gaussian update can't
                reweight).
        """
        self._landmarks = np.asarray(landmarks, dtype=np.float64)
        self._sigma_v_predict = float(sigma_v_predict)
        self._sigma_omega_predict = float(sigma_omega_predict)
        self._sigma_bearing = float(sigma_bearing)
        self._sigma_distance = float(sigma_distance)

        points = MerweScaledSigmaPoints(n=3, alpha=0.3, beta=2.0, kappa=0.0)
        self._ukf = UnscentedKalmanFilter(dim_x=3, dim_z=2, dt=1.0,
            hx=_hx_landmark, fx=_fx, points=points,
            x_mean_fn=_x_mean, z_mean_fn=_z_mean,
            residual_x=_residual_x, residual_z=_residual_z)
        self._ukf.x = np.array([init_state.x, init_state.y, init_state.theta], dtype=np.float64)
        self._ukf.P = np.diag([sigma_xy ** 2, sigma_xy ** 2, sigma_theta ** 2]).astype(np.float64)
        # Modest R inflation (2x std, 4x variance) above nominal sensor sigmas accounts for
        # sub-pixel blob-center noise that isn't part of the theoretical sensor model. Heavier
        # inflation isn't needed now that extract_observations gates associations using the
        # filter's covariance (the feedback loop that caused long-horizon divergence was bad data
        # association, not measurement weighting).
        r_inflate = 4.0
        self._ukf.R = np.diag([sigma_bearing ** 2 * r_inflate,
             sigma_distance ** 2 * r_inflate]).astype(np.float64)
        # P eigenvalue floor, purely for Cholesky stability on long runs.
        self._P_min_eig = np.array([1e-6, 1e-6, 1e-6], dtype=np.float64)

    @property
    def particles(self) -> np.ndarray:
        """
        Empty (0, 3) array. The UKF has no particle representation; this property exists so the
        policy's particle-array code path reliably falls through to mean_state / cov_state.
        """
        return np.zeros((0, 3), dtype=np.float64)

    @property
    def weights(self) -> np.ndarray:
        """
        Empty array  -  matches the shape story of particles.
        """
        return np.zeros(0, dtype=np.float64)

    @property
    def mean_state(self) -> np.ndarray:
        """
        Current filter mean [x, y, theta] (wrapped theta).
        """
        return np.asarray(self._ukf.x, dtype=np.float64)

    @property
    def cov_state(self) -> np.ndarray:
        """
        Current filter covariance matrix (3x3). Its [0,0]+[1,1] trace is what the policy's
        uncertainty signal reads.
        """
        return np.asarray(self._ukf.P, dtype=np.float64)

    @property
    def n_eff(self) -> float:
        """
        Effective sample size, always 1 for a Gaussian filter. Returned for API parity with
        sim.particle.ParticleFilter.
        """
        return 1.0

    # Mahalanobis^2 cutoff for measurement gating. chi^2(2 DOF, 0.997) ~ 11.83, i.e. reject if the
    # observation is more than ~3sigma from the predicted (bearing, distance). Keeps the filter
    # robust to the fake associations the blob detector occasionally produces.
    _MAHALANOBIS_GATE = 11.83

    def update(self, observed=None, **kwargs) -> None:
        """
        Run one predict/update cycle. Mirrors ParticleFilter.update.

        The policy calls this twice per timestep (once with observations=None for predict, once
        with dt=0 and observations for measurement update). Here both happen in one call,
        dispatched on whether dt > 0 / observations is non-empty.

        Args:
            observed: Accepted for signature parity with the PF; ignored.
            **kwargs: Expects v, omega, dt, sigma_v,
                sigma_omega, observations. dt > 0 triggers a predict with process-noise Q scaled
                from the provided sigmas. Each observation is applied sequentially with Mahalanobis
                gating against regenerated sigma points so one outlier can't corrupt subsequent
                landmark updates this step.
        """
        v = float(kwargs.get("v", 0.0))
        omega = float(kwargs.get("omega", 0.0))
        dt = float(kwargs.get("dt", 0.0))
        sigma_v = float(kwargs.get("sigma_v", self._sigma_v_predict))
        sigma_omega = float(kwargs.get("sigma_omega", self._sigma_omega_predict))
        observations = kwargs.get("observations") or []

        if dt > 0.0:
            sv = sigma_v * dt
            sw = sigma_omega * dt
            # Floor Q for numerical stability only.
            eps = 1e-9
            self._ukf.Q = np.diag([max(sv ** 2, eps), max(sv ** 2, eps), max(sw ** 2, eps)])
            self._ukf.predict(dt=dt, u=(v, omega))
            self._ukf.x[2] = wrap_angle(self._ukf.x[2])
            self._ukf.P = _enforce_pd(self._ukf.P, self._P_min_eig)

        for obs in observations:
            lm = self._landmarks[obs.landmark_id]
            z = np.array([obs.bearing, obs.distance], dtype=np.float64)

            # Regenerate sigma points from the *current* (x, P). filterpy's UKF.update() re-uses
            # self.sigmas_f from the last predict, so sequential landmark updates within one call
            # would otherwise score against stale sigma points.
            self._ukf.sigmas_f = self._ukf.points_fn.sigma_points(self._ukf.x, self._ukf.P)

            if not self._mahalanobis_accept(z, lm):
                continue

            self._ukf.update(z=z, hx=_hx_landmark, lm=lm)
            self._ukf.x[2] = wrap_angle(self._ukf.x[2])
            self._ukf.P = _enforce_pd(self._ukf.P, self._P_min_eig)

    def _mahalanobis_accept(self, z: np.ndarray, lm: np.ndarray) -> bool:
        """Gate one observation against the *current* posterior.

        Recomputes the innovation covariance from sigma points each
        call so sequential landmark updates score against current
        statistics, not stale ones. Returns False on singular S.
        """
        sigmas_h = np.asarray([_hx_landmark(s, lm=lm) for s in self._ukf.sigmas_f])
        Wm, Wc = self._ukf.Wm, self._ukf.Wc
        z_pred = _z_mean(sigmas_h, Wm)
        innovation = _residual_z(z, z_pred)
        Pz = self._ukf.R.copy()
        for i in range(sigmas_h.shape[0]):
            dz = _residual_z(sigmas_h[i], z_pred)
            Pz += Wc[i] * np.outer(dz, dz)
        try:
            mahal_sq = float(innovation @ np.linalg.solve(Pz, innovation))
        except np.linalg.LinAlgError:
            return False
        return mahal_sq <= self._MAHALANOBIS_GATE
