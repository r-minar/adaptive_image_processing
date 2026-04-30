"""Simple potential-field obstacle avoidance.

Stateless: each call shapes the nominal (v, omega) command using
only the obstacles within safe_dist of the current pose. The robot
is treated as a point; pick safe_dist generously to accommodate the
physical body. Speed is floored at 0.1 m/s so the robot never
stalls, and near-head-on approaches break symmetry on sign(theta)
to keep ties deterministic.
"""

import numpy as np
from sim.simulation import Obstacle, RobotState


def avoid_obstacles(state: RobotState,
                    obstacles: list[Obstacle],
                    v_nom: float,
                    omega_nom: float,
                    safe_dist: float = 1.0,
                    k_omega: float = 5.0) -> tuple[float, float]:
    """
    Apply repulsive potential-field corrections to nominal velocity
    commands.

    For each obstacle within safe_dist, a repulsive force is
    computed from the nearest point on the obstacle boundary to the
    robot. The force is decomposed into a steering correction
    (omega) and a speed reduction (v). See the module docstring
    for the full formulation.

    Args:
        state: Current robot pose.
        obstacles: Axis-aligned rectangular obstacles to consider.
        v_nom: Nominal forward speed (m/s).
        omega_nom: Nominal angular rate (rad/s).
        safe_dist: Influence radius (m); no correction is applied
            from obstacles farther than this.
        k_omega: Steering gain on the potential-field magnitude.

    Returns:
        (v, omega): Adjusted commands. v is clipped to
            [0.1, v_nom]; omega is omega_nom plus the accumulated
            repulsive steering correction.
    """
    heading = np.array([np.cos(state.theta), np.sin(state.theta)])
    omega_corr = 0.0
    # Track closest obstacle for speed scaling.
    min_dist = safe_dist

    for obs in obstacles:
        # Nearest point on the obstacle boundary to the robot.
        nx = float(np.clip(state.x, obs.x_min, obs.x_max))
        ny = float(np.clip(state.y, obs.y_min, obs.y_max))
        dx = state.x - nx
        dy = state.y - ny
        distance = float(np.hypot(dx, dy))

        if distance < 1e-6:
            # The robot should never be inside an obstacle; if the
            # motion model ever lands here, steer hard left as an
            # emergency escape and force the speed-scale branch to
            # the minimum (v_scale = 0).
            omega_corr += k_omega * 2.0
            min_dist = 0.0
            continue

        if distance >= safe_dist:
            # Outside the influence radius; no action needed.
            continue

        min_dist = min(min_dist, distance)

        # Unit vector pointing from the obstacle boundary toward
        # the robot.
        repulse = np.array([dx / distance, dy / distance])

        # Potential-field magnitude: zero at safe_dist, grows as
        # the robot approaches.
        magnitude = k_omega * (1.0 / distance - 1.0 / safe_dist)

        # 2-D cross product heading x repulse:
        #     positive -> repulse is CCW from heading, so the
        #                 obstacle is to the left; steer right.
        #     negative -> repulse is CW from heading, so the
        #                 obstacle is to the right; steer left.
        cross = float(heading[0] * repulse[1]
                      - heading[1] * repulse[0])

        # Break symmetry for near-head-on approaches (cross ~ 0,
        # obstacle ahead). Use the sign of theta for a
        # deterministic tie-break.
        if (abs(cross) < 0.05
            and float(np.dot(heading, -repulse)) > 0.8):
            cross = 0.1 if state.theta >= 0.0 else -0.1

        omega_corr += magnitude * cross

    # Slow down proportionally when near any obstacle: v_scale
    # grows from 0 at contact to 1 at safe_dist. The max(..., 0.15)
    # keeps the robot moving even in tight quarters.
    v_scale = min_dist / safe_dist
    v = float(np.clip(v_nom * max(v_scale, 0.15), 0.1, v_nom))

    return v, float(omega_nom + omega_corr)
