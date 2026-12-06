"""Collision-certified, C2 piecewise quintic interpolation of path waypoints."""

from dataclasses import dataclass
from math import comb

import numpy as np
from scipy.optimize import minimize

from path_planner import GEOMETRY_TOLERANCE, SAFETY_MARGIN, segment_clearance


_GAUSS_NODES, _GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(8)
_GAUSS_NODES = (_GAUSS_NODES + 1) / 2
_GAUSS_WEIGHTS *= 0.5


def _bernstein(u, degree):
    return np.stack(
        [comb(degree, j) * u**j * (1 - u)**(degree - j) for j in range(degree + 1)],
        axis=-1,
    )


@dataclass(frozen=True)
class Trajectory:
    times: np.ndarray
    controls: np.ndarray
    clearance_bound: float
    speed_bound: float
    acceleration_bound: float
    objective_before: float | None = None
    objective_after: float | None = None

    def evaluate(self, times, order=0):
        """Evaluate position, velocity, acceleration or jerk."""
        if order not in (0, 1, 2, 3):
            raise ValueError("Derivative order must be 0, 1, 2 or 3.")
        times = np.asarray(times, dtype=float)
        if not np.isfinite(times).all() or np.any((times < 0) | (times > self.times[-1])):
            raise ValueError("Evaluation times must lie in the trajectory interval.")
        if len(self.times) == 1:
            point = self.controls[0, 0] if order == 0 else np.zeros(3)
            return np.broadcast_to(point, times.shape + (3,)).copy()

        segment = np.minimum(np.searchsorted(self.times, times, side="right") - 1,
                             len(self.times) - 2)
        duration = np.diff(self.times)[segment]
        u = (times - self.times[segment]) / duration
        control = self.controls[segment]
        degree = 5
        for _ in range(order):
            control = degree * np.diff(control, axis=-2) / duration[..., None, None]
            degree -= 1
        weights = _bernstein(u, degree)
        return np.sum(weights[..., None] * control, axis=-2)

    def jerk_energy(self):
        """Integrate squared jerk exactly on each quintic piece."""
        duration = np.diff(self.times)[:, None]
        t = self.times[:-1, None] + duration * _GAUSS_NODES
        jerk = self.evaluate(t, order=3)
        return float(np.sum(duration * _GAUSS_WEIGHTS * np.sum(jerk**2, axis=2)))

    def sample_times(self, samples_per_segment=100):
        u = np.linspace(0.0, 1.0, samples_per_segment, endpoint=False)
        interior = self.times[:-1, None] + np.diff(self.times)[:, None] * u
        return np.r_[interior.ravel(), self.times[-1]]


def _distance_to_chord(point, start, end):
    direction = end - start
    squared_length = float(direction @ direction)
    if squared_length == 0:
        return float(np.linalg.norm(point - start))
    u = np.clip((point - start) @ direction / squared_length, 0.0, 1.0)
    return float(np.linalg.norm(point - (start + u * direction)))


def _safe_speed(path, index, duration, clearance, bounds, tangent, speed):
    point = path[index]
    left, right = path[index - 1], path[index + 1]
    for _ in range(40):
        before = point - (2 * duration[index - 1] * speed / 5) * tangent
        after = point + (2 * duration[index] * speed / 5) * tangent
        if (
            np.all((before >= 0) & (before <= bounds))
            and np.all((after >= 0) & (after <= bounds))
            and _distance_to_chord(before[:2], left[:2], point[:2])
            < clearance[index - 1] - SAFETY_MARGIN - GEOMETRY_TOLERANCE
            and _distance_to_chord(after[:2], point[:2], right[:2])
            < clearance[index] - SAFETY_MARGIN - GEOMETRY_TOLERANCE
        ):
            return speed
        speed *= 0.5
    return 0.0


def _safe_velocities(path, duration, clearance, bounds, max_speed):
    length = np.linalg.norm(np.diff(path, axis=0), axis=1)
    direction = np.diff(path, axis=0) / length[:, None]
    tangents = np.zeros_like(path)
    initial, upper = np.zeros(len(path)), np.zeros(len(path))
    for i in range(1, len(path) - 1):
        bisector = direction[i - 1] + direction[i]
        norm = np.linalg.norm(bisector)
        if norm <= GEOMETRY_TOLERANCE:
            continue
        tangent = bisector / norm
        nominal = min(length[i - 1] / duration[i - 1], length[i] / duration[i])
        initial[i] = _safe_speed(path, i, duration, clearance, bounds, tangent,
                                 min(0.75 * max_speed, nominal))
        upper[i] = max(initial[i], _safe_speed(path, i, duration, clearance, bounds, tangent,
                                              min(max_speed, 1.25 * nominal)))
        tangents[i] = tangent
    return tangents, initial, upper


def _position_controls(path, duration, velocity):
    departure = duration[:, None] * velocity[:-1] / 5
    arrival = duration[:, None] * velocity[1:] / 5
    return np.stack(
        (path[:-1], path[:-1] + departure, path[:-1] + 2 * departure,
         path[1:] - 2 * arrival, path[1:] - arrival, path[1:]), axis=1
    )


def _optimize_speeds(path, duration, tangents, initial, upper, cylinders, limits):
    """Minimize jerk, limit penalties, and close-obstacle cost at fixed times."""
    base = np.repeat(np.stack((path[:-1], path[1:]), axis=1), 3, axis=1)
    # Each piece depends only on the normalized speeds at its two endpoints.
    scaled = tangents * upper[:, None]
    start = duration[:, None] * scaled[:-1] / 5
    end = duration[:, None] * scaled[1:] / 5
    response = np.zeros((len(duration), 6, 2, 3))
    response[:, 1, 0], response[:, 2, 0] = start, 2 * start
    response[:, 4, 1], response[:, 3, 1] = -end, -2 * end
    offsets, sensitivities = [], []
    for order, factor in enumerate((1, 5, 20, 60)):
        basis = _bernstein(_GAUSS_NODES, 5 - order)
        scale = factor / duration**order
        offsets.append(scale[:, None, None]
                       * np.einsum("qk,skd->sqd", basis, np.diff(base, n=order, axis=1)))
        sensitivities.append(scale[:, None, None, None]
                             * np.einsum("qk,sked->sqed", basis,
                                         np.diff(response, n=order, axis=1)))

    weights = duration[:, None] * _GAUSS_WEIGHTS
    jerk_scale = limits[1]**2 / limits[0]
    clearance_band = 0.08

    def objective(interior):
        full = np.r_[0.0, interior, 0.0]
        endpoint = np.column_stack((full[:-1], full[1:]))
        position, velocity, acceleration, jerk = [
            offset + np.einsum("sqed,se->sqd", sensitivity, endpoint)
            for offset, sensitivity in zip(offsets, sensitivities)
        ]
        density = np.sum(jerk**2, axis=2) / jerk_scale**2
        gradients = [np.zeros_like(position)]
        for values, limit in zip((velocity, acceleration), limits):
            norm = np.linalg.norm(values, axis=2)
            excess = np.maximum(norm / limit - 1, 0)
            density += 10 * excess**2
            slope = 20 * excess / (limit * np.maximum(norm, GEOMETRY_TOLERANCE))
            gradients.append(slope[:, :, None] * values)
        gradients.append(2 * jerk / jerk_scale**2)

        delta = position[:, :, None, :2] - cylinders[:, :2]
        distance = np.linalg.norm(delta, axis=3)
        gap = distance - cylinders[:, 3]
        proximity = np.maximum((SAFETY_MARGIN + clearance_band - gap) / clearance_band, 0)
        density += 3 * np.sum(proximity**2, axis=2)
        obstacle_slope = -6 * proximity / (clearance_band
                                           * np.maximum(distance, GEOMETRY_TOLERANCE))
        gradients[0][:, :, :2] = np.sum(obstacle_slope[..., None] * delta, axis=2)

        local = sum(np.einsum("sq,sqd,sqed->se", weights, grad, sensitivity)
                    for grad, sensitivity in zip(gradients, sensitivities))
        return float(np.sum(weights * density)), local[:-1, 1] + local[1:, 0]

    seed = np.divide(initial[1:-1], upper[1:-1], out=np.zeros(len(path) - 2),
                     where=upper[1:-1] > 0)
    before = objective(seed)[0]
    result = minimize(objective, seed, jac=True, method="L-BFGS-B",
                      bounds=[(0.0, 1.0)] * len(seed), options={"maxiter": 60})
    candidate = np.clip(result.x, 0.0, 1.0)
    after = objective(candidate)[0]
    if not np.isfinite(after) or after > before:
        return initial, before, before
    return upper * np.r_[0.0, candidate, 0.0], before, after


def _derivative_norm_bound(controls, subdivisions=3):
    """Bound the norm by the convex hull on each dyadic subinterval."""
    polygons = controls
    for _ in range(subdivisions):
        level = polygons
        left = [level[:, 0]]
        right = [level[:, -1]]
        while level.shape[1] > 1:
            level = (level[:, :-1] + level[:, 1:]) * 0.5
            left.append(level[:, 0])
            right.append(level[:, -1])
        polygons = np.concatenate((np.stack(left, axis=1),
                                   np.stack(right[::-1], axis=1)))
    return float(np.max(np.linalg.norm(polygons, axis=2)))


def plan_trajectory(env, path, *, max_speed=2.0, max_acceleration=3.0,
                    stop_at_waypoints=False, optimize=True):
    """Interpolate every waypoint with continuous velocity and acceleration."""
    path = np.asarray(path, dtype=float)
    limits = np.array([max_speed, max_acceleration])
    if not np.isfinite(limits).all() or np.any(limits <= 0):
        raise ValueError("Speed and acceleration limits must be positive and finite.")
    if np.any(env.cylinders[:, 2] < env.env_height):
        raise ValueError("This trajectory certificate requires full-height cylinders.")
    if path.ndim != 2 or path.shape[1] != 3 or len(path) == 0:
        raise ValueError("Path must have shape (N, 3) with N >= 1.")
    if not np.isfinite(path).all() or any(env.is_outside(point) for point in path):
        raise ValueError("All path points must be finite and inside the map.")
    if len(path) == 1:
        clearance = segment_clearance(env, path[0], path[0])
        if clearance <= SAFETY_MARGIN + GEOMETRY_TOLERANCE:
            raise ValueError("The waypoint does not meet the required clearance.")
        return Trajectory(np.array([0.0]), np.repeat(path[:, None, :], 6, axis=1),
                          clearance, 0.0, 0.0)

    length = np.linalg.norm(np.diff(path, axis=0), axis=1)
    if np.any(length <= GEOMETRY_TOLERANCE):
        raise ValueError("Consecutive path points must be distinct.")
    clearance = np.array([segment_clearance(env, a, b) for a, b in zip(path, path[1:])])
    if np.any(clearance <= SAFETY_MARGIN + GEOMETRY_TOLERANCE):
        raise ValueError("The path does not meet the required clearance.")

    # Use the analytic peaks of a rest-to-rest quintic as an initial timing.
    duration = np.maximum(1.875 * length / max_speed,
                          np.sqrt((10 / np.sqrt(3)) * length / max_acceleration))
    tangents = np.zeros_like(path)
    speeds = np.zeros(len(path))
    before = after = None
    if not stop_at_waypoints:
        tangents, speeds, upper = _safe_velocities(
            path, duration, clearance, np.asarray(env.space_size), max_speed
        )
        if optimize and np.any(upper):
            speeds, before, after = _optimize_speeds(
                path, duration, tangents, speeds, upper, env.cylinders, limits
            )
    controls = _position_controls(path, duration, tangents * speeds[:, None])
    deviation = np.array([
        max(_distance_to_chord(control[:2], a[:2], b[:2]) for control in segment)
        for a, b, segment in zip(path, path[1:], controls)
    ])

    speed = _derivative_norm_bound(5 * np.diff(controls, axis=1)
                                   / duration[:, None, None])
    acceleration = _derivative_norm_bound(20 * np.diff(controls, n=2, axis=1)
                                          / duration[:, None, None]**2)
    stretch = max(1.0, speed / max_speed, np.sqrt(acceleration / max_acceleration))
    return Trajectory(np.r_[0.0, np.cumsum(stretch * duration)], controls,
                      float(np.min(clearance - deviation)), float(speed / stretch),
                      float(acceleration / stretch**2), before, after)
