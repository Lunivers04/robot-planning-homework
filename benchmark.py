"""Reproduce the report's experiments, checks, and supplementary plots."""

import argparse
import csv
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from flight_environment import FlightEnvironment
from main import DEFAULT_OBSTACLES, DEFAULT_SEED, FOREST_RADII, GOAL, START
from path_planner import (
    DEFAULT_RING_POINTS, SAFETY_MARGIN, TRAJECTORY_BUFFER,
    NoPathError, plan_path, segment_clearance,
)
from trajectory_generator import plan_trajectory


def measure(function, repeats):
    timing = []
    for _ in range(repeats):
        before = perf_counter()
        result = function()
        timing.append((perf_counter() - before) * 1e3)
    return result, median(timing)


def curve_metrics(env, path, trajectory):
    t = trajectory.sample_times(1200)
    samples = trajectory.evaluate(t)
    distance = np.linalg.norm(samples[:, None, :2] - env.cylinders[None, :, :2], axis=2)
    sampled_clearance = np.min(distance - env.cylinders[:, 3], initial=np.inf)
    path_error = np.max(np.linalg.norm(trajectory.evaluate(trajectory.times) - path, axis=1))
    velocity = trajectory.evaluate(t, 1)
    acceleration = trajectory.evaluate(t, 2)
    vmax = np.max(np.linalg.norm(velocity, axis=1))
    amax = np.max(np.linalg.norm(acceleration, axis=1))

    assert np.all(samples >= -1e-11) and np.all(samples <= np.array(env.space_size) + 1e-11)
    assert path_error < 1e-10
    assert SAFETY_MARGIN < trajectory.clearance_bound <= sampled_clearance + 1e-10
    assert vmax <= trajectory.speed_bound + 1e-10 <= 2.0 + 2e-10
    assert amax <= trajectory.acceleration_bound + 1e-10 <= 3.0 + 2e-10
    if trajectory.objective_before is not None:
        assert trajectory.objective_after <= trajectory.objective_before
    duration = np.diff(trajectory.times)[:, None]
    control = trajectory.controls
    v_left, v_right = 5 * (control[:, 1] - control[:, 0]) / duration, (
        5 * (control[:, -1] - control[:, -2]) / duration
    )
    second = 20 * np.diff(control, n=2, axis=1) / duration[:, None, :]**2
    assert np.allclose(v_right[:-1], v_left[1:], atol=1e-10, rtol=0)
    assert np.allclose(second[:-1, -1], second[1:, 0], atol=1e-10, rtol=0)
    assert np.allclose(v_left[0], 0, atol=1e-10, rtol=0)
    assert np.allclose(v_right[-1], 0, atol=1e-10, rtol=0)
    speeds_at_knots = np.linalg.norm(trajectory.evaluate(trajectory.times[1:-1], 1), axis=1)

    return {
        "duration_s": float(trajectory.times[-1]),
        "certified_clearance_m": trajectory.clearance_bound,
        "sampled_clearance_m": float(sampled_clearance),
        "waypoint_error_m": float(path_error),
        "sampled_speed_mps": float(vmax),
        "sampled_acceleration_mps2": float(amax),
        "speed_bound_mps": trajectory.speed_bound,
        "acceleration_bound_mps2": trajectory.acceleration_bound,
        "min_internal_speed_mps": float(np.min(speeds_at_knots, initial=np.inf)),
        "distance_m": float(np.linalg.norm(np.diff(samples, axis=0), axis=1).sum()),
        "jerk_energy_m2ps5": trajectory.jerk_energy(),
        "objective_before": trajectory.objective_before,
        "objective_after": trajectory.objective_after,
    }


def run_case(group, env, seed, ring_points, repeats, start=START, goal=GOAL):
    row = {"group": group, "seed": seed, "obstacles": len(env.cylinders),
           "ring_points": ring_points}
    margin = SAFETY_MARGIN + TRAJECTORY_BUFFER
    if any(env.is_collide(point, epsilon=margin) for point in (start, goal)):
        return {**row, "status": "blocked_endpoint"}, None, None

    try:
        result, path_ms = measure(lambda: plan_path(env, start, goal, ring_points=ring_points),
                                  repeats)
    except NoPathError:
        return {**row, "status": "no_graph_path"}, None, None
    path = result.points
    assert np.array_equal(path[0], start) and np.array_equal(path[-1], goal)
    assert all(not env.is_outside(point) for point in path)
    clearance = min(segment_clearance(env, a, b) for a, b in zip(path, path[1:]))
    assert clearance > margin - 1e-12
    chord = np.linalg.norm(np.asarray(goal) - start)
    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    assert length >= chord - 1e-12
    trajectory, trajectory_ms = measure(lambda: plan_trajectory(env, path), repeats)
    metrics = curve_metrics(env, path, trajectory)
    row.update(status="ok", length_m=float(length), excess_pct=float(100 * (length / chord - 1)),
               path_clearance_m=clearance, waypoints=len(path), nodes=result.nodes,
               expanded=result.expanded, edge_checks=result.checked_edges,
               path_ms=path_ms, trajectory_ms=trajectory_ms, **metrics)
    return row, path, trajectory


def plot_clearance(env, path, trajectory, out):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from matplotlib.lines import Line2D

    t = trajectory.sample_times(500)
    smooth = trajectory.evaluate(t)
    clearance = np.linalg.norm(smooth[:, None, :2] - env.cylinders[None, :, :2], axis=2)
    _, index = np.unravel_index(np.argmin(clearance - env.cylinders[:, 3]), clearance.shape)
    focus = env.cylinders[index, :2]

    fig, axes = plt.subplots(2, 1, figsize=(5.0, 8.0), layout="constrained")
    for axis in axes:
        for cx, cy, _, radius in env.cylinders:
            axis.add_patch(Circle((cx, cy), radius, fc="#b6c6d2", ec="#54758c", lw=0.7))
            axis.add_patch(Circle((cx, cy), radius + SAFETY_MARGIN, fc="none",
                                  ec="#81909c", ls=":", lw=0.85))
        axis.plot(*path[:, :2].T, color="#b64427", lw=2.5, ls="--")
        axis.plot(*smooth[:, :2].T, color="#205f95", lw=1.25)
        axis.plot(*path[[0, -1], :2].T, color="#515b66", lw=1.0, ls="--")
        axis.scatter(*path[:, :2].T, facecolor="white", edgecolor="#b64427", s=19, zorder=4)
        axis.set(xlabel="x (m)", ylabel="y (m)", aspect="equal")
        axis.grid(alpha=0.17)
    axes[0].set(xlim=(0, 20), ylim=(0, 20), title="Map overview")
    axes[1].set(xlim=(focus[0] - 1.25, focus[0] + 1.25),
                ylim=(focus[1] - 1.25, focus[1] + 1.25),
                title="Closest cylinder")
    handles = [
        Line2D([0], [0], color="#b64427", lw=2.5, ls="--", label="Polyline"),
        Line2D([0], [0], color="#205f95", lw=1.25, label="Quintic trajectory"),
        Line2D([0], [0], color="#515b66", lw=1.0, ls="--", label="Start-goal line"),
        Line2D([0], [0], color="#81909c", lw=1.4, ls=":", label="0.20 m safety boundary"),
    ]
    axes[0].legend(handles=handles, loc="upper left", fontsize=9, frameon=False)
    fig.savefig(out / "clearance_xy.png", dpi=240)
    plt.close(fig)


def plot_derivatives(optimized, initial, out):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(5.5, 5.6), sharex=True, layout="constrained")
    for trajectory, label, color, style in (
        (initial, "Initial trajectory", "#a54a31", "--"),
        (optimized, "Optimized trajectory", "#205f95", "-"),
    ):
        t = trajectory.sample_times(300)
        for order, axis in enumerate(axes, 1):
            magnitude = np.linalg.norm(trajectory.evaluate(t, order), axis=1)
            axis.plot(t, magnitude, color=color, ls=style, lw=1.55, label=label)
    for axis, limit, label in zip(
        axes, (2, 3, None), ("Speed (m/s)", "Acceleration (m/s²)", "Jerk (m/s³)")
    ):
        if limit is not None:
            axis.axhline(limit, color="#747474", ls=":", lw=0.9)
        axis.set_ylabel(label)
        axis.grid(alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False)
    axes[-1].set_xlabel("Time (s)")
    fig.savefig(out / "derivatives.png", dpi=240)
    plt.close(fig)


def summarize(rows, name, title):
    print(title)
    for value in sorted({row[name] for row in rows}):
        selected = [row for row in rows if row[name] == value]
        ok = [row for row in selected if row["status"] == "ok"]
        blocked = sum(row["status"] == "blocked_endpoint" for row in selected)
        if not ok:
            print(value, "no successful runs")
            continue
        metric = lambda field: np.array([row[field] for row in ok])
        print(f"{value}: {len(ok)}/{len(selected) - blocked} feasible, {blocked} blocked; "
              f"path ms {np.median(metric('path_ms')):.3f}/{np.percentile(metric('path_ms'),90):.3f}, "
              f"traj ms {np.median(metric('trajectory_ms')):.3f}, "
              f"excess % {np.median(metric('excess_pct')):.4f}, "
              f"worst cert {np.min(metric('certified_clearance_m')):.5f} m, "
              f"expanded {np.median(metric('expanded')):.1f}, "
              f"checked {np.median(metric('edge_checks')):.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("report"))
    args = parser.parse_args()
    figures = args.output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    default = FlightEnvironment(DEFAULT_OBSTACLES, seed=DEFAULT_SEED, radius_range=FOREST_RADII)
    detailed, path, trajectory = run_case("default", default, DEFAULT_SEED,
                                          DEFAULT_RING_POINTS, 7)
    print("Default:", detailed)
    print("Path:", path.tolist())
    print("Waypoint times:", trajectory.times.tolist())
    initial, initial_ms = measure(lambda: plan_trajectory(default, path, optimize=False), 7)
    initial_metrics = curve_metrics(default, path, initial)
    print("Initial trajectory:", initial_metrics, "planning ms:", initial_ms)
    stopped = plan_trajectory(default, path, stop_at_waypoints=True)
    stop_metrics = curve_metrics(default, path, stopped)
    print("Rest-at-waypoints baseline:", stop_metrics)

    check = FlightEnvironment(0)
    check.cylinders = np.array([[10.0, 10.0, 5.0, 0.3]])
    radius = 0.3 + SAFETY_MARGIN + TRAJECTORY_BUFFER
    shortest_xy = 2 * np.sqrt(7**2 - radius**2) + 2 * radius * np.arcsin(radius / 7)
    shortest = float(np.hypot(shortest_xy, 3))
    resolutions = (8, 16, 32, 64)
    analytic = [run_case("single_cylinder", check, "", n, 3,
                         (3., 10., 0.), (17., 10., 3.))[0] for n in resolutions]
    print(f"Single-cylinder exact infimum: {shortest:.8f} m")
    for row in analytic:
        print(row["ring_points"], f"{row['length_m']:.8f} m, "
              f"excess {(row['length_m'] - shortest) * 1000:.3f} mm")

    density, resolution = [], []
    for count in (25, 50, 100):
        for seed in range(24):
            env = FlightEnvironment(count, seed=seed)
            row, _, _ = run_case("density", env, seed, DEFAULT_RING_POINTS, 1)
            density.append(row)
            if count == 50 and row["status"] == "ok" and row["waypoints"] > 2:
                for n in resolutions:
                    if n == DEFAULT_RING_POINTS:
                        resolution.append({**row, "group": "resolution"})
                    else:
                        test, _, _ = run_case("resolution", env, seed, n, 1)
                        resolution.append(test)
    summarize(density, "obstacles", "Density cohort (all 24 maps per density)")
    summarize(resolution, "ring_points", "Resolution cohort (shared 50-obstacle maps requiring detours)")

    rows = [detailed,
            {**detailed, **initial_metrics, "group": "initial", "trajectory_ms": initial_ms},
            {**detailed, **stop_metrics, "group": "stop_baseline", "trajectory_ms": ""},
            *analytic, *density, *resolution]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (args.output_dir / "benchmark.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    plot_clearance(default, path, trajectory, figures)
    plot_derivatives(trajectory, initial, figures)


if __name__ == "__main__":
    main()
