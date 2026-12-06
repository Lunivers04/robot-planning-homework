"""Run the course scenario and display the two requested result figures."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from flight_environment import FlightEnvironment
from path_planner import DEFAULT_RING_POINTS, SAFETY_MARGIN, plan_path, segment_clearance
from trajectory_generator import plan_trajectory


START = (1.0, 2.0, 0.0)
GOAL = (18.0, 18.0, 3.0)
DEFAULT_OBSTACLES = 115
DEFAULT_SEED = 131
FOREST_RADII = (0.42, 0.70)


def plot_trajectory(path, trajectory):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(7.0, 6.1), layout="constrained")
    t = trajectory.sample_times(180)
    coordinates = trajectory.evaluate(t)
    for i, (axis, coordinate) in enumerate(zip(axes, "xyz")):
        axis.plot(t, coordinates[:, i], color="#205f95", lw=2, label="Quintic trajectory")
        axis.scatter(trajectory.times, path[:, i], s=26, marker="o", zorder=3,
                     facecolor="white", edgecolor="#ac3f27", linewidth=1.3, label="Waypoints")
        axis.set_ylabel(f"{coordinate} (m)")
        axis.grid(alpha=0.25)
    axes[0].legend(loc="upper left", frameon=False)
    axes[-1].set_xlabel("Time (s)")
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random forest seed.")
    parser.add_argument("--obstacles", type=int, default=DEFAULT_OBSTACLES,
                        help="Number of cylinders in the forest.")
    parser.add_argument("--ring-points", type=int, default=DEFAULT_RING_POINTS)
    parser.add_argument("--save-dir", type=Path, help="Save the two figures as PNG files.")
    parser.add_argument("--no-show", action="store_true", help="Use a headless backend.")
    args = parser.parse_args(argv)

    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    try:
        env = FlightEnvironment(args.obstacles, seed=args.seed, radius_range=FOREST_RADII)
        start_time = perf_counter()
        result = plan_path(env, START, GOAL, ring_points=args.ring_points)
        path_time = perf_counter() - start_time
        path = result.points
        start_time = perf_counter()
        trajectory = plan_trajectory(env, path)
        trajectory_time = perf_counter() - start_time
    except (ValueError, RuntimeError) as error:
        parser.exit(2, f"Planning failed: {error}\n")

    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    clearance = min(segment_clearance(env, a, b) for a, b in zip(path, path[1:]))
    error = np.linalg.norm(trajectory.evaluate(trajectory.times) - path, axis=1).max()
    print(f"Random forest: {len(env.cylinders)} cylinders, seed {args.seed}")
    print(f"Path: {len(path)} waypoints, {length:.4f} m, {clearance:.4f} m clearance, "
          f"{path_time * 1e3:.2f} ms")
    print(f"Search: {result.expanded} expansions, {result.checked_edges} edge checks")
    print(f"Trajectory: {trajectory.times[-1]:.3f} s duration, "
          f"{trajectory.clearance_bound:.4f} m certified clearance, "
          f"{error:.2e} m waypoint error, {trajectory_time * 1e3:.2f} ms")
    print(f"Integrated squared jerk: {trajectory.jerk_energy():.3f} m^2/s^5")

    figures = (env.plot_cylinders(path, show=False, safety_margin=SAFETY_MARGIN),
               plot_trajectory(path, trajectory))
    if args.save_dir is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        for name, fig in zip(("path_3d", "trajectory_xyz"), figures):
            fig.savefig(args.save_dir / f"{name}.png", dpi=240, bbox_inches="tight")
    if not args.no_show:
        plt.show()
    for figure in figures:
        plt.close(figure)


if __name__ == "__main__":
    main()
