"""Course map, point predicates and visualization for upright cylinders."""

import numpy as np


class FlightEnvironment:
    def __init__(self, obs_num, *, seed=None, radius_range=(0.1, 0.3)):
        self.env_width = 20.0
        self.env_length = 20.0
        self.env_height = 5.0
        self.space_size = (self.env_width, self.env_length, self.env_height)
        self._obs_num = obs_num
        self._rng = np.random.default_rng(seed)
        self.cylinders = self.generate_random_cylinders(
            self.space_size, obs_num, *radius_range, self.env_height, self.env_height
        )

    def generate_random_cylinders(
        self, space_size, count, min_radius, max_radius, min_height, max_height,
        max_tries=100000,
    ):
        if count < 0:
            raise ValueError("The obstacle count cannot be negative.")
        width, length, height = space_size
        cylinders = np.empty((count, 4))
        placed = 0
        for _ in range(max_tries):
            if placed == count:
                return cylinders
            radius = self._rng.uniform(min_radius, max_radius)
            cylinder_height = self._rng.uniform(min_height, min(max_height, height))
            x = self._rng.uniform(radius, width - radius)
            y = self._rng.uniform(radius, length - radius)
            previous = cylinders[:placed]
            distance = np.hypot(x - previous[:, 0], y - previous[:, 1])
            if np.all(distance >= radius + previous[:, 3]):
                cylinders[placed] = (x, y, cylinder_height, radius)
                placed += 1
        if placed == count:
            return cylinders
        raise RuntimeError(f"Placed only {placed} of {count} non-overlapping cylinders.")

    def is_outside(self, point):
        """Return whether a point lies outside the closed map box."""
        x, y, z = point
        return not (0 <= x <= self.env_width and 0 <= y <= self.env_length
                    and 0 <= z <= self.env_height)

    def is_collide(self, point, epsilon=0.2):
        """Treat contact with a cylinder expanded by epsilon as collision."""
        x, y, z = point
        cx, cy, height, radius = self.cylinders.T
        return bool(np.any((z >= 0) & (z <= height)
                           & (np.hypot(x - cx, y - cy) <= radius + epsilon)))

    def plot_cylinders(self, path=None, *, show=True, safety_margin=0.2):
        """Draw the 3D map and an overhead view of the complete route."""
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(10.0, 5.2) if path is not None else (7.0, 5.3),
                         layout="constrained")
        if path is not None:
            grid = fig.add_gridspec(1, 2, width_ratios=(1.12, 1))
            ax = fig.add_subplot(grid[0], projection="3d", computed_zorder=False)
            overview = fig.add_subplot(grid[1])
        else:
            ax = fig.add_subplot(projection="3d", computed_zorder=False)
        theta = np.linspace(0, 2 * np.pi, 33)
        for cx, cy, height, radius in self.cylinders:
            x = cx + radius * np.cos(theta)
            y = cy + radius * np.sin(theta)
            ax.plot_surface(np.tile(x, (2, 1)), np.tile(y, (2, 1)),
                            np.broadcast_to([[0], [height]], (2, len(theta))),
                            color="#7796a9", alpha=0.33, linewidth=0, shade=False)
            ax.plot(x, y, np.full_like(x, height), color="#7796a9", lw=0.5, alpha=0.70)

        ax.set(xlim=(0, self.env_width), ylim=(0, self.env_length),
               zlim=(0, self.env_height), xlabel="x (m)", ylabel="y (m)", zlabel="z (m)",
               xticks=(0, 5, 10, 15, 20), yticks=(0, 5, 10, 15, 20), zticks=(0, 2.5, 5))
        ax.set_box_aspect(self.space_size)
        ax.view_init(elev=47, azim=-64)
        if path is not None:
            path = np.asarray(path)
            ax.plot(*path.T, color="#b64427", lw=2.5, zorder=6, label="Planned path")
            ax.scatter(*path[1:-1].T, color="#b64427", s=18, depthshade=False, zorder=7)
            ax.scatter(*path[0], color="#153a59", marker="o", s=35, depthshade=False,
                       zorder=8, label="Start")
            ax.scatter(*path[-1], color="#268265", marker="^", s=46, depthshade=False,
                       zorder=8, label="Goal")
            ax.set_title("3D route")
            ax.legend(loc="upper left", frameon=False, fontsize=9)
            self._plot_top_view(overview, path[:, :2], safety_margin)
        if show:
            plt.show()
        return fig

    def _plot_top_view(self, axis, xy, safety_margin):
        from matplotlib.lines import Line2D
        from matplotlib.patches import Circle
        from matplotlib.patheffects import Normal, Stroke

        for x, y, _, radius in self.cylinders:
            axis.add_patch(Circle((x, y), radius, facecolor="#b7ccd8", edgecolor="#577487",
                                  linewidth=0.65))
            axis.add_patch(Circle((x, y), radius + safety_margin, fill=False,
                                  linestyle=":", linewidth=0.7, edgecolor="#647988",
                                  alpha=0.65))
        straight, = axis.plot(*xy[[0, -1]].T, color="#515b66", linewidth=1.45,
                              linestyle="--", label="Start-goal line")
        route, = axis.plot(*xy.T, color="#b64427", linewidth=2.5, zorder=4,
                           label="Planned path",
                           path_effects=[Stroke(linewidth=3.7, foreground="white"), Normal()])
        distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        if distance[-1] >= 3.0:
            for fraction in (0.23, 0.50, 0.77):
                section = fraction * distance[-1] + np.array([-0.24, 0.24])
                tail, tip = np.column_stack([np.interp(section, distance, coordinate)
                                             for coordinate in xy.T])
                axis.annotate("", xy=tip, xytext=tail,
                              arrowprops={"arrowstyle": "-|>", "color": "#b64427",
                                          "mutation_scale": 13, "linewidth": 1.8}, zorder=5)
        axis.scatter(*xy[0], color="#153a59", marker="o", s=38, zorder=6)
        axis.scatter(*xy[-1], color="#268265", marker="^", s=48, zorder=6)
        axis.set(xlim=(0, self.env_width), ylim=(0, self.env_length), aspect="equal",
                 xticks=(0, 5, 10, 15, 20), yticks=(0, 5, 10, 15, 20),
                 xlabel="x (m)", ylabel="y (m)", title="Full route (top view)")
        axis.set_axisbelow(True)
        axis.grid(alpha=0.25)
        safety_boundary = Line2D([0], [0], color="#647988", linestyle=":",
                                 label="Safety boundary")
        axis.legend(handles=(route, straight, safety_boundary), loc="upper left",
                    facecolor="white", framealpha=0.95, fontsize=9)
