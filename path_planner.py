"""A* on a planar visibility graph for the course's full-height cylinders."""

from dataclasses import dataclass
from heapq import heappop, heappush

import numpy as np


SAFETY_MARGIN = 0.20
TRAJECTORY_BUFFER = 0.025
DEFAULT_RING_POINTS = 32
GEOMETRY_TOLERANCE = 1e-9


class NoPathError(ValueError):
    """The endpoints or the sampled visibility graph admit no safe route."""


@dataclass(frozen=True)
class PathResult:
    points: np.ndarray
    nodes: int
    expanded: int
    checked_edges: int


def _require_full_height(env):
    if np.any(env.cylinders[:, 2] < env.env_height):
        raise ValueError("This planner requires full-height course cylinders.")


def _segment_distances_squared(start, ends, centers):
    """Squared XY distance from each center to each closed line segment."""
    delta = ends - start
    offset = centers - start
    length_squared = np.sum(delta * delta, axis=1)
    projection = np.divide(
        (delta[:, None, :] * offset).sum(axis=2),
        length_squared[:, None],
        out=np.zeros((len(ends), len(centers))),
        where=length_squared[:, None] > 0,
    )
    nearest = np.clip(projection, 0.0, 1.0)[:, :, None] * delta[:, None, :]
    difference = offset - nearest
    return (difference * difference).sum(axis=2)


def segment_clearance(env, start, end):
    """Minimum horizontal clearance to the physical cylinders along an edge."""
    if len(env.cylinders) == 0:
        return float("inf")
    squared = _segment_distances_squared(
        np.asarray(start)[:2], np.asarray(end)[None, :2], env.cylinders[:, :2]
    )
    return float(np.min(np.sqrt(squared[0]) - env.cylinders[:, 3]))


def _visibility_nodes(start, goal, centers, radii, bounds, ring_points):
    angles = np.linspace(0, 2 * np.pi, ring_points, endpoint=False)
    unit = np.column_stack((np.cos(angles), np.sin(angles)))
    # Consecutive ring points form a chord strictly outside the inflated disk.
    ring_radii = (radii + 2 * GEOMETRY_TOLERANCE) / np.cos(np.pi / ring_points)
    ring = (centers[:, None, :] + ring_radii[:, None, None] * unit).reshape(-1, 2)
    ring = ring[np.all((ring >= 0.0) & (ring <= bounds), axis=1)]
    delta = ring[:, None, :] - centers
    outside = np.all(np.sum(delta * delta, axis=2) > radii**2, axis=1)
    return np.vstack((start, goal, ring[outside]))


def _visible_edges(start, ends, centers, radii_squared, box_min, box_max):
    """Check segments between already validated free endpoints."""
    low = np.minimum(start, ends)
    high = np.maximum(start, ends)
    overlaps = ((low[:, None, 0] <= box_max[:, 0])
                & (high[:, None, 0] >= box_min[:, 0])
                & (low[:, None, 1] <= box_max[:, 1])
                & (high[:, None, 1] >= box_min[:, 1]))
    edge, obstacle = np.nonzero(overlaps)
    dx, dy = (ends - start).T
    cx, cy = (centers - start).T
    dx, dy = dx[edge], dy[edge]
    cx, cy = cx[obstacle], cy[obstacle]
    length_squared = dx**2 + dy**2
    dot = dx * cx + dy * cy
    cross = dx * cy - dy * cx
    # With both endpoints free, only projections inside the segment can collide.
    blocked = ((dot > 0) & (dot < length_squared)
               & (cross**2 <= radii_squared[obstacle] * length_squared))
    visible = np.ones(len(ends), dtype=bool)
    visible[edge[blocked]] = False
    return visible


def _visibility_graph(nodes, centers, radii):
    """Build a symmetric adjacency matrix by checking each unordered pair once."""
    graph = np.zeros((len(nodes), len(nodes)), dtype=bool)
    box_min, box_max = centers - radii[:, None], centers + radii[:, None]
    radii_squared = radii**2
    for index, start in enumerate(nodes[:-1]):
        others = slice(index + 1, None)
        visible = _visible_edges(start, nodes[others], centers, radii_squared, box_min, box_max)
        graph[index, others] = visible
        graph[others, index] = visible
    return graph


def _astar(nodes, graph):
    """Run standard A* on an explicit graph with Euclidean edge costs."""
    heuristic = np.linalg.norm(nodes - nodes[1], axis=1)
    costs = np.full(len(nodes), np.inf)
    parents = np.full(len(nodes), -1, dtype=int)
    costs[0] = 0.0
    queue = [(float(heuristic[0]), 0.0, 0)]
    expanded = 0

    while queue:
        _, cost, index = heappop(queue)
        if cost != costs[index]:
            continue
        if index == 1:
            break
        expanded += 1
        neighbors = np.flatnonzero(graph[index])
        next_costs = cost + np.linalg.norm(nodes[neighbors] - nodes[index], axis=1)
        improved = next_costs < costs[neighbors]
        updated = neighbors[improved]
        costs[updated] = next_costs[improved]
        parents[updated] = index
        for neighbor in updated:
            next_cost = float(costs[neighbor])
            heappush(queue, (next_cost + float(heuristic[neighbor]), next_cost, neighbor))
    else:
        raise NoPathError("No route in the visibility graph at this ring resolution.")

    indices = [1]
    while indices[-1] != 0:
        indices.append(parents[indices[-1]])
    return nodes[indices[::-1]], expanded


def plan_path(env, start, goal, *, ring_points=DEFAULT_RING_POINTS):
    """Minimize path length on the sampled graph and assign height by arclength."""
    _require_full_height(env)
    if ring_points < 8:
        raise ValueError("Use at least eight samples per obstacle.")
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    margin = SAFETY_MARGIN + TRAJECTORY_BUFFER
    for label, point in (("Start", start), ("Goal", goal)):
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError(f"{label} must have three finite coordinates.")
        if env.is_outside(point) or env.is_collide(point, epsilon=margin):
            raise NoPathError(f"{label} lies outside the map or inside the planning margin.")

    if np.array_equal(start, goal):
        return PathResult(start[None, :], 1, 0, 0)
    if segment_clearance(env, start, goal) > margin:
        return PathResult(np.vstack((start, goal)), 2, 0, 1)

    centers = env.cylinders[:, :2]
    radii = env.cylinders[:, 3] + margin
    nodes = _visibility_nodes(
        start[:2], goal[:2], centers, radii, np.asarray(env.space_size[:2]), ring_points
    )
    graph = _visibility_graph(nodes, centers, radii)
    xy, expanded = _astar(nodes, graph)
    arclength = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    z = start[2] + (goal[2] - start[2]) * arclength / arclength[-1]
    points = np.column_stack((xy, z))
    points[0], points[-1] = start, goal
    checked = len(nodes) * (len(nodes) - 1) // 2 + 1
    return PathResult(points, len(nodes), expanded, checked)
