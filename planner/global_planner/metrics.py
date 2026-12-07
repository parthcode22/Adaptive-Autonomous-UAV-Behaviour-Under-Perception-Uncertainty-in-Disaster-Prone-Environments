"""Path evaluation metrics and validity checks."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple
import numpy as np

from .grid_utils import (
    compute_distance_transform,
    is_segment_collision_free,
    world_to_grid,
    in_bounds,
)


def compute_path_length(path: Sequence[Tuple[float, float]]) -> float:
    """Compute total Euclidean length of a 2D path in meters."""
    if len(path) < 2:
        return 0.0
    pts = np.asarray(path, dtype=np.float64)
    diffs = np.diff(pts, axis=0)
    return float(np.sum(np.linalg.norm(diffs, axis=1)))


def compute_min_clearance(
    path: Sequence[Tuple[float, float]],
    occupancy_grid: np.ndarray,
    resolution: float = 1.0,
    origin: Tuple[float, float] = (0.0, 0.0),
    distance_map: Optional[np.ndarray] = None,
    occupied_threshold: float = 0.5,
) -> float:
    """Compute minimum Euclidean distance (in meters) from any path waypoint to obstacles."""
    if not path:
        return 0.0
    if distance_map is None:
        distance_map = compute_distance_transform(
            occupancy_grid, resolution=resolution, occupied_threshold=occupied_threshold
        )
    min_dist = np.inf
    for pt in path:
        cell = world_to_grid(pt, resolution, origin)
        if not in_bounds(cell, occupancy_grid.shape):
            return 0.0
        d = float(distance_map[cell[0], cell[1]])
        if d < min_dist:
            min_dist = d
    return float(min_dist)


def is_path_collision_free(
    path: Sequence[Tuple[float, float]],
    occupancy_grid: np.ndarray,
    resolution: float = 1.0,
    origin: Tuple[float, float] = (0.0, 0.0),
    clearance: float = 0.0,
    distance_map: Optional[np.ndarray] = None,
    occupied_threshold: float = 0.5,
) -> bool:
    """Verify that every waypoint and segment of `path` is within bounds and collision-free."""
    if not path:
        return False
    if clearance > 0.0 and distance_map is None:
        distance_map = compute_distance_transform(
            occupancy_grid, resolution=resolution, occupied_threshold=occupied_threshold
        )
    if len(path) == 1:
        return is_segment_collision_free(
            path[0],
            path[0],
            occupancy_grid,
            resolution=resolution,
            origin=origin,
            clearance=clearance,
            distance_map=distance_map,
            occupied_threshold=occupied_threshold,
        )
    for i in range(len(path) - 1):
        if not is_segment_collision_free(
            path[i],
            path[i + 1],
            occupancy_grid,
            resolution=resolution,
            origin=origin,
            clearance=clearance,
            distance_map=distance_map,
            occupied_threshold=occupied_threshold,
        ):
            return False
    return True

