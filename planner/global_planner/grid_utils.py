"""Grid utilities, coordinate conversions, and exact Euclidean distance transform.

Coordinate Conventions:
    - Grid coordinates: `(row, col)` integer indices into a 2D NumPy array of shape `(H, W)`.
      `row` corresponds to the y-axis (0..H-1) and `col` corresponds to the x-axis (0..W-1).
    - World coordinates: `(x, y)` in meters.
      `x = origin[0] + (col + 0.5) * resolution`
      `y = origin[1] + (row + 0.5) * resolution`
    - Occupancy grid: 2D array where values >= `occupied_threshold` (default 0.5) are obstacles.
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np


def world_to_grid(
    point: Tuple[float, float],
    resolution: float = 1.0,
    origin: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[int, int]:
    """Convert world `(x, y)` coordinates in meters to grid `(row, col)` indices."""
    x, y = float(point[0]), float(point[1])
    col = int(np.floor((x - origin[0]) / resolution))
    row = int(np.floor((y - origin[1]) / resolution))
    return (row, col)


def grid_to_world(
    cell: Tuple[int, int],
    resolution: float = 1.0,
    origin: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[float, float]:
    """Convert grid `(row, col)` indices to world `(x, y)` cell-center coordinates in meters."""
    row, col = int(cell[0]), int(cell[1])
    x = origin[0] + (col + 0.5) * resolution
    y = origin[1] + (row + 0.5) * resolution
    return (x, y)


def in_bounds(cell: Tuple[int, int], shape: Tuple[int, int]) -> bool:
    """Return True if `(row, col)` is within `[0, H) x [0, W)`."""
    r, c = cell
    return 0 <= r < shape[0] and 0 <= c < shape[1]


def world_in_bounds(
    point: Tuple[float, float],
    shape: Tuple[int, int],
    resolution: float = 1.0,
    origin: Tuple[float, float] = (0.0, 0.0),
) -> bool:
    """Return True if world `(x, y)` lies within the grid boundaries."""
    return in_bounds(world_to_grid(point, resolution, origin), shape)


def is_occupied(
    occupancy_grid: np.ndarray,
    cell: Tuple[int, int],
    occupied_threshold: float = 0.5,
) -> bool:
    """Return True if `cell` is out of bounds or occupied."""
    if not in_bounds(cell, occupancy_grid.shape):
        return True
    return bool(occupancy_grid[cell[0], cell[1]] >= occupied_threshold)


def compute_distance_transform(
    occupancy_grid: np.ndarray,
    resolution: float = 1.0,
    occupied_threshold: float = 0.5,
) -> np.ndarray:
    """Compute exact 2D Euclidean distance (in meters) from each cell to the nearest obstacle.

    Uses a 2-pass 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher)
    implemented in pure NumPy/Python without requiring SciPy.
    """
    occ = occupancy_grid >= occupied_threshold
    h, w = occ.shape
    if not np.any(occ):
        return np.full((h, w), np.inf, dtype=np.float64)

    inf = float(h * h + w * w) * 2.0
    dt = np.where(occ, 0.0, inf).astype(np.float64)

    def _edt_1d(f: np.ndarray) -> np.ndarray:
        n = f.shape[0]
        v = np.zeros(n, dtype=np.int64)
        z = np.zeros(n + 1, dtype=np.float64)
        k = 0
        z[0] = -np.inf
        z[1] = np.inf
        for q in range(1, n):
            while True:
                r = v[k]
                s = ((f[q] + q * q) - (f[r] + r * r)) / (2.0 * (q - r))
                if s <= z[k]:
                    k -= 1
                else:
                    break
            k += 1
            v[k] = q
            z[k] = s
            z[k + 1] = np.inf

        d = np.empty(n, dtype=np.float64)
        k = 0
        for q in range(n):
            while z[k + 1] < q:
                k += 1
            r = v[k]
            d[q] = (q - r) * (q - r) + f[r]
        return d

    # Pass 1: along columns
    for c in range(w):
        dt[:, c] = _edt_1d(dt[:, c])
    # Pass 2: along rows
    for r in range(h):
        dt[r, :] = _edt_1d(dt[r, :])

    return np.sqrt(dt) * resolution


def bresenham_line(
    c0: Tuple[int, int], c1: Tuple[int, int]
) -> List[Tuple[int, int]]:
    """Return all grid cells `(row, col)` on the discrete line between `c0` and `c1`."""
    r0, col0 = int(c0[0]), int(c0[1])
    r1, col1 = int(c1[0]), int(c1[1])
    cells: List[Tuple[int, int]] = []
    dr = abs(r1 - r0)
    dc = abs(col1 - col0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if col0 < col1 else -1
    err = dr - dc

    r, c = r0, col0
    while True:
        cells.append((r, c))
        if r == r1 and c == col1:
            break
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r += sr
        if e2 < dr:
            err += dr
            c += sc
    return cells


def is_segment_collision_free(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    occupancy_grid: np.ndarray,
    resolution: float = 1.0,
    origin: Tuple[float, float] = (0.0, 0.0),
    clearance: float = 0.0,
    distance_map: Optional[np.ndarray] = None,
    occupied_threshold: float = 0.5,
) -> bool:
    """Check if the straight-line segment between world points `p1` and `p2` is collision-free."""
    c1 = world_to_grid(p1, resolution, origin)
    c2 = world_to_grid(p2, resolution, origin)
    if not in_bounds(c1, occupancy_grid.shape) or not in_bounds(c2, occupancy_grid.shape):
        return False

    cells = bresenham_line(c1, c2)
    for r, c in cells:
        if is_occupied(occupancy_grid, (r, c), occupied_threshold):
            return False
        if clearance > 0.0 and distance_map is not None:
            if distance_map[r, c] < clearance:
                return False
    return True

