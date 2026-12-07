"""8-connected A* global path planner on a 2D occupancy grid."""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .grid_utils import (
    compute_distance_transform,
    grid_to_world,
    in_bounds,
    is_occupied,
    world_to_grid,
)
from .metrics import compute_min_clearance, compute_path_length


@dataclass
class AStarResult:
    """Result returned by AStarPlanner.plan()."""

    success: bool
    path: List[Tuple[float, float]] = field(default_factory=list)
    path_length: float = 0.0
    min_clearance: float = 0.0
    planning_time: float = 0.0
    explored_nodes: int = 0
    message: str = ""


class AStarPlanner:
    """2D 8-connected A* planner with configurable heuristic and obstacle clearance."""

    _SQRT2 = math.sqrt(2.0)
    _MOVES = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, _SQRT2),
        (-1, 1, _SQRT2),
        (1, -1, _SQRT2),
        (1, 1, _SQRT2),
    )

    def __init__(
        self,
        resolution: float = 1.0,
        origin: Tuple[float, float] = (0.0, 0.0),
        obstacle_clearance: float = 0.0,
        heuristic: str = "octile",
        occupied_threshold: float = 0.5,
        allow_diagonal_corner_cutting: bool = False,
    ) -> None:
        if heuristic not in ("octile", "euclidean"):
            raise ValueError(f"Unsupported heuristic '{heuristic}'. Use 'octile' or 'euclidean'.")
        self.resolution = float(resolution)
        self.origin = (float(origin[0]), float(origin[1]))
        self.obstacle_clearance = float(obstacle_clearance)
        self.heuristic = heuristic
        self.occupied_threshold = float(occupied_threshold)
        self.allow_diagonal_corner_cutting = bool(allow_diagonal_corner_cutting)

    def _heuristic(self, a: Tuple[int, int], b: Tuple[int, int]) -> float:
        dr = abs(a[0] - b[0])
        dc = abs(a[1] - b[1])
        if self.heuristic == "euclidean":
            return math.hypot(dr, dc)
        # Octile distance
        d_min = min(dr, dc)
        d_max = max(dr, dc)
        return (d_max - d_min) + self._SQRT2 * d_min

    def _is_cell_valid(
        self,
        cell: Tuple[int, int],
        occupancy_grid: np.ndarray,
        distance_map: Optional[np.ndarray],
    ) -> bool:
        if not in_bounds(cell, occupancy_grid.shape):
            return False
        if is_occupied(occupancy_grid, cell, self.occupied_threshold):
            return False
        if self.obstacle_clearance > 0.0 and distance_map is not None:
            if distance_map[cell[0], cell[1]] < self.obstacle_clearance:
                return False
        return True

    def plan(
        self,
        occupancy_grid: np.ndarray,
        start_world: Tuple[float, float],
        goal_world: Tuple[float, float],
        distance_map: Optional[np.ndarray] = None,
    ) -> AStarResult:
        """Plan a collision-free path from `start_world` to `goal_world`."""
        t0 = time.perf_counter()
        grid = np.asarray(occupancy_grid)
        if grid.ndim != 2:
            raise ValueError("occupancy_grid must be a 2D array.")

        if distance_map is None and self.obstacle_clearance > 0.0:
            distance_map = compute_distance_transform(
                grid, resolution=self.resolution, occupied_threshold=self.occupied_threshold
            )

        start_cell = world_to_grid(start_world, self.resolution, self.origin)
        goal_cell = world_to_grid(goal_world, self.resolution, self.origin)

        if not self._is_cell_valid(start_cell, grid, distance_map):
            return AStarResult(
                success=False,
                planning_time=time.perf_counter() - t0,
                message="Start position is out of bounds, occupied, or violates clearance.",
            )
        if not self._is_cell_valid(goal_cell, grid, distance_map):
            return AStarResult(
                success=False,
                planning_time=time.perf_counter() - t0,
                message="Goal position is out of bounds, occupied, or violates clearance.",
            )

        if start_cell == goal_cell:
            path = [grid_to_world(start_cell, self.resolution, self.origin)]
            min_clr = compute_min_clearance(
                path, grid, self.resolution, self.origin, distance_map, self.occupied_threshold
            )
            return AStarResult(
                success=True,
                path=path,
                path_length=0.0,
                min_clearance=min_clr,
                planning_time=time.perf_counter() - t0,
                explored_nodes=1,
                message="Start equals goal.",
            )

        open_heap: List[Tuple[float, int, Tuple[int, int]]] = []
        counter = 0
        g_score: Dict[Tuple[int, int], float] = {start_cell: 0.0}
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        closed: set[Tuple[int, int]] = set()

        heapq.heappush(open_heap, (self._heuristic(start_cell, goal_cell), counter, start_cell))

        while open_heap:
            _, _, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            closed.add(current)

            if current == goal_cell:
                cell_path = [current]
                while current in came_from:
                    current = came_from[current]
                    cell_path.append(current)
                cell_path.reverse()
                world_path = [
                    grid_to_world(c, self.resolution, self.origin) for c in cell_path
                ]
                length = compute_path_length(world_path)
                min_clr = compute_min_clearance(
                    world_path,
                    grid,
                    self.resolution,
                    self.origin,
                    distance_map,
                    self.occupied_threshold,
                )
                return AStarResult(
                    success=True,
                    path=world_path,
                    path_length=length,
                    min_clearance=min_clr,
                    planning_time=time.perf_counter() - t0,
                    explored_nodes=len(closed),
                    message="Path found.",
                )

            cr, cc = current
            for dr, dc, step_cost in self._MOVES:
                nr, nc = cr + dr, cc + dc
                neighbor = (nr, nc)
                if neighbor in closed:
                    continue
                if not self._is_cell_valid(neighbor, grid, distance_map):
                    continue
                if not self.allow_diagonal_corner_cutting and dr != 0 and dc != 0:
                    if not (
                        self._is_cell_valid((cr + dr, cc), grid, distance_map)
                        and self._is_cell_valid((cr, cc + dc), grid, distance_map)
                    ):
                        continue

                tentative_g = g_score[current] + step_cost
                if tentative_g < g_score.get(neighbor, math.inf):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    counter += 1
                    f_score = tentative_g + self._heuristic(neighbor, goal_cell)
                    heapq.heappush(open_heap, (f_score, counter, neighbor))

        return AStarResult(
            success=False,
            planning_time=time.perf_counter() - t0,
            explored_nodes=len(closed),
            message="No collision-free path found.",
        )

