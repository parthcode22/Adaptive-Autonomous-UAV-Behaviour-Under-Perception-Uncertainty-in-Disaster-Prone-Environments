"""Sampling-based RRT* global path planner on a 2D occupancy grid."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .grid_utils import (
    compute_distance_transform,
    in_bounds,
    is_occupied,
    is_segment_collision_free,
    world_to_grid,
)
from .metrics import compute_min_clearance, compute_path_length


@dataclass
class RRTStarResult:
    """Result returned by RRTStarPlanner.plan()."""

    success: bool
    path: List[Tuple[float, float]] = field(default_factory=list)
    path_length: float = 0.0
    min_clearance: float = 0.0
    planning_time: float = 0.0
    iterations: int = 0
    tree_size: int = 0
    message: str = ""


@dataclass
class _Node:
    x: float
    y: float
    parent: Optional[int]
    cost: float


class RRTStarPlanner:
    """2D RRT* planner with parent selection, rewiring, and obstacle clearance."""

    def __init__(
        self,
        resolution: float = 1.0,
        origin: Tuple[float, float] = (0.0, 0.0),
        step_size: float = 2.0,
        max_iterations: int = 1500,
        goal_sample_rate: float = 0.15,
        rewire_radius: float = 4.0,
        goal_tolerance: float = 1.5,
        obstacle_clearance: float = 0.0,
        occupied_threshold: float = 0.5,
        seed: Optional[int] = None,
    ) -> None:
        self.resolution = float(resolution)
        self.origin = (float(origin[0]), float(origin[1]))
        self.step_size = float(step_size)
        self.max_iterations = int(max_iterations)
        self.goal_sample_rate = float(goal_sample_rate)
        self.rewire_radius = float(rewire_radius)
        self.goal_tolerance = float(goal_tolerance)
        self.obstacle_clearance = float(obstacle_clearance)
        self.occupied_threshold = float(occupied_threshold)
        self.seed = seed

    def _is_point_valid(
        self,
        pt: Tuple[float, float],
        grid: np.ndarray,
        distance_map: Optional[np.ndarray],
    ) -> bool:
        cell = world_to_grid(pt, self.resolution, self.origin)
        if not in_bounds(cell, grid.shape):
            return False
        if is_occupied(grid, cell, self.occupied_threshold):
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
    ) -> RRTStarResult:
        """Plan a collision-free path from `start_world` to `goal_world` using RRT*."""
        t0 = time.perf_counter()
        grid = np.asarray(occupancy_grid)
        if grid.ndim != 2:
            raise ValueError("occupancy_grid must be a 2D array.")

        if distance_map is None and self.obstacle_clearance > 0.0:
            distance_map = compute_distance_transform(
                grid, resolution=self.resolution, occupied_threshold=self.occupied_threshold
            )

        start = (float(start_world[0]), float(start_world[1]))
        goal = (float(goal_world[0]), float(goal_world[1]))

        if not self._is_point_valid(start, grid, distance_map):
            return RRTStarResult(
                success=False,
                planning_time=time.perf_counter() - t0,
                message="Start position is out of bounds, occupied, or violates clearance.",
            )
        if not self._is_point_valid(goal, grid, distance_map):
            return RRTStarResult(
                success=False,
                planning_time=time.perf_counter() - t0,
                message="Goal position is out of bounds, occupied, or violates clearance.",
            )

        rng = np.random.default_rng(self.seed)
        h, w = grid.shape
        x_min, y_min = self.origin
        x_max = x_min + w * self.resolution
        y_max = y_min + h * self.resolution

        nodes: List[_Node] = [_Node(start[0], start[1], parent=None, cost=0.0)]
        best_goal_idx: Optional[int] = None
        best_goal_cost = math.inf

        for it in range(1, self.max_iterations + 1):
            if rng.random() < self.goal_sample_rate:
                sx, sy = goal
            else:
                sx = float(rng.uniform(x_min, x_max))
                sy = float(rng.uniform(y_min, y_max))

            # Nearest node
            nearest_idx = 0
            nearest_dist_sq = math.inf
            for idx, node in enumerate(nodes):
                d_sq = (node.x - sx) ** 2 + (node.y - sy) ** 2
                if d_sq < nearest_dist_sq:
                    nearest_dist_sq = d_sq
                    nearest_idx = idx

            nearest = nodes[nearest_idx]
            dist = math.sqrt(nearest_dist_sq)
            if dist < 1e-9:
                continue

            if dist > self.step_size:
                scale = self.step_size / dist
                nx = nearest.x + (sx - nearest.x) * scale
                ny = nearest.y + (sy - nearest.y) * scale
            else:
                nx, ny = sx, sy

            new_pt = (nx, ny)
            if not is_segment_collision_free(
                (nearest.x, nearest.y),
                new_pt,
                grid,
                resolution=self.resolution,
                origin=self.origin,
                clearance=self.obstacle_clearance,
                distance_map=distance_map,
                occupied_threshold=self.occupied_threshold,
            ):
                continue

            # Find nearby nodes for parent selection & rewiring
            near_indices: List[int] = []
            r_sq = self.rewire_radius ** 2
            for idx, node in enumerate(nodes):
                if (node.x - nx) ** 2 + (node.y - ny) ** 2 <= r_sq:
                    near_indices.append(idx)

            best_parent = nearest_idx
            best_cost = nearest.cost + math.hypot(nx - nearest.x, ny - nearest.y)

            for idx in near_indices:
                cand = nodes[idx]
                seg_len = math.hypot(nx - cand.x, ny - cand.y)
                cand_cost = cand.cost + seg_len
                if cand_cost < best_cost:
                    if is_segment_collision_free(
                        (cand.x, cand.y),
                        new_pt,
                        grid,
                        resolution=self.resolution,
                        origin=self.origin,
                        clearance=self.obstacle_clearance,
                        distance_map=distance_map,
                        occupied_threshold=self.occupied_threshold,
                    ):
                        best_parent = idx
                        best_cost = cand_cost

            new_idx = len(nodes)
            nodes.append(_Node(nx, ny, parent=best_parent, cost=best_cost))

            # Rewire nearby nodes
            for idx in near_indices:
                if idx == best_parent:
                    continue
                cand = nodes[idx]
                seg_len = math.hypot(cand.x - nx, cand.y - ny)
                new_cand_cost = best_cost + seg_len
                if new_cand_cost < cand.cost:
                    if is_segment_collision_free(
                        new_pt,
                        (cand.x, cand.y),
                        grid,
                        resolution=self.resolution,
                        origin=self.origin,
                        clearance=self.obstacle_clearance,
                        distance_map=distance_map,
                        occupied_threshold=self.occupied_threshold,
                    ):
                        cand.parent = new_idx
                        cand.cost = new_cand_cost

            # Check if new node can connect to goal
            dist_to_goal = math.hypot(goal[0] - nx, goal[1] - ny)
            if dist_to_goal <= self.goal_tolerance:
                if is_segment_collision_free(
                    new_pt,
                    goal,
                    grid,
                    resolution=self.resolution,
                    origin=self.origin,
                    clearance=self.obstacle_clearance,
                    distance_map=distance_map,
                    occupied_threshold=self.occupied_threshold,
                ):
                    total_cost = best_cost + dist_to_goal
                    if total_cost < best_goal_cost:
                        best_goal_cost = total_cost
                        best_goal_idx = new_idx

        if best_goal_idx is None:
            return RRTStarResult(
                success=False,
                planning_time=time.perf_counter() - t0,
                iterations=self.max_iterations,
                tree_size=len(nodes),
                message="RRT* failed to find a valid path within max_iterations.",
            )

        # Reconstruct path
        path: List[Tuple[float, float]] = [goal]
        curr: Optional[int] = best_goal_idx
        while curr is not None:
            n = nodes[curr]
            path.append((n.x, n.y))
            curr = n.parent
        path.reverse()

        length = compute_path_length(path)
        min_clr = compute_min_clearance(
            path, grid, self.resolution, self.origin, distance_map, self.occupied_threshold
        )
        return RRTStarResult(
            success=True,
            path=path,
            path_length=length,
            min_clearance=min_clr,
            planning_time=time.perf_counter() - t0,
            iterations=self.max_iterations,
            tree_size=len(nodes),
            message="Path found.",
        )

