"""Unit tests for AStarPlanner."""

import unittest
import numpy as np

from planner.global_planner.astar import AStarPlanner
from planner.global_planner.metrics import is_path_collision_free


class TestAStarPlanner(unittest.TestCase):
    def test_open_terrain_octile_and_euclidean(self) -> None:
        grid = np.zeros((20, 20), dtype=np.float64)
        for heuristic in ("octile", "euclidean"):
            planner = AStarPlanner(resolution=1.0, heuristic=heuristic)
            res = planner.plan(grid, (1.5, 1.5), (18.5, 18.5))
            self.assertTrue(res.success)
            self.assertGreater(len(res.path), 1)
            self.assertGreater(res.path_length, 0.0)
            self.assertGreaterEqual(res.explored_nodes, 1)
            self.assertTrue(is_path_collision_free(res.path, grid, resolution=1.0))

    def test_multiple_obstacles_and_clearance(self) -> None:
        grid = np.zeros((25, 25), dtype=np.float64)
        grid[5:10, 5:10] = 1.0
        grid[12:18, 12:17] = 1.0
        clearance = 1.5
        planner = AStarPlanner(resolution=1.0, obstacle_clearance=clearance)
        res = planner.plan(grid, (1.5, 1.5), (22.5, 22.5))
        self.assertTrue(res.success)
        self.assertGreaterEqual(res.min_clearance, clearance)
        self.assertTrue(
            is_path_collision_free(res.path, grid, resolution=1.0, clearance=clearance)
        )

    def test_narrow_passage(self) -> None:
        grid = np.zeros((20, 20), dtype=np.float64)
        grid[:, 10] = 1.0
        grid[9:11, 10] = 0.0  # 2-cell wide passage
        planner = AStarPlanner(resolution=1.0, obstacle_clearance=0.0)
        res = planner.plan(grid, (2.5, 2.5), (17.5, 17.5))
        self.assertTrue(res.success)
        self.assertTrue(is_path_collision_free(res.path, grid, resolution=1.0))

    def test_blocked_direct_path(self) -> None:
        grid = np.zeros((20, 20), dtype=np.float64)
        grid[2:18, 10] = 1.0  # long wall forcing detour
        planner = AStarPlanner(resolution=1.0)
        res = planner.plan(grid, (5.5, 10.5), (15.5, 10.5))
        self.assertTrue(res.success)
        self.assertGreater(res.path_length, 10.0)
        self.assertTrue(is_path_collision_free(res.path, grid, resolution=1.0))

    def test_completely_blocked_returns_failure(self) -> None:
        grid = np.zeros((15, 15), dtype=np.float64)
        grid[:, 7] = 1.0
        planner = AStarPlanner(resolution=1.0)
        res = planner.plan(grid, (2.5, 7.5), (12.5, 7.5))
        self.assertFalse(res.success)
        self.assertEqual(res.path, [])


if __name__ == "__main__":
    unittest.main()

