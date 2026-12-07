"""Unit tests for RRTStarPlanner."""

import unittest
import numpy as np

from planner.global_planner.rrt_star import RRTStarPlanner
from planner.global_planner.metrics import is_path_collision_free


class TestRRTStarPlanner(unittest.TestCase):
    def test_open_terrain(self) -> None:
        grid = np.zeros((20, 20), dtype=np.float64)
        planner = RRTStarPlanner(
            resolution=1.0,
            step_size=2.5,
            max_iterations=800,
            goal_sample_rate=0.2,
            rewire_radius=5.0,
            goal_tolerance=2.0,
            seed=42,
        )
        res = planner.plan(grid, (1.5, 1.5), (18.5, 18.5))
        self.assertTrue(res.success)
        self.assertGreater(len(res.path), 1)
        self.assertTrue(is_path_collision_free(res.path, grid, resolution=1.0))

    def test_multiple_obstacles_with_clearance(self) -> None:
        grid = np.zeros((25, 25), dtype=np.float64)
        grid[6:12, 8:14] = 1.0
        grid[14:20, 12:18] = 1.0
        clearance = 1.0
        planner = RRTStarPlanner(
            resolution=1.0,
            step_size=2.0,
            max_iterations=1500,
            goal_sample_rate=0.15,
            rewire_radius=4.5,
            goal_tolerance=2.0,
            obstacle_clearance=clearance,
            seed=7,
        )
        res = planner.plan(grid, (2.5, 2.5), (22.5, 22.5))
        self.assertTrue(res.success)
        self.assertGreaterEqual(res.min_clearance, clearance)
        self.assertTrue(
            is_path_collision_free(res.path, grid, resolution=1.0, clearance=clearance)
        )

    def test_completely_blocked_fails(self) -> None:
        grid = np.zeros((15, 15), dtype=np.float64)
        grid[:, 7] = 1.0
        planner = RRTStarPlanner(
            resolution=1.0,
            step_size=2.0,
            max_iterations=400,
            seed=1,
        )
        res = planner.plan(grid, (2.5, 7.5), (12.5, 7.5))
        self.assertFalse(res.success)
        self.assertEqual(res.path, [])


if __name__ == "__main__":
    unittest.main()

