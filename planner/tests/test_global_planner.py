"""Integration tests for GlobalPlanner across all synthetic scenarios."""

import unittest
import numpy as np

from planner.global_planner.global_planner import GlobalPlanner
from planner.global_planner.region_prioritizer import CandidateRegion
from planner.global_planner.metrics import is_path_collision_free


class TestGlobalPlanner(unittest.TestCase):
    def test_hybrid_selection_and_dynamic_replanning(self) -> None:
        grid = np.zeros((30, 30), dtype=np.float64)
        grid[5:20, 12] = 1.0  # wall obstacle

        victim_map = np.zeros((30, 30), dtype=np.float64)
        danger_map = np.zeros((30, 30), dtype=np.float64)
        uncertainty_map = np.full((30, 30), 0.3, dtype=np.float64)
        coverage_map = np.zeros((30, 30), dtype=np.float64)

        # R1: high victim, safe
        victim_map[25, 25] = 0.90
        danger_map[25, 25] = 0.10
        # R2: very high victim, but unsafe
        victim_map[10, 20] = 0.98
        danger_map[10, 20] = 0.92
        # R3: moderate victim, high uncertainty, safe
        victim_map[5, 25] = 0.50
        danger_map[5, 25] = 0.15
        uncertainty_map[5, 25] = 0.95

        regions = [
            CandidateRegion("R1", (25.5, 25.5)),
            CandidateRegion("R2", (20.5, 10.5)),
            CandidateRegion("R3", (25.5, 5.5)),
        ]

        planner = GlobalPlanner(
            resolution=1.0,
            obstacle_clearance=1.0,
            run_rrt_star_always=True,
        )
        res1 = planner.plan(
            grid,
            (2.5, 2.5),
            regions,
            victim_map=victim_map,
            danger_map=danger_map,
            uncertainty_map=uncertainty_map,
            coverage_map=coverage_map,
        )
        self.assertTrue(res1.success)
        self.assertEqual(res1.selected_region.region_id, "R1")
        self.assertIn(res1.algorithm, ("A*", "RRT*"))
        self.assertTrue(
            is_path_collision_free(res1.path, grid, resolution=1.0, clearance=1.0)
        )

        # Dynamic change: R1 becomes covered and danger rises; planner should adapt to R3
        coverage_map[25, 25] = 1.0
        danger_map[25, 25] = 0.85
        res2 = planner.plan(
            grid,
            (2.5, 2.5),
            regions,
            victim_map=victim_map,
            danger_map=danger_map,
            uncertainty_map=uncertainty_map,
            coverage_map=coverage_map,
        )
        self.assertTrue(res2.success)
        self.assertEqual(res2.selected_region.region_id, "R3")
        self.assertTrue(
            is_path_collision_free(res2.path, grid, resolution=1.0, clearance=1.0)
        )


if __name__ == "__main__":
    unittest.main()

