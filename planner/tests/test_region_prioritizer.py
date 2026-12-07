"""Unit tests for RegionPrioritizer."""

import unittest
import numpy as np

from planner.global_planner.region_prioritizer import (
    CandidateRegion,
    PrioritizerWeights,
    RegionPrioritizer,
)


class TestRegionPrioritizer(unittest.TestCase):
    def test_high_victim_preferred_when_safe(self) -> None:
        prioritizer = RegionPrioritizer(max_danger_threshold=0.7)
        c1 = CandidateRegion("R1", (10.0, 10.0), victim_prob=0.9, danger_prob=0.1, uncertainty=0.2, coverage=0.1)
        c2 = CandidateRegion("R2", (10.0, 10.0), victim_prob=0.3, danger_prob=0.1, uncertainty=0.2, coverage=0.1)
        ranked = prioritizer.rank_regions((0.0, 0.0), [c2, c1])
        self.assertEqual(ranked[0].region.region_id, "R1")
        self.assertTrue(ranked[0].is_safe)

    def test_high_danger_rejects_even_high_victim_and_uncertainty(self) -> None:
        prioritizer = RegionPrioritizer(max_danger_threshold=0.7)
        unsafe_high_victim = CandidateRegion(
            "R_DANGER", (5.0, 5.0), victim_prob=0.99, danger_prob=0.85, uncertainty=0.95, coverage=0.0
        )
        safe_moderate = CandidateRegion(
            "R_SAFE", (15.0, 15.0), victim_prob=0.45, danger_prob=0.20, uncertainty=0.30, coverage=0.2
        )
        ranked = prioritizer.rank_regions((0.0, 0.0), [unsafe_high_victim, safe_moderate])
        self.assertEqual(ranked[0].region.region_id, "R_SAFE")
        self.assertTrue(ranked[0].is_safe)
        self.assertFalse(ranked[1].is_safe)
        self.assertIn("exceeds threshold", ranked[1].rejection_reason)

    def test_uncertainty_increases_exploration_priority_within_safety(self) -> None:
        weights = PrioritizerWeights(
            victim_prob=0.3, danger_prob=0.2, uncertainty=0.3, coverage=0.1, travel_cost=0.1
        )
        prioritizer = RegionPrioritizer(weights=weights, max_danger_threshold=0.7)
        low_unc = CandidateRegion("LOW_U", (10.0, 10.0), victim_prob=0.5, danger_prob=0.1, uncertainty=0.1, coverage=0.2)
        high_unc = CandidateRegion("HIGH_U", (10.0, 10.0), victim_prob=0.5, danger_prob=0.1, uncertainty=0.9, coverage=0.2)
        ranked = prioritizer.rank_regions((0.0, 0.0), [low_unc, high_unc])
        self.assertEqual(ranked[0].region.region_id, "HIGH_U")

    def test_sampling_from_probability_maps(self) -> None:
        victim_map = np.zeros((20, 20), dtype=np.float64)
        danger_map = np.zeros((20, 20), dtype=np.float64)
        uncertainty_map = np.zeros((20, 20), dtype=np.float64)
        coverage_map = np.zeros((20, 20), dtype=np.float64)

        victim_map[15, 15] = 0.95
        danger_map[15, 15] = 0.1
        victim_map[5, 5] = 0.8
        danger_map[5, 5] = 0.9  # unsafe

        c1 = CandidateRegion("R_MAP_UNSAFE", (5.5, 5.5))
        c2 = CandidateRegion("R_MAP_SAFE", (15.5, 15.5))

        prioritizer = RegionPrioritizer(max_danger_threshold=0.7, resolution=1.0)
        ranked = prioritizer.rank_regions(
            (0.5, 0.5),
            [c1, c2],
            victim_map=victim_map,
            danger_map=danger_map,
            uncertainty_map=uncertainty_map,
            coverage_map=coverage_map,
        )
        self.assertEqual(ranked[0].region.region_id, "R_MAP_SAFE")
        self.assertFalse(ranked[1].is_safe)


if __name__ == "__main__":
    unittest.main()

