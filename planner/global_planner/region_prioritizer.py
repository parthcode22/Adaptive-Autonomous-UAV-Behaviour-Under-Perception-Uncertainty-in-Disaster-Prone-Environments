"""Confidence-aware region prioritization for SURE-UAV global planning."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .grid_utils import in_bounds, world_to_grid


@dataclass
class CandidateRegion:
    """A candidate search region in world coordinates."""

    region_id: str
    position: Tuple[float, float]
    victim_prob: float = 0.0
    danger_prob: float = 0.0
    uncertainty: float = 0.0
    coverage: float = 0.0
    radius: float = 0.0


@dataclass
class PrioritizerWeights:
    """Explicit weights for each normalized scoring factor.

    Directions:
        - victim_prob: positive (+), higher victim probability increases priority.
        - danger_prob: negative (-), higher danger reduces priority.
        - uncertainty: positive (+), higher uncertainty increases exploration value.
        - coverage: negative (-), higher exploration coverage reduces priority.
        - travel_cost: negative (-), higher estimated travel cost reduces priority.
    """

    victim_prob: float = 0.40
    danger_prob: float = 0.25
    uncertainty: float = 0.15
    coverage: float = 0.10
    travel_cost: float = 0.10


@dataclass
class RegionScore:
    """Detailed scoring breakdown for a candidate region."""

    region: CandidateRegion
    total_score: float
    is_safe: bool
    estimated_travel_cost: float
    factor_contributions: Dict[str, float] = field(default_factory=dict)
    rejection_reason: str = ""


class RegionPrioritizer:
    """Scores and ranks candidate search regions with explicit safety constraints."""

    def __init__(
        self,
        weights: Optional[PrioritizerWeights] = None,
        max_danger_threshold: float = 0.70,
        resolution: float = 1.0,
        origin: Tuple[float, float] = (0.0, 0.0),
    ) -> None:
        self.weights = weights or PrioritizerWeights()
        self.max_danger_threshold = float(max_danger_threshold)
        self.resolution = float(resolution)
        self.origin = (float(origin[0]), float(origin[1]))

    @staticmethod
    def _clip01(val: float) -> float:
        return float(max(0.0, min(1.0, val)))

    def _sample_map(
        self,
        prob_map: Optional[np.ndarray],
        position: Tuple[float, float],
        fallback: float,
    ) -> float:
        if prob_map is None:
            return self._clip01(fallback)
        cell = world_to_grid(position, self.resolution, self.origin)
        if not in_bounds(cell, prob_map.shape):
            return self._clip01(fallback)
        return self._clip01(float(prob_map[cell[0], cell[1]]))

    def rank_regions(
        self,
        start_world: Tuple[float, float],
        candidates: Sequence[CandidateRegion],
        victim_map: Optional[np.ndarray] = None,
        danger_map: Optional[np.ndarray] = None,
        uncertainty_map: Optional[np.ndarray] = None,
        coverage_map: Optional[np.ndarray] = None,
    ) -> List[RegionScore]:
        """Score and rank candidate regions. Safe regions are ranked ahead of unsafe ones."""
        if not candidates:
            return []

        raw_distances = [
            math.hypot(c.position[0] - start_world[0], c.position[1] - start_world[1])
            for c in candidates
        ]
        max_dist = max(raw_distances) if raw_distances else 1.0
        if max_dist < 1e-9:
            max_dist = 1.0

        w = self.weights
        weight_sum = (
            abs(w.victim_prob)
            + abs(w.danger_prob)
            + abs(w.uncertainty)
            + abs(w.coverage)
            + abs(w.travel_cost)
        )
        norm = weight_sum if weight_sum > 1e-9 else 1.0

        scores: List[RegionScore] = []
        for cand, dist in zip(candidates, raw_distances):
            v = self._sample_map(victim_map, cand.position, cand.victim_prob)
            d = self._sample_map(danger_map, cand.position, cand.danger_prob)
            u = self._sample_map(uncertainty_map, cand.position, cand.uncertainty)
            cov = self._sample_map(coverage_map, cand.position, cand.coverage)
            norm_dist = self._clip01(dist / max_dist)

            is_safe = d <= self.max_danger_threshold
            rejection_reason = (
                ""
                if is_safe
                else f"Danger probability {d:.2f} exceeds threshold {self.max_danger_threshold:.2f}."
            )

            c_victim = +(w.victim_prob / norm) * v
            c_danger = -(w.danger_prob / norm) * d
            c_uncertainty = +(w.uncertainty / norm) * u
            c_coverage = -(w.coverage / norm) * cov
            c_travel = -(w.travel_cost / norm) * norm_dist

            total = c_victim + c_danger + c_uncertainty + c_coverage + c_travel
            if not is_safe:
                total = -math.inf

            scores.append(
                RegionScore(
                    region=cand,
                    total_score=total,
                    is_safe=is_safe,
                    estimated_travel_cost=dist,
                    factor_contributions={
                        "victim_prob": c_victim,
                        "danger_prob": c_danger,
                        "uncertainty": c_uncertainty,
                        "coverage": c_coverage,
                        "travel_cost": c_travel,
                    },
                    rejection_reason=rejection_reason,
                )
            )

        scores.sort(key=lambda s: (s.is_safe, s.total_score), reverse=True)
        return scores

