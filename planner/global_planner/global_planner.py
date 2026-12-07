"""Hybrid Confidence-Aware Global Planner combining RegionPrioritizer, A*, and RRT*."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .astar import AStarPlanner, AStarResult
from .grid_utils import compute_distance_transform
from .region_prioritizer import (
    CandidateRegion,
    PrioritizerWeights,
    RegionPrioritizer,
    RegionScore,
)
from .rrt_star import RRTStarPlanner, RRTStarResult


@dataclass
class GlobalPlanResult:
    """Unified output of GlobalPlanner.plan()."""

    success: bool
    selected_region: Optional[CandidateRegion] = None
    algorithm: str = "NONE"
    path: List[Tuple[float, float]] = field(default_factory=list)
    path_length: float = 0.0
    min_clearance: float = 0.0
    planning_time: float = 0.0
    explored_nodes: int = 0
    region_scores: List[RegionScore] = field(default_factory=list)
    message: str = ""


class GlobalPlanner:
    """Selects a safe target region and plans a collision-free path using A* and RRT*."""

    def __init__(
        self,
        resolution: float = 1.0,
        origin: Tuple[float, float] = (0.0, 0.0),
        obstacle_clearance: float = 0.0,
        occupied_threshold: float = 0.5,
        astar_planner: Optional[AStarPlanner] = None,
        rrt_star_planner: Optional[RRTStarPlanner] = None,
        prioritizer: Optional[RegionPrioritizer] = None,
        run_rrt_star_always: bool = False,
        length_weight: float = 1.0,
        clearance_weight: float = 0.3,
        time_weight: float = 0.1,
    ) -> None:
        self.resolution = float(resolution)
        self.origin = (float(origin[0]), float(origin[1]))
        self.obstacle_clearance = float(obstacle_clearance)
        self.occupied_threshold = float(occupied_threshold)

        self.astar = astar_planner or AStarPlanner(
            resolution=self.resolution,
            origin=self.origin,
            obstacle_clearance=self.obstacle_clearance,
            occupied_threshold=self.occupied_threshold,
        )
        self.rrt_star = rrt_star_planner or RRTStarPlanner(
            resolution=self.resolution,
            origin=self.origin,
            obstacle_clearance=self.obstacle_clearance,
            occupied_threshold=self.occupied_threshold,
        )
        self.prioritizer = prioritizer or RegionPrioritizer(
            resolution=self.resolution,
            origin=self.origin,
        )

        self.run_rrt_star_always = bool(run_rrt_star_always)
        self.length_weight = float(length_weight)
        self.clearance_weight = float(clearance_weight)
        self.time_weight = float(time_weight)

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "GlobalPlanner":
        """Construct a GlobalPlanner from a configuration dictionary."""
        grid_cfg = config.get("grid", {})
        res = float(grid_cfg.get("resolution", 1.0))
        origin_raw = grid_cfg.get("origin", [0.0, 0.0])
        origin = (float(origin_raw[0]), float(origin_raw[1]))
        clearance = float(grid_cfg.get("obstacle_clearance", 0.0))
        occ_thresh = float(grid_cfg.get("occupied_threshold", 0.5))

        astar_cfg = config.get("astar", {})
        astar = AStarPlanner(
            resolution=res,
            origin=origin,
            obstacle_clearance=clearance,
            heuristic=str(astar_cfg.get("heuristic", "octile")),
            occupied_threshold=occ_thresh,
            allow_diagonal_corner_cutting=bool(
                astar_cfg.get("allow_diagonal_corner_cutting", False)
            ),
        )

        rrt_cfg = config.get("rrt_star", {})
        rrt_star = RRTStarPlanner(
            resolution=res,
            origin=origin,
            step_size=float(rrt_cfg.get("step_size", 2.0)),
            max_iterations=int(rrt_cfg.get("max_iterations", 1500)),
            goal_sample_rate=float(rrt_cfg.get("goal_sample_rate", 0.15)),
            rewire_radius=float(rrt_cfg.get("rewire_radius", 4.0)),
            goal_tolerance=float(rrt_cfg.get("goal_tolerance", 1.5)),
            obstacle_clearance=clearance,
            occupied_threshold=occ_thresh,
            seed=rrt_cfg.get("seed", None),
        )

        prio_cfg = config.get("region_prioritizer", {})
        w_cfg = prio_cfg.get("weights", {})
        weights = PrioritizerWeights(
            victim_prob=float(w_cfg.get("victim_prob", 0.40)),
            danger_prob=float(w_cfg.get("danger_prob", 0.25)),
            uncertainty=float(w_cfg.get("uncertainty", 0.15)),
            coverage=float(w_cfg.get("coverage", 0.10)),
            travel_cost=float(w_cfg.get("travel_cost", 0.10)),
        )
        prioritizer = RegionPrioritizer(
            weights=weights,
            max_danger_threshold=float(prio_cfg.get("max_danger_threshold", 0.70)),
            resolution=res,
            origin=origin,
        )

        hybrid_cfg = config.get("hybrid", {})
        return cls(
            resolution=res,
            origin=origin,
            obstacle_clearance=clearance,
            occupied_threshold=occ_thresh,
            astar_planner=astar,
            rrt_star_planner=rrt_star,
            prioritizer=prioritizer,
            run_rrt_star_always=bool(hybrid_cfg.get("run_rrt_star_always", False)),
            length_weight=float(hybrid_cfg.get("length_weight", 1.0)),
            clearance_weight=float(hybrid_cfg.get("clearance_weight", 0.3)),
            time_weight=float(hybrid_cfg.get("time_weight", 0.1)),
        )

    def _score_candidate_path(
        self, length: float, min_clearance: float, planning_time: float
    ) -> float:
        """Lower cost is better: penalize length and time, reward clearance."""
        clr = min(min_clearance, 10.0)
        return (
            self.length_weight * length
            - self.clearance_weight * clr
            + self.time_weight * planning_time
        )

    def plan(
        self,
        occupancy_grid: np.ndarray,
        start_world: Tuple[float, float],
        candidate_regions: Sequence[CandidateRegion],
        victim_map: Optional[np.ndarray] = None,
        danger_map: Optional[np.ndarray] = None,
        uncertainty_map: Optional[np.ndarray] = None,
        coverage_map: Optional[np.ndarray] = None,
    ) -> GlobalPlanResult:
        """Select the best safe target region and plan a collision-free path."""
        grid = np.asarray(occupancy_grid)
        ranked = self.prioritizer.rank_regions(
            start_world=start_world,
            candidates=candidate_regions,
            victim_map=victim_map,
            danger_map=danger_map,
            uncertainty_map=uncertainty_map,
            coverage_map=coverage_map,
        )
        safe_regions = [s for s in ranked if s.is_safe]
        if not safe_regions:
            return GlobalPlanResult(
                success=False,
                region_scores=ranked,
                message="No safe candidate regions available.",
            )

        distance_map: Optional[np.ndarray] = None
        if self.obstacle_clearance > 0.0:
            distance_map = compute_distance_transform(
                grid, resolution=self.resolution, occupied_threshold=self.occupied_threshold
            )

        for score_entry in safe_regions:
            target = score_entry.region
            astar_res: AStarResult = self.astar.plan(
                grid, start_world, target.position, distance_map=distance_map
            )

            rrt_res: Optional[RRTStarResult] = None
            if not astar_res.success or self.run_rrt_star_always:
                rrt_res = self.rrt_star.plan(
                    grid, start_world, target.position, distance_map=distance_map
                )

            candidates: List[Tuple[str, float, Any]] = []
            if astar_res.success:
                cost = self._score_candidate_path(
                    astar_res.path_length, astar_res.min_clearance, astar_res.planning_time
                )
                candidates.append(("A*", cost, astar_res))
            if rrt_res is not None and rrt_res.success:
                cost = self._score_candidate_path(
                    rrt_res.path_length, rrt_res.min_clearance, rrt_res.planning_time
                )
                candidates.append(("RRT*", cost, rrt_res))

            if candidates:
                candidates.sort(key=lambda item: item[1])
                algo, _, best = candidates[0]
                nodes = (
                    best.explored_nodes
                    if isinstance(best, AStarResult)
                    else best.tree_size
                )
                return GlobalPlanResult(
                    success=True,
                    selected_region=target,
                    algorithm=algo,
                    path=best.path,
                    path_length=best.path_length,
                    min_clearance=best.min_clearance,
                    planning_time=best.planning_time,
                    explored_nodes=nodes,
                    region_scores=ranked,
                    message=f"Planned path to {target.region_id} using {algo}.",
                )

        return GlobalPlanResult(
            success=False,
            region_scores=ranked,
            message="All safe candidate regions were unreachable.",
        )

