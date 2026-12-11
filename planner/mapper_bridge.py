"""
mapper_bridge.py — GridMap-to-GlobalPlanner Bridge (Phase 5B.2)
================================================================
Validates utils.interfaces.GridMap and forwards its occupancy and
semantic layers to GlobalPlanner and RegionPrioritizer without modifying
existing planner algorithms.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

from planner.global_planner.global_planner import GlobalPlanResult, GlobalPlanner
from planner.global_planner.region_prioritizer import CandidateRegion, RegionPrioritizer, RegionScore
from utils.interfaces import GridMap


def validate_grid_map_for_planner(grid_map: GridMap, expected_frame_id: str = "world") -> None:
    """Validate GridMap metadata and layer shapes before planning."""
    if not isinstance(grid_map, GridMap):
        raise TypeError(f"Expected GridMap, got {type(grid_map)}")
    if grid_map.frame_id != expected_frame_id:
        raise ValueError(f"GridMap frame_id {grid_map.frame_id!r} != expected {expected_frame_id!r}")
    for name in ("victim", "danger", "uncertainty", "coverage"):
        if name in grid_map.layers and grid_map.layers[name].shape != grid_map.occupancy_data.shape:
            raise ValueError(f"Layer '{name}' shape mismatch")


def plan_from_grid_map(
    planner: GlobalPlanner,
    grid_map: GridMap,
    start_world: Tuple[float, float],
    candidate_regions: Sequence[CandidateRegion],
    expected_frame_id: str = "world",
) -> GlobalPlanResult:
    """Run GlobalPlanner.plan() using a GridMap."""
    validate_grid_map_for_planner(grid_map, expected_frame_id=expected_frame_id)
    return planner.plan(
        occupancy_grid=grid_map.occupancy_data,
        start_world=start_world,
        candidate_regions=candidate_regions,
        victim_map=grid_map.layers.get("victim"),
        danger_map=grid_map.layers.get("danger"),
        uncertainty_map=grid_map.layers.get("uncertainty"),
        coverage_map=grid_map.layers.get("coverage"),
    )


def rank_regions_from_grid_map(
    prioritizer: RegionPrioritizer,
    grid_map: GridMap,
    start_world: Tuple[float, float],
    candidates: Sequence[CandidateRegion],
    expected_frame_id: str = "world",
) -> Sequence[RegionScore]:
    """Run RegionPrioritizer.rank_regions() using a GridMap."""
    validate_grid_map_for_planner(grid_map, expected_frame_id=expected_frame_id)
    return prioritizer.rank_regions(
        start_world=start_world,
        candidates=candidates,
        victim_map=grid_map.layers.get("victim"),
        danger_map=grid_map.layers.get("danger"),
        uncertainty_map=grid_map.layers.get("uncertainty"),
        coverage_map=grid_map.layers.get("coverage"),
    )
