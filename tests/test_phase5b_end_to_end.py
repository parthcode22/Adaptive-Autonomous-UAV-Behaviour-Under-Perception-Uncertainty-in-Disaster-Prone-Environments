"""Phase 5B.3 end-to-end tests: Sensor inputs -> SpatialMapper -> GridMap -> Mapper Bridge -> GlobalPlanner."""

from __future__ import annotations

import unittest

import numpy as np

from mapping.spatial_mapper import SpatialMapper, SpatialMapperConfig
from planner.global_planner.astar import AStarPlanner
from planner.global_planner.global_planner import GlobalPlanner
from planner.global_planner.grid_utils import grid_to_world, is_occupied, world_to_grid
from planner.global_planner.metrics import compute_min_clearance, compute_path_length, is_path_collision_free
from planner.global_planner.region_prioritizer import CandidateRegion, RegionPrioritizer
from planner.global_planner.rrt_star import RRTStarPlanner
from planner.mapper_bridge import plan_from_grid_map, rank_regions_from_grid_map, validate_grid_map_for_planner
from utils.interfaces import Detection, GridMap, UAVPose
from utils.transforms import SensorExtrinsics
from perception.consolidated import ObstacleDetectionOutput


class TestPhase5BEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = SpatialMapperConfig(width=40, height=40, resolution=0.5, origin_x=-10.0, origin_y=-10.0)
        self.pose = UAVPose(timestamp=1.0, position=(0.0, 0.0, 1.5), frame_id="world")
        self.extrinsics = SensorExtrinsics(frame_id="lidar_link", translation=(0.0, 0.0, 0.0))

    def test_open_obstacle_cluster_narrow_passage_and_astar_rrt_metrics(self) -> None:
        mapper = SpatialMapper(self.cfg)
        # Building/obstacle wall at x=3.0 with a narrow passage at y=0.0
        wall_pts = [[3.0, y, 0.0] for y in (-3.0, -2.5, -2.0, -1.5, 1.5, 2.0, 2.5, 3.0)]
        mapper.update_lidar(np.array(wall_pts, dtype=np.float32), self.pose, self.extrinsics, timestamp=1.0, current_time=1.1)
        gm = mapper.get_grid_map()

        validate_grid_map_for_planner(gm)
        planner = GlobalPlanner(resolution=self.cfg.resolution, origin=(self.cfg.origin_x, self.cfg.origin_y))
        candidates = [CandidateRegion(region_id="target", position=(6.0, 0.0), victim_prob=0.9, uncertainty=0.4, danger_prob=0.0)]
        res = plan_from_grid_map(planner, gm, start_world=(0.0, 0.0), candidate_regions=candidates)
        self.assertTrue(res.success)
        self.assertGreater(len(res.path), 1)

        # Metrics
        length = compute_path_length(res.path)
        clearance = compute_min_clearance(res.path, gm.occupancy_data, self.cfg.resolution, (self.cfg.origin_x, self.cfg.origin_y))
        self.assertGreater(length, 0.0)
        self.assertGreaterEqual(clearance, 0.0)
        self.assertTrue(is_path_collision_free(res.path, gm.occupancy_data, self.cfg.resolution, (self.cfg.origin_x, self.cfg.origin_y)))

        # Direct A* and RRT* verification on mapper-generated GridMap
        astar = AStarPlanner(resolution=self.cfg.resolution, origin=(self.cfg.origin_x, self.cfg.origin_y))
        a_res = astar.plan(gm.occupancy_data, start_world=(0.0, 0.0), goal_world=(6.0, 0.0))
        self.assertTrue(a_res.success)

        rrt = RRTStarPlanner(resolution=self.cfg.resolution, origin=(self.cfg.origin_x, self.cfg.origin_y), max_iterations=600, seed=42)
        r_res = rrt.plan(gm.occupancy_data, start_world=(0.0, 0.0), goal_world=(6.0, 0.0))
        self.assertTrue(r_res.success)

    def test_unreachable_goal_and_replanning_on_new_obstacle(self) -> None:
        mapper = SpatialMapper(self.cfg)
        # Initial open path from (0,0) to (4,0)
        mapper.update_lidar(np.array([[8.0, 0.0, 0.0]], dtype=np.float32), self.pose, self.extrinsics, timestamp=1.0, current_time=1.1)
        planner = GlobalPlanner(resolution=self.cfg.resolution, origin=(self.cfg.origin_x, self.cfg.origin_y))
        candidates = [CandidateRegion(region_id="goal", position=(4.0, 0.0), victim_prob=0.8, uncertainty=0.3, danger_prob=0.0)]

        res1 = plan_from_grid_map(planner, mapper.get_grid_map(), start_world=(0.0, 0.0), candidate_regions=candidates)
        self.assertTrue(res1.success)

        # Introduce obstacle directly at (2.0, 0.0) -> replan must avoid (2.0, 0.0)
        mapper.update_lidar(np.array([[2.0, 0.0, 0.0]], dtype=np.float32), self.pose, self.extrinsics, timestamp=1.5, current_time=1.6)
        gm2 = mapper.get_grid_map()
        res2 = plan_from_grid_map(planner, gm2, start_world=(0.0, 0.0), candidate_regions=candidates)
        self.assertTrue(res2.success)
        self.assertTrue(is_path_collision_free(res2.path, gm2.occupancy_data, self.cfg.resolution, (self.cfg.origin_x, self.cfg.origin_y)))

        # Place obstacle directly on goal (4.0, 0.0) twice to confirm occupied -> unreachable
        mapper.update_lidar(np.array([[4.0, 0.0, 0.0]], dtype=np.float32), self.pose, self.extrinsics, timestamp=2.0, current_time=2.1)
        mapper.update_lidar(np.array([[4.0, 0.0, 0.0]], dtype=np.float32), self.pose, self.extrinsics, timestamp=2.2, current_time=2.3)
        res3 = plan_from_grid_map(planner, mapper.get_grid_map(), start_world=(0.0, 0.0), candidate_regions=candidates)
        self.assertFalse(res3.success)

    def test_semantic_prioritization_and_unknown_cell_behaviour(self) -> None:
        mapper = SpatialMapper(self.cfg)
        # Unknown cell remains -1.0 and is_occupied() is False (optimistic convention)
        gm0 = mapper.get_grid_map()
        cell = world_to_grid((5.0, 5.0), self.cfg.resolution, (self.cfg.origin_x, self.cfg.origin_y))
        self.assertEqual(gm0.occupancy_data[cell], -1.0)
        self.assertFalse(is_occupied(gm0.occupancy_data, cell))

        # World <-> Grid roundtrip
        wx, wy = grid_to_world(cell, self.cfg.resolution, (self.cfg.origin_x, self.cfg.origin_y))
        self.assertAlmostEqual(wx, 5.25, places=2)
        self.assertAlmostEqual(wy, 5.25, places=2)

        # Semantic layers: region A has confirmed victim, region B has high danger
        det_victim = Detection(timestamp=1.0, class_name="victim", confidence=0.9, bounding_box=(0, 0, 10, 10), frame_id="world", position=(5.0, 0.0, 0.0), victim_probability=0.95)
        det_danger = Detection(timestamp=1.0, class_name="fire", confidence=0.95, bounding_box=(0, 0, 10, 10), frame_id="world", position=(-5.0, 0.0, 0.0), victim_probability=None)
        mapper.update_detections(ObstacleDetectionOutput(detections=[det_victim, det_danger], timestamp=1.0, frame_id="world"))

        gm = mapper.get_grid_map()
        prioritizer = RegionPrioritizer(resolution=self.cfg.resolution, origin=(self.cfg.origin_x, self.cfg.origin_y))
        cands = [
            CandidateRegion(region_id="victim_zone", position=(5.0, 0.0)),
            CandidateRegion(region_id="danger_zone", position=(-5.0, 0.0)),
        ]
        ranked = rank_regions_from_grid_map(prioritizer, gm, start_world=(0.0, 0.0), candidates=cands)
        self.assertEqual(ranked[0].region.region_id, "victim_zone")

    def test_invalid_gridmap_and_stale_data_rejected(self) -> None:
        bad_gm = GridMap(timestamp=1.0, resolution=0.5, origin_x=0.0, origin_y=0.0, frame_id="odom", occupancy_data=np.zeros((10, 10), dtype=np.float32))
        with self.assertRaises(ValueError):
            validate_grid_map_for_planner(bad_gm)

        mapper = SpatialMapper(self.cfg)
        self.assertFalse(mapper.update_lidar(np.array([[2.0, 0.0, 0.0]], dtype=np.float32), self.pose, self.extrinsics, timestamp=1.0, current_time=10.0))
        self.assertTrue(np.all(mapper.get_grid_map().occupancy_data == -1.0))


if __name__ == "__main__":
    unittest.main()
