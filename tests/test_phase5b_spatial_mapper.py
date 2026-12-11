"""Phase 5B.2 unit tests for SpatialMapper and planner.mapper_bridge."""

from __future__ import annotations

import unittest

import numpy as np

from mapping.spatial_mapper import SpatialMapper, SpatialMapperConfig
from perception.consolidated import DepthOutput, ObstacleDetectionOutput
from planner.global_planner.global_planner import GlobalPlanner
from planner.global_planner.grid_utils import world_to_grid
from planner.global_planner.region_prioritizer import CandidateRegion
from planner.mapper_bridge import plan_from_grid_map, validate_grid_map_for_planner
from utils.interfaces import Detection, UAVPose
from utils.transforms import SensorExtrinsics


class TestPhase5BSpatialMapper(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = SpatialMapperConfig(width=40, height=40, resolution=0.5, origin_x=-10.0, origin_y=-10.0)
        self.mapper = SpatialMapper(self.cfg)
        self.pose = UAVPose(timestamp=1.0, position=(0.0, 0.0, 1.5), frame_id="world")
        self.extrinsics = SensorExtrinsics(frame_id="lidar_link", translation=(0.0, 0.0, 0.0))

    def test_initial_unknown_and_layer_shapes(self) -> None:
        gm = self.mapper.get_grid_map()
        self.assertTrue(np.all(gm.occupancy_data == -1.0))
        for name in ("victim", "danger", "uncertainty", "coverage"):
            self.assertEqual(gm.layers[name].shape, gm.occupancy_data.shape)
        self.assertTrue(np.all(gm.layers["victim"] == 0.0))
        self.assertTrue(np.all(gm.layers["coverage"] == 0.0))

    def test_lidar_raycast_free_occupied_coverage_and_oob(self) -> None:
        pts = np.array([[4.0, 0.0, 0.0]], dtype=np.float32)
        ok = self.mapper.update_lidar(pts, self.pose, self.extrinsics, timestamp=1.0, current_time=1.1)
        self.assertTrue(ok)
        gm = self.mapper.get_grid_map()

        start_cell = world_to_grid((0.0, 0.0), self.cfg.resolution, (self.cfg.origin_x, self.cfg.origin_y))
        end_cell = world_to_grid((4.0, 0.0), self.cfg.resolution, (self.cfg.origin_x, self.cfg.origin_y))
        self.assertTrue(0.0 <= gm.occupancy_data[start_cell] < 0.5)
        self.assertGreaterEqual(gm.occupancy_data[end_cell], 0.5)
        self.assertEqual(gm.layers["coverage"][end_cell], 1.0)

        # Out-of-bounds point does not crash
        oob = np.array([[500.0, 500.0, 0.0]], dtype=np.float32)
        self.assertTrue(self.mapper.update_lidar(oob, self.pose, self.extrinsics, timestamp=1.2, current_time=1.3))

    def test_stale_invalid_relative_depth_and_yolo_person_not_victim(self) -> None:
        pts = np.array([[2.0, 0.0, 0.0]], dtype=np.float32)
        # Stale
        self.assertFalse(self.mapper.update_lidar(pts, self.pose, self.extrinsics, timestamp=1.0, current_time=10.0))
        # NaN
        bad_pts = np.array([[np.nan, 0.0, 0.0]], dtype=np.float32)
        self.assertFalse(self.mapper.update_lidar(bad_pts, self.pose, self.extrinsics, timestamp=1.0, current_time=1.1))

        # Relative DA3 depth does not alter metric occupancy
        depth_out = DepthOutput(depth_map=np.ones((16, 16), dtype=np.float32), timestamp=1.0, frame_id="cam", image_shape=(16, 16), backend="da3", is_metric=False)
        self.assertTrue(self.mapper.accept_relative_depth(depth_out))
        self.assertTrue(np.all(self.mapper.get_grid_map().occupancy_data == -1.0))

        # Generic YOLO person detection (victim_probability=None) -> danger only, victim stays 0
        det = Detection(timestamp=1.0, class_name="person", confidence=0.9, bounding_box=(0, 0, 10, 10), frame_id="world", position=(1.0, 1.0, 0.0), victim_probability=None)
        self.assertTrue(self.mapper.update_detections(ObstacleDetectionOutput(detections=[det], timestamp=1.0, frame_id="world")))
        gm = self.mapper.get_grid_map()
        self.assertTrue(np.all(gm.layers["victim"] == 0.0))
        self.assertGreater(float(np.max(gm.layers["danger"])), 0.0)

        # Invalid frame_id rejected
        bad_pose = UAVPose(timestamp=1.0, position=(0.0, 0.0, 1.5), frame_id="odom")
        with self.assertRaises(ValueError):
            self.mapper.update_lidar(pts, bad_pose, self.extrinsics, timestamp=1.0)

    def test_planner_bridge_and_global_planning(self) -> None:
        pts = np.array([[4.0, 0.0, 0.0]], dtype=np.float32)
        self.mapper.update_lidar(pts, self.pose, self.extrinsics, timestamp=1.0, current_time=1.1)
        gm = self.mapper.get_grid_map()

        validate_grid_map_for_planner(gm)
        planner = GlobalPlanner(resolution=self.cfg.resolution, origin=(self.cfg.origin_x, self.cfg.origin_y))
        candidates = [CandidateRegion(region_id="r1", position=(6.0, 2.0), victim_prob=0.8, uncertainty=0.5, danger_prob=0.0)]
        res = plan_from_grid_map(planner, gm, start_world=(0.0, 0.0), candidate_regions=candidates)
        self.assertTrue(res.success)
        self.assertGreater(len(res.path), 1)


if __name__ == "__main__":
    unittest.main()
