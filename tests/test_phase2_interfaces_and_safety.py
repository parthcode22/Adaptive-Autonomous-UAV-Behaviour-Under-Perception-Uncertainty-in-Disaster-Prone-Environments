"""Phase 2 unit tests: common interfaces, transforms, sync, health, safety."""

from __future__ import annotations

import math
import unittest

import numpy as np

from utils.interfaces import (
    Detection,
    GridMap,
    HealthStatus,
    SensorData,
    SensorHealth,
    SensorType,
    UAVPose,
)
from utils.transforms import (
    SensorExtrinsics,
    compose_transforms,
    euler_to_rotation_matrix,
    invert_transform,
    make_transform,
    pose_to_transform,
    quaternion_to_rotation_matrix,
    rotation_matrix_to_quaternion,
    sensor_to_world_transform,
    transform_points,
    validate_transform_matrix,
)
from utils.sync import SensorSynchronizer
from utils.health_monitor import SensorHealthMonitor, SensorMonitorConfig
from utils.safety_state import SafetyConfig, SafetyInputs, SafetyState, SafetyStateManager


class TestCommonInterfaces(unittest.TestCase):
    def test_valid_construction_and_optional_fields(self) -> None:
        sd = SensorData(timestamp=1.5, frame_id="lidar_link", sensor_type=SensorType.LIDAR, data=np.zeros((3, 3)))
        self.assertIsNone(sd.sequence_id)

        pose = UAVPose(timestamp=1.5, position=(1.0, 2.0, 3.0))
        self.assertEqual(pose.frame_id, "world")
        self.assertEqual(pose.orientation, (0.0, 0.0, 0.0, 1.0))

        det = Detection(
            timestamp=1.5,
            class_name="person",
            confidence=0.85,
            bounding_box=(10.0, 20.0, 50.0, 80.0),
            frame_id="camera_link",
        )
        self.assertIsNone(det.position)
        self.assertIsNone(det.victim_probability)

        gm = GridMap(
            timestamp=1.5,
            resolution=0.1,
            origin_x=-5.0,
            origin_y=-5.0,
            frame_id="world",
            occupancy_data=np.zeros((10, 10), dtype=np.int8),
        )
        self.assertEqual(gm.layers, {})

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            SensorData(timestamp=-1.0, frame_id="cam", sensor_type=SensorType.CAMERA, data=None)
        with self.assertRaises(ValueError):
            UAVPose(timestamp=1.0, position=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            Detection(timestamp=1.0, class_name="person", confidence=1.5, bounding_box=(0, 0, 1, 1), frame_id="cam")
        with self.assertRaises(ValueError):
            GridMap(timestamp=1.0, resolution=0.0, origin_x=0.0, origin_y=0.0, frame_id="world", occupancy_data=np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            SensorHealth(
                sensor_type="lidar",
                last_update_timestamp=1.0,
                expected_frequency=0.0,
                measured_frequency=1.0,
                latency=0.1,
                is_stale=False,
                reliability=1.0,
                status=HealthStatus.HEALTHY,
            )


class TestCoordinateTransforms(unittest.TestCase):
    def test_identity_and_translation(self) -> None:
        T_id = make_transform()
        pts = np.array([[1.0, 2.0, 3.0]])
        np.testing.assert_allclose(transform_points(T_id, pts), pts, atol=1e-7)

        T_tr = make_transform((2.0, -1.0, 0.5))
        np.testing.assert_allclose(transform_points(T_tr, pts), np.array([[3.0, 1.0, 3.5]]), atol=1e-7)

    def test_rotation_and_quaternion_roundtrip(self) -> None:
        R = euler_to_rotation_matrix(0.2, -0.3, 1.1)
        q = rotation_matrix_to_quaternion(R)
        R_back = quaternion_to_rotation_matrix(q)
        np.testing.assert_allclose(R, R_back, atol=1e-6)

    def test_inverse_and_lidar_to_body_to_world(self) -> None:
        R_wb = euler_to_rotation_matrix(0.0, 0.0, math.pi / 2.0)
        q_wb = rotation_matrix_to_quaternion(R_wb)
        pose = UAVPose(timestamp=1.0, position=(10.0, 5.0, 2.0), orientation=q_wb)
        T_wb = pose_to_transform(pose)

        extrinsics = SensorExtrinsics(frame_id="lidar_link", translation=(0.2, 0.0, -0.1), rotation_euler=(0.0, 0.0, 0.0))
        T_bs = extrinsics.to_matrix()
        T_ws = sensor_to_world_transform(T_wb, T_bs)

        p_sensor = np.array([1.0, 0.0, 0.0])
        p_world = transform_points(T_ws, p_sensor)
        # Body rotated +90 deg yaw: body +X -> world +Y; sensor x=1.2 -> world (10.0, 6.2, 1.9)
        np.testing.assert_allclose(p_world, np.array([10.0, 6.2, 1.9]), atol=1e-6)

        T_sw = invert_transform(T_ws)
        np.testing.assert_allclose(compose_transforms(T_ws, T_sw), np.eye(4), atol=1e-6)

        with self.assertRaises(ValueError):
            validate_transform_matrix(np.zeros((3, 3)))


class TestSynchronization(unittest.TestCase):
    def test_matching_interpolation_and_out_of_order(self) -> None:
        sync = SensorSynchronizer(pose_buffer_size=5, sensor_buffer_size=5, sync_tolerance=0.2, max_pose_gap=2.0, stale_threshold=2.0)
        sync.add_pose(UAVPose(timestamp=1.0, position=(0.0, 0.0, 1.0)))
        sync.add_pose(UAVPose(timestamp=2.0, position=(10.0, 0.0, 1.0)))
        # Out-of-order sensor data
        sync.add_sensor_data(SensorData(timestamp=1.5, frame_id="lidar_link", sensor_type=SensorType.LIDAR, data="scan2"))
        sync.add_sensor_data(SensorData(timestamp=1.1, frame_id="lidar_link", sensor_type=SensorType.LIDAR, data="scan1"))

        res = sync.get_synchronized("lidar", target_ts=1.45, current_time=1.6)
        self.assertFalse(res.is_missing)
        self.assertFalse(res.is_stale)
        self.assertEqual(res.sensor_data.data, "scan2")
        np.testing.assert_allclose(res.pose.position, (5.0, 0.0, 1.0), atol=1e-6)

    def test_stale_missing_outside_tolerance_and_buffer_limit(self) -> None:
        sync = SensorSynchronizer(pose_buffer_size=3, sensor_buffer_size=2, sync_tolerance=0.1, stale_threshold=1.0)
        sync.add_pose(UAVPose(timestamp=1.0, position=(0.0, 0.0, 1.0)))
        sync.add_pose(UAVPose(timestamp=2.0, position=(1.0, 0.0, 1.0)))
        sync.add_sensor_data(SensorData(timestamp=1.0, frame_id="cam", sensor_type="camera", data="a"))
        sync.add_sensor_data(SensorData(timestamp=1.5, frame_id="cam", sensor_type="camera", data="b"))
        sync.add_sensor_data(SensorData(timestamp=2.0, frame_id="cam", sensor_type="camera", data="c"))

        # Buffer size is 2, so 1.0 was evicted
        res_evicted = sync.get_synchronized("camera", target_ts=1.0, current_time=2.1)
        self.assertTrue(res_evicted.is_missing)

        # Stale check
        res_stale = sync.get_synchronized("camera", target_ts=1.5, current_time=5.0)
        self.assertTrue(res_stale.is_stale)


class TestSensorHealthMonitor(unittest.TestCase):
    def test_expected_reduced_stale_missing_and_latency(self) -> None:
        mon = SensorHealthMonitor({
            "lidar": SensorMonitorConfig(expected_frequency=2.0, stale_timeout=1.5, max_latency=0.2, min_frequency_ratio=0.5)
        })
        self.assertEqual(mon.get_health("lidar", 1.0).status, HealthStatus.MISSING)

        mon.record_observation("lidar", capture_timestamp=1.0, arrival_timestamp=1.05)
        mon.record_observation("lidar", capture_timestamp=1.5, arrival_timestamp=1.55)
        h_ok = mon.get_health("lidar", current_time=1.6)
        self.assertEqual(h_ok.status, HealthStatus.HEALTHY)
        self.assertAlmostEqual(h_ok.measured_frequency, 2.0, places=3)

        # High latency -> DEGRADED
        mon.record_observation("lidar", capture_timestamp=2.0, arrival_timestamp=2.8)
        h_lat = mon.get_health("lidar", current_time=2.8)
        self.assertEqual(h_lat.status, HealthStatus.DEGRADED)

        # Stale
        h_stale = mon.get_health("lidar", current_time=5.0)
        self.assertEqual(h_stale.status, HealthStatus.STALE)
        self.assertTrue(h_stale.is_stale)


class TestSafetyStateManager(unittest.TestCase):
    def test_nominal_degraded_hover_recovery_normal(self) -> None:
        mgr = SafetyStateManager(SafetyConfig(hover_timeout_sec=5.0, recovery_confirm_sec=1.0, min_state_dwell_sec=0.2))
        cmd = mgr.update(SafetyInputs(timestamp=0.0, position_available=True, altitude_available=True))
        self.assertEqual(cmd.state, SafetyState.NORMAL)
        self.assertTrue(cmd.allow_forward_navigation)

        # NORMAL -> DEGRADED
        cmd = mgr.update(SafetyInputs(timestamp=0.5, position_available=True, altitude_available=True, perception_healthy=False))
        self.assertEqual(cmd.state, SafetyState.DEGRADED)
        self.assertFalse(cmd.allow_forward_navigation)

        # DEGRADED -> HOVER
        cmd = mgr.update(SafetyInputs(timestamp=1.0, position_available=True, altitude_available=True, perception_healthy=False))
        self.assertEqual(cmd.state, SafetyState.HOVER)
        self.assertTrue(cmd.request_hover)

        # HOVER -> RECOVERY
        cmd = mgr.update(SafetyInputs(timestamp=1.5, position_available=True, altitude_available=True, perception_healthy=True))
        self.assertEqual(cmd.state, SafetyState.RECOVERY)

        # RECOVERY -> NORMAL after recovery_confirm_sec
        cmd = mgr.update(SafetyInputs(timestamp=2.6, position_available=True, altitude_available=True, perception_healthy=True))
        self.assertEqual(cmd.state, SafetyState.NORMAL)

    def test_hover_timeout_and_unavailable_altitude_or_position(self) -> None:
        mgr = SafetyStateManager(SafetyConfig(hover_timeout_sec=2.0, min_state_dwell_sec=0.1))
        mgr.update(SafetyInputs(timestamp=0.0, position_available=True, altitude_available=True))
        mgr.update(SafetyInputs(timestamp=0.2, position_available=False, altitude_available=True))
        self.assertEqual(mgr.state, SafetyState.DEGRADED)

        # Unavailable altitude in DEGRADED -> FAILSAFE_LANDING (emergency)
        cmd = mgr.update(SafetyInputs(timestamp=0.4, position_available=False, altitude_available=False))
        self.assertEqual(cmd.state, SafetyState.FAILSAFE_LANDING)
        self.assertTrue(cmd.request_failsafe_landing)
        self.assertTrue(cmd.emergency_failsafe)

        # Test HOVER -> FAILSAFE_LANDING on timeout with verified fresh landing site
        mgr.reset(timestamp=0.0)
        mgr.update(SafetyInputs(timestamp=0.2, position_available=True, altitude_available=True, perception_healthy=False))
        mgr.update(SafetyInputs(timestamp=0.4, position_available=True, altitude_available=True, perception_healthy=False))
        self.assertEqual(mgr.state, SafetyState.HOVER)
        cmd = mgr.update(
            SafetyInputs(
                timestamp=2.5,
                position_available=True,
                altitude_available=True,
                perception_healthy=True,
                safe_landing_verified=True,
                landing_map_age_sec=0.5,
            )
        )
        # Note: all_healthy=True would enter RECOVERY, so test timeout while perception_healthy=False
        mgr.reset(timestamp=0.0)
        mgr.update(SafetyInputs(timestamp=0.2, position_available=True, altitude_available=True, perception_healthy=False))
        mgr.update(SafetyInputs(timestamp=0.4, position_available=True, altitude_available=True, perception_healthy=False))
        cmd = mgr.update(
            SafetyInputs(
                timestamp=2.5,
                position_available=True,
                altitude_available=True,
                perception_healthy=False,
                safe_landing_verified=True,
                landing_map_age_sec=0.5,
            )
        )
        self.assertEqual(cmd.state, SafetyState.FAILSAFE_LANDING)
        self.assertTrue(cmd.emergency_failsafe)  # perception_healthy=False -> cannot verify site


if __name__ == "__main__":
    unittest.main()
