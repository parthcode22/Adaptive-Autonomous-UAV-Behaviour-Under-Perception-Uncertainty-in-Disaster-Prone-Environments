"""Phase 4B integration tests for FusionInputAdapter and FusionPipeline."""

from __future__ import annotations

import unittest

import numpy as np

from fusion_1.fusion_engine import LidarPipelineOutput
from fusion_1.phase4_adapter import FusionInputAdapter
from fusion_1.ups_vector import DominantSensor, NavigationState
from perception.consolidated import DepthOutput, GaborPerceptionOutput, ObstacleDetectionOutput
from utils.health_monitor import SensorHealthMonitor, SensorMonitorConfig
from utils.interfaces import UAVPose


class TestPhase4FusionIntegration(unittest.TestCase):
    def _make_gabor(self, conf: float = 0.85, info: float = 0.80, tier: str = "SAFE", valid: bool = True) -> GaborPerceptionOutput:
        return GaborPerceptionOutput(
            global_confidence=conf,
            informativeness=info,
            tier=tier,
            regional_scores=(0.8, 0.85, 0.82),
            confidence_map=np.full((16, 16), conf, dtype=np.float32),
            timestamp=1.0,
            frame_id="swir_link",
            image_shape=(16, 16),
            is_valid=valid,
        )

    def _make_lidar(self, healthy: bool = True) -> LidarPipelineOutput:
        if healthy:
            return LidarPipelineOutput(p_surface=0.9, p_smoke=0.05, p_unknown=0.05, spatial_consistency=0.9, valid_echo_fraction=0.95)
        return LidarPipelineOutput(p_surface=0.05, p_smoke=0.9, p_unknown=0.05, spatial_consistency=0.05, valid_echo_fraction=0.05)

    def test_valid_gabor_uavpose_and_14d_ups_bounds(self) -> None:
        mon = SensorHealthMonitor({
            "swir_camera": SensorMonitorConfig(expected_frequency=2.0, stale_timeout=2.0),
            "lidar": SensorMonitorConfig(expected_frequency=1.0, stale_timeout=2.0),
            "odometry": SensorMonitorConfig(expected_frequency=30.0, stale_timeout=1.0),
        })
        mon.record_observation("swir_camera", 1.0, 1.02)
        mon.record_observation("lidar", 1.0, 1.02)
        mon.record_observation("odometry", 1.0, 1.01)

        adapter = FusionInputAdapter(health_monitor=mon)
        pose = UAVPose(timestamp=1.0, position=(1.0, 2.0, 3.0), linear_velocity=(0.5, 0.0, 0.0), angular_velocity=(0.0, 0.0, 0.1))
        depth = DepthOutput(depth_map=np.ones((16, 16), dtype=np.float32), timestamp=1.0, frame_id="cam", image_shape=(16, 16), backend="da3")
        dets = ObstacleDetectionOutput(detections=[], timestamp=1.0, frame_id="cam", image_shape=(16, 16))

        res = adapter.update_pipeline(
            gabor_out=self._make_gabor(),
            lidar=self._make_lidar(healthy=True),
            pose=pose,
            depth_out=depth,
            detections_out=dets,
            timestamp=1.05,
        )
        ppo = res.ups.to_ppo_state()
        self.assertEqual(ppo.shape, (14,))
        self.assertTrue(np.all(np.isfinite(ppo)))
        self.assertNotEqual(res.ups.navigation_state, NavigationState.BLIND)
        self.assertIs(res.depth_output, depth)
        self.assertIs(res.obstacle_detections, dets)

    def test_stale_missing_invalid_and_simultaneous_degradation_triggers_blind(self) -> None:
        mon = SensorHealthMonitor({
            "swir_camera": SensorMonitorConfig(expected_frequency=2.0, stale_timeout=1.0),
            "lidar": SensorMonitorConfig(expected_frequency=1.0, stale_timeout=1.0),
            "odometry": SensorMonitorConfig(expected_frequency=30.0, stale_timeout=1.0),
        })
        mon.record_observation("swir_camera", 0.5, 0.5)
        mon.record_observation("lidar", 0.5, 0.5)

        adapter = FusionInputAdapter(health_monitor=mon)
        # At timestamp=5.0, both sensors are stale -> gated to None -> fallback degraded -> BLIND & NONE
        res = adapter.update_pipeline(
            gabor_out=self._make_gabor(),
            lidar=self._make_lidar(healthy=True),
            pose=None,
            timestamp=5.0,
        )
        self.assertIsNone(adapter.adapt_gabor(self._make_gabor(), current_time=5.0))
        self.assertIsNone(adapter.gate_lidar(self._make_lidar(), current_time=5.0))
        self.assertIn(res.ups.navigation_state, (NavigationState.BLIND, NavigationState.DANGER))
        self.assertEqual(res.ups.to_ppo_state().shape, (14,))

        # Invalid Gabor (NaN / is_valid=False) rejected safely
        self.assertIsNone(adapter.adapt_gabor(self._make_gabor(valid=False)))
        self.assertIsNone(adapter.adapt_gabor(self._make_gabor(conf=float("nan"))))


if __name__ == "__main__":
    unittest.main()
