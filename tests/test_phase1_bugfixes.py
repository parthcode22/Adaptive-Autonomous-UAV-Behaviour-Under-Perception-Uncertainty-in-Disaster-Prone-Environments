"""Phase 1 regression tests for SURE-UAV critical bug fixes."""

import io
import os
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from fusion_1.ups_vector import (
    DominantSensor,
    FusionThresholds,
    NavigationState,
    UnifiedPerceptualState,
)
from fusion_1.fusion_engine import (
    FusionEngine,
    GaborPipelineOutput,
    LidarPipelineOutput,
    OdometryInput,
)


class TestFusionDegradation(unittest.TestCase):
    def test_both_sensors_degraded_triggers_blind_and_none(self) -> None:
        thresh = FusionThresholds()
        nav = UnifiedPerceptualState.derive_navigation_state(
            scene_conf=0.10,
            obstacle_conf=0.20,
            w_visual=0.50,
            w_lidar=0.50,
            danger_timer=0.0,
            thresh=thresh,
            r_visual=0.02,
            r_lidar=0.03,
        )
        dom = UnifiedPerceptualState.derive_dominant_sensor(
            w_visual=0.50,
            w_lidar=0.50,
            thresh=thresh,
            r_visual=0.02,
            r_lidar=0.03,
        )
        self.assertEqual(nav, NavigationState.BLIND)
        self.assertEqual(dom, DominantSensor.NONE)

    def test_healthy_single_sensor_visual_or_lidar(self) -> None:
        engine = FusionEngine()
        # Healthy visual, degraded lidar
        gabor_good = GaborPipelineOutput(
            global_confidence=0.90, informativeness=0.85, tier="SAFE"
        )
        lidar_bad = LidarPipelineOutput(
            p_surface=0.05, p_smoke=0.90, p_unknown=0.05,
            spatial_consistency=0.05, valid_echo_fraction=0.05,
        )
        ups_vis = engine.fuse(gabor_good, lidar_bad, OdometryInput(), timestamp=1.0)
        self.assertEqual(ups_vis.dominant_sensor, DominantSensor.VISUAL)
        self.assertNotEqual(ups_vis.navigation_state, NavigationState.BLIND)

        # Degraded visual, healthy lidar
        gabor_bad = GaborPipelineOutput(
            global_confidence=0.05, informativeness=0.05, tier="DANGER"
        )
        lidar_good = LidarPipelineOutput(
            p_surface=0.90, p_smoke=0.05, p_unknown=0.05,
            spatial_consistency=0.90, valid_echo_fraction=0.95,
        )
        ups_lid = engine.fuse(gabor_bad, lidar_good, OdometryInput(), timestamp=2.0)
        self.assertEqual(ups_lid.dominant_sensor, DominantSensor.LIDAR)
        self.assertNotEqual(ups_lid.navigation_state, NavigationState.BLIND)


class TestDepthEstimator(unittest.TestCase):
    def test_midas_repo_identifier_and_predict_shape(self) -> None:
        mock_torch = MagicMock()
        mock_model = MagicMock()
        # Simulate MiDaS output tensor (1, 32, 32)
        mock_tensor = MagicMock()
        mock_tensor.squeeze.return_value.cpu.return_value.numpy.return_value = (
            np.ones((32, 32), dtype=np.float32) * 2.5
        )
        mock_model.return_value = mock_tensor

        mock_transforms = MagicMock()
        mock_transforms.small_transform.side_effect = lambda rgb: rgb

        def hub_load_side_effect(repo, name):
            if name == "transforms":
                return mock_transforms
            return mock_model

        mock_torch.hub.load.side_effect = hub_load_side_effect
        mock_torch.no_grad.return_value.__enter__ = MagicMock(return_value=None)
        mock_torch.no_grad.return_value.__exit__ = MagicMock(return_value=False)

        with patch.dict(sys.modules, {"torch": mock_torch}):
            if "perception.depth_estimator" in sys.modules:
                del sys.modules["perception.depth_estimator"]
            from perception.depth_estimator import DepthEstimator

            est = DepthEstimator(backend="midas")
            mock_torch.hub.load.assert_any_call("intel-isl/MiDaS", "transforms")

            img = np.zeros((120, 160, 3), dtype=np.uint8)
            depth = est.predict(img)
            self.assertEqual(depth.shape, (120, 160))
            self.assertTrue(np.all(np.isfinite(depth)))


class TestDynamicObstacleDetector(unittest.TestCase):
    def test_local_checkpoint_path_and_optical_flow_and_ttc(self) -> None:
        from Victimdetection.detector import DynamicObstacleDetector, _DEFAULT_MODEL_PATH

        self.assertTrue(_DEFAULT_MODEL_PATH.endswith("yolov8n.pt"))
        self.assertTrue(os.path.exists(_DEFAULT_MODEL_PATH))

        det = DynamicObstacleDetector()

        # Two detections in one frame: moving box1 (textured), static box2
        rng = np.random.default_rng(42)
        patch_tex = rng.integers(50, 250, size=(40, 40, 3), dtype=np.uint8)

        f1 = np.zeros((240, 320, 3), dtype=np.uint8)
        f1[20:60, 20:60] = patch_tex  # box1
        f1[150:190, 150:190] = 200  # box2
        det.update_prev_frame(f1)

        f2 = np.zeros((240, 320, 3), dtype=np.uint8)
        f2[20:60, 35:75] = patch_tex  # box1 shifted right by 15px
        f2[150:190, 150:190] = 200  # box2 static

        moving1, _ = det.is_dynamic(f2, (20, 20, 75, 60))
        moving2, _ = det.is_dynamic(f2, (150, 150, 190, 190))
        det.update_prev_frame(f2)

        self.assertTrue(moving1)
        self.assertFalse(moving2)

        # TTC scales with actual image dimensions
        sample_det = {"area": 10000}
        ttc_small = det.calculate_ttc(sample_det, frame_shape=(240, 320))
        ttc_large = det.calculate_ttc(sample_det, frame_shape=(480, 640))
        self.assertGreater(ttc_large, ttc_small)


class TestPhaseExtractorNoDebugPrint(unittest.TestCase):
    def test_extract_produces_no_stdout(self) -> None:
        from Uncertainity.phase_extractor import PhaseMapExtractor

        extractor = PhaseMapExtractor()
        gray = np.random.rand(64, 64).astype(np.float32)
        buf = io.StringIO()
        with redirect_stdout(buf):
            res = extractor.extract(gray)
        self.assertEqual(buf.getvalue(), "")
        self.assertIn("confidence", res)


if __name__ == "__main__":
    unittest.main()

