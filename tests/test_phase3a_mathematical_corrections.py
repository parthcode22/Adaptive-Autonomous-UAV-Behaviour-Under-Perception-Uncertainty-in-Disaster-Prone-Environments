"""Phase 3A regression tests for mathematical corrections and input validation."""

from __future__ import annotations

import sys
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from perception.confidence_estimator import ConfidenceEstimator
from Uncertainity.Coherence_map import CoherenceMapComputer


class TestConfidenceEstimatorCorrections(unittest.TestCase):
    def setUp(self) -> None:
        self.est = ConfidenceEstimator(window=15, depth_var_scale=0.05)
        self.frame = np.full((64, 64, 3), 120, dtype=np.uint8)

    def test_normal_constant_and_noisy_depth(self) -> None:
        const_depth = np.ones((64, 64), dtype=np.float32) * 3.0
        cmap_c, mc_c = self.est.estimate(self.frame, const_depth)
        self.assertEqual(cmap_c.shape, (64, 64))
        self.assertTrue(0.0 <= mc_c <= 1.0)
        self.assertTrue(np.all((cmap_c >= 0.0) & (cmap_c <= 1.0)))

        rng = np.random.default_rng(0)
        noisy_depth = rng.normal(0.0, 1.0, size=(64, 64)).astype(np.float32)
        cmap_n, mc_n = self.est.estimate(self.frame, noisy_depth)
        self.assertLess(float(np.mean(cmap_n)), float(np.mean(cmap_c)))
        self.assertTrue(0.0 <= mc_n <= 1.0)

        # Depth discontinuity
        step_depth = np.zeros((64, 64), dtype=np.float32)
        step_depth[:, 32:] = 2.0
        cmap_s, mc_s = self.est.estimate(self.frame, step_depth)
        self.assertTrue(0.0 <= mc_s <= 1.0)
        self.assertTrue(np.all((cmap_s >= 0.0) & (cmap_s <= 1.0)))

    def test_nan_inf_and_empty_rejected(self) -> None:
        bad_nan = np.ones((64, 64), dtype=np.float32)
        bad_nan[0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.est.estimate(self.frame, bad_nan)

        bad_inf = np.ones((64, 64), dtype=np.float32)
        bad_inf[0, 0] = np.inf
        with self.assertRaises(ValueError):
            self.est.estimate(self.frame, bad_inf)

        with self.assertRaises(ValueError):
            self.est.estimate(np.empty((0, 0, 3), dtype=np.uint8), np.ones((64, 64), dtype=np.float32))


class TestDepthEstimatorValidation(unittest.TestCase):
    def _make_estimator(self, output_array: np.ndarray):
        mock_torch = MagicMock()
        mock_model = MagicMock()
        mock_tensor = MagicMock()
        mock_tensor.squeeze.return_value.cpu.return_value.numpy.return_value = output_array
        mock_model.return_value = mock_tensor

        mock_transforms = MagicMock()
        mock_transforms.small_transform.side_effect = lambda rgb: rgb

        def hub_load(repo, name):
            return mock_transforms if name == "transforms" else mock_model

        mock_torch.hub.load.side_effect = hub_load
        mock_torch.no_grad.return_value.__enter__ = MagicMock(return_value=None)
        mock_torch.no_grad.return_value.__exit__ = MagicMock(return_value=False)

        with patch.dict(sys.modules, {"torch": mock_torch}):
            if "perception.depth_estimator" in sys.modules:
                del sys.modules["perception.depth_estimator"]
            from perception.depth_estimator import DepthEstimator
            return DepthEstimator(backend="midas"), mock_torch

    def test_valid_constant_nan_inf_and_invalid_image(self) -> None:
        img = np.zeros((48, 64, 3), dtype=np.uint8)
        est, _ = self._make_estimator(np.ones((32, 32), dtype=np.float32) * 2.5)
        out = est.predict(img)
        self.assertEqual(out.shape, (48, 64))
        self.assertTrue(est.last_is_degenerate)

        est_nan, _ = self._make_estimator(np.full((32, 32), np.nan, dtype=np.float32))
        with self.assertRaises(ValueError):
            est_nan.predict(img)

        est_inf, _ = self._make_estimator(np.full((32, 32), np.inf, dtype=np.float32))
        with self.assertRaises(ValueError):
            est_inf.predict(img)

        with self.assertRaises(ValueError):
            est.predict(np.empty((0, 0, 3), dtype=np.uint8))


class TestCoherenceMapInputValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.comp = CoherenceMapComputer()

    def test_uint8_and_float_formats_comparable(self) -> None:
        rng = np.random.default_rng(7)
        img_u8 = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
        img_f01 = img_u8.astype(np.float32) / 255.0
        img_f255 = img_u8.astype(np.float32)

        r_u8 = self.comp.compute(img_u8)
        r_f01 = self.comp.compute(img_f01)
        r_f255 = self.comp.compute(img_f255)

        self.assertAlmostEqual(r_u8["global_conf"], r_f01["global_conf"], places=3)
        self.assertAlmostEqual(r_u8["global_conf"], r_f255["global_conf"], places=3)

    def test_empty_invalid_and_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.comp.compute(np.empty((0, 0), dtype=np.float32))
        with self.assertRaises(ValueError):
            self.comp.compute(np.zeros((32, 32, 3), dtype=np.float32))
        bad = np.zeros((32, 32), dtype=np.float32)
        bad[1, 1] = np.nan
        with self.assertRaises(ValueError):
            self.comp.compute(bad)


class TestDynamicObstacleDetectorTTC(unittest.TestCase):
    def test_ttc_proxy_and_invalid_inputs(self) -> None:
        mock_ultralytics = MagicMock()
        with patch.dict(sys.modules, {"ultralytics": mock_ultralytics}):
            if "Victimdetection.detector" in sys.modules:
                del sys.modules["Victimdetection.detector"]
            from Victimdetection.detector import DynamicObstacleDetector
            det = DynamicObstacleDetector()

        self.assertIn("dimensionless", det.calculate_ttc.__doc__.lower())
        ttc_valid = det.calculate_ttc({"area": 10000}, drone_speed=1.0, frame_shape=(240, 320))
        self.assertTrue(np.isfinite(ttc_valid) and ttc_valid > 0.0)

        self.assertEqual(det.calculate_ttc({"area": 0}, drone_speed=1.0, frame_shape=(240, 320)), float("inf"))
        self.assertEqual(det.calculate_ttc({"area": -5}, drone_speed=1.0, frame_shape=(240, 320)), float("inf"))
        self.assertEqual(det.calculate_ttc({"area": 100}, drone_speed=0.0, frame_shape=(240, 320)), float("inf"))
        self.assertEqual(det.calculate_ttc({"area": 100}, drone_speed=-1.0, frame_shape=(240, 320)), float("inf"))


if __name__ == "__main__":
    unittest.main()
