"""Unit tests for DA3-LARGE depth estimator and DepthEstimator integration."""

from __future__ import annotations

import os
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from perception.confidence_estimator import ConfidenceEstimator


def _make_mock_da3_module(depth_output: np.ndarray) -> types.ModuleType:
    mod = types.ModuleType("depth_anything_3")
    api_mod = types.ModuleType("depth_anything_3.api")

    mock_model = MagicMock()
    mock_model.to.return_value = mock_model
    mock_pred = MagicMock()
    mock_pred.depth = [depth_output]
    mock_model.inference.return_value = mock_pred

    mock_cls = MagicMock()
    mock_cls.from_pretrained.return_value = mock_model
    api_mod.DepthAnything3 = mock_cls
    mod.api = api_mod  # type: ignore[attr-defined]
    return mod, api_mod  # type: ignore[return-value]


class TestDA3DepthEstimatorUnit(unittest.TestCase):
    def test_init_predict_resize_and_downstream_confidence(self) -> None:
        raw_depth = np.linspace(1.0, 5.0, 32 * 48, dtype=np.float32).reshape(32, 48)
        mod, api_mod = _make_mock_da3_module(raw_depth)

        with patch.dict(sys.modules, {"depth_anything_3": mod, "depth_anything_3.api": api_mod}):
            from perception.da3_depth_estimator import DA3DepthEstimator
            from perception.depth_estimator import DepthEstimator

            est = DepthEstimator()  # defaults to DA3-LARGE
            self.assertEqual(est.backend, "da3")

            bgr = np.full((64, 96, 3), 120, dtype=np.uint8)
            out = est.predict(bgr)
            self.assertEqual(out.shape, (64, 96))
            self.assertEqual(out.dtype, np.float32)
            self.assertFalse(est.last_is_degenerate)

            # Downstream compatibility with ConfidenceEstimator
            conf_map, mean_conf = ConfidenceEstimator().estimate(bgr, out)
            self.assertEqual(conf_map.shape, (64, 96))
            self.assertTrue(0.0 <= mean_conf <= 1.0)

            # Device selection
            est_cpu = DA3DepthEstimator(device="cpu")
            self.assertEqual(est_cpu.device, "cpu")

    def test_invalid_inputs_and_nan_inf_rejected(self) -> None:
        mod, api_mod = _make_mock_da3_module(np.full((16, 16), np.nan, dtype=np.float32))
        with patch.dict(sys.modules, {"depth_anything_3": mod, "depth_anything_3.api": api_mod}):
            from perception.da3_depth_estimator import DA3DepthEstimator

            est = DA3DepthEstimator(device="cpu")
            with self.assertRaises(ValueError):
                est.predict(np.empty((0, 0, 3), dtype=np.uint8))
            with self.assertRaises(ValueError):
                est.predict(np.zeros((16, 16), dtype=np.uint8))
            with self.assertRaises(ValueError):
                est.predict(np.zeros((32, 32, 3), dtype=np.uint8))

        mod_inf, api_inf = _make_mock_da3_module(np.full((16, 16), np.inf, dtype=np.float32))
        with patch.dict(sys.modules, {"depth_anything_3": mod_inf, "depth_anything_3.api": api_inf}):
            from perception.da3_depth_estimator import DA3DepthEstimator

            est_inf = DA3DepthEstimator(device="cpu")
            with self.assertRaises(ValueError):
                est_inf.predict(np.zeros((32, 32, 3), dtype=np.uint8))


@unittest.skipUnless(
    os.environ.get("SURE_UAV_RUN_LIVE_DA3") == "1",
    "Set SURE_UAV_RUN_LIVE_DA3=1 to run live DA3-LARGE checkpoint download/inference test.",
)
class TestDA3DepthEstimatorLive(unittest.TestCase):
    def test_live_checkpoint_inference(self) -> None:
        from perception.depth_estimator import DepthEstimator

        est = DepthEstimator()
        bgr = np.zeros((120, 160, 3), dtype=np.uint8)
        out = est.predict(bgr)
        self.assertEqual(out.shape, (120, 160))
        self.assertTrue(np.all(np.isfinite(out)))


if __name__ == "__main__":
    unittest.main()
