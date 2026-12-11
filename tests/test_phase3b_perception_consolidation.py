"""Phase 3B unit tests for ConsolidatedPerceptionAdapter and standardized outputs."""

from __future__ import annotations

import unittest

import numpy as np

from perception.consolidated import (
    ConsolidatedPerceptionAdapter,
    DepthOutput,
    GaborPerceptionOutput,
    ObstacleDetectionOutput,
)


class TestPhase3BPerceptionConsolidation(unittest.TestCase):
    def setUp(self) -> None:
        self.adapter = ConsolidatedPerceptionAdapter()

    def test_valid_da3_and_midas_depth_outputs(self) -> None:
        d = np.ones((48, 64), dtype=np.float32) * 2.0
        out_da3 = self.adapter.adapt_depth(d, backend="da3", timestamp=1.25, frame_id="camera_link", expected_shape=(48, 64))
        self.assertIsInstance(out_da3, DepthOutput)
        self.assertTrue(out_da3.is_valid)
        self.assertFalse(out_da3.is_metric)
        self.assertEqual(out_da3.backend, "da3")
        self.assertEqual(out_da3.image_shape, (48, 64))
        self.assertEqual(out_da3.timestamp, 1.25)
        self.assertEqual(out_da3.frame_id, "camera_link")

        out_midas = self.adapter.adapt_depth(d, backend="midas", timestamp=2.0, frame_id="camera_link")
        self.assertTrue(out_midas.is_valid)
        self.assertFalse(out_midas.is_metric)
        self.assertEqual(out_midas.backend, "midas")

    def test_valid_gabor_and_obstacle_outputs(self) -> None:
        gabor_raw = {
            "conf_map": np.full((48, 64), 0.7, dtype=np.float32),
            "global_conf": 0.72,
            "informativeness": 0.80,
            "tier": "SAFE",
            "left_conf": 0.70,
            "center_conf": 0.75,
            "right_conf": 0.71,
        }
        g_out = self.adapter.adapt_gabor(gabor_raw, timestamp=1.5, frame_id="swir_link", expected_shape=(48, 64))
        self.assertIsInstance(g_out, GaborPerceptionOutput)
        self.assertTrue(g_out.is_valid)
        self.assertEqual(g_out.tier, "SAFE")
        self.assertEqual(g_out.regional_scores, (0.70, 0.75, 0.71))

        dets_raw = [{"label": "person", "conf": 0.88, "box": (10, 20, 50, 80), "center": (30, 50), "area": 2400}]
        d_out = self.adapter.adapt_detections(dets_raw, timestamp=1.5, frame_id="camera_link", image_shape=(48, 64))
        self.assertIsInstance(d_out, ObstacleDetectionOutput)
        self.assertTrue(d_out.is_valid)
        self.assertEqual(len(d_out.detections), 1)
        self.assertIsNone(d_out.detections[0].victim_probability)

    def test_invalid_empty_nan_inf_mismatch_and_missing_outputs(self) -> None:
        self.assertFalse(self.adapter.adapt_depth(None).is_valid)
        self.assertFalse(self.adapter.adapt_depth(np.empty((0, 0), dtype=np.float32)).is_valid)

        d_nan = np.ones((16, 16), dtype=np.float32)
        d_nan[0, 0] = np.nan
        self.assertFalse(self.adapter.adapt_depth(d_nan).is_valid)

        d_inf = np.ones((16, 16), dtype=np.float32)
        d_inf[0, 0] = np.inf
        self.assertFalse(self.adapter.adapt_depth(d_inf).is_valid)

        d_ok = np.ones((16, 16), dtype=np.float32)
        self.assertFalse(self.adapter.adapt_depth(d_ok, expected_shape=(32, 32)).is_valid)

        self.assertFalse(self.adapter.adapt_gabor(None).is_valid)
        self.assertFalse(self.adapter.adapt_detections(None).is_valid)

        # Missing timestamp/frame_id preserved as None (not fabricated)
        out_no_meta = self.adapter.adapt_depth(d_ok, timestamp=None, frame_id=None)
        self.assertTrue(out_no_meta.is_valid)
        self.assertIsNone(out_no_meta.timestamp)
        self.assertIsNone(out_no_meta.frame_id)


if __name__ == "__main__":
    unittest.main()
