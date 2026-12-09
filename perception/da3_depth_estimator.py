"""
da3_depth_estimator.py — Depth Anything 3 Large (DA3-LARGE) Backend
====================================================================
Provides relative depth estimation using ByteDance-Seed Depth-Anything-3
(`depth-anything/DA3-LARGE`).

Output Representation:
    - Uncalibrated relative depth (float32, same HxW as input BGR image).
    - NOT metric distance in metres. LiDAR remains the source of metric
      distance measurements.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import torch


DEFAULT_DA3_MODEL_ID = "depth-anything/DA3-LARGE"


class DA3DepthEstimator:
    """
    Wrapper around DepthAnything3 (`depth-anything/DA3-LARGE`) that loads
    the model once at initialization and runs relative depth inference.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_DA3_MODEL_ID,
        device: Optional[str] = None,
    ) -> None:
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        try:
            from depth_anything_3.api import DepthAnything3  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "depth_anything_3 is not installed. Install it from "
                "https://github.com/ByteDance-Seed/Depth-Anything-3 "
                "(e.g. `pip install git+https://github.com/ByteDance-Seed/Depth-Anything-3.git`)."
            ) from exc

        self.model_id = model_id
        self.last_is_degenerate: bool = False
        self.model = DepthAnything3.from_pretrained(model_id).to(self.device)
        if hasattr(self.model, "eval"):
            self.model.eval()

    def predict(self, bgr_image: np.ndarray) -> np.ndarray:
        """
        Predict uncalibrated relative depth map (same HxW as input BGR image).
        Not metric depth.
        """
        if (
            not isinstance(bgr_image, np.ndarray)
            or bgr_image.size == 0
            or bgr_image.ndim != 3
            or bgr_image.shape[2] != 3
        ):
            raise ValueError("bgr_image must be a non-empty (H, W, 3) numpy.ndarray")
        if not np.all(np.isfinite(bgr_image)):
            raise ValueError("bgr_image contains NaN or Inf values")

        h, w = bgr_image.shape[:2]
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

        with torch.no_grad():
            prediction = self.model.inference([rgb])

        depth_raw = prediction.depth[0]
        if hasattr(depth_raw, "detach"):
            depth = depth_raw.detach().cpu().numpy()
        else:
            depth = np.asarray(depth_raw, dtype=np.float32)

        depth = np.squeeze(depth).astype(np.float32, copy=False)
        if depth.size == 0 or depth.ndim != 2:
            raise ValueError(f"Invalid DA3 depth output shape: {depth.shape}")
        if not np.all(np.isfinite(depth)):
            raise ValueError("DA3 depth output contains NaN or Inf values")

        self.last_is_degenerate = bool(np.ptp(depth) < 1e-8)
        if depth.shape != (h, w):
            depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
        return depth
