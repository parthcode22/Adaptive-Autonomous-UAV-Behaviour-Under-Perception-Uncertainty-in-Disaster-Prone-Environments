"""
consolidated.py — Phase 3B Perception Output Consolidation
==========================================================
Standardizes outputs from existing depth (DA3 / MiDaS), Gabor uncertainty,
and YOLO obstacle-detection modules without modifying their algorithms.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from utils.interfaces import Detection


@dataclass
class DepthOutput:
    """Standardized relative-depth output (is_metric=False)."""
    depth_map: Optional[np.ndarray]
    timestamp: Optional[float]
    frame_id: Optional[str]
    image_shape: Optional[Tuple[int, int]]
    backend: str
    is_metric: bool = False
    is_valid: bool = True
    invalid_reason: Optional[str] = None


@dataclass
class GaborPerceptionOutput:
    """Standardized Gabor uncertainty/confidence output."""
    global_confidence: Optional[float]
    informativeness: Optional[float]
    tier: Optional[str]
    regional_scores: Optional[Tuple[float, float, float]]
    confidence_map: Optional[np.ndarray]
    timestamp: Optional[float]
    frame_id: Optional[str]
    image_shape: Optional[Tuple[int, int]]
    is_valid: bool = True
    invalid_reason: Optional[str] = None


@dataclass
class ObstacleDetectionOutput:
    """Standardized obstacle-detection output using Phase 2 Detection."""
    detections: List[Detection] = field(default_factory=list)
    timestamp: Optional[float] = None
    frame_id: Optional[str] = None
    image_shape: Optional[Tuple[int, int]] = None
    is_valid: bool = True
    invalid_reason: Optional[str] = None


class ConsolidatedPerceptionAdapter:
    """
    Validates and converts raw perception module outputs into standardized
    Phase 3B dataclasses without performing sensor fusion.
    """

    @staticmethod
    def _validate_metadata(
        timestamp: Optional[float],
        frame_id: Optional[str],
    ) -> Tuple[Optional[float], Optional[str], Optional[str]]:
        if timestamp is not None:
            if not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp) or timestamp < 0.0:
                return None, frame_id, f"invalid_timestamp:{timestamp!r}"
        if frame_id is not None and (not isinstance(frame_id, str) or not frame_id.strip()):
            return timestamp, None, f"invalid_frame_id:{frame_id!r}"
        return timestamp, frame_id, None

    def adapt_depth(
        self,
        depth_map: Optional[np.ndarray],
        backend: str = "da3",
        timestamp: Optional[float] = None,
        frame_id: Optional[str] = None,
        expected_shape: Optional[Tuple[int, int]] = None,
    ) -> DepthOutput:
        ts, fid, meta_err = self._validate_metadata(timestamp, frame_id)
        if meta_err is not None:
            return DepthOutput(None, ts, fid, expected_shape, backend, is_metric=False, is_valid=False, invalid_reason=meta_err)

        if depth_map is None:
            return DepthOutput(None, ts, fid, expected_shape, backend, is_metric=False, is_valid=False, invalid_reason="missing_depth_map")

        if not isinstance(depth_map, np.ndarray) or depth_map.size == 0 or depth_map.ndim != 2:
            return DepthOutput(None, ts, fid, expected_shape, backend, is_metric=False, is_valid=False, invalid_reason="invalid_depth_shape")

        if not np.all(np.isfinite(depth_map)):
            return DepthOutput(None, ts, fid, depth_map.shape[:2], backend, is_metric=False, is_valid=False, invalid_reason="non_finite_depth")

        shape = (int(depth_map.shape[0]), int(depth_map.shape[1]))
        if expected_shape is not None and shape != expected_shape:
            return DepthOutput(None, ts, fid, shape, backend, is_metric=False, is_valid=False, invalid_reason=f"shape_mismatch:{shape}!={expected_shape}")

        return DepthOutput(
            depth_map=depth_map.astype(np.float32, copy=False),
            timestamp=ts,
            frame_id=fid,
            image_shape=shape,
            backend=backend,
            is_metric=False,
            is_valid=True,
        )

    def adapt_gabor(
        self,
        gabor_result: Optional[Dict[str, Any]],
        timestamp: Optional[float] = None,
        frame_id: Optional[str] = None,
        expected_shape: Optional[Tuple[int, int]] = None,
    ) -> GaborPerceptionOutput:
        ts, fid, meta_err = self._validate_metadata(timestamp, frame_id)
        if meta_err is not None:
            return GaborPerceptionOutput(None, None, None, None, None, ts, fid, expected_shape, is_valid=False, invalid_reason=meta_err)

        if gabor_result is None or not isinstance(gabor_result, dict):
            return GaborPerceptionOutput(None, None, None, None, None, ts, fid, expected_shape, is_valid=False, invalid_reason="missing_gabor_result")

        conf_map = gabor_result.get("conf_map")
        if not isinstance(conf_map, np.ndarray) or conf_map.size == 0 or conf_map.ndim != 2:
            return GaborPerceptionOutput(None, None, None, None, None, ts, fid, expected_shape, is_valid=False, invalid_reason="invalid_conf_map")
        if not np.all(np.isfinite(conf_map)):
            return GaborPerceptionOutput(None, None, None, None, None, ts, fid, conf_map.shape[:2], is_valid=False, invalid_reason="non_finite_conf_map")

        shape = (int(conf_map.shape[0]), int(conf_map.shape[1]))
        if expected_shape is not None and shape != expected_shape:
            return GaborPerceptionOutput(None, None, None, None, None, ts, fid, shape, is_valid=False, invalid_reason=f"shape_mismatch:{shape}!={expected_shape}")

        global_conf = gabor_result.get("global_conf")
        info = gabor_result.get("informativeness")
        tier = gabor_result.get("tier")
        regional = (
            float(gabor_result["left_conf"]),
            float(gabor_result["center_conf"]),
            float(gabor_result["right_conf"]),
        ) if all(k in gabor_result for k in ("left_conf", "center_conf", "right_conf")) else None

        return GaborPerceptionOutput(
            global_confidence=float(global_conf) if global_conf is not None else None,
            informativeness=float(info) if info is not None else None,
            tier=str(tier) if tier is not None else None,
            regional_scores=regional,
            confidence_map=conf_map,
            timestamp=ts,
            frame_id=fid,
            image_shape=shape,
            is_valid=True,
        )

    def adapt_detections(
        self,
        raw_detections: Optional[Sequence[Dict[str, Any]]],
        timestamp: Optional[float] = None,
        frame_id: Optional[str] = None,
        image_shape: Optional[Tuple[int, int]] = None,
    ) -> ObstacleDetectionOutput:
        ts, fid, meta_err = self._validate_metadata(timestamp, frame_id)
        if meta_err is not None:
            return ObstacleDetectionOutput([], ts, fid, image_shape, is_valid=False, invalid_reason=meta_err)

        if raw_detections is None:
            return ObstacleDetectionOutput([], ts, fid, image_shape, is_valid=False, invalid_reason="missing_detections")

        det_ts = ts if ts is not None else 0.0
        det_fid = fid if fid is not None else "unknown"
        converted: List[Detection] = []
        for item in raw_detections:
            box = item.get("box")
            if box is None or len(box) != 4:
                return ObstacleDetectionOutput([], ts, fid, image_shape, is_valid=False, invalid_reason="invalid_bounding_box")
            converted.append(
                Detection(
                    timestamp=det_ts,
                    class_name=str(item["label"]),
                    confidence=float(item["conf"]),
                    bounding_box=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    frame_id=det_fid,
                    position=None,
                    victim_probability=None,  # Generic YOLO detection is not a confirmed victim
                )
            )

        return ObstacleDetectionOutput(
            detections=converted,
            timestamp=ts,
            frame_id=fid,
            image_shape=image_shape,
            is_valid=True,
        )
