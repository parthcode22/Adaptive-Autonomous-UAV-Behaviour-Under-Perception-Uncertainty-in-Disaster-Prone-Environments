"""
sync.py — Timestamp-Based Sensor Synchronization (Phase 2)
==========================================================
Provides bounded, capture-timestamp-ordered buffers for asynchronous
multi-rate sensors, nearest-timestamp matching, stale-data rejection,
and SLERP + linear interpolation of UAVPose.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .interfaces import SensorData, UAVPose


def slerp_quaternion(
    q0: Tuple[float, float, float, float],
    q1: Tuple[float, float, float, float],
    alpha: float,
) -> Tuple[float, float, float, float]:
    """Spherical linear interpolation between unit quaternions (qx, qy, qz, qw)."""
    a = np.asarray(q0, dtype=np.float64)
    b = np.asarray(q1, dtype=np.float64)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    dot = min(max(dot, -1.0), 1.0)

    if dot > 0.9995:
        res = a + alpha * (b - a)
        res /= np.linalg.norm(res)
        return (float(res[0]), float(res[1]), float(res[2]), float(res[3]))

    theta_0 = math.acos(dot)
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * alpha
    sin_theta = math.sin(theta)

    s0 = math.cos(theta) - dot * sin_theta / sin_theta_0
    s1 = sin_theta / sin_theta_0
    res = s0 * a + s1 * b
    res /= np.linalg.norm(res)
    return (float(res[0]), float(res[1]), float(res[2]), float(res[3]))


@dataclass
class SyncMatchResult:
    """Result of synchronizing a sensor measurement with UAVPose."""
    sensor_data: Optional[SensorData]
    pose: Optional[UAVPose]
    time_error: Optional[float]
    is_stale: bool
    is_missing: bool
    reason: str = ""


class BoundedTimestampBuffer:
    """
    Bounded buffer ordered by capture timestamp.
    Supports out-of-order insertion and evicts the oldest entry when full.
    """

    def __init__(self, max_size: int = 200) -> None:
        if max_size <= 0:
            raise ValueError(f"max_size must be > 0, got {max_size}")
        self.max_size = max_size
        self._timestamps: List[float] = []
        self._items: List[object] = []

    def __len__(self) -> int:
        return len(self._items)

    def add(self, timestamp: float, item: object) -> None:
        idx = bisect.bisect_right(self._timestamps, timestamp)
        self._timestamps.insert(idx, timestamp)
        self._items.insert(idx, item)
        if len(self._items) > self.max_size:
            self._timestamps.pop(0)
            self._items.pop(0)

    def get_nearest(self, target_ts: float, tolerance: float) -> Tuple[Optional[object], Optional[float]]:
        """Return (item, abs_dt) nearest to target_ts within tolerance, or (None, min_dt)."""
        if not self._timestamps:
            return None, None
        idx = bisect.bisect_left(self._timestamps, target_ts)
        candidates: List[int] = []
        if idx < len(self._timestamps):
            candidates.append(idx)
        if idx > 0:
            candidates.append(idx - 1)
        best_idx = min(candidates, key=lambda i: abs(self._timestamps[i] - target_ts))
        dt = abs(self._timestamps[best_idx] - target_ts)
        if dt <= tolerance:
            return self._items[best_idx], dt
        return None, dt

    def get_bracketing(self, target_ts: float) -> Tuple[Optional[object], Optional[object]]:
        """Return (before_item, after_item) bracketing target_ts."""
        if not self._timestamps:
            return None, None
        idx = bisect.bisect_left(self._timestamps, target_ts)
        if idx == 0:
            if self._timestamps[0] == target_ts:
                return self._items[0], self._items[0]
            return None, self._items[0]
        if idx == len(self._timestamps):
            return self._items[-1], None
        return self._items[idx - 1], self._items[idx]

    def latest(self) -> Optional[object]:
        return self._items[-1] if self._items else None


class SensorSynchronizer:
    """
    Synchronizes asynchronous multi-rate sensor streams with UAVPose
    using capture timestamps (never arrival time).
    """

    def __init__(
        self,
        pose_buffer_size: int = 500,
        sensor_buffer_size: int = 100,
        sync_tolerance: float = 0.15,
        max_pose_gap: float = 0.50,
        stale_threshold: float = 2.0,
    ) -> None:
        if sync_tolerance <= 0.0 or max_pose_gap <= 0.0 or stale_threshold <= 0.0:
            raise ValueError("sync_tolerance, max_pose_gap, and stale_threshold must be > 0")
        self.sync_tolerance = sync_tolerance
        self.max_pose_gap = max_pose_gap
        self.stale_threshold = stale_threshold
        self._pose_buffer = BoundedTimestampBuffer(max_size=pose_buffer_size)
        self._sensor_buffers: Dict[str, BoundedTimestampBuffer] = {}
        self._sensor_buffer_size = sensor_buffer_size

    def add_pose(self, pose: UAVPose) -> None:
        self._pose_buffer.add(pose.timestamp, pose)

    def add_sensor_data(self, msg: SensorData) -> None:
        key = msg.sensor_type.value if hasattr(msg.sensor_type, "value") else str(msg.sensor_type)
        if key not in self._sensor_buffers:
            self._sensor_buffers[key] = BoundedTimestampBuffer(max_size=self._sensor_buffer_size)
        self._sensor_buffers[key].add(msg.timestamp, msg)

    def interpolate_pose(self, target_ts: float) -> Optional[UAVPose]:
        """Interpolate UAVPose at target_ts using linear + SLERP."""
        before, after = self._pose_buffer.get_bracketing(target_ts)
        if before is None or after is None:
            # Fallback to nearest if within sync_tolerance
            nearest, _ = self._pose_buffer.get_nearest(target_ts, self.sync_tolerance)
            return nearest  # type: ignore[return-value]

        p0: UAVPose = before  # type: ignore[assignment]
        p1: UAVPose = after   # type: ignore[assignment]
        dt = p1.timestamp - p0.timestamp
        if dt > self.max_pose_gap:
            return None
        if dt <= 1e-9:
            return p0

        alpha = (target_ts - p0.timestamp) / dt
        pos = tuple(p0.position[i] + alpha * (p1.position[i] - p0.position[i]) for i in range(3))
        lin_vel = tuple(p0.linear_velocity[i] + alpha * (p1.linear_velocity[i] - p0.linear_velocity[i]) for i in range(3))
        ang_vel = tuple(p0.angular_velocity[i] + alpha * (p1.angular_velocity[i] - p0.angular_velocity[i]) for i in range(3))
        ori = slerp_quaternion(p0.orientation, p1.orientation, alpha)

        return UAVPose(
            timestamp=target_ts,
            position=pos,  # type: ignore[arg-type]
            orientation=ori,
            linear_velocity=lin_vel,  # type: ignore[arg-type]
            angular_velocity=ang_vel,  # type: ignore[arg-type]
            frame_id=p0.frame_id,
        )

    def get_synchronized(
        self,
        sensor_key: str,
        target_ts: float,
        current_time: Optional[float] = None,
    ) -> SyncMatchResult:
        """
        Retrieve a sensor measurement near target_ts and its interpolated UAVPose.
        Rejects stale measurements when current_time - msg.timestamp > stale_threshold.
        """
        buf = self._sensor_buffers.get(sensor_key)
        if buf is None or len(buf) == 0:
            return SyncMatchResult(None, None, None, is_stale=False, is_missing=True, reason="no_sensor_data")

        msg, dt = buf.get_nearest(target_ts, self.sync_tolerance)
        if msg is None:
            return SyncMatchResult(None, None, dt, is_stale=False, is_missing=True, reason="outside_tolerance")

        sensor_msg: SensorData = msg  # type: ignore[assignment]
        if current_time is not None and (current_time - sensor_msg.timestamp) > self.stale_threshold:
            return SyncMatchResult(sensor_msg, None, dt, is_stale=True, is_missing=False, reason="stale_measurement")

        pose = self.interpolate_pose(sensor_msg.timestamp)
        if pose is None:
            return SyncMatchResult(sensor_msg, None, dt, is_stale=False, is_missing=True, reason="missing_pose")

        return SyncMatchResult(sensor_msg, pose, dt, is_stale=False, is_missing=False, reason="ok")
