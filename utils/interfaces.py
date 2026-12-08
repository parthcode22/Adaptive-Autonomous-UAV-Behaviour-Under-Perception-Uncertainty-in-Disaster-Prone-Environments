"""
interfaces.py — Common Data Interfaces for SURE-UAV (Phase 2)
=============================================================
Defines typed, validated dataclasses shared across perception, fusion,
synchronization, mapping, and flight-safety modules.

All timestamps are in seconds (float, monotonic or UNIX epoch).
All spatial units are metres (m) and angular units are radians (rad).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional, Tuple

import numpy as np


class SensorType(Enum):
    """Supported sensor modalities in SURE-UAV."""
    CAMERA = "camera"
    SWIR_CAMERA = "swir_camera"
    DEPTH_CAMERA = "depth_camera"
    LIDAR = "lidar"
    IMU = "imu"
    ODOMETRY = "odometry"
    GPS = "gps"
    UWB_RADAR = "uwb_radar"
    OTHER = "other"


class HealthStatus(Enum):
    """Operational health status of a sensor stream."""
    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    STALE = "STALE"
    MISSING = "MISSING"


def _validate_finite_timestamp(ts: float, name: str = "timestamp") -> None:
    if not isinstance(ts, (int, float)) or not math.isfinite(ts) or ts < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {ts!r}")


def _validate_non_empty_str(val: str, name: str) -> None:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{name} must be a non-empty string, got {val!r}")


@dataclass
class SensorData:
    """
    Generic container for a timestamped sensor observation.

    Attributes
    ----------
    timestamp : float
        Capture timestamp in seconds (>= 0, finite).
    frame_id : str
        Coordinate frame in which the measurement is expressed.
    sensor_type : SensorType | str
        Modality of the sensor (e.g. SensorType.CAMERA, SensorType.LIDAR).
    data : Any
        Payload (e.g. np.ndarray image/pointcloud, dict of IMU readings).
    sequence_id : int, optional
        Monotonically increasing sequence number if provided by driver.
    """
    timestamp: float
    frame_id: str
    sensor_type: SensorType | str
    data: Any
    sequence_id: Optional[int] = None

    def __post_init__(self) -> None:
        _validate_finite_timestamp(self.timestamp, "timestamp")
        _validate_non_empty_str(self.frame_id, "frame_id")
        if isinstance(self.sensor_type, str):
            _validate_non_empty_str(self.sensor_type, "sensor_type")
        elif not isinstance(self.sensor_type, SensorType):
            raise TypeError(f"sensor_type must be SensorType or str, got {type(self.sensor_type)}")
        if self.sequence_id is not None and (not isinstance(self.sequence_id, int) or self.sequence_id < 0):
            raise ValueError(f"sequence_id must be a non-negative int or None, got {self.sequence_id!r}")


@dataclass
class UAVPose:
    """
    6-DoF UAV pose and twist in a reference frame (typically 'world' ENU).

    Orientation convention:
        Quaternion (qx, qy, qz, qw) using Hamilton convention (scalar-last),
        representing rotation from body frame (FLU: +X forward, +Y left, +Z up)
        to reference frame (world ENU: +X east, +Y north, +Z up).
        Intrinsic ZYX (yaw-pitch-roll) Euler angles are used when converting
        to/from Euler representation.

    Attributes
    ----------
    timestamp : float
        Capture timestamp in seconds.
    position : Tuple[float, float, float]
        (x, y, z) in metres.
    orientation : Tuple[float, float, float, float]
        Unit quaternion (qx, qy, qz, qw).
    linear_velocity : Tuple[float, float, float]
        (vx, vy, vz) in m/s.
    angular_velocity : Tuple[float, float, float]
        (wx, wy, wz) in rad/s.
    frame_id : str
        Reference frame ID (default 'world').
    """
    timestamp: float
    position: Tuple[float, float, float]
    orientation: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    linear_velocity: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    angular_velocity: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    frame_id: str = "world"

    def __post_init__(self) -> None:
        _validate_finite_timestamp(self.timestamp, "timestamp")
        _validate_non_empty_str(self.frame_id, "frame_id")
        if len(self.position) != 3 or not all(math.isfinite(v) for v in self.position):
            raise ValueError(f"position must be 3 finite floats, got {self.position!r}")
        if len(self.orientation) != 4 or not all(math.isfinite(v) for v in self.orientation):
            raise ValueError(f"orientation must be 4 finite floats (qx, qy, qz, qw), got {self.orientation!r}")
        norm = math.sqrt(sum(q * q for q in self.orientation))
        if norm < 1e-8:
            raise ValueError("orientation quaternion must have non-zero norm")
        self.orientation = tuple(q / norm for q in self.orientation)  # type: ignore[assignment]
        if len(self.linear_velocity) != 3 or not all(math.isfinite(v) for v in self.linear_velocity):
            raise ValueError(f"linear_velocity must be 3 finite floats, got {self.linear_velocity!r}")
        if len(self.angular_velocity) != 3 or not all(math.isfinite(v) for v in self.angular_velocity):
            raise ValueError(f"angular_velocity must be 3 finite floats, got {self.angular_velocity!r}")


@dataclass
class Detection:
    """
    Object / obstacle detection in image or 3D space.

    Note: Generic YOLO 'person' detections must NOT be treated as confirmed
    victim detections; victim_probability is optional and populated only by
    dedicated victim-confirmation logic (e.g. UWB radar).

    Attributes
    ----------
    timestamp : float
        Capture timestamp in seconds.
    class_name : str
        Detected class label (e.g. 'person', 'obstacle').
    confidence : float
        Detector confidence in [0.0, 1.0].
    bounding_box : Tuple[float, float, float, float]
        (x1, y1, x2, y2) pixel coordinates.
    frame_id : str
        Coordinate frame of the detection.
    position : Tuple[float, float, float], optional
        3D position (x, y, z) in metres if depth/projection is available.
    victim_probability : float, optional
        Probability in [0.0, 1.0] from dedicated victim confirmation.
    """
    timestamp: float
    class_name: str
    confidence: float
    bounding_box: Tuple[float, float, float, float]
    frame_id: str
    position: Optional[Tuple[float, float, float]] = None
    victim_probability: Optional[float] = None

    def __post_init__(self) -> None:
        _validate_finite_timestamp(self.timestamp, "timestamp")
        _validate_non_empty_str(self.class_name, "class_name")
        _validate_non_empty_str(self.frame_id, "frame_id")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"confidence must be in [0.0, 1.0], got {self.confidence!r}")
        if len(self.bounding_box) != 4 or not all(math.isfinite(v) for v in self.bounding_box):
            raise ValueError(f"bounding_box must be 4 finite numbers, got {self.bounding_box!r}")
        if self.position is not None:
            if len(self.position) != 3 or not all(math.isfinite(v) for v in self.position):
                raise ValueError(f"position must be 3 finite floats, got {self.position!r}")
        if self.victim_probability is not None and not (0.0 <= self.victim_probability <= 1.0):
            raise ValueError(f"victim_probability must be in [0.0, 1.0], got {self.victim_probability!r}")


@dataclass
class GridMap:
    """
    2D occupancy grid map interface, extensible for future semantic layers
    (victim, danger, uncertainty, coverage).

    Attributes
    ----------
    timestamp : float
        Timestamp of the latest map update in seconds.
    resolution : float
        Metres per grid cell (> 0).
    origin_x : float
        World X coordinate of cell (0, 0) in metres.
    origin_y : float
        World Y coordinate of cell (0, 0) in metres.
    frame_id : str
        Reference frame ID (typically 'world').
    occupancy_data : np.ndarray
        2D array (H, W) of occupancy values (e.g. -1 unknown, 0 free, 100 occupied,
        or probabilities in [0, 1]).
    layers : Dict[str, np.ndarray]
        Optional extra layers (e.g. 'victim', 'danger', 'uncertainty', 'coverage').
    """
    timestamp: float
    resolution: float
    origin_x: float
    origin_y: float
    frame_id: str
    occupancy_data: np.ndarray
    layers: Dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_finite_timestamp(self.timestamp, "timestamp")
        _validate_non_empty_str(self.frame_id, "frame_id")
        if not math.isfinite(self.resolution) or self.resolution <= 0.0:
            raise ValueError(f"resolution must be > 0, got {self.resolution!r}")
        if not (math.isfinite(self.origin_x) and math.isfinite(self.origin_y)):
            raise ValueError("origin_x and origin_y must be finite")
        if not isinstance(self.occupancy_data, np.ndarray) or self.occupancy_data.ndim != 2:
            raise ValueError("occupancy_data must be a 2D numpy.ndarray")
        for layer_name, layer_arr in self.layers.items():
            if not isinstance(layer_arr, np.ndarray) or layer_arr.shape != self.occupancy_data.shape:
                raise ValueError(
                    f"Layer '{layer_name}' shape {getattr(layer_arr, 'shape', None)} "
                    f"must match occupancy_data shape {self.occupancy_data.shape}"
                )


@dataclass
class SensorHealth:
    """
    Health, frequency, and latency telemetry for a single sensor stream.

    Attributes
    ----------
    sensor_type : SensorType | str
        Sensor identifier.
    last_update_timestamp : Optional[float]
        Capture timestamp of the most recent measurement (None if never seen).
    expected_frequency : float
        Expected update rate in Hz (> 0).
    measured_frequency : float
        Measured update rate in Hz (>= 0).
    latency : float
        Latest observed measurement latency in seconds (>= 0).
    is_stale : bool
        True if the sensor has exceeded its staleness timeout.
    reliability : float
        Normalized reliability score in [0.0, 1.0].
    status : HealthStatus
        Discrete health classification.
    """
    sensor_type: SensorType | str
    last_update_timestamp: Optional[float]
    expected_frequency: float
    measured_frequency: float
    latency: float
    is_stale: bool
    reliability: float
    status: HealthStatus

    def __post_init__(self) -> None:
        if self.last_update_timestamp is not None:
            _validate_finite_timestamp(self.last_update_timestamp, "last_update_timestamp")
        if not math.isfinite(self.expected_frequency) or self.expected_frequency <= 0.0:
            raise ValueError(f"expected_frequency must be > 0, got {self.expected_frequency!r}")
        if not math.isfinite(self.measured_frequency) or self.measured_frequency < 0.0:
            raise ValueError(f"measured_frequency must be >= 0, got {self.measured_frequency!r}")
        if not math.isfinite(self.latency) or self.latency < 0.0:
            raise ValueError(f"latency must be >= 0, got {self.latency!r}")
        if not (0.0 <= self.reliability <= 1.0):
            raise ValueError(f"reliability must be in [0.0, 1.0], got {self.reliability!r}")
        if not isinstance(self.status, HealthStatus):
            raise TypeError(f"status must be HealthStatus, got {type(self.status)}")
