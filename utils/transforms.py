"""
transforms.py — Coordinate Conventions & Homogeneous Transformations (Phase 2)
===============================================================================
Coordinate Frame Conventions (ROS 2 REP-103 / Gazebo / PX4):
    1. World frame ('world'):
       ENU (+X East, +Y North, +Z Up), right-handed, metres, radians.
    2. UAV Body frame ('base_link'):
       FLU (+X Forward, +Y Left, +Z Up), right-handed, metres, radians.
    3. Sensor frame (e.g. 'lidar_link', 'camera_link'):
       Defined by explicit SensorExtrinsics relative to 'base_link'.

Required Composition:
    P_world = T_world_body @ T_body_sensor @ P_sensor

Rotation Conventions:
    - Quaternions are scalar-last (qx, qy, qz, qw), Hamilton convention.
    - Euler angles are (roll, pitch, yaw) in radians using intrinsic ZYX
      (extrinsic XYZ) order: R = Rz(yaw) @ Ry(pitch) @ Rx(roll).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple, Union

import numpy as np

from .interfaces import UAVPose


@dataclass(frozen=True)
class SensorExtrinsics:
    """
    Explicit extrinsic calibration of a sensor relative to the UAV body frame.
    No default mounting offsets are assumed; callers must provide explicit values.
    """
    frame_id: str
    translation: Tuple[float, float, float]
    rotation_euler: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    def to_matrix(self) -> np.ndarray:
        """Return 4x4 homogeneous transform T_body_sensor."""
        R = euler_to_rotation_matrix(*self.rotation_euler)
        return make_transform(self.translation, R)


def validate_transform_matrix(T: np.ndarray, atol: float = 1e-5) -> None:
    """Validate that T is a finite 4x4 SE(3) homogeneous transformation matrix."""
    if not isinstance(T, np.ndarray) or T.shape != (4, 4):
        raise ValueError(f"Transform must be a (4, 4) numpy.ndarray, got {getattr(T, 'shape', type(T))}")
    if not np.all(np.isfinite(T)):
        raise ValueError("Transform matrix contains non-finite values")
    if not np.allclose(T[3, :], np.array([0.0, 0.0, 0.0, 1.0]), atol=atol):
        raise ValueError(f"Bottom row of homogeneous transform must be [0, 0, 0, 1], got {T[3, :]}")
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=atol):
        raise ValueError("Rotation submatrix is not orthonormal")
    if abs(np.linalg.det(R) - 1.0) > atol:
        raise ValueError(f"Rotation submatrix determinant must be +1, got {np.linalg.det(R)}")


def quaternion_to_rotation_matrix(q: Tuple[float, float, float, float] | np.ndarray) -> np.ndarray:
    """Convert unit quaternion (qx, qy, qz, qw) to 3x3 rotation matrix."""
    q_arr = np.asarray(q, dtype=np.float64)
    if q_arr.shape != (4,) or not np.all(np.isfinite(q_arr)):
        raise ValueError(f"Quaternion must have shape (4,) with finite values, got {q_arr.shape}")
    norm = float(np.linalg.norm(q_arr))
    if norm < 1e-8:
        raise ValueError("Quaternion norm must be non-zero")
    qx, qy, qz, qw = q_arr / norm

    return np.array([
        [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw),       2.0 * (qx * qz + qy * qw)],
        [2.0 * (qx * qy + qz * qw),       1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
        [2.0 * (qx * qz - qy * qw),       2.0 * (qy * qz + qx * qw),       1.0 - 2.0 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def rotation_matrix_to_quaternion(R: np.ndarray) -> Tuple[float, float, float, float]:
    """Convert 3x3 rotation matrix to unit quaternion (qx, qy, qz, qw)."""
    R_arr = np.asarray(R, dtype=np.float64)
    if R_arr.shape != (3, 3) or not np.all(np.isfinite(R_arr)):
        raise ValueError(f"Rotation matrix must be (3, 3) finite, got {R_arr.shape}")

    trace = float(np.trace(R_arr))
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        qw = 0.25 * s
        qx = (R_arr[2, 1] - R_arr[1, 2]) / s
        qy = (R_arr[0, 2] - R_arr[2, 0]) / s
        qz = (R_arr[1, 0] - R_arr[0, 1]) / s
    elif R_arr[0, 0] > R_arr[1, 1] and R_arr[0, 0] > R_arr[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R_arr[0, 0] - R_arr[1, 1] - R_arr[2, 2])
        qw = (R_arr[2, 1] - R_arr[1, 2]) / s
        qx = 0.25 * s
        qy = (R_arr[0, 1] + R_arr[1, 0]) / s
        qz = (R_arr[0, 2] + R_arr[2, 0]) / s
    elif R_arr[1, 1] > R_arr[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R_arr[1, 1] - R_arr[0, 0] - R_arr[2, 2])
        qw = (R_arr[0, 2] - R_arr[2, 0]) / s
        qx = (R_arr[0, 1] + R_arr[1, 0]) / s
        qy = 0.25 * s
        qz = (R_arr[1, 2] + R_arr[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R_arr[2, 2] - R_arr[0, 0] - R_arr[1, 1])
        qw = (R_arr[1, 0] - R_arr[0, 1]) / s
        qx = (R_arr[0, 2] + R_arr[2, 0]) / s
        qy = (R_arr[1, 2] + R_arr[2, 1]) / s
        qz = 0.25 * s

    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    return (qx / norm, qy / norm, qz / norm, qw / norm)


def euler_to_rotation_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """
    Convert intrinsic ZYX Euler angles (roll, pitch, yaw) in radians
    to a 3x3 rotation matrix: R = Rz(yaw) @ Ry(pitch) @ Rx(roll).
    """
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,               cp * cr],
    ], dtype=np.float64)


def rotation_matrix_to_euler(R: np.ndarray) -> Tuple[float, float, float]:
    """Convert 3x3 rotation matrix to intrinsic ZYX Euler angles (roll, pitch, yaw) in radians."""
    R_arr = np.asarray(R, dtype=np.float64)
    if R_arr.shape != (3, 3):
        raise ValueError(f"Expected (3, 3) matrix, got {R_arr.shape}")
    sy = math.sqrt(R_arr[0, 0] ** 2 + R_arr[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        roll = math.atan2(R_arr[2, 1], R_arr[2, 2])
        pitch = math.atan2(-R_arr[2, 0], sy)
        yaw = math.atan2(R_arr[1, 0], R_arr[0, 0])
    else:
        roll = math.atan2(-R_arr[1, 2], R_arr[1, 1])
        pitch = math.atan2(-R_arr[2, 0], sy)
        yaw = 0.0
    return (roll, pitch, yaw)


def make_transform(
    translation: Tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
    rotation: Union[np.ndarray, Tuple[float, float, float, float], None] = None,
) -> np.ndarray:
    """Construct a 4x4 homogeneous transformation matrix."""
    t = np.asarray(translation, dtype=np.float64)
    if t.shape != (3,) or not np.all(np.isfinite(t)):
        raise ValueError(f"translation must have shape (3,) with finite values, got {t.shape}")

    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = t
    if rotation is not None:
        rot_arr = np.asarray(rotation, dtype=np.float64)
        if rot_arr.shape == (3, 3):
            T[:3, :3] = rot_arr
        elif rot_arr.shape == (4,):
            T[:3, :3] = quaternion_to_rotation_matrix(rot_arr)
        else:
            raise ValueError(f"rotation must be (3, 3) matrix or (4,) quaternion, got {rot_arr.shape}")
    validate_transform_matrix(T)
    return T


def compose_transforms(T_a_b: np.ndarray, T_b_c: np.ndarray) -> np.ndarray:
    """Compose two 4x4 transforms: T_a_c = T_a_b @ T_b_c."""
    validate_transform_matrix(T_a_b)
    validate_transform_matrix(T_b_c)
    return T_a_b @ T_b_c


def invert_transform(T: np.ndarray) -> np.ndarray:
    """Compute exact SE(3) inverse of a 4x4 homogeneous transform."""
    validate_transform_matrix(T)
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """
    Transform 3D point(s) using a 4x4 homogeneous matrix: P_out = R @ P_in + t.
    Supports shape (3,) or (N, 3).
    """
    validate_transform_matrix(T)
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        if pts.shape != (3,):
            raise ValueError(f"Single point must have shape (3,), got {pts.shape}")
        return (T[:3, :3] @ pts) + T[:3, 3]
    if pts.ndim == 2 and pts.shape[1] == 3:
        return (pts @ T[:3, :3].T) + T[:3, 3]
    raise ValueError(f"Points must have shape (3,) or (N, 3), got {pts.shape}")


def pose_to_transform(pose: UAVPose) -> np.ndarray:
    """Convert a UAVPose to 4x4 homogeneous transform T_world_body."""
    return make_transform(pose.position, pose.orientation)


def sensor_to_world_transform(T_world_body: np.ndarray, T_body_sensor: np.ndarray) -> np.ndarray:
    """Compute T_world_sensor = T_world_body @ T_body_sensor."""
    return compose_transforms(T_world_body, T_body_sensor)
