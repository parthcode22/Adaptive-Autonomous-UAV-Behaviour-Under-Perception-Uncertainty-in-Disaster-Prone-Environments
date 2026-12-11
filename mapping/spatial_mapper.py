"""
spatial_mapper.py — SURE-UAV Spatial Mapper (Phase 5B.2)
=========================================================
Converts metric LiDAR point clouds, UAVPose, GaborPerceptionOutput,
ObstacleDetectionOutput, and relative DepthOutput into a planner-compatible
utils.interfaces.GridMap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from perception.consolidated import (
    DepthOutput,
    GaborPerceptionOutput,
    ObstacleDetectionOutput,
)
from planner.global_planner.grid_utils import bresenham_line, in_bounds, world_to_grid
from utils.interfaces import GridMap, UAVPose
from utils.transforms import (
    SensorExtrinsics,
    pose_to_transform,
    sensor_to_world_transform,
    transform_points,
)


@dataclass
class SpatialMapperConfig:
    """Configuration for SpatialMapper."""
    width: int = 100
    height: int = 100
    resolution: float = 0.5
    origin_x: float = -25.0
    origin_y: float = -25.0
    frame_id: str = "world"
    stale_threshold_sec: float = 2.0
    min_lidar_z_rel: float = -1.5
    max_lidar_z_rel: float = 1.5
    free_step: float = 0.15
    occupied_step: float = 0.35


class SpatialMapper:
    """
    Maintains a 2D world-frame GridMap with occupancy, victim, danger,
    uncertainty, and coverage layers.
    """

    def __init__(self, config: Optional[SpatialMapperConfig] = None) -> None:
        self.config = config or SpatialMapperConfig()
        h, w = self.config.height, self.config.width
        if h <= 0 or w <= 0:
            raise ValueError("Map width and height must be > 0")
        if self.config.resolution <= 0.0:
            raise ValueError("Map resolution must be > 0")

        self.occupancy_data = np.full((h, w), -1.0, dtype=np.float32)
        self.victim = np.zeros((h, w), dtype=np.float32)
        self.danger = np.zeros((h, w), dtype=np.float32)
        self.uncertainty = np.ones((h, w), dtype=np.float32)
        self.coverage = np.zeros((h, w), dtype=np.float32)
        self.latest_timestamp: float = 0.0

    def _is_stale(self, ts: float, current_time: Optional[float]) -> bool:
        if current_time is None:
            return False
        return (current_time - ts) > self.config.stale_threshold_sec

    def _validate_pose(self, pose: UAVPose) -> None:
        if pose.frame_id != self.config.frame_id:
            raise ValueError(f"UAVPose frame_id {pose.frame_id!r} != map frame_id {self.config.frame_id!r}")

    def update_lidar(
        self,
        points_sensor: np.ndarray,
        pose: UAVPose,
        extrinsics: SensorExtrinsics,
        timestamp: float,
        current_time: Optional[float] = None,
    ) -> bool:
        """
        Transform LiDAR points from sensor frame to world ENU and raycast
        into occupancy_data and coverage. Returns True if applied.
        """
        if not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp) or timestamp < 0.0:
            return False
        if self._is_stale(timestamp, current_time):
            return False
        self._validate_pose(pose)

        if not isinstance(points_sensor, np.ndarray) or points_sensor.size == 0:
            return False
        if points_sensor.ndim != 2 or points_sensor.shape[1] != 3:
            return False
        if not np.all(np.isfinite(points_sensor)):
            return False

        T_wb = pose_to_transform(pose)
        T_bs = extrinsics.to_matrix()
        T_ws = sensor_to_world_transform(T_wb, T_bs)

        sensor_origin_world = T_ws[:3, 3]
        pts_world = transform_points(T_ws, points_sensor)

        # Altitude filter relative to UAV body z
        uav_z = pose.position[2]
        z_mask = (
            (pts_world[:, 2] >= uav_z + self.config.min_lidar_z_rel)
            & (pts_world[:, 2] <= uav_z + self.config.max_lidar_z_rel)
        )
        pts_world = pts_world[z_mask]
        if pts_world.shape[0] == 0:
            return False

        origin_xy = (self.config.origin_x, self.config.origin_y)
        shape = self.occupancy_data.shape
        start_cell = world_to_grid((float(sensor_origin_world[0]), float(sensor_origin_world[1])), self.config.resolution, origin_xy)

        for pt in pts_world:
            end_cell = world_to_grid((float(pt[0]), float(pt[1])), self.config.resolution, origin_xy)
            ray = bresenham_line(start_cell, end_cell)
            for cell in ray[:-1]:
                if in_bounds(cell, shape):
                    r, c = cell
                    cur = float(self.occupancy_data[r, c])
                    if cur < 0.0:
                        self.occupancy_data[r, c] = 0.0
                    else:
                        self.occupancy_data[r, c] = max(0.0, cur - self.config.free_step)
                    self.coverage[r, c] = 1.0

            if in_bounds(end_cell, shape):
                r, c = end_cell
                cur = float(self.occupancy_data[r, c])
                if cur < 0.0:
                    self.occupancy_data[r, c] = min(1.0, 0.5 + self.config.occupied_step)
                else:
                    self.occupancy_data[r, c] = min(1.0, cur + self.config.occupied_step)
                self.coverage[r, c] = 1.0

        self.latest_timestamp = max(self.latest_timestamp, float(timestamp))
        return True

    def update_gabor(
        self,
        gabor_out: Optional[GaborPerceptionOutput],
        current_time: Optional[float] = None,
    ) -> bool:
        """Update uncertainty layer from valid GaborPerceptionOutput."""
        if gabor_out is None or not gabor_out.is_valid:
            return False
        if gabor_out.timestamp is not None and self._is_stale(gabor_out.timestamp, current_time):
            return False
        if gabor_out.global_confidence is None or not math.isfinite(gabor_out.global_confidence):
            return False

        unc_val = float(np.clip(1.0 - gabor_out.global_confidence, 0.0, 1.0))
        observed = self.coverage > 0.0
        if np.any(observed):
            self.uncertainty[observed] = 0.5 * self.uncertainty[observed] + 0.5 * unc_val
        if gabor_out.timestamp is not None:
            self.latest_timestamp = max(self.latest_timestamp, float(gabor_out.timestamp))
        return True

    def update_detections(
        self,
        det_out: Optional[ObstacleDetectionOutput],
        current_time: Optional[float] = None,
    ) -> bool:
        """
        Update danger/victim layers from ObstacleDetectionOutput.
        Generic YOLO 'person' detections (victim_probability=None) NEVER
        populate the victim layer.
        """
        if det_out is None or not det_out.is_valid:
            return False
        if det_out.timestamp is not None and self._is_stale(det_out.timestamp, current_time):
            return False

        origin_xy = (self.config.origin_x, self.config.origin_y)
        shape = self.occupancy_data.shape
        for det in det_out.detections:
            if det.position is None:
                continue
            if det.frame_id != self.config.frame_id:
                raise ValueError(f"Detection frame_id {det.frame_id!r} != map frame_id {self.config.frame_id!r}")
            cell = world_to_grid((det.position[0], det.position[1]), self.config.resolution, origin_xy)
            if not in_bounds(cell, shape):
                continue
            r, c = cell
            self.danger[r, c] = float(np.clip(max(self.danger[r, c], det.confidence), 0.0, 1.0))
            if det.victim_probability is not None:
                self.victim[r, c] = float(np.clip(max(self.victim[r, c], det.victim_probability), 0.0, 1.0))

        if det_out.timestamp is not None:
            self.latest_timestamp = max(self.latest_timestamp, float(det_out.timestamp))
        return True

    def accept_relative_depth(self, depth_out: Optional[DepthOutput]) -> bool:
        """
        Validate relative DepthOutput without converting to metric distance.
        Does not modify metric occupancy_data.
        """
        if depth_out is None or not depth_out.is_valid or depth_out.is_metric:
            return False
        return True

    def get_grid_map(self) -> GridMap:
        """Return current spatial state as utils.interfaces.GridMap."""
        return GridMap(
            timestamp=self.latest_timestamp,
            resolution=self.config.resolution,
            origin_x=self.config.origin_x,
            origin_y=self.config.origin_y,
            frame_id=self.config.frame_id,
            occupancy_data=self.occupancy_data.copy(),
            layers={
                "victim": self.victim.copy(),
                "danger": self.danger.copy(),
                "uncertainty": self.uncertainty.copy(),
                "coverage": self.coverage.copy(),
            },
        )
