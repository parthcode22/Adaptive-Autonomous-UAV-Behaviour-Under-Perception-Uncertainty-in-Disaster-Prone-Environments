"""
phase4_adapter.py — Phase 4B Sensor Fusion Integration Adapter
=============================================================
Connects Phase 2 interfaces (UAVPose, SensorHealthMonitor) and Phase 3B
consolidated perception outputs (GaborPerceptionOutput, DepthOutput,
ObstacleDetectionOutput) to the existing FusionPipeline without modifying
the 14-D UPS or core fusion mathematics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from perception.consolidated import (
    DepthOutput,
    GaborPerceptionOutput,
    ObstacleDetectionOutput,
)
from utils.health_monitor import SensorHealthMonitor
from utils.interfaces import HealthStatus, UAVPose

from .fusion_engine import GaborPipelineOutput, LidarPipelineOutput, OdometryInput
from .fusion_pipeline import FusionPipeline
from .ups_vector import UnifiedPerceptualState


@dataclass
class Phase4UpdateResult:
    """Result of one Phase 4B-adapted fusion cycle."""
    ups: UnifiedPerceptualState
    depth_output: Optional[DepthOutput] = None
    obstacle_detections: Optional[ObstacleDetectionOutput] = None


class FusionInputAdapter:
    """
    Adapts and health-gates Phase 2 / Phase 3B inputs for FusionPipeline.
    """

    def __init__(
        self,
        health_monitor: Optional[SensorHealthMonitor] = None,
        pipeline: Optional[FusionPipeline] = None,
    ) -> None:
        self.health_monitor = health_monitor
        self.pipeline = pipeline or FusionPipeline()

    def _is_sensor_available(self, sensor_key: str, current_time: Optional[float]) -> bool:
        if self.health_monitor is None or current_time is None:
            return True
        health = self.health_monitor.get_health(sensor_key, current_time)
        if health.is_stale or health.status in (HealthStatus.STALE, HealthStatus.MISSING):
            return False
        if health.reliability <= 0.0:
            return False
        return True

    def adapt_gabor(
        self,
        gabor_out: Optional[GaborPerceptionOutput],
        current_time: Optional[float] = None,
        sensor_key: str = "swir_camera",
    ) -> Optional[GaborPipelineOutput]:
        if gabor_out is None or not gabor_out.is_valid:
            return None
        if not self._is_sensor_available(sensor_key, current_time):
            return None
        if gabor_out.global_confidence is None or gabor_out.informativeness is None:
            return None
        if not (math.isfinite(gabor_out.global_confidence) and math.isfinite(gabor_out.informativeness)):
            return None

        left, center, right = gabor_out.regional_scores or (0.5, 0.5, 0.5)
        if not all(math.isfinite(v) for v in (left, center, right)):
            return None

        return GaborPipelineOutput(
            global_confidence=gabor_out.global_confidence,
            informativeness=gabor_out.informativeness,
            tier=gabor_out.tier or "DANGER",
            regional_left=left,
            regional_center=center,
            regional_right=right,
        )

    def adapt_odometry(
        self,
        pose: Optional[UAVPose],
        current_time: Optional[float] = None,
        sensor_key: str = "odometry",
    ) -> Optional[OdometryInput]:
        if pose is None:
            return None
        if not self._is_sensor_available(sensor_key, current_time):
            return None
        vals = (*pose.position, *pose.linear_velocity, pose.angular_velocity[2])
        if not all(math.isfinite(v) for v in vals):
            return None
        return OdometryInput(
            vx=float(pose.linear_velocity[0]),
            vy=float(pose.linear_velocity[1]),
            vz=float(pose.linear_velocity[2]),
            yaw_rate=float(pose.angular_velocity[2]),
            x=float(pose.position[0]),
            y=float(pose.position[1]),
            z=float(pose.position[2]),
        )

    def gate_lidar(
        self,
        lidar: Optional[LidarPipelineOutput],
        current_time: Optional[float] = None,
        sensor_key: str = "lidar",
    ) -> Optional[LidarPipelineOutput]:
        if lidar is None:
            return None
        if not self._is_sensor_available(sensor_key, current_time):
            return None
        vals = (
            lidar.p_surface,
            lidar.p_smoke,
            lidar.p_unknown,
            lidar.spatial_consistency,
            lidar.valid_echo_fraction,
            lidar.beta_estimate,
            lidar.obstacle_proximity,
        )
        if not all(math.isfinite(v) for v in vals):
            return None
        return lidar

    def update_pipeline(
        self,
        gabor_out: Optional[GaborPerceptionOutput] = None,
        lidar: Optional[LidarPipelineOutput] = None,
        pose: Optional[UAVPose] = None,
        depth_out: Optional[DepthOutput] = None,
        detections_out: Optional[ObstacleDetectionOutput] = None,
        radar_flag: int = 0,
        timestamp: Optional[float] = None,
    ) -> Phase4UpdateResult:
        """
        Adapt and health-gate inputs, then run FusionPipeline.update().
        DepthOutput (relative depth) and ObstacleDetectionOutput are preserved
        for downstream mapping without being fed into metric LiDAR fusion.
        """
        gabor_in = self.adapt_gabor(gabor_out, current_time=timestamp)
        lidar_in = self.gate_lidar(lidar, current_time=timestamp)
        odom_in = self.adapt_odometry(pose, current_time=timestamp)

        ups = self.pipeline.update(
            gabor=gabor_in,
            lidar=lidar_in,
            odometry=odom_in,
            radar_flag=radar_flag,
            timestamp=timestamp,
        )
        return Phase4UpdateResult(
            ups=ups,
            depth_output=depth_out,
            obstacle_detections=detections_out,
        )
