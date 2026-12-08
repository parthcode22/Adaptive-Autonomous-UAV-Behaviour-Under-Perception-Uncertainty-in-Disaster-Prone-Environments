# Phase 2: Common Data Interfaces, Coordinate Conventions, Synchronization & State Safety

## 1. Overview
Phase 2 establishes the shared data contracts, SE(3) coordinate transformations, capture-timestamp synchronization, sensor health monitoring, and degraded-state flight safety logic for SURE-UAV without modifying the existing 14-D UPS, fusion engine, planners, or Gazebo/PX4 configurations.

## 2. Common Data Interfaces (`utils/interfaces.py`)
- **`SensorData`**: Timestamped (`timestamp`, `frame_id`, `sensor_type`, `data`, optional `sequence_id`) container for camera, SWIR, LiDAR, IMU, odometry, GPS, and UWB radar.
- **`UAVPose`**: 6-DoF pose (`position` in metres, `orientation` unit quaternion `(qx, qy, qz, qw)`, `linear_velocity` in m/s, `angular_velocity` in rad/s, `frame_id`).
- **`Detection`**: Object/obstacle detection (`timestamp`, `class_name`, `confidence`, `bounding_box`, `frame_id`, optional `position`, optional `victim_probability`). Generic YOLO `person` detections leave `victim_probability=None` and are not treated as confirmed victims.
- **`GridMap`**: 2D occupancy grid (`timestamp`, `resolution`, `origin_x`, `origin_y`, `frame_id`, `occupancy_data`) with extensible `layers` dict for future `victim`, `danger`, `uncertainty`, and `coverage` layers.
- **`SensorHealth`**: Per-sensor telemetry (`sensor_type`, `last_update_timestamp`, `expected_frequency`, `measured_frequency`, `latency`, `is_stale`, `reliability`, `status`).

## 3. Coordinate Frames & Transformations (`utils/transforms.py`)
- **World frame (`world`)**: ENU (`+X` East, `+Y` North, `+Z` Up), metres, radians.
- **UAV Body frame (`base_link`)**: FLU (`+X` Forward, `+Y` Left, `+Z` Up), metres, radians.
- **Sensor frame**: Defined by explicit `SensorExtrinsics(frame_id, translation, rotation_euler)` relative to `base_link`.
- **Rotation conventions**: Scalar-last Hamilton quaternion `(qx, qy, qz, qw)`; intrinsic ZYX Euler `(roll, pitch, yaw)` where $R = R_z(\text{yaw}) R_y(\text{pitch}) R_x(\text{roll})$.
- **Composition equation**:
  $$P_{\text{world}} = T_{\text{world\_body}} \times T_{\text{body\_sensor}} \times P_{\text{sensor}}$$

## 4. Timestamp Synchronization (`utils/sync.py`)
- `BoundedTimestampBuffer` maintains capture-timestamp-ordered entries with out-of-order insertion and bounded eviction.
- `SensorSynchronizer` matches sensor measurements within `sync_tolerance`, rejects stale measurements (`current_time - timestamp > stale_threshold`), and interpolates `UAVPose` using linear interpolation for position/velocity and SLERP for orientation.

## 5. Sensor Frequency & Latency Monitoring (`utils/health_monitor.py`)
- `SensorHealthMonitor` tracks sliding-window capture frequency, measurement latency (`arrival - capture`), timestamp gaps, and staleness.
- `GAZEBO_REFERENCE_RATES_HZ` provides configurable reference defaults (SWIR camera `2.07 Hz`, 3D LiDAR `1.18 Hz`, IMU `30.4 Hz`, GPS `3.7 Hz`, Odometry `30.0 Hz`).

## 6. Degraded-State Flight Safety (`utils/safety_state.py`)
```
NORMAL ──(estimator/perception degraded)──▶ DEGRADED
  ▲                                            │
  │ (recovery_confirm_sec)                     ├─(estimators_ok & authority)──▶ HOVER
  │                                            └─(no altitude / no authority)─▶ FAILSAFE_LANDING
RECOVERY ◀──(all_healthy)──────────────────────┘
  │                                            ▲
  └──(degraded)──▶ DEGRADED                    └──(hover_timeout_sec or estimator loss)
```
- Does not implement a low-level flight controller, control motor outputs, or override PX4 authority.
- Does not assume IMU alone can hold position or guarantee altitude hold without altitude estimation.
- Rejects outdated landing-site maps (`landing_map_age_sec > max_landing_map_age_sec`).

## 7. Known Limitations & Deferred Items
- Unit-tested in isolation without live Gazebo/PX4 topics (ROS 2 / PX4 bridge integration is deferred to later phases).
- `GridMap` occupancy-grid mapper and DWA local planner are deferred to later phases.
