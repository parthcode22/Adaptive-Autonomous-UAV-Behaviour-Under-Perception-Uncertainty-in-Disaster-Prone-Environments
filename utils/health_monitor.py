"""
health_monitor.py — Sensor Frequency & Latency Monitoring (Phase 2)
===================================================================
Tracks capture frequencies, measurement latencies, timestamp gaps,
stale data, and availability for Camera, LiDAR, IMU, Odometry, and GPS.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional

from .interfaces import HealthStatus, SensorHealth, SensorType


# Observed approximate Gazebo rates (reference defaults, configurable per sensor)
GAZEBO_REFERENCE_RATES_HZ: Dict[str, float] = {
    SensorType.SWIR_CAMERA.value: 2.07,
    SensorType.CAMERA.value: 2.07,
    SensorType.LIDAR.value: 1.18,
    SensorType.IMU.value: 30.4,
    SensorType.GPS.value: 3.7,
    SensorType.ODOMETRY.value: 30.0,
}


@dataclass
class SensorMonitorConfig:
    """Configurable thresholds for a single sensor stream."""
    expected_frequency: float
    stale_timeout: float = 2.0
    max_latency: float = 0.5
    min_frequency_ratio: float = 0.5
    window_size: int = 20


class SensorHealthMonitor:
    """
    Monitors sensor update rates, latency, gaps, and staleness.
    """

    def __init__(self, configs: Optional[Dict[str, SensorMonitorConfig]] = None) -> None:
        self._configs: Dict[str, SensorMonitorConfig] = configs or {}
        self._timestamps: Dict[str, Deque[float]] = {}
        self._latest_latency: Dict[str, float] = {}
        self._max_gap: Dict[str, float] = {}

    def register_sensor(self, sensor_key: str, config: SensorMonitorConfig) -> None:
        self._configs[sensor_key] = config
        if sensor_key not in self._timestamps:
            self._timestamps[sensor_key] = deque(maxlen=config.window_size)

    def record_observation(
        self,
        sensor_key: str,
        capture_timestamp: float,
        arrival_timestamp: Optional[float] = None,
    ) -> None:
        """Record a sensor observation using its capture timestamp."""
        if sensor_key not in self._configs:
            expected = GAZEB0_DEFAULT if (GAZEB0_DEFAULT := GAZEBO_REFERENCE_RATES_HZ.get(sensor_key)) else 10.0
            self.register_sensor(sensor_key, SensorMonitorConfig(expected_frequency=expected))

        buf = self._timestamps.setdefault(
            sensor_key, deque(maxlen=self._configs[sensor_key].window_size)
        )
        if buf:
            gap = capture_timestamp - buf[-1]
            if gap > 0.0:
                self._max_gap[sensor_key] = max(self._max_gap.get(sensor_key, 0.0), gap)
        buf.append(capture_timestamp)

        if arrival_timestamp is not None:
            self._latest_latency[sensor_key] = max(0.0, arrival_timestamp - capture_timestamp)
        else:
            self._latest_latency.setdefault(sensor_key, 0.0)

    def get_health(self, sensor_key: str, current_time: float) -> SensorHealth:
        """Compute current SensorHealth for sensor_key at current_time."""
        cfg = self._configs.get(sensor_key)
        if cfg is None:
            expected = GAZEBO_REFERENCE_RATES_HZ.get(sensor_key, 10.0)
            cfg = SensorMonitorConfig(expected_frequency=expected)

        buf = self._timestamps.get(sensor_key)
        if not buf:
            return SensorHealth(
                sensor_type=sensor_key,
                last_update_timestamp=None,
                expected_frequency=cfg.expected_frequency,
                measured_frequency=0.0,
                latency=0.0,
                is_stale=True,
                reliability=0.0,
                status=HealthStatus.MISSING,
            )

        last_ts = buf[-1]
        age = max(0.0, current_time - last_ts)
        is_stale = age > cfg.stale_timeout
        latency = self._latest_latency.get(sensor_key, 0.0)

        if len(buf) >= 2:
            span = buf[-1] - buf[0]
            measured_freq = (len(buf) - 1) / span if span > 1e-6 else cfg.expected_frequency
        else:
            measured_freq = cfg.expected_frequency if not is_stale else 0.0

        freq_ratio = min(1.0, measured_freq / cfg.expected_frequency)
        latency_penalty = 0.0 if latency <= cfg.max_latency else min(1.0, (latency - cfg.max_latency) / cfg.max_latency)

        if is_stale:
            status = HealthStatus.STALE
            reliability = 0.0
        elif freq_ratio < cfg.min_frequency_ratio or latency > cfg.max_latency:
            status = HealthStatus.DEGRADED
            reliability = max(0.0, min(1.0, freq_ratio * (1.0 - 0.5 * latency_penalty)))
        else:
            status = HealthStatus.HEALTHY
            reliability = max(0.0, min(1.0, freq_ratio * (1.0 - 0.2 * latency_penalty)))

        return SensorHealth(
            sensor_type=sensor_key,
            last_update_timestamp=last_ts,
            expected_frequency=cfg.expected_frequency,
            measured_frequency=measured_freq,
            latency=latency,
            is_stale=is_stale,
            reliability=reliability,
            status=status,
        )

    def get_all_health(self, current_time: float) -> Dict[str, SensorHealth]:
        return {k: self.get_health(k, current_time) for k in self._configs}
