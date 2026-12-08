"""
safety_state.py — Degraded-State Flight Safety Architecture (Phase 2)
=====================================================================
Software-level state monitoring and safety-management interface.
Does NOT implement a low-level flight controller, does NOT control motor
outputs, and does NOT override PX4 flight-control authority.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class SafetyState(Enum):
    """Flight safety state machine states."""
    NORMAL = "NORMAL"
    DEGRADED = "DEGRADED"
    HOVER = "HOVER"
    RECOVERY = "RECOVERY"
    FAILSAFE_LANDING = "FAILSAFE_LANDING"


@dataclass
class SafetyConfig:
    """Configurable timeouts and hysteresis guards for SafetyStateManager."""
    hover_timeout_sec: float = 10.0
    recovery_confirm_sec: float = 2.0
    min_state_dwell_sec: float = 0.5
    max_landing_map_age_sec: float = 2.0


@dataclass
class SafetyInputs:
    """Estimator and sensor-health inputs evaluated by SafetyStateManager."""
    timestamp: float
    position_available: bool
    altitude_available: bool
    control_authority: bool = True
    perception_healthy: bool = True
    safe_landing_verified: bool = False
    landing_map_age_sec: Optional[float] = None


@dataclass(frozen=True)
class SafetyCommand:
    """High-level safety directive for the navigation/PX4 interface."""
    state: SafetyState
    allow_forward_navigation: bool
    request_hover: bool
    request_failsafe_landing: bool
    emergency_failsafe: bool
    use_verified_landing_site: bool
    reason: str


class SafetyStateManager:
    """
    Manages transitions between NORMAL, DEGRADED, HOVER, RECOVERY, and
    FAILSAFE_LANDING with configurable timeouts and dwell hysteresis.
    """

    def __init__(self, config: Optional[SafetyConfig] = None) -> None:
        self.config = config or SafetyConfig()
        self.state: SafetyState = SafetyState.NORMAL
        self._state_entered_at: Optional[float] = None
        self._recovery_healthy_since: Optional[float] = None

    def _can_transition(self, now: float) -> bool:
        if self._state_entered_at is None:
            return True
        return (now - self._state_entered_at) >= self.config.min_state_dwell_sec

    def _enter(self, new_state: SafetyState, now: float) -> None:
        self.state = new_state
        self._state_entered_at = now
        if new_state != SafetyState.RECOVERY:
            self._recovery_healthy_since = None

    def _is_landing_site_valid(self, inputs: SafetyInputs) -> bool:
        if not inputs.safe_landing_verified:
            return False
        if not (inputs.position_available and inputs.altitude_available and inputs.perception_healthy):
            return False
        if inputs.landing_map_age_sec is None:
            return False
        return inputs.landing_map_age_sec <= self.config.max_landing_map_age_sec

    def update(self, inputs: SafetyInputs) -> SafetyCommand:
        """Evaluate current inputs and return the active SafetyCommand."""
        now = inputs.timestamp
        if self._state_entered_at is None:
            self._state_entered_at = now

        estimators_ok = inputs.position_available and inputs.altitude_available
        all_healthy = estimators_ok and inputs.perception_healthy and inputs.control_authority

        if self.state == SafetyState.NORMAL:
            if not estimators_ok or not inputs.perception_healthy:
                if self._can_transition(now):
                    self._enter(SafetyState.DEGRADED, now)

        elif self.state == SafetyState.DEGRADED:
            if not inputs.altitude_available or not inputs.control_authority:
                # Cannot guarantee altitude hold without altitude estimate or authority
                if self._can_transition(now):
                    self._enter(SafetyState.FAILSAFE_LANDING, now)
            elif estimators_ok and inputs.control_authority:
                if self._can_transition(now):
                    self._enter(SafetyState.HOVER, now)

        elif self.state == SafetyState.HOVER:
            if not estimators_ok or not inputs.control_authority:
                if self._can_transition(now):
                    self._enter(SafetyState.FAILSAFE_LANDING, now)
            elif all_healthy:
                if self._can_transition(now):
                    self._enter(SafetyState.RECOVERY, now)
                    self._recovery_healthy_since = now
            elif (now - self._state_entered_at) >= self.config.hover_timeout_sec:
                self._enter(SafetyState.FAILSAFE_LANDING, now)

        elif self.state == SafetyState.RECOVERY:
            if not estimators_ok or not inputs.perception_healthy:
                self._enter(SafetyState.DEGRADED, now)
            elif all_healthy:
                if self._recovery_healthy_since is None:
                    self._recovery_healthy_since = now
                elif (now - self._recovery_healthy_since) >= self.config.recovery_confirm_sec:
                    self._enter(SafetyState.NORMAL, now)

        elif self.state == SafetyState.FAILSAFE_LANDING:
            # Terminal failsafe state until external reset
            pass

        return self._build_command(inputs)

    def reset(self, timestamp: float = 0.0) -> None:
        self.state = SafetyState.NORMAL
        self._state_entered_at = timestamp
        self._recovery_healthy_since = None

    def _build_command(self, inputs: SafetyInputs) -> SafetyCommand:
        if self.state == SafetyState.NORMAL:
            return SafetyCommand(
                state=self.state,
                allow_forward_navigation=True,
                request_hover=False,
                request_failsafe_landing=False,
                emergency_failsafe=False,
                use_verified_landing_site=False,
                reason="normal_operation",
            )
        if self.state == SafetyState.DEGRADED:
            return SafetyCommand(
                state=self.state,
                allow_forward_navigation=False,
                request_hover=False,
                request_failsafe_landing=False,
                emergency_failsafe=False,
                use_verified_landing_site=False,
                reason="degraded_estimation_stop_forward_nav",
            )
        if self.state == SafetyState.HOVER:
            return SafetyCommand(
                state=self.state,
                allow_forward_navigation=False,
                request_hover=True,
                request_failsafe_landing=False,
                emergency_failsafe=False,
                use_verified_landing_site=False,
                reason="hover_and_monitor_recovery",
            )
        if self.state == SafetyState.RECOVERY:
            return SafetyCommand(
                state=self.state,
                allow_forward_navigation=False,
                request_hover=True,
                request_failsafe_landing=False,
                emergency_failsafe=False,
                use_verified_landing_site=False,
                reason="verifying_recovery_criteria",
            )
        # FAILSAFE_LANDING
        site_valid = self._is_landing_site_valid(inputs)
        return SafetyCommand(
            state=self.state,
            allow_forward_navigation=False,
            request_hover=False,
            request_failsafe_landing=True,
            emergency_failsafe=not site_valid,
            use_verified_landing_site=site_valid,
            reason="failsafe_landing_verified_site" if site_valid else "failsafe_landing_emergency",
        )
