from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Vec3:
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class TelemetryFrame:
    timestamp: float
    packet_id: int
    status: int
    session_type: int
    track: str
    car_model: str
    x: float
    y: float
    z: float
    velocity_x: float
    velocity_y: float
    velocity_z: float
    heading: float
    pitch: float
    roll: float
    speed_kmh: float
    gear: int
    rpm: int
    max_rpm: int
    gas: float
    brake: float
    steer_angle: float
    normalized_car_position: float
    completed_laps: int
    current_lap_ms: int
    is_in_pit: bool
    is_in_pit_lane: bool
    is_valid_lap: bool


@dataclass(frozen=True)
class RoutePoint:
    index: int
    distance_m: float
    x: float
    y: float
    z: float
    heading: float
    speed_kmh: float
    gear: int
    rpm: int
    normalized_car_position: float
    lap: int
    curvature: float = 0.0
    target_accel_ms2: float = 0.0
    track_left_m: float = 0.0
    track_right_m: float = 0.0


@dataclass(frozen=True)
class RouteMatch:
    point: RoutePoint
    index: int
    distance_m: float
    signed_lateral_error_m: float
    projected_s_m: float = 0.0
    segment_t: float = 0.0


@dataclass(frozen=True)
class ControlCommand:
    steer: float
    gas: float
    brake: float
    gear_up: bool = False
    gear_down: bool = False
    reason: str = "track"
    target_speed_kmh: float = 0.0

    def clipped(self) -> "ControlCommand":
        return ControlCommand(
            steer=max(-1.0, min(1.0, self.steer)),
            gas=max(0.0, min(1.0, self.gas)),
            brake=max(0.0, min(1.0, self.brake)),
            gear_up=self.gear_up,
            gear_down=self.gear_down,
            reason=self.reason,
            target_speed_kmh=self.target_speed_kmh,
        )


@dataclass(frozen=True)
class DriveConfig:
    loop_hz: float = 30.0
    max_steer: float = 0.75
    max_gas: float = 0.45
    max_brake: float = 0.55
    min_route_points: int = 20
    min_record_spacing_m: float = 1.0
    lookahead_min_m: float = 6.0
    lookahead_max_m: float = 45.0
    lookahead_speed_gain: float = 0.55
    off_route_lookahead_factor: float = 0.62
    speed_lookahead_min_m: float = 4.0
    speed_lookahead_max_m: float = 24.0
    speed_lookahead_gain: float = 0.08
    exit_throttle_lookahead_m: float = 0.0
    exit_throttle_probe_m: float = 8.0
    exit_throttle_min_rise_kmh: float = 2.0
    exit_throttle_min_target_gain_kmh: float = 2.0
    accel_full_gas_lookahead_m: float = 0.0
    accel_full_gas_min_rise_kmh: float = 3.0
    accel_full_gas_overspeed_kmh: float = 1.0
    accel_full_gas_max_error_m: float = 1.8
    no_brake_ranges: tuple[tuple[int, int], ...] = ()
    no_brake_max_route_error_m: float = 1.2
    no_brake_max_overspeed_kmh: float = 12.0
    no_brake_min_gas: float = 1.0
    gas_cap_ranges: tuple[tuple[int, int, float], ...] = ()
    steer_cap_ranges: tuple[tuple[int, int, float, float], ...] = ()
    lateral_guard_ranges: tuple[tuple[int, int, float, float, float, float], ...] = ()
    predictive_lateral_guard_ranges: tuple[tuple[int, int, float, float, float, float, float], ...] = ()
    track_margin_guard_enabled: bool = True
    track_margin_min_m: float = 0.70
    track_margin_gain: float = 0.25
    track_margin_steer_limit: float = 0.25
    wheelbase_m: float = 2.7
    speed_kp: float = 0.055
    speed_ki: float = 0.006
    speed_kd: float = 0.012
    longitudinal_controller: str = "speed-pid"
    planner_v2_longitudinal: bool = False
    accel_feedforward_gain: float = 1.0
    accel_speed_kp: float = 0.45
    accel_speed_kd: float = 0.04
    throttle_accel_ms2: float = 5.5
    brake_decel_ms2: float = 11.0
    accel_deadband_ms2: float = 0.20
    brake_accel_deadband_ms2: float = 0.30
    accel_no_brake_under_target_kmh: float = 3.0
    speed_deadband_kmh: float = 1.5
    brake_deadband_kmh: float = 2.0
    brake_gain: float = 0.08
    full_gas_error_kmh: float = 0.0
    target_speed_scale: float = 1.0
    target_speed_cap_kmh: float = 0.0
    steer_controller: str = "stanley"
    heading_steer_gain: float = 0.85
    heading_lookahead_m: float = 10.0
    stanley_cross_track_gain: float = 1.10
    stanley_lateral_damping_gain: float = 0.35
    stanley_softening_speed_ms: float = 9.0
    stanley_curvature_feedforward_gain: float = 0.6
    stanley_low_speed_cross_track_scale: float = 1.0
    stanley_low_speed_max_kmh: float = 95.0
    stanley_low_speed_min_error_m: float = 0.45
    hybrid_blend_max_kmh: float = 95.0
    hybrid_blend_min_error_m: float = 0.45
    hybrid_blend_full_error_m: float = 1.20
    hybrid_pure_pursuit_weight: float = 0.70
    hybrid_tracking_lookahead_min_m: float = 5.0
    hybrid_tracking_lookahead_max_m: float = 14.0
    hybrid_tracking_lookahead_speed_gain: float = 0.08
    hybrid_lateral_error_gain: float = 0.16
    hybrid_lateral_error_limit: float = 0.45
    lateral_error_steer_gain: float = 0.11
    lateral_error_steer_limit: float = 0.80
    lateral_error_recovery_gain_scale: float = 0.45
    steer_deadband: float = 0.020
    steer_lateral_deadband_m: float = 0.30
    steer_flip_deadband: float = 0.08
    steer_smoothing: float = 0.55
    steer_high_speed_min_kmh: float = 120.0
    steer_high_speed_deadband: float = 0.035
    steer_high_speed_lateral_deadband_m: float = 0.75
    steer_high_speed_deadband_max_curvature: float = 0.0005
    steer_high_speed_deadband_lookahead_m: float = 40.0
    recovery_steer_smoothing: float = 0.58
    steer_rate_limit_per_s: float = 1.8
    steer_rate_limit_bypass_error_m: float = 1.0
    steer_rate_limit_bypass_steer: float = 0.18
    steer_rate_limit_bypass_per_s: float = 5.0
    recovery_steer_rate_limit_per_s: float = 1.0
    error_slowdown_start_m: float = 1.5
    error_throttle_cut_m: float = 3.0
    error_throttle_min_gas: float = 0.0
    error_throttle_min_gas_speed_error_kmh: float = 8.0
    error_throttle_cut_min_speed_kmh: float = 20.0
    error_brake_start_m: float = 3.0
    error_brake_gain: float = 0.18
    error_brake_min_speed_kmh: float = 25.0
    gas_rise_rate_per_s: float = 3.0
    gas_fall_rate_per_s: float = 8.0
    brake_rise_rate_per_s: float = 4.0
    brake_fall_rate_per_s: float = 10.0
    gas_after_brake_deadband_kmh: float = 4.0
    brake_after_gas_deadband_kmh: float = 0.0
    capture_speed_cap_kmh: float = 55.0
    capture_max_gas: float = 0.35
    capture_max_steer: float = 0.45
    capture_heading_abort_rad: float = 0.90
    capture_heading_abort_speed_kmh: float = 5.0
    capture_release_error_m: float = 1.0
    capture_release_speed_kmh: float = 35.0
    capture_reenter_error_m: float = 3.0
    posture_recovery_speed_cap_kmh: float = 48.0
    posture_recovery_duration_s: float = 1.5
    posture_min_speed_kmh: float = 20.0
    posture_heading_error_rad: float = 0.34
    posture_slip_angle_rad: float = 0.30
    posture_yaw_rate_rad_s: float = 1.15
    posture_lateral_rate_m_s: float = 4.0
    posture_corner_grace_speed_kmh: float = 95.0
    posture_route_error_grace_m: float = 0.90
    posture_severe_heading_error_rad: float = 0.75
    posture_severe_slip_angle_rad: float = 0.65
    posture_severe_yaw_rate_rad_s: float = 2.20
    route_error_abort_m: float = 12.0
    stale_telemetry_timeout_s: float = 1.0
    stuck_timeout_s: float = 8.0
    stuck_speed_kmh: float = 2.0
    drive_recover_timeout_s: float = 2.0
    drive_recover_min_gas: float = 0.25
    drive_recover_max_speed_kmh: float = 12.0
    drive_recover_min_route_error_m: float = 2.5
    finish_brake: float = 0.80
    finish_stop_speed_kmh: float = 0.3
    finish_stop_timeout_s: float = 10.0
    shift_min_interval_s: float = 0.35
    allow_downshift: bool = False
    follow_route_gears: bool = False
    speed_gear_assist: bool = False
    route_gear_min_speed_kmh: float = 80.0
    max_gear: int = 7
    upshift_rpm_ratio: float = 0.92
    downshift_rpm_ratio: float = 0.42
    pit_speed_kmh: float = 48.0
