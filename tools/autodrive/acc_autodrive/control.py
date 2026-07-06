from __future__ import annotations

import math
import time
from dataclasses import dataclass

from .models import ControlCommand, DriveConfig, RouteMatch, TelemetryFrame
from .route import Route


def normalize_angle(rad: float) -> float:
    while rad > math.pi:
        rad -= 2.0 * math.pi
    while rad < -math.pi:
        rad += 2.0 * math.pi
    return rad


class SpeedPid:
    def __init__(self, kp: float, ki: float, kd: float) -> None:
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral = 0.0
        self.last_error: float | None = None

    def reset(self) -> None:
        self.integral = 0.0
        self.last_error = None

    def update(self, error: float, dt: float) -> float:
        dt = max(1e-3, dt)
        self.integral = max(-40.0, min(40.0, self.integral + error * dt))
        derivative = 0.0 if self.last_error is None else (error - self.last_error) / dt
        self.last_error = error
        return self.kp * error + self.ki * self.integral + self.kd * derivative


@dataclass
class DriveState:
    nearest_index: int = -1
    last_shift_ts: float = 0.0
    stopped_since: float | None = None
    capture_mode: bool = True
    last_yaw: float | None = None
    last_lateral_error_m: float | None = None
    last_steer: float = 0.0
    last_gas: float = 0.0
    last_brake: float = 0.0
    steer_flip_score: float = 0.0
    recovery_until_ts: float = 0.0
    last_accel_speed_error_ms: float | None = None


class RouteFollower:
    def __init__(self, route: Route, config: DriveConfig) -> None:
        if len(route.points) < config.min_route_points:
            raise ValueError(f"route has {len(route.points)} points; need at least {config.min_route_points}")
        self.route = route
        self.config = config
        self.state = DriveState()
        self.speed_pid = SpeedPid(config.speed_kp, config.speed_ki, config.speed_kd)

    def compute(self, frame: TelemetryFrame, dt: float) -> tuple[ControlCommand, RouteMatch]:
        match = self.route.nearest(frame.x, frame.z, self.state.nearest_index)
        self.state.nearest_index = match.index

        if match.distance_m > self.config.route_error_abort_m:
            return ControlCommand(0.0, 0.0, 0.0, reason="route_error_abort"), match

        lateral_error = match.signed_lateral_error_m
        lateral_error_abs = abs(lateral_error)
        if lateral_error_abs > self.config.capture_reenter_error_m:
            self.state.capture_mode = True
        lookahead = self._lookahead(frame.speed_kmh)
        if (
            lateral_error_abs > self.config.error_slowdown_start_m
            and frame.speed_kmh >= self.config.error_throttle_cut_min_speed_kmh
        ):
            lookahead = max(self.config.lookahead_min_m, lookahead * self.config.off_route_lookahead_factor)
        posture = self._posture(frame, match.index, lateral_error, dt, route_s_m=match.projected_s_m)
        recovery_active = posture["unstable"] or time.monotonic() < self.state.recovery_until_ts
        if posture["unstable"]:
            self.state.recovery_until_ts = time.monotonic() + self.config.posture_recovery_duration_s
            recovery_active = True
        low_speed_capture = self.state.capture_mode and frame.speed_kmh < self.config.capture_release_speed_kmh
        if (
            low_speed_capture
            and frame.speed_kmh <= self.config.capture_heading_abort_speed_kmh
            and abs(float(posture["heading_error"])) > self.config.capture_heading_abort_rad
        ):
            return ControlCommand(0.0, 0.0, 0.0, reason="capture_heading_abort"), match
        if low_speed_capture:
            recovery_active = False
        if recovery_active:
            lookahead = min(self.config.lookahead_max_m, max(lookahead, lookahead * 1.7))
        target = self.route.target_from_s(match.projected_s_m, lookahead)
        if self.config.steer_controller == "pure-pursuit":
            steer = self._pure_pursuit_steer(frame, target.x, target.z, lookahead)
            lateral_gain = self.config.lateral_error_steer_gain
            if recovery_active:
                lateral_gain *= self.config.lateral_error_recovery_gain_scale
            steer -= max(
                -self.config.lateral_error_steer_limit,
                min(self.config.lateral_error_steer_limit, lateral_error * lateral_gain),
            )
        elif self.config.steer_controller == "hybrid":
            steer = self._hybrid_steer(
                frame,
                match.index,
                match.projected_s_m,
                lateral_error,
                float(posture["lateral_rate"]),
            )
        else:
            steer = self._stanley_steer(
                frame,
                match.index,
                lateral_error,
                float(posture["lateral_rate"]),
                route_s_m=match.projected_s_m,
            )
        steer = self._predictive_lateral_guard_steer(
            match.index,
            lateral_error,
            float(posture["lateral_rate"]),
            steer,
        )
        steer = self._track_margin_guard_steer(match.point, lateral_error, steer)
        steer = self._lateral_guard_steer(match.index, lateral_error, steer)
        steer = self._stabilize_steer(
            steer,
            lateral_error_abs,
            frame.speed_kmh,
            recovery_active,
            high_speed_deadband_allowed=self._allow_high_speed_steer_deadband(match.projected_s_m),
        )

        speed_target = self.route.target_from_s(match.projected_s_m, self._speed_lookahead(frame.speed_kmh))
        target_speed = self._target_speed(speed_target.speed_kmh)
        if recovery_active:
            target_speed = min(target_speed, self.config.posture_recovery_speed_cap_kmh)
        if self.state.capture_mode:
            target_speed = min(target_speed, self.config.capture_speed_cap_kmh)
            if (
                lateral_error_abs <= self.config.capture_release_error_m
                and frame.speed_kmh >= self.config.capture_release_speed_kmh
            ):
                self.state.capture_mode = False
        if not self.state.capture_mode and not recovery_active:
            target_speed = self._exit_throttle_target(match.index, target_speed, route_s_m=match.projected_s_m)
        speed_error = target_speed - frame.speed_kmh
        if self.config.longitudinal_controller == "accel":
            gas, brake = self._accel_control_pedals(
                target_accel_ms2=speed_target.target_accel_ms2,
                target_speed_kmh=target_speed,
                speed_kmh=frame.speed_kmh,
                dt=dt,
            )
        else:
            pid_out = self.speed_pid.update(speed_error, dt)
            gas = 0.0 if abs(speed_error) <= self.config.speed_deadband_kmh else max(0.0, min(self.config.max_gas, pid_out))
            brake = 0.0
        if low_speed_capture:
            gas = min(gas, self.config.capture_max_gas)
        use_planner_v2_longitudinal = (
            self.config.planner_v2_longitudinal and self.config.longitudinal_controller == "accel"
        )
        if not use_planner_v2_longitudinal and speed_error < -self.config.brake_deadband_kmh:
            gas = 0.0
            brake = max(0.0, min(self.config.max_brake, -speed_error * self.config.brake_gain))
        if (
            not use_planner_v2_longitudinal
            and self.config.full_gas_error_kmh > 0.0
            and speed_error >= self.config.full_gas_error_kmh
            and not low_speed_capture
            and brake <= 0.0
        ):
            gas = max(gas, self.config.max_gas)
        if not use_planner_v2_longitudinal and self._should_hold_full_gas(
            match.index,
            speed_error,
            lateral_error_abs,
            low_speed_capture,
            recovery_active,
            brake,
            route_s_m=match.projected_s_m,
        ):
            gas = max(gas, self.config.max_gas)
        if (
            not use_planner_v2_longitudinal
            and lateral_error_abs > self.config.error_slowdown_start_m
            and frame.speed_kmh >= self.config.error_throttle_cut_min_speed_kmh
        ):
            throttle_window = max(0.1, self.config.error_throttle_cut_m - self.config.error_slowdown_start_m)
            throttle_scale = 1.0 - ((lateral_error_abs - self.config.error_slowdown_start_m) / throttle_window)
            gas_limit = self.config.max_gas * max(0.0, min(1.0, throttle_scale))
            if (
                self.config.error_throttle_min_gas > 0.0
                and speed_error >= self.config.error_throttle_min_gas_speed_error_kmh
                and lateral_error_abs < self.config.error_brake_start_m
                and brake <= 0.0
                and not low_speed_capture
            ):
                gas_limit = max(gas_limit, min(self.config.max_gas, self.config.error_throttle_min_gas))
            gas = min(gas, gas_limit)
        if (
            not use_planner_v2_longitudinal
            and lateral_error_abs > self.config.error_brake_start_m
            and frame.speed_kmh >= self.config.error_brake_min_speed_kmh
        ):
            error_brake = (lateral_error_abs - self.config.error_brake_start_m) * self.config.error_brake_gain
            brake = max(brake, min(self.config.max_brake, error_brake))
            gas = 0.0
        if not use_planner_v2_longitudinal and self._should_suppress_brake(
            match.index,
            lateral_error_abs,
            speed_error,
            low_speed_capture,
            recovery_active,
        ):
            brake = 0.0
            gas = max(gas, min(self.config.max_gas, self.config.no_brake_min_gas))
        if not use_planner_v2_longitudinal:
            gas = min(gas, self._gas_cap(match.index, low_speed_capture, recovery_active))
        gas, brake = self._stabilize_pedals(gas, brake, speed_error, dt)

        target_gear = None
        if (
            self.config.follow_route_gears
            and not low_speed_capture
            and frame.speed_kmh >= self.config.route_gear_min_speed_kmh
        ):
            target_gear = speed_target.gear
        if self.config.speed_gear_assist and not low_speed_capture:
            speed_gear = self._speed_gear_target(frame.speed_kmh)
            if target_gear is None:
                target_gear = speed_gear
            else:
                target_gear = max(target_gear, speed_gear)
        gear_up, gear_down = self._shift_decision(frame, target_gear)
        steer = self._steer_cap(match.index, steer)
        steer = self._limit_steer_rate(
            steer,
            dt,
            self._steer_rate_limit(steer, lateral_error_abs, recovery_active),
        )
        steer = self._steer_cap(match.index, steer)
        if low_speed_capture:
            steer = max(-self.config.capture_max_steer, min(self.config.capture_max_steer, steer))
        self.state.last_steer = steer
        return ControlCommand(
            steer=max(-self.config.max_steer, min(self.config.max_steer, steer)),
            gas=gas,
            brake=brake,
            gear_up=gear_up,
            gear_down=gear_down,
            reason="track:posture_recovery" if recovery_active else "track",
            target_speed_kmh=target_speed,
        ).clipped(), match

    def _posture(
        self,
        frame: TelemetryFrame,
        route_index: int,
        lateral_error: float,
        dt: float,
        route_s_m: float | None = None,
    ) -> dict[str, float | bool]:
        route_heading = self._route_heading(route_index, self.config.heading_lookahead_m, route_s_m)
        vehicle_yaw = normalize_angle(frame.heading + math.pi / 2.0)
        heading_error = normalize_angle(route_heading - vehicle_yaw)
        yaw_rate = 0.0
        if self.state.last_yaw is not None:
            yaw_rate = normalize_angle(vehicle_yaw - self.state.last_yaw) / max(1e-3, dt)
        self.state.last_yaw = vehicle_yaw

        lateral_rate = 0.0
        if self.state.last_lateral_error_m is not None:
            lateral_rate = (lateral_error - self.state.last_lateral_error_m) / max(1e-3, dt)
        self.state.last_lateral_error_m = lateral_error

        speed_ms = math.hypot(frame.velocity_x, frame.velocity_z)
        slip_angle = 0.0
        if speed_ms > 1.0:
            movement_heading = math.atan2(frame.velocity_z, frame.velocity_x)
            slip_angle = normalize_angle(movement_heading - vehicle_yaw)

        if frame.speed_kmh < self.config.posture_min_speed_kmh:
            unstable = False
        else:
            heading_unstable = abs(heading_error) > self.config.posture_heading_error_rad
            slip_unstable = abs(slip_angle) > self.config.posture_slip_angle_rad
            yaw_unstable = abs(yaw_rate) > self.config.posture_yaw_rate_rad_s
            lateral_unstable = abs(lateral_rate) > self.config.posture_lateral_rate_m_s and abs(lateral_error) > 0.8
            unstable = heading_unstable or slip_unstable or yaw_unstable or lateral_unstable
            in_slow_corner_grace = (
                frame.speed_kmh <= self.config.posture_corner_grace_speed_kmh
                and abs(lateral_error) <= self.config.posture_route_error_grace_m
            )
            severe_unstable = (
                abs(heading_error) > self.config.posture_heading_error_rad
                and abs(heading_error) > self.config.posture_severe_heading_error_rad
            ) or (
                abs(slip_angle) > self.config.posture_severe_slip_angle_rad
            ) or (
                abs(yaw_rate) > self.config.posture_severe_yaw_rate_rad_s
            )
            if unstable and in_slow_corner_grace and not severe_unstable:
                unstable = False
        return {
            "heading_error": heading_error,
            "yaw_rate": yaw_rate,
            "lateral_rate": lateral_rate,
            "slip_angle": slip_angle,
            "unstable": unstable,
        }

    def _route_heading(self, index: int, ahead_m: float | None = None, route_s_m: float | None = None) -> float:
        if route_s_m is None:
            cur = self.route.points[index % len(self.route.points)]
            if ahead_m is None or ahead_m <= 0.0:
                nxt = self.route.points[(index + 1) % len(self.route.points)]
            else:
                nxt = self.route.target_ahead(index, ahead_m)
        else:
            cur = self.route.sample_at_distance(route_s_m)
            nxt = self.route.target_from_s(route_s_m, ahead_m if ahead_m is not None and ahead_m > 0.0 else 1.0)
        return math.atan2(nxt.z - cur.z, nxt.x - cur.x)

    def _limit_steer_rate(self, steer: float, dt: float, limit_per_s: float) -> float:
        if limit_per_s <= 0.0:
            return steer
        max_delta = max(0.02, limit_per_s * max(1e-3, dt))
        delta = max(-max_delta, min(max_delta, steer - self.state.last_steer))
        return self.state.last_steer + delta

    def _steer_rate_limit(self, steer: float, lateral_error_abs: float, recovery_active: bool) -> float:
        if recovery_active:
            return self.config.recovery_steer_rate_limit_per_s
        limit = self.config.steer_rate_limit_per_s
        if (
            lateral_error_abs >= self.config.steer_rate_limit_bypass_error_m
            or abs(steer) >= self.config.steer_rate_limit_bypass_steer
        ):
            limit = max(limit, self.config.steer_rate_limit_bypass_per_s)
        return limit

    def _stabilize_steer(
        self,
        steer: float,
        lateral_error_abs: float,
        speed_kmh: float = 0.0,
        recovery_active: bool = False,
        high_speed_deadband_allowed: bool = True,
    ) -> float:
        if recovery_active:
            smoothing = self.config.recovery_steer_smoothing
        else:
            smoothing = self.config.steer_smoothing
            high_speed_near_route = (
                speed_kmh >= self.config.steer_high_speed_min_kmh
                and lateral_error_abs <= self.config.steer_high_speed_lateral_deadband_m
                and high_speed_deadband_allowed
            )
            if high_speed_near_route and abs(steer) <= self.config.steer_high_speed_deadband:
                steer = 0.0
            if lateral_error_abs <= self.config.steer_lateral_deadband_m and abs(steer) <= self.config.steer_deadband:
                steer = 0.0
            flip_deadband = self.config.steer_flip_deadband
            lateral_deadband = self.config.steer_lateral_deadband_m * 2.0
            if high_speed_near_route:
                flip_deadband = max(flip_deadband, self.config.steer_high_speed_deadband * 2.0)
                lateral_deadband = max(lateral_deadband, self.config.steer_high_speed_lateral_deadband_m)
            if (
                self.state.last_steer * steer < 0.0
                and abs(steer) <= flip_deadband
                and lateral_error_abs <= lateral_deadband
            ):
                steer = 0.0
        smoothing = max(0.0, min(1.0, smoothing))
        return self.state.last_steer + (steer - self.state.last_steer) * smoothing

    def _allow_high_speed_steer_deadband(self, route_s_m: float) -> bool:
        max_curvature = max(0.0, self.config.steer_high_speed_deadband_max_curvature)
        lookahead_m = max(0.0, self.config.steer_high_speed_deadband_lookahead_m)
        if lookahead_m <= 0.0:
            return abs(self.route.sample_at_distance(route_s_m).curvature) <= max_curvature

        step_count = max(1, int(math.ceil(lookahead_m / 10.0)))
        for step in range(step_count + 1):
            sample_s = route_s_m + lookahead_m * (step / step_count)
            if abs(self.route.sample_at_distance(sample_s).curvature) > max_curvature:
                return False
        return True

    def _limit_pedal_rate(self, value: float, last_value: float, rise_rate: float, fall_rate: float, dt: float) -> float:
        if value >= last_value:
            max_delta = max(0.0, rise_rate) * max(1e-3, dt)
        else:
            max_delta = max(0.0, fall_rate) * max(1e-3, dt)
        delta = max(-max_delta, min(max_delta, value - last_value))
        return last_value + delta

    def _stabilize_pedals(self, gas: float, brake: float, speed_error_kmh: float, dt: float) -> tuple[float, float]:
        if gas > 0.02 and self.state.last_brake > 0.02 and speed_error_kmh < self.config.gas_after_brake_deadband_kmh:
            gas = 0.0
        if (
            brake > 0.02
            and self.state.last_gas > 0.02
            and self.config.brake_after_gas_deadband_kmh > 0.0
            and speed_error_kmh > -self.config.brake_after_gas_deadband_kmh
        ):
            brake = 0.0
        gas = self._limit_pedal_rate(
            gas,
            self.state.last_gas,
            self.config.gas_rise_rate_per_s,
            self.config.gas_fall_rate_per_s,
            dt,
        )
        brake = self._limit_pedal_rate(
            brake,
            self.state.last_brake,
            self.config.brake_rise_rate_per_s,
            self.config.brake_fall_rate_per_s,
            dt,
        )
        if gas > 0.02 and brake > 0.02:
            if brake >= gas:
                gas = 0.0
            else:
                brake = 0.0
        self.state.last_gas = gas
        self.state.last_brake = brake
        return gas, brake

    def _lookahead(self, speed_kmh: float) -> float:
        raw = self.config.lookahead_min_m + speed_kmh * self.config.lookahead_speed_gain
        return max(self.config.lookahead_min_m, min(self.config.lookahead_max_m, raw))

    def _speed_lookahead(self, speed_kmh: float) -> float:
        raw = self.config.speed_lookahead_min_m + speed_kmh * self.config.speed_lookahead_gain
        return max(self.config.speed_lookahead_min_m, min(self.config.speed_lookahead_max_m, raw))

    def _hybrid_tracking_lookahead(self, speed_kmh: float) -> float:
        raw = self.config.hybrid_tracking_lookahead_min_m + speed_kmh * self.config.hybrid_tracking_lookahead_speed_gain
        return max(
            self.config.hybrid_tracking_lookahead_min_m,
            min(self.config.hybrid_tracking_lookahead_max_m, raw),
        )

    def _target_speed(self, route_speed_kmh: float) -> float:
        target = max(8.0, route_speed_kmh * max(0.0, self.config.target_speed_scale))
        if self.config.target_speed_cap_kmh > 0.0:
            target = min(target, self.config.target_speed_cap_kmh)
        return target

    def _accel_control_pedals(
        self,
        *,
        target_accel_ms2: float,
        target_speed_kmh: float,
        speed_kmh: float,
        dt: float,
    ) -> tuple[float, float]:
        error_ms = (target_speed_kmh - speed_kmh) / 3.6
        if self.state.last_accel_speed_error_ms is None:
            derivative = 0.0
        else:
            derivative = (error_ms - self.state.last_accel_speed_error_ms) / max(1e-3, dt)
        self.state.last_accel_speed_error_ms = error_ms

        a_cmd = (
            target_accel_ms2 * self.config.accel_feedforward_gain
            + self.config.accel_speed_kp * error_ms
            + self.config.accel_speed_kd * derivative
        )
        if error_ms > self.config.accel_no_brake_under_target_kmh / 3.6 and a_cmd < 0.0:
            a_cmd = max(0.0, self.config.accel_speed_kp * error_ms)
        if a_cmd > self.config.accel_deadband_ms2:
            throttle = a_cmd / max(0.1, self.config.throttle_accel_ms2)
            return max(0.0, min(self.config.max_gas, throttle)), 0.0
        if a_cmd < -self.config.brake_accel_deadband_ms2:
            brake = -a_cmd / max(0.1, self.config.brake_decel_ms2)
            return 0.0, max(0.0, min(self.config.max_brake, brake))
        return 0.0, 0.0

    def _exit_throttle_target(
        self,
        route_index: int,
        target_speed_kmh: float,
        route_s_m: float | None = None,
    ) -> float:
        if self.config.exit_throttle_lookahead_m <= 0.0:
            return target_speed_kmh
        if route_s_m is None:
            current_profile = self._target_speed(self.route.points[route_index % len(self.route.points)].speed_kmh)
            probe_profile = self._target_speed(
                self.route.target_ahead(route_index, self.config.exit_throttle_probe_m).speed_kmh
            )
            exit_profile = self._target_speed(
                self.route.target_ahead(route_index, self.config.exit_throttle_lookahead_m).speed_kmh
            )
        else:
            current_profile = self._target_speed(self.route.sample_at_distance(route_s_m).speed_kmh)
            probe_profile = self._target_speed(
                self.route.target_from_s(route_s_m, self.config.exit_throttle_probe_m).speed_kmh
            )
            exit_profile = self._target_speed(
                self.route.target_from_s(route_s_m, self.config.exit_throttle_lookahead_m).speed_kmh
            )
        if probe_profile < current_profile + self.config.exit_throttle_min_rise_kmh:
            return target_speed_kmh
        if exit_profile < target_speed_kmh + self.config.exit_throttle_min_target_gain_kmh:
            return target_speed_kmh
        return exit_profile

    def _should_hold_full_gas(
        self,
        route_index: int,
        speed_error_kmh: float,
        lateral_error_abs_m: float,
        low_speed_capture: bool,
        recovery_active: bool,
        brake: float,
        route_s_m: float | None = None,
    ) -> bool:
        if self.config.accel_full_gas_lookahead_m <= 0.0:
            return False
        if low_speed_capture or recovery_active or brake > 0.0:
            return False
        if lateral_error_abs_m > self.config.accel_full_gas_max_error_m:
            return False
        if speed_error_kmh < -self.config.accel_full_gas_overspeed_kmh:
            return False
        if route_s_m is None:
            current_profile = self._target_speed(self.route.points[route_index % len(self.route.points)].speed_kmh)
            ahead_profile = self._target_speed(
                self.route.target_ahead(route_index, self.config.accel_full_gas_lookahead_m).speed_kmh
            )
        else:
            current_profile = self._target_speed(self.route.sample_at_distance(route_s_m).speed_kmh)
            ahead_profile = self._target_speed(
                self.route.target_from_s(route_s_m, self.config.accel_full_gas_lookahead_m).speed_kmh
            )
        return ahead_profile >= current_profile + self.config.accel_full_gas_min_rise_kmh

    def _should_suppress_brake(
        self,
        route_index: int,
        lateral_error_abs_m: float,
        speed_error_kmh: float,
        low_speed_capture: bool,
        recovery_active: bool,
    ) -> bool:
        if not self.config.no_brake_ranges:
            return False
        if low_speed_capture or recovery_active:
            return False
        if lateral_error_abs_m > self.config.no_brake_max_route_error_m:
            return False
        if speed_error_kmh < -self.config.no_brake_max_overspeed_kmh:
            return False
        route_size = len(self.route.points)
        idx = route_index % route_size
        return any(_index_in_range(idx, start, end, route_size) for start, end in self.config.no_brake_ranges)

    def _gas_cap(self, route_index: int, low_speed_capture: bool, recovery_active: bool) -> float:
        if not self.config.gas_cap_ranges or low_speed_capture or recovery_active:
            return self.config.max_gas
        route_size = len(self.route.points)
        idx = route_index % route_size
        cap = self.config.max_gas
        for start, end, range_cap in self.config.gas_cap_ranges:
            if _index_in_range(idx, start, end, route_size):
                cap = min(cap, max(0.0, min(self.config.max_gas, range_cap)))
        return cap

    def _steer_cap(self, route_index: int, steer: float) -> float:
        if not self.config.steer_cap_ranges:
            return steer
        route_size = len(self.route.points)
        idx = route_index % route_size
        lower = -self.config.max_steer
        upper = self.config.max_steer
        for start, end, range_min, range_max in self.config.steer_cap_ranges:
            if _index_in_range(idx, start, end, route_size):
                lower = max(lower, range_min)
                upper = min(upper, range_max)
        if lower > upper:
            lower, upper = upper, lower
        return max(lower, min(upper, steer))

    def _lateral_guard_steer(self, route_index: int, lateral_error_m: float, steer: float) -> float:
        if not self.config.lateral_guard_ranges:
            return steer
        route_size = len(self.route.points)
        idx = route_index % route_size
        correction = 0.0
        for start, end, min_lateral, max_lateral, gain, limit in self.config.lateral_guard_ranges:
            if not _index_in_range(idx, start, end, route_size):
                continue
            range_limit = max(0.0, abs(limit))
            if lateral_error_m < min_lateral:
                correction += min(range_limit, (min_lateral - lateral_error_m) * max(0.0, gain))
            elif lateral_error_m > max_lateral:
                correction -= min(range_limit, (lateral_error_m - max_lateral) * max(0.0, gain))
        return max(-self.config.max_steer, min(self.config.max_steer, steer + correction))

    def _track_margin_guard_steer(self, point, lateral_error_m: float, steer: float) -> float:
        if not self.config.track_margin_guard_enabled:
            return steer
        if point.track_left_m <= 0.0 or point.track_right_m <= 0.0:
            return steer
        min_margin = max(0.0, self.config.track_margin_min_m)
        if min_margin <= 0.0:
            return steer

        left_margin = point.track_left_m - lateral_error_m
        right_margin = point.track_right_m + lateral_error_m
        gain = max(0.0, self.config.track_margin_gain)
        limit = max(0.0, self.config.track_margin_steer_limit)
        correction = 0.0
        if left_margin < min_margin:
            correction -= min(limit, (min_margin - left_margin) * gain)
        if right_margin < min_margin:
            correction += min(limit, (min_margin - right_margin) * gain)
        return max(-self.config.max_steer, min(self.config.max_steer, steer + correction))

    def _predictive_lateral_guard_steer(
        self,
        route_index: int,
        lateral_error_m: float,
        lateral_rate_m_s: float,
        steer: float,
    ) -> float:
        if not self.config.predictive_lateral_guard_ranges:
            return steer
        route_size = len(self.route.points)
        idx = route_index % route_size
        correction = 0.0
        for start, end, min_lateral, max_lateral, preview_s, gain, limit in self.config.predictive_lateral_guard_ranges:
            if not _index_in_range(idx, start, end, route_size):
                continue
            predicted_lateral = lateral_error_m + lateral_rate_m_s * max(0.0, preview_s)
            range_limit = max(0.0, abs(limit))
            if predicted_lateral < min_lateral:
                correction += min(range_limit, (min_lateral - predicted_lateral) * max(0.0, gain))
            elif predicted_lateral > max_lateral:
                correction -= min(range_limit, (predicted_lateral - max_lateral) * max(0.0, gain))
        return max(-self.config.max_steer, min(self.config.max_steer, steer + correction))

    def _speed_gear_target(self, speed_kmh: float) -> int:
        if speed_kmh <= 105.0:
            return 2
        if speed_kmh <= 145.0:
            return 3
        if speed_kmh <= 180.0:
            return 4
        if speed_kmh <= 216.0:
            return 5
        if speed_kmh <= 249.0:
            return 6
        return min(7, self.config.max_gear)

    def _pure_pursuit_steer(self, frame: TelemetryFrame, target_x: float, target_z: float, lookahead_m: float) -> float:
        dx = target_x - frame.x
        dz = target_z - frame.z
        target_heading = math.atan2(dz, dx)
        # ACC heading is rotated by 90 degrees relative to the X/Z plane angle.
        vehicle_yaw = normalize_angle(frame.heading + math.pi / 2.0)
        alpha = normalize_angle(target_heading - vehicle_yaw)
        curvature = 2.0 * math.sin(alpha) / max(1.0, lookahead_m)
        steering_angle = math.atan(self.config.wheelbase_m * curvature)
        return steering_angle / math.radians(35.0)

    def _hybrid_steer(
        self,
        frame: TelemetryFrame,
        route_index: int,
        route_s_m: float,
        lateral_error: float,
        lateral_rate_m_s: float = 0.0,
    ) -> float:
        stanley = self._stanley_steer(
            frame,
            route_index,
            lateral_error,
            lateral_rate_m_s,
            route_s_m=route_s_m,
        )
        max_speed = max(0.0, self.config.hybrid_blend_max_kmh)
        min_error = max(0.0, self.config.hybrid_blend_min_error_m)
        full_error = max(min_error + 0.01, self.config.hybrid_blend_full_error_m)
        if max_speed <= 0.0:
            return stanley
        speed_factor = max(0.0, min(1.0, (max_speed - frame.speed_kmh) / max(1.0, max_speed * 0.35)))
        error_factor = max(0.0, min(1.0, (abs(lateral_error) - min_error) / (full_error - min_error)))
        blend = speed_factor * error_factor
        if blend <= 0.0:
            return stanley

        lookahead = self._hybrid_tracking_lookahead(frame.speed_kmh)
        target = self.route.target_from_s(route_s_m, lookahead)
        pursuit = self._pure_pursuit_steer(frame, target.x, target.z, lookahead)
        lateral_correction = max(
            -self.config.hybrid_lateral_error_limit,
            min(self.config.hybrid_lateral_error_limit, -lateral_error * self.config.hybrid_lateral_error_gain),
        )
        weight = max(0.0, min(1.0, self.config.hybrid_pure_pursuit_weight)) * blend
        lateral_correction *= blend
        return stanley * (1.0 - weight) + pursuit * weight + lateral_correction

    def _stanley_steer(
        self,
        frame: TelemetryFrame,
        route_index: int,
        lateral_error: float,
        lateral_rate_m_s: float = 0.0,
        route_s_m: float | None = None,
    ) -> float:
        route_heading = self._route_heading(route_index, self.config.heading_lookahead_m, route_s_m)
        vehicle_yaw = normalize_angle(frame.heading + math.pi / 2.0)
        heading_error = normalize_angle(route_heading - vehicle_yaw) * self.config.heading_steer_gain
        speed_ms = max(0.0, frame.speed_kmh / 3.6)
        cross_track_gain = self.config.stanley_cross_track_gain
        lateral_damping_gain = self.config.stanley_lateral_damping_gain
        if (
            self.config.stanley_low_speed_cross_track_scale > 1.0
            and frame.speed_kmh <= self.config.stanley_low_speed_max_kmh
            and abs(lateral_error) >= self.config.stanley_low_speed_min_error_m
        ):
            scale = self.config.stanley_low_speed_cross_track_scale
            cross_track_gain *= scale
            lateral_damping_gain *= scale
        cross_track = math.atan2(
            cross_track_gain * lateral_error,
            speed_ms + max(0.1, self.config.stanley_softening_speed_ms),
        )
        cross_track += math.atan2(
            lateral_damping_gain * lateral_rate_m_s,
            speed_ms + max(0.1, self.config.stanley_softening_speed_ms),
        )
        curvature_ff = 0.0
        if self.config.stanley_curvature_feedforward_gain != 0.0:
            curvature = self.route.curvature_at(route_index)
            if route_s_m is not None:
                curvature = self.route.sample_at_distance(route_s_m).curvature
            curvature_ff = (
                math.atan(self.config.wheelbase_m * curvature)
                * self.config.stanley_curvature_feedforward_gain
            )
        steering_angle = curvature_ff + heading_error - cross_track
        return steering_angle / math.radians(35.0)

    def _shift_decision(self, frame: TelemetryFrame, target_gear: int | None = None) -> tuple[bool, bool]:
        now = time.monotonic()
        if now - self.state.last_shift_ts < self.config.shift_min_interval_s:
            return False, False
        if frame.max_rpm <= 0 or frame.gear <= 0:
            return False, False
        if target_gear is not None and target_gear >= 2 and frame.gear >= 2:
            bounded_target = min(self.config.max_gear, target_gear)
            if frame.gear > bounded_target:
                self.state.last_shift_ts = now
                return False, True
        ratio = frame.rpm / frame.max_rpm
        if ratio >= self.config.upshift_rpm_ratio and frame.gear < self.config.max_gear:
            self.state.last_shift_ts = now
            return True, False
        if self.config.allow_downshift and ratio <= self.config.downshift_rpm_ratio and frame.gear > 2 and frame.speed_kmh < 120:
            self.state.last_shift_ts = now
            return False, True
        return False, False


def _index_in_range(idx: int, start: int, end: int, size: int) -> bool:
    start %= size
    end %= size
    if start <= end:
        return start <= idx <= end
    return idx >= start or idx <= end
