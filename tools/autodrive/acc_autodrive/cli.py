from __future__ import annotations

import argparse
import json
import signal
import sys
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import TextIO

from .control import RouteFollower, normalize_angle
from .models import ControlCommand, DriveConfig, RouteMatch, TelemetryFrame
from .optimizer import (
    cap_speed_profile,
    generate_physics_speed_profile,
    optimize_lap_profile,
    optimize_line,
    optimize_stability,
    transfer_speed_profile,
)
from .planning import import_raceline_to_route, resample_raceline_to_route
from .route import Route, RouteRecorder, planar_distance, preprocess_route
from .telemetry import AccSharedMemoryReader
from .vjoy import VJoyDevice


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ACC vJoy autodrive tools")
    parser.add_argument("--loop-hz", type=float, default=30.0, help="Control loop rate, default: 30")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("probe-telemetry", help="Print ACC shared-memory frames")

    test_vjoy = sub.add_parser("test-vjoy", help="Apply fixed vJoy controls and print ACC telemetry response")
    test_vjoy.add_argument("--device", type=int, default=1)
    test_vjoy.add_argument("--seconds", type=float, default=2.0)
    test_vjoy.add_argument("--steer", type=float, default=0.0)
    test_vjoy.add_argument("--gas", type=float, default=0.0)
    test_vjoy.add_argument("--brake", type=float, default=0.0)

    record = sub.add_parser("record-route", help="Record a seed route while driving manually")
    record.add_argument("--output", type=Path, required=True)
    record.add_argument("--min-spacing", type=float, default=1.0)
    record.add_argument("--max-gap", type=float, default=60.0, help="Reset recording if consecutive points jump farther than this many meters")
    record.add_argument("--max-points", type=int, default=0, help="0 means unlimited")
    record.add_argument("--stop-after-laps", type=int, default=0, help="Stop after this many completed laps, 0 means manual Ctrl+C")
    record.add_argument("--stop-after-wraps", type=int, default=0, help="Stop after this many start/finish position wraps, 0 means disabled")

    preprocess = sub.add_parser("preprocess-route", help="Resample and smooth a route into a regular spatial trajectory")
    preprocess.add_argument("--route", type=Path, required=True)
    preprocess.add_argument("--output", type=Path, required=True)
    preprocess.add_argument("--open-route", action="store_true", help="Treat the input as an open route instead of a closed lap")
    preprocess.add_argument("--spacing", type=float, default=1.0, help="Target point spacing in meters")
    preprocess.add_argument("--smooth-radius", type=float, default=0.0, help="Circular position smoothing radius in meters")
    preprocess.add_argument("--smooth-speed-radius", type=float, default=0.0, help="Circular speed smoothing radius in meters")

    import_raceline = sub.add_parser("import-raceline", help="Convert planner-v2/TUM/CommonRoad raceline CSV into the drive-route CSV format")
    import_raceline.add_argument("--input", type=Path, required=True)
    import_raceline.add_argument("--output", type=Path, required=True)
    import_raceline.add_argument("--default-gear", type=int, default=3)
    import_raceline.add_argument("--default-rpm", type=int, default=5000)
    import_raceline.add_argument("--speed-scale", type=float, default=1.0, help="Scale imported vx_mps before writing speed_kmh")

    resample_raceline = sub.add_parser("resample-raceline", help="Resample planner-v2/TUM/CommonRoad raceline CSV while preserving vx/ax/kappa/corridor fields")
    resample_raceline.add_argument("--input", type=Path, required=True)
    resample_raceline.add_argument("--output", type=Path, required=True)
    resample_raceline.add_argument("--spacing", type=float, default=1.0, help="Target spacing in meters")
    resample_raceline.add_argument("--default-gear", type=int, default=3)
    resample_raceline.add_argument("--default-rpm", type=int, default=5000)
    resample_raceline.add_argument("--speed-scale", type=float, default=1.0, help="Scale imported vx_mps before writing speed_kmh")

    dry = sub.add_parser("dry-run", help="Read route and telemetry, print commands, do not write vJoy")
    dry.add_argument("--route", type=Path, required=True)
    dry.add_argument("--open-route", action="store_true", help="Treat the route as open instead of closed")
    dry.add_argument("--log", type=Path)
    dry.add_argument("--stop-after-wraps", type=int, default=0, help="Stop after this many route index wraps, 0 means manual Ctrl+C")
    dry.add_argument("--stop-after-seconds", type=float, default=0.0, help="Stop with finish braking after this many seconds, 0 disables")
    dry.add_argument("--abort-invalid-lap", action="store_true", help="Brake and stop if an already-valid lap becomes invalid")
    dry.add_argument("--finish-brake", type=float, default=0.80, help="Brake command used after the final route wrap")
    dry.add_argument("--finish-stop-speed", type=float, default=0.3, help="Exit after finish braking once speed is below this km/h")
    dry.add_argument("--finish-stop-timeout", type=float, default=10.0, help="Maximum seconds to keep finish braking")
    dry.add_argument("--speed-scale", type=float, default=1.0, help="Scale route target speeds, 1.0 means recorded speed")
    dry.add_argument("--speed-cap", type=float, default=0.0, help="Optional global target speed cap in km/h, 0 disables")
    _add_steer_stability_args(dry)

    drive = sub.add_parser("drive-route", help="Drive a route through vJoy")
    drive.add_argument("--route", type=Path, required=True)
    drive.add_argument("--open-route", action="store_true", help="Treat the route as open instead of closed")
    drive.add_argument("--log", type=Path)
    drive.add_argument("--device", type=int, default=1)
    drive.add_argument("--max-gas", type=float, default=0.45)
    drive.add_argument("--max-brake", type=float, default=0.55)
    drive.add_argument("--max-steer", type=float, default=0.75)
    drive.add_argument("--route-error-abort", type=float, default=12.0)
    drive.add_argument("--stop-after-wraps", type=int, default=0, help="Stop after this many route index wraps, 0 means manual Ctrl+C")
    drive.add_argument("--stop-after-seconds", type=float, default=0.0, help="Stop with finish braking after this many seconds, 0 disables")
    drive.add_argument("--abort-invalid-lap", action="store_true", help="Brake and stop if an already-valid lap becomes invalid")
    drive.add_argument("--finish-brake", type=float, default=0.80, help="Brake command used after the final route wrap")
    drive.add_argument("--finish-stop-speed", type=float, default=0.3, help="Exit after finish braking once speed is below this km/h")
    drive.add_argument("--finish-stop-timeout", type=float, default=10.0, help="Maximum seconds to keep finish braking")
    drive.add_argument("--speed-scale", type=float, default=1.0, help="Scale route target speeds, 1.0 means recorded speed")
    drive.add_argument("--speed-cap", type=float, default=0.0, help="Optional global target speed cap in km/h, 0 disables")
    drive.add_argument("--auto-recover", action="store_true", help="Before driving, automatically recover to a test-ready pose")
    drive.add_argument("--auto-recover-log", type=Path, help="Recovery JSONL log; defaults next to --log")
    drive.add_argument("--auto-recover-summary", type=Path, help="Recovery summary JSON; defaults next to the recovery log")
    drive.add_argument("--auto-recover-timeout", type=float, default=60.0)
    drive.add_argument("--auto-recover-speed", type=float, default=18.0)
    drive.add_argument("--auto-recover-max-error", type=float, default=30.0)
    drive.add_argument("--auto-recover-ready-error", type=float, default=0.80)
    drive.add_argument("--auto-recover-ready-heading", type=float, default=10.0)
    drive.add_argument("--auto-recover-ready-speed", type=float, default=0.3)
    drive.add_argument("--auto-recover-clearance-check", type=float, default=4.0)
    drive.add_argument("--auto-recover-assume-clear", action="store_true")
    drive.add_argument("--auto-recover-reverse", action="store_true", help="Allow reverse attempts if forward recovery is blocked")
    drive.add_argument("--auto-recover-obstacle-timeout", type=float, default=8.0)
    drive.add_argument("--auto-recover-reverse-attempts", type=int, default=4)
    drive.add_argument("--auto-recover-reverse-duration", type=float, default=4.0)
    drive.add_argument("--auto-recover-reverse-speed", type=float, default=5.0)
    drive.add_argument("--drive-recover-timeout", type=float, default=2.0, help="Trigger in-run recovery after this many seconds of low-speed throttle mismatch")
    drive.add_argument("--drive-recover-min-gas", type=float, default=0.25)
    drive.add_argument("--drive-recover-max-speed", type=float, default=12.0)
    drive.add_argument("--drive-recover-min-error", type=float, default=2.5)
    _add_steer_stability_args(drive)

    recover = sub.add_parser("recover-pose", help="Creep back to the route and stop in a test-ready pose")
    recover.add_argument("--route", type=Path, required=True)
    recover.add_argument("--open-route", action="store_true", help="Treat the route as open instead of closed")
    recover.add_argument("--log", type=Path)
    recover.add_argument("--summary", type=Path, help="Write final recovery result JSON; defaults next to --log")
    recover.add_argument("--device", type=int, default=1)
    recover.add_argument("--timeout", type=float, default=60.0)
    recover.add_argument("--recovery-speed", type=float, default=16.0)
    recover.add_argument("--max-route-error", type=float, default=30.0)
    recover.add_argument("--ready-error", type=float, default=0.80)
    recover.add_argument("--ready-heading-deg", type=float, default=10.0)
    recover.add_argument("--ready-speed", type=float, default=0.3)
    recover.add_argument("--clearance-check-error", type=float, default=4.0)
    recover.add_argument("--assume-clear", action="store_true")
    recover.add_argument("--settle-brake", type=float, default=0.55)
    recover.add_argument("--launch-speed", type=float, default=3.0)
    recover.add_argument("--launch-gas", type=float, default=0.45)
    recover.add_argument("--allow-reverse-recovery", action="store_true")
    recover.add_argument("--reverse-attempts", type=int, default=2, help="Maximum reverse attempts during recovery")
    recover.add_argument("--reverse-duration", type=float, default=2.0)
    recover.add_argument("--reverse-gas", type=float, default=0.30)
    recover.add_argument("--reverse-speed", type=float, default=4.0)
    recover.add_argument("--align-heading-deg", type=float, default=55.0)
    recover.add_argument("--align-speed", type=float, default=7.0)
    recover.add_argument("--align-gas", type=float, default=0.20)
    recover.add_argument("--align-brake", type=float, default=0.0)
    recover.add_argument("--max-gas", type=float, default=0.22)
    recover.add_argument("--max-brake", type=float, default=0.60)
    recover.add_argument("--max-steer", type=float, default=0.55)
    recover.add_argument("--obstacle-timeout", type=float, default=8.0)
    recover.add_argument("--obstacle-min-speed", type=float, default=2.0)
    recover.add_argument("--obstacle-min-error-improvement", type=float, default=1.0)
    recover.add_argument("--obstacle-max-error-growth", type=float, default=1.5)
    recover.add_argument("--print-interval", type=float, default=0.25)
    _add_steer_stability_args(recover)

    pit = sub.add_parser("pit-exit", help="Follow a pit route, then switch to the main route")
    pit.add_argument("--pit-route", type=Path, required=True)
    pit.add_argument("--main-route", type=Path, required=True)
    pit.add_argument("--log", type=Path)
    pit.add_argument("--device", type=int, default=1)
    pit.add_argument("--pit-speed", type=float, default=48.0)

    opt = sub.add_parser("optimize-route", help="Legacy baseline: create a stability-biased route from a drive log")
    opt.add_argument("--route", type=Path, required=True)
    opt.add_argument("--log", type=Path, required=True)
    opt.add_argument("--output", type=Path, required=True)

    opt_line = sub.add_parser("optimize-line", help="Legacy baseline: create a conservatively shifted route line from a drive log")
    opt_line.add_argument("--route", type=Path, required=True)
    opt_line.add_argument("--log", type=Path, required=True)
    opt_line.add_argument("--output", type=Path, required=True)
    opt_line.add_argument("--gain", type=float, default=0.22)
    opt_line.add_argument("--max-shift", type=float, default=0.35)
    opt_line.add_argument("--min-error", type=float, default=0.18)
    opt_line.add_argument("--min-samples", type=int, default=5)
    opt_line.add_argument("--smooth-radius", type=int, default=8)
    opt_line.add_argument("--include-range", action="append", default=[], help="Only optimize route indices in START:END; can be repeated")
    opt_line.add_argument("--exclude-range", action="append", default=[], help="Skip route indices in START:END; can be repeated")

    opt_lap = sub.add_parser("optimize-lap", help="Legacy baseline: create a line and speed optimized route from a drive log")
    opt_lap.add_argument("--route", type=Path, required=True)
    opt_lap.add_argument("--log", type=Path, required=True)
    opt_lap.add_argument("--output", type=Path, required=True)
    opt_lap.add_argument("--line-gain", type=float, default=0.30)
    opt_lap.add_argument("--max-shift", type=float, default=0.30)
    opt_lap.add_argument("--min-error", type=float, default=0.16)
    opt_lap.add_argument("--min-samples", type=int, default=5)
    opt_lap.add_argument("--line-smooth-radius", type=int, default=10)
    opt_lap.add_argument("--speed-up-gain", type=float, default=0.0012)
    opt_lap.add_argument("--max-speed-up", type=float, default=0.03)
    opt_lap.add_argument("--max-speed-down", type=float, default=0.08)
    opt_lap.add_argument("--risk-error", type=float, default=1.80, help="Route error treated as high-risk for speed reduction")
    opt_lap.add_argument("--risk-avg-error", type=float, default=1.20, help="Average route error treated as high-risk for speed reduction")
    opt_lap.add_argument("--speed-smooth-radius", type=int, default=10)
    opt_lap.add_argument("--include-range", action="append", default=[], help="Only optimize route indices in START:END; can be repeated")
    opt_lap.add_argument("--exclude-range", action="append", default=[], help="Skip route indices in START:END; can be repeated")

    transfer_speed = sub.add_parser("transfer-speed-profile", help="Copy a reference route speed profile onto another route line")
    transfer_speed.add_argument("--route", type=Path, required=True)
    transfer_speed.add_argument("--reference-route", type=Path, required=True)
    transfer_speed.add_argument("--output", type=Path, required=True)

    cap_speed = sub.add_parser("cap-speed-profile", help="Cap route speeds with a reference route in selected index ranges")
    cap_speed.add_argument("--route", type=Path, required=True)
    cap_speed.add_argument("--reference-route", type=Path, required=True)
    cap_speed.add_argument("--output", type=Path, required=True)
    cap_speed.add_argument("--range", action="append", default=[], help="Cap route indices in START:END; can be repeated")

    physics_speed = sub.add_parser("generate-speed-profile", help="Generate a curvature/brake/accel-limited route speed profile")
    physics_speed.add_argument("--route", type=Path, required=True)
    physics_speed.add_argument("--output", type=Path, required=True)
    physics_speed.add_argument("--lat-accel", type=float, default=0.0, help="Lateral accel limit in m/s^2; 0 estimates from the input route")
    physics_speed.add_argument("--lat-percentile", type=float, default=0.92, help="Input-route lateral acceleration percentile used when --lat-accel is 0")
    physics_speed.add_argument("--lat-scale", type=float, default=0.92, help="Safety scale applied to estimated lateral acceleration")
    physics_speed.add_argument("--brake-accel", type=float, default=8.5, help="Usable braking deceleration in m/s^2")
    physics_speed.add_argument("--accel", type=float, default=4.0, help="Usable forward acceleration in m/s^2")
    physics_speed.add_argument("--min-speed", type=float, default=40.0, help="Minimum generated speed in km/h")
    physics_speed.add_argument("--max-speed", type=float, default=0.0, help="Maximum generated speed in km/h; 0 uses input route max")
    physics_speed.add_argument("--curvature-epsilon", type=float, default=1e-4)
    physics_speed.add_argument("--smooth-radius", type=int, default=5, help="Circular speed smoothing radius in points")

    analyze_route_cmd = sub.add_parser("analyze-route", help="Estimate target lap time from a route speed profile")
    analyze_route_cmd.add_argument("--route", type=Path, required=True)
    analyze_route_cmd.add_argument("--open-route", action="store_true", help="Treat the route as open instead of closed")
    analyze_route_cmd.add_argument("--speed-scale", type=float, default=1.0)
    analyze_route_cmd.add_argument("--speed-cap", type=float, default=0.0)

    analyze_log_cmd = sub.add_parser("analyze-log", help="Summarize a drive JSONL log")
    analyze_log_cmd.add_argument("--log", type=Path, required=True)
    analyze_log_cmd.add_argument("--loop-hz", type=float, default=30.0)

    analyze_loss_cmd = sub.add_parser("analyze-lap-loss", help="Compare a completed log lap against route target time")
    analyze_loss_cmd.add_argument("--route", type=Path, required=True)
    analyze_loss_cmd.add_argument("--log", type=Path, required=True)
    analyze_loss_cmd.add_argument("--bins", type=int, default=24)
    analyze_loss_cmd.add_argument("--top", type=int, default=8)
    analyze_loss_cmd.add_argument("--loop-hz", type=float, default=30.0)
    analyze_loss_cmd.add_argument("--speed-scale", type=float, default=1.0)
    analyze_loss_cmd.add_argument("--speed-cap", type=float, default=0.0)
    analyze_loss_cmd.add_argument(
        "--max-valid-route-error",
        type=float,
        default=0.0,
        help="Reject a complete lap if any row exceeds this route error; 0 disables",
    )

    return parser


class StopFlag:
    def __init__(self) -> None:
        self.stop = False

    def install(self) -> None:
        def handler(_signum, _frame) -> None:
            self.stop = True

        signal.signal(signal.SIGINT, handler)
        signal.signal(signal.SIGTERM, handler)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = DriveConfig(loop_hz=args.loop_hz)

    if args.command == "probe-telemetry":
        return probe_telemetry(config)
    if args.command == "test-vjoy":
        return test_vjoy_response(args, config)
    if args.command == "record-route":
        return record_route(args, config)
    if args.command == "preprocess-route":
        route = Route.load(args.route, closed=not args.open_route)
        points = preprocess_route(
            route,
            spacing_m=args.spacing,
            smooth_radius_m=args.smooth_radius,
            smooth_speed_radius_m=args.smooth_speed_radius,
        )
        Route.save(args.output, points)
        print(f"Wrote preprocessed route with {len(points)} points: {args.output}")
        return 0
    if args.command == "import-raceline":
        count = import_raceline_to_route(
            args.input,
            args.output,
            default_gear=args.default_gear,
            default_rpm=args.default_rpm,
            speed_scale=args.speed_scale,
        )
        print(f"Wrote imported planner-v2 route with {count} points: {args.output}")
        return 0
    if args.command == "resample-raceline":
        count = resample_raceline_to_route(
            args.input,
            args.output,
            spacing_m=args.spacing,
            default_gear=args.default_gear,
            default_rpm=args.default_rpm,
            speed_scale=args.speed_scale,
        )
        print(f"Wrote resampled planner-v2 route with {count} points: {args.output}")
        return 0
    if args.command == "dry-run":
        config = DriveConfig(
            loop_hz=args.loop_hz,
            finish_brake=args.finish_brake,
            finish_stop_speed_kmh=args.finish_stop_speed,
            finish_stop_timeout_s=args.finish_stop_timeout,
            target_speed_scale=args.speed_scale,
            target_speed_cap_kmh=args.speed_cap,
            steer_controller=args.steer_controller,
            heading_steer_gain=args.heading_steer_gain,
            heading_lookahead_m=args.heading_lookahead,
            stanley_cross_track_gain=args.stanley_gain,
            stanley_lateral_damping_gain=args.stanley_lateral_damping,
            stanley_softening_speed_ms=args.stanley_softening,
            stanley_curvature_feedforward_gain=args.stanley_curvature_feedforward,
            stanley_low_speed_cross_track_scale=args.stanley_low_speed_cross_track_scale,
            stanley_low_speed_max_kmh=args.stanley_low_speed_max_speed,
            stanley_low_speed_min_error_m=args.stanley_low_speed_min_error,
            hybrid_blend_max_kmh=args.hybrid_blend_max_speed,
            hybrid_blend_min_error_m=args.hybrid_blend_min_error,
            hybrid_blend_full_error_m=args.hybrid_blend_full_error,
            hybrid_pure_pursuit_weight=args.hybrid_pure_pursuit_weight,
            hybrid_tracking_lookahead_min_m=args.hybrid_lookahead_min,
            hybrid_tracking_lookahead_max_m=args.hybrid_lookahead_max,
            hybrid_tracking_lookahead_speed_gain=args.hybrid_lookahead_gain,
            hybrid_lateral_error_gain=args.hybrid_lateral_gain,
            hybrid_lateral_error_limit=args.hybrid_lateral_limit,
            speed_lookahead_min_m=args.speed_lookahead_min,
            speed_lookahead_max_m=args.speed_lookahead_max,
            speed_lookahead_gain=args.speed_lookahead_gain,
            exit_throttle_lookahead_m=args.exit_throttle_lookahead,
            exit_throttle_probe_m=args.exit_throttle_probe,
            exit_throttle_min_rise_kmh=args.exit_throttle_min_rise,
            exit_throttle_min_target_gain_kmh=args.exit_throttle_min_target_gain,
            accel_full_gas_lookahead_m=args.accel_full_gas_lookahead,
            accel_full_gas_min_rise_kmh=args.accel_full_gas_min_rise,
            accel_full_gas_overspeed_kmh=args.accel_full_gas_overspeed,
            accel_full_gas_max_error_m=args.accel_full_gas_max_error,
            no_brake_ranges=tuple(_parse_index_ranges(args.no_brake_range)),
            no_brake_max_route_error_m=args.no_brake_max_route_error,
            no_brake_max_overspeed_kmh=args.no_brake_max_overspeed,
            no_brake_min_gas=args.no_brake_min_gas,
            gas_cap_ranges=tuple(_parse_gas_cap_ranges(args.gas_cap_range)),
            steer_cap_ranges=tuple(_parse_steer_cap_ranges(args.steer_cap_range)),
            lateral_guard_ranges=tuple(_parse_lateral_guard_ranges(args.lateral_guard_range)),
            predictive_lateral_guard_ranges=tuple(
                _parse_predictive_lateral_guard_ranges(args.predictive_lateral_guard_range)
            ),
            speed_kp=args.speed_kp,
            speed_ki=args.speed_ki,
            speed_kd=args.speed_kd,
            longitudinal_controller=args.longitudinal_controller,
            accel_feedforward_gain=args.accel_feedforward,
            accel_speed_kp=args.accel_speed_kp,
            accel_speed_kd=args.accel_speed_kd,
            throttle_accel_ms2=args.throttle_accel,
            brake_decel_ms2=args.brake_decel,
            accel_deadband_ms2=args.accel_deadband,
            brake_accel_deadband_ms2=args.brake_accel_deadband,
            accel_no_brake_under_target_kmh=args.accel_no_brake_under_target,
            speed_deadband_kmh=args.speed_deadband,
            brake_deadband_kmh=args.brake_deadband,
            brake_gain=args.brake_gain,
            full_gas_error_kmh=args.full_gas_error,
            error_slowdown_start_m=args.error_slowdown_start,
            error_throttle_cut_m=args.error_throttle_cut,
            error_throttle_min_gas=args.error_throttle_min_gas,
            error_throttle_min_gas_speed_error_kmh=args.error_throttle_min_gas_speed_error,
            error_brake_start_m=args.error_brake_start,
            error_brake_gain=args.error_brake_gain,
            error_brake_min_speed_kmh=args.error_brake_min_speed,
            capture_max_gas=args.capture_max_gas,
            capture_max_steer=args.capture_max_steer,
            capture_heading_abort_rad=args.capture_heading_abort,
            posture_corner_grace_speed_kmh=args.posture_corner_grace_speed,
            posture_route_error_grace_m=args.posture_route_error_grace,
            posture_severe_heading_error_rad=args.posture_severe_heading_error,
            posture_severe_slip_angle_rad=args.posture_severe_slip_angle,
            posture_severe_yaw_rate_rad_s=args.posture_severe_yaw_rate,
            allow_downshift=args.allow_downshift,
            follow_route_gears=args.follow_route_gears,
            speed_gear_assist=args.speed_gear_assist,
            route_gear_min_speed_kmh=args.route_gear_min_speed,
            max_gear=args.max_gear,
            gas_rise_rate_per_s=args.gas_rise_rate,
            gas_fall_rate_per_s=args.gas_fall_rate,
            brake_rise_rate_per_s=args.brake_rise_rate,
            brake_fall_rate_per_s=args.brake_fall_rate,
            gas_after_brake_deadband_kmh=args.gas_after_brake_deadband,
            brake_after_gas_deadband_kmh=args.brake_after_gas_deadband,
            steer_deadband=args.steer_deadband,
            steer_lateral_deadband_m=args.steer_lateral_deadband,
            steer_flip_deadband=args.steer_flip_deadband,
            steer_smoothing=args.steer_smoothing,
            steer_high_speed_min_kmh=args.steer_high_speed_min,
            steer_high_speed_deadband=args.steer_high_speed_deadband,
            steer_high_speed_lateral_deadband_m=args.steer_high_speed_lateral_deadband,
            steer_high_speed_deadband_max_curvature=args.steer_high_speed_deadband_max_curvature,
            steer_high_speed_deadband_lookahead_m=args.steer_high_speed_deadband_lookahead,
            steer_rate_limit_per_s=args.steer_rate_limit,
            steer_rate_limit_bypass_error_m=args.steer_rate_limit_bypass_error,
            steer_rate_limit_bypass_steer=args.steer_rate_limit_bypass_steer,
            steer_rate_limit_bypass_per_s=args.steer_rate_limit_bypass,
            recovery_steer_rate_limit_per_s=args.recovery_steer_rate_limit,
        )
        config = _apply_control_profile(config, args)
        return run_route(args, config, write_vjoy=False)
    if args.command == "drive-route":
        config = DriveConfig(
            loop_hz=args.loop_hz,
            max_gas=args.max_gas,
            max_brake=args.max_brake,
            max_steer=args.max_steer,
            route_error_abort_m=args.route_error_abort,
            drive_recover_timeout_s=args.drive_recover_timeout,
            drive_recover_min_gas=args.drive_recover_min_gas,
            drive_recover_max_speed_kmh=args.drive_recover_max_speed,
            drive_recover_min_route_error_m=args.drive_recover_min_error,
            finish_brake=args.finish_brake,
            finish_stop_speed_kmh=args.finish_stop_speed,
            finish_stop_timeout_s=args.finish_stop_timeout,
            target_speed_scale=args.speed_scale,
            target_speed_cap_kmh=args.speed_cap,
            steer_controller=args.steer_controller,
            heading_steer_gain=args.heading_steer_gain,
            heading_lookahead_m=args.heading_lookahead,
            stanley_cross_track_gain=args.stanley_gain,
            stanley_lateral_damping_gain=args.stanley_lateral_damping,
            stanley_softening_speed_ms=args.stanley_softening,
            stanley_curvature_feedforward_gain=args.stanley_curvature_feedforward,
            stanley_low_speed_cross_track_scale=args.stanley_low_speed_cross_track_scale,
            stanley_low_speed_max_kmh=args.stanley_low_speed_max_speed,
            stanley_low_speed_min_error_m=args.stanley_low_speed_min_error,
            hybrid_blend_max_kmh=args.hybrid_blend_max_speed,
            hybrid_blend_min_error_m=args.hybrid_blend_min_error,
            hybrid_blend_full_error_m=args.hybrid_blend_full_error,
            hybrid_pure_pursuit_weight=args.hybrid_pure_pursuit_weight,
            hybrid_tracking_lookahead_min_m=args.hybrid_lookahead_min,
            hybrid_tracking_lookahead_max_m=args.hybrid_lookahead_max,
            hybrid_tracking_lookahead_speed_gain=args.hybrid_lookahead_gain,
            hybrid_lateral_error_gain=args.hybrid_lateral_gain,
            hybrid_lateral_error_limit=args.hybrid_lateral_limit,
            speed_lookahead_min_m=args.speed_lookahead_min,
            speed_lookahead_max_m=args.speed_lookahead_max,
            speed_lookahead_gain=args.speed_lookahead_gain,
            exit_throttle_lookahead_m=args.exit_throttle_lookahead,
            exit_throttle_probe_m=args.exit_throttle_probe,
            exit_throttle_min_rise_kmh=args.exit_throttle_min_rise,
            exit_throttle_min_target_gain_kmh=args.exit_throttle_min_target_gain,
            accel_full_gas_lookahead_m=args.accel_full_gas_lookahead,
            accel_full_gas_min_rise_kmh=args.accel_full_gas_min_rise,
            accel_full_gas_overspeed_kmh=args.accel_full_gas_overspeed,
            accel_full_gas_max_error_m=args.accel_full_gas_max_error,
            no_brake_ranges=tuple(_parse_index_ranges(args.no_brake_range)),
            no_brake_max_route_error_m=args.no_brake_max_route_error,
            no_brake_max_overspeed_kmh=args.no_brake_max_overspeed,
            no_brake_min_gas=args.no_brake_min_gas,
            gas_cap_ranges=tuple(_parse_gas_cap_ranges(args.gas_cap_range)),
            steer_cap_ranges=tuple(_parse_steer_cap_ranges(args.steer_cap_range)),
            lateral_guard_ranges=tuple(_parse_lateral_guard_ranges(args.lateral_guard_range)),
            predictive_lateral_guard_ranges=tuple(
                _parse_predictive_lateral_guard_ranges(args.predictive_lateral_guard_range)
            ),
            speed_kp=args.speed_kp,
            speed_ki=args.speed_ki,
            speed_kd=args.speed_kd,
            longitudinal_controller=args.longitudinal_controller,
            accel_feedforward_gain=args.accel_feedforward,
            accel_speed_kp=args.accel_speed_kp,
            accel_speed_kd=args.accel_speed_kd,
            throttle_accel_ms2=args.throttle_accel,
            brake_decel_ms2=args.brake_decel,
            accel_deadband_ms2=args.accel_deadband,
            brake_accel_deadband_ms2=args.brake_accel_deadband,
            accel_no_brake_under_target_kmh=args.accel_no_brake_under_target,
            speed_deadband_kmh=args.speed_deadband,
            brake_deadband_kmh=args.brake_deadband,
            brake_gain=args.brake_gain,
            full_gas_error_kmh=args.full_gas_error,
            error_slowdown_start_m=args.error_slowdown_start,
            error_throttle_cut_m=args.error_throttle_cut,
            error_throttle_min_gas=args.error_throttle_min_gas,
            error_throttle_min_gas_speed_error_kmh=args.error_throttle_min_gas_speed_error,
            error_brake_start_m=args.error_brake_start,
            error_brake_gain=args.error_brake_gain,
            error_brake_min_speed_kmh=args.error_brake_min_speed,
            capture_max_gas=args.capture_max_gas,
            capture_max_steer=args.capture_max_steer,
            capture_heading_abort_rad=args.capture_heading_abort,
            posture_corner_grace_speed_kmh=args.posture_corner_grace_speed,
            posture_route_error_grace_m=args.posture_route_error_grace,
            posture_severe_heading_error_rad=args.posture_severe_heading_error,
            posture_severe_slip_angle_rad=args.posture_severe_slip_angle,
            posture_severe_yaw_rate_rad_s=args.posture_severe_yaw_rate,
            allow_downshift=args.allow_downshift,
            follow_route_gears=args.follow_route_gears,
            speed_gear_assist=args.speed_gear_assist,
            route_gear_min_speed_kmh=args.route_gear_min_speed,
            max_gear=args.max_gear,
            gas_rise_rate_per_s=args.gas_rise_rate,
            gas_fall_rate_per_s=args.gas_fall_rate,
            brake_rise_rate_per_s=args.brake_rise_rate,
            brake_fall_rate_per_s=args.brake_fall_rate,
            gas_after_brake_deadband_kmh=args.gas_after_brake_deadband,
            brake_after_gas_deadband_kmh=args.brake_after_gas_deadband,
            steer_deadband=args.steer_deadband,
            steer_lateral_deadband_m=args.steer_lateral_deadband,
            steer_flip_deadband=args.steer_flip_deadband,
            steer_smoothing=args.steer_smoothing,
            steer_high_speed_min_kmh=args.steer_high_speed_min,
            steer_high_speed_deadband=args.steer_high_speed_deadband,
            steer_high_speed_lateral_deadband_m=args.steer_high_speed_lateral_deadband,
            steer_high_speed_deadband_max_curvature=args.steer_high_speed_deadband_max_curvature,
            steer_high_speed_deadband_lookahead_m=args.steer_high_speed_deadband_lookahead,
            steer_rate_limit_per_s=args.steer_rate_limit,
            steer_rate_limit_bypass_error_m=args.steer_rate_limit_bypass_error,
            steer_rate_limit_bypass_steer=args.steer_rate_limit_bypass_steer,
            steer_rate_limit_bypass_per_s=args.steer_rate_limit_bypass,
            recovery_steer_rate_limit_per_s=args.recovery_steer_rate_limit,
        )
        config = _apply_control_profile(config, args)
        return run_route(args, config, write_vjoy=True)
    if args.command == "recover-pose":
        config = DriveConfig(
            loop_hz=args.loop_hz,
            max_gas=args.max_gas,
            max_brake=args.max_brake,
            max_steer=args.max_steer,
            route_error_abort_m=args.max_route_error,
            target_speed_cap_kmh=args.recovery_speed,
            capture_speed_cap_kmh=args.recovery_speed,
            capture_max_gas=args.max_gas,
            capture_max_steer=args.max_steer,
            capture_heading_abort_rad=math.pi,
            capture_release_speed_kmh=args.recovery_speed + 5.0,
            error_throttle_cut_min_speed_kmh=args.recovery_speed + 10.0,
            error_brake_min_speed_kmh=args.recovery_speed + 10.0,
            steer_controller=args.steer_controller,
            heading_steer_gain=args.heading_steer_gain,
            heading_lookahead_m=args.heading_lookahead,
            stanley_cross_track_gain=args.stanley_gain,
            stanley_lateral_damping_gain=args.stanley_lateral_damping,
            stanley_softening_speed_ms=args.stanley_softening,
            stanley_curvature_feedforward_gain=args.stanley_curvature_feedforward,
            stanley_low_speed_cross_track_scale=args.stanley_low_speed_cross_track_scale,
            stanley_low_speed_max_kmh=args.stanley_low_speed_max_speed,
            stanley_low_speed_min_error_m=args.stanley_low_speed_min_error,
            hybrid_blend_max_kmh=args.hybrid_blend_max_speed,
            hybrid_blend_min_error_m=args.hybrid_blend_min_error,
            hybrid_blend_full_error_m=args.hybrid_blend_full_error,
            hybrid_pure_pursuit_weight=args.hybrid_pure_pursuit_weight,
            hybrid_tracking_lookahead_min_m=args.hybrid_lookahead_min,
            hybrid_tracking_lookahead_max_m=args.hybrid_lookahead_max,
            hybrid_tracking_lookahead_speed_gain=args.hybrid_lookahead_gain,
            hybrid_lateral_error_gain=args.hybrid_lateral_gain,
            hybrid_lateral_error_limit=args.hybrid_lateral_limit,
            speed_lookahead_min_m=args.speed_lookahead_min,
            speed_lookahead_max_m=args.speed_lookahead_max,
            speed_lookahead_gain=args.speed_lookahead_gain,
            exit_throttle_lookahead_m=args.exit_throttle_lookahead,
            exit_throttle_probe_m=args.exit_throttle_probe,
            exit_throttle_min_rise_kmh=args.exit_throttle_min_rise,
            exit_throttle_min_target_gain_kmh=args.exit_throttle_min_target_gain,
            accel_full_gas_lookahead_m=args.accel_full_gas_lookahead,
            accel_full_gas_min_rise_kmh=args.accel_full_gas_min_rise,
            accel_full_gas_overspeed_kmh=args.accel_full_gas_overspeed,
            accel_full_gas_max_error_m=args.accel_full_gas_max_error,
            no_brake_ranges=tuple(_parse_index_ranges(args.no_brake_range)),
            no_brake_max_route_error_m=args.no_brake_max_route_error,
            no_brake_max_overspeed_kmh=args.no_brake_max_overspeed,
            no_brake_min_gas=args.no_brake_min_gas,
            gas_cap_ranges=tuple(_parse_gas_cap_ranges(args.gas_cap_range)),
            steer_cap_ranges=tuple(_parse_steer_cap_ranges(args.steer_cap_range)),
            lateral_guard_ranges=tuple(_parse_lateral_guard_ranges(args.lateral_guard_range)),
            predictive_lateral_guard_ranges=tuple(
                _parse_predictive_lateral_guard_ranges(args.predictive_lateral_guard_range)
            ),
            speed_kp=args.speed_kp,
            speed_ki=args.speed_ki,
            speed_kd=args.speed_kd,
            longitudinal_controller=args.longitudinal_controller,
            accel_feedforward_gain=args.accel_feedforward,
            accel_speed_kp=args.accel_speed_kp,
            accel_speed_kd=args.accel_speed_kd,
            throttle_accel_ms2=args.throttle_accel,
            brake_decel_ms2=args.brake_decel,
            accel_deadband_ms2=args.accel_deadband,
            brake_accel_deadband_ms2=args.brake_accel_deadband,
            accel_no_brake_under_target_kmh=args.accel_no_brake_under_target,
            speed_deadband_kmh=args.speed_deadband,
            brake_deadband_kmh=args.brake_deadband,
            brake_gain=args.brake_gain,
            full_gas_error_kmh=args.full_gas_error,
            error_slowdown_start_m=args.error_slowdown_start,
            error_throttle_cut_m=args.error_throttle_cut,
            error_brake_start_m=args.error_brake_start,
            error_brake_gain=args.error_brake_gain,
            posture_corner_grace_speed_kmh=args.posture_corner_grace_speed,
            posture_route_error_grace_m=args.posture_route_error_grace,
            posture_severe_heading_error_rad=args.posture_severe_heading_error,
            posture_severe_slip_angle_rad=args.posture_severe_slip_angle,
            posture_severe_yaw_rate_rad_s=args.posture_severe_yaw_rate,
            allow_downshift=args.allow_downshift,
            follow_route_gears=args.follow_route_gears,
            speed_gear_assist=args.speed_gear_assist,
            route_gear_min_speed_kmh=args.route_gear_min_speed,
            max_gear=args.max_gear,
            gas_rise_rate_per_s=args.gas_rise_rate,
            gas_fall_rate_per_s=args.gas_fall_rate,
            brake_rise_rate_per_s=args.brake_rise_rate,
            brake_fall_rate_per_s=args.brake_fall_rate,
            gas_after_brake_deadband_kmh=args.gas_after_brake_deadband,
            brake_after_gas_deadband_kmh=args.brake_after_gas_deadband,
            steer_deadband=args.steer_deadband,
            steer_lateral_deadband_m=args.steer_lateral_deadband,
            steer_flip_deadband=args.steer_flip_deadband,
            steer_smoothing=args.steer_smoothing,
            steer_high_speed_min_kmh=args.steer_high_speed_min,
            steer_high_speed_deadband=args.steer_high_speed_deadband,
            steer_high_speed_lateral_deadband_m=args.steer_high_speed_lateral_deadband,
            steer_high_speed_deadband_max_curvature=args.steer_high_speed_deadband_max_curvature,
            steer_high_speed_deadband_lookahead_m=args.steer_high_speed_deadband_lookahead,
            steer_rate_limit_per_s=args.steer_rate_limit,
            steer_rate_limit_bypass_error_m=args.steer_rate_limit_bypass_error,
            steer_rate_limit_bypass_steer=args.steer_rate_limit_bypass_steer,
            steer_rate_limit_bypass_per_s=args.steer_rate_limit_bypass,
            recovery_steer_rate_limit_per_s=args.recovery_steer_rate_limit,
        )
        config = _apply_control_profile(config, args)
        return recover_pose(args, config)
    if args.command == "pit-exit":
        config = DriveConfig(loop_hz=args.loop_hz, pit_speed_kmh=args.pit_speed)
        return run_pit_exit(args, config)
    if args.command == "optimize-route":
        count = optimize_stability(args.route, args.log, args.output)
        print(f"Wrote optimized route with {count} points: {args.output}")
        return 0
    if args.command == "optimize-line":
        count = optimize_line(
            args.route,
            args.log,
            args.output,
            gain=args.gain,
            max_shift_m=args.max_shift,
            min_abs_error_m=args.min_error,
            min_samples=args.min_samples,
            smooth_radius=args.smooth_radius,
            include_ranges=_parse_index_ranges(args.include_range),
            exclude_ranges=_parse_index_ranges(args.exclude_range),
        )
        print(f"Wrote line-optimized route with {count} points: {args.output}")
        return 0
    if args.command == "optimize-lap":
        count = optimize_lap_profile(
            args.route,
            args.log,
            args.output,
            line_gain=args.line_gain,
            max_shift_m=args.max_shift,
            min_abs_error_m=args.min_error,
            min_samples=args.min_samples,
            line_smooth_radius=args.line_smooth_radius,
            speed_up_gain=args.speed_up_gain,
            max_speed_up=args.max_speed_up,
            max_speed_down=args.max_speed_down,
            risk_error_m=args.risk_error,
            risk_avg_error_m=args.risk_avg_error,
            speed_smooth_radius=args.speed_smooth_radius,
            include_ranges=_parse_index_ranges(args.include_range),
            exclude_ranges=_parse_index_ranges(args.exclude_range),
        )
        print(f"Wrote lap-optimized route with {count} points: {args.output}")
        return 0
    if args.command == "transfer-speed-profile":
        count = transfer_speed_profile(args.route, args.reference_route, args.output)
        print(f"Wrote route with transferred speed profile and {count} points: {args.output}")
        return 0
    if args.command == "cap-speed-profile":
        count = cap_speed_profile(args.route, args.reference_route, args.output, ranges=_parse_index_ranges(args.range))
        print(f"Wrote speed-capped route with {count} points: {args.output}")
        return 0
    if args.command == "generate-speed-profile":
        count = generate_physics_speed_profile(
            args.route,
            args.output,
            lateral_accel_ms2=args.lat_accel,
            lateral_accel_percentile=args.lat_percentile,
            lateral_accel_scale=args.lat_scale,
            brake_accel_ms2=args.brake_accel,
            accel_ms2=args.accel,
            min_speed_kmh=args.min_speed,
            max_speed_kmh=args.max_speed,
            curvature_epsilon=args.curvature_epsilon,
            smooth_radius=args.smooth_radius,
        )
        print(f"Wrote physics speed profile with {count} points: {args.output}")
        return 0
    if args.command == "analyze-route":
        return analyze_route(args)
    if args.command == "analyze-log":
        return analyze_log(args)
    if args.command == "analyze-lap-loss":
        return analyze_lap_loss(args)
    raise AssertionError(args.command)


def _add_steer_stability_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--control-profile", choices=("legacy", "planner-v2"), default="legacy", help="Apply a preset control semantics profile")
    parser.add_argument("--steer-controller", choices=("stanley", "pure-pursuit", "hybrid"), default="stanley")
    parser.add_argument("--heading-steer-gain", type=float, default=0.85, help="Stanley heading-error steering gain")
    parser.add_argument("--heading-lookahead", type=float, default=10.0, help="Meters ahead used to smooth route heading")
    parser.add_argument("--stanley-gain", type=float, default=1.10, help="Stanley cross-track steering gain")
    parser.add_argument("--stanley-lateral-damping", type=float, default=0.35, help="Stanley damping for lateral error rate")
    parser.add_argument("--stanley-softening", type=float, default=9.0, help="Stanley softening speed in m/s")
    parser.add_argument("--stanley-curvature-feedforward", type=float, default=0.6, help="Scale route-curvature steering feedforward for Stanley; 0 disables")
    parser.add_argument("--stanley-low-speed-cross-track-scale", type=float, default=1.0, help="Scale Stanley cross-track gain below --stanley-low-speed-max-speed when route error is large")
    parser.add_argument("--stanley-low-speed-max-speed", type=float, default=95.0, help="Maximum speed for low-speed Stanley cross-track scaling")
    parser.add_argument("--stanley-low-speed-min-error", type=float, default=0.45, help="Minimum lateral route error for low-speed Stanley cross-track scaling")
    parser.add_argument("--hybrid-blend-max-speed", type=float, default=95.0, help="Maximum speed where hybrid steering blends in short-lookahead pure pursuit")
    parser.add_argument("--hybrid-blend-min-error", type=float, default=0.45, help="Minimum route error where hybrid steering blends in short-lookahead pure pursuit")
    parser.add_argument("--hybrid-blend-full-error", type=float, default=1.20, help="Route error where hybrid steering reaches full blend weight")
    parser.add_argument("--hybrid-pure-pursuit-weight", type=float, default=0.70, help="Pure-pursuit weight in hybrid steering when active")
    parser.add_argument("--hybrid-lookahead-min", type=float, default=5.0, help="Minimum hybrid short tracking lookahead in meters")
    parser.add_argument("--hybrid-lookahead-max", type=float, default=14.0, help="Maximum hybrid short tracking lookahead in meters")
    parser.add_argument("--hybrid-lookahead-gain", type=float, default=0.08, help="Hybrid short tracking lookahead meters per km/h")
    parser.add_argument("--hybrid-lateral-gain", type=float, default=0.16, help="Direct lateral-error steering gain for hybrid tracking")
    parser.add_argument("--hybrid-lateral-limit", type=float, default=0.45, help="Maximum direct lateral-error steering correction for hybrid tracking")
    parser.add_argument("--speed-lookahead-min", type=float, default=4.0, help="Minimum speed-target lookahead in meters")
    parser.add_argument("--speed-lookahead-max", type=float, default=24.0, help="Maximum speed-target lookahead in meters")
    parser.add_argument("--speed-lookahead-gain", type=float, default=0.08, help="Speed-target lookahead meters per km/h")
    parser.add_argument("--exit-throttle-lookahead", type=float, default=0.0, help="Use this farther route-speed lookahead on rising exit speed profiles; 0 disables")
    parser.add_argument("--exit-throttle-probe", type=float, default=8.0, help="Short probe distance used to confirm route speed is rising")
    parser.add_argument("--exit-throttle-min-rise", type=float, default=2.0, help="Minimum km/h rise at the short probe before exit throttle anticipation")
    parser.add_argument("--exit-throttle-min-target-gain", type=float, default=2.0, help="Minimum km/h target-speed gain required before applying exit throttle anticipation")
    parser.add_argument("--accel-full-gas-lookahead", type=float, default=0.0, help="Force full gas on rising route-speed profiles within this lookahead; 0 disables")
    parser.add_argument("--accel-full-gas-min-rise", type=float, default=3.0, help="Minimum km/h route-speed rise before acceleration full-gas hold")
    parser.add_argument("--accel-full-gas-overspeed", type=float, default=1.0, help="Allow full-gas hold until current speed is this many km/h over target")
    parser.add_argument("--accel-full-gas-max-error", type=float, default=1.8, help="Maximum lateral route error for acceleration full-gas hold")
    parser.add_argument("--no-brake-range", action="append", default=[], help="Suppress braking and hold gas in route index range START:END when close to route")
    parser.add_argument("--no-brake-max-route-error", type=float, default=1.2, help="Maximum route error for --no-brake-range")
    parser.add_argument("--no-brake-max-overspeed", type=float, default=12.0, help="Maximum overspeed in km/h where --no-brake-range can suppress brake")
    parser.add_argument("--no-brake-min-gas", type=float, default=1.0, help="Minimum gas command while --no-brake-range is active")
    parser.add_argument("--gas-cap-range", action="append", default=[], help="Cap gas in route index range START:END:CAP; can be repeated")
    parser.add_argument("--steer-cap-range", action="append", default=[], help="Clamp steer in route index range START:END:MIN:MAX; can be repeated")
    parser.add_argument("--lateral-guard-range", action="append", default=[], help="Add boundary steering in route index range START:END:MIN_LAT:MAX_LAT:GAIN:LIMIT; can be repeated")
    parser.add_argument("--predictive-lateral-guard-range", action="append", default=[], help="Add predictive boundary steering in route index range START:END:MIN_LAT:MAX_LAT:PREVIEW_S:GAIN:LIMIT; can be repeated")
    parser.add_argument("--disable-track-margin-guard", action="store_true", help="Disable planner-v2 track corridor margin steering guard")
    parser.add_argument("--track-margin-min", type=float, default=0.70, help="Minimum left/right corridor margin before guard steering")
    parser.add_argument("--track-margin-gain", type=float, default=0.25, help="Track corridor margin guard gain")
    parser.add_argument("--track-margin-steer-limit", type=float, default=0.25, help="Maximum steering correction from track corridor margin guard")
    parser.add_argument("--speed-kp", type=float, default=0.055, help="Speed PID proportional gain")
    parser.add_argument("--speed-ki", type=float, default=0.006, help="Speed PID integral gain")
    parser.add_argument("--speed-kd", type=float, default=0.012, help="Speed PID derivative gain")
    parser.add_argument("--longitudinal-controller", choices=("speed-pid", "accel"), default="speed-pid", help="Use legacy speed PID or target-acceleration longitudinal control")
    parser.add_argument("--accel-feedforward", type=float, default=1.0, help="Scale route target_accel_ms2 in acceleration longitudinal control")
    parser.add_argument("--accel-speed-kp", type=float, default=0.45, help="Acceleration-control speed error gain in m/s^2 per m/s")
    parser.add_argument("--accel-speed-kd", type=float, default=0.04, help="Acceleration-control speed error derivative gain")
    parser.add_argument("--throttle-accel", type=float, default=5.5, help="Acceleration mapped to full throttle in m/s^2")
    parser.add_argument("--brake-decel", type=float, default=11.0, help="Deceleration mapped to full brake in m/s^2")
    parser.add_argument("--accel-deadband", type=float, default=0.20, help="Positive acceleration deadband before throttle")
    parser.add_argument("--brake-accel-deadband", type=float, default=0.30, help="Negative acceleration deadband before brake")
    parser.add_argument("--accel-no-brake-under-target", type=float, default=3.0, help="Disable negative acceleration feedforward braking when actual speed is this many km/h below target")
    parser.add_argument("--speed-deadband", type=float, default=1.5, help="Coast when target/current speed differ by less than this km/h")
    parser.add_argument("--brake-deadband", type=float, default=2.0, help="Do not brake until overspeed exceeds this km/h")
    parser.add_argument("--brake-gain", type=float, default=0.08, help="Brake command per km/h of overspeed beyond the brake deadband")
    parser.add_argument("--full-gas-error", type=float, default=0.0, help="Force max gas when this many km/h below target speed; 0 disables")
    parser.add_argument("--error-slowdown-start", type=float, default=1.5, help="Start cutting throttle above this lateral route error in meters")
    parser.add_argument("--error-throttle-cut", type=float, default=3.0, help="Fully cut throttle at this lateral route error in meters")
    parser.add_argument("--error-throttle-min-gas", type=float, default=0.0, help="Keep at least this gas while underspeed before route-error braking; 0 disables")
    parser.add_argument("--error-throttle-min-gas-speed-error", type=float, default=8.0, help="Minimum target speed deficit for --error-throttle-min-gas")
    parser.add_argument("--error-brake-start", type=float, default=3.0, help="Start route-error braking above this lateral route error in meters")
    parser.add_argument("--error-brake-gain", type=float, default=0.18, help="Brake command per meter of route error above --error-brake-start")
    parser.add_argument("--error-brake-min-speed", type=float, default=25.0, help="Minimum speed for route-error braking in km/h")
    parser.add_argument("--capture-max-gas", type=float, default=0.35, help="Maximum gas while low-speed route capture is active")
    parser.add_argument("--capture-max-steer", type=float, default=0.45, help="Maximum absolute steering while low-speed route capture is active")
    parser.add_argument("--capture-heading-abort", type=float, default=0.90, help="Abort low-speed capture above this route heading error in radians")
    parser.add_argument("--posture-corner-grace-speed", type=float, default=95.0, help="Suppress posture recovery below this speed when the car is still close to the route")
    parser.add_argument("--posture-route-error-grace", type=float, default=0.90, help="Route-error window for slow-corner posture recovery suppression")
    parser.add_argument("--posture-severe-heading-error", type=float, default=0.75, help="Heading error that still triggers posture recovery inside slow-corner grace")
    parser.add_argument("--posture-severe-slip-angle", type=float, default=0.65, help="Slip angle that still triggers posture recovery inside slow-corner grace")
    parser.add_argument("--posture-severe-yaw-rate", type=float, default=2.20, help="Yaw rate that still triggers posture recovery inside slow-corner grace")
    parser.add_argument("--allow-downshift", action="store_true", help="Allow automatic downshift button presses")
    parser.add_argument("--follow-route-gears", action="store_true", help="Shift toward the recorded route gear at the speed lookahead point")
    parser.add_argument("--speed-gear-assist", action="store_true", help="Downshift when current speed is too low for the current gear")
    parser.add_argument("--route-gear-min-speed", type=float, default=80.0, help="Minimum speed for route-gear downshift assistance")
    parser.add_argument("--max-gear", type=int, default=7, help="Highest shared-memory gear value allowed for auto upshift")
    parser.add_argument("--gas-rise-rate", type=float, default=3.0, help="Maximum gas increase per second")
    parser.add_argument("--gas-fall-rate", type=float, default=8.0, help="Maximum gas release per second")
    parser.add_argument("--brake-rise-rate", type=float, default=4.0, help="Maximum brake increase per second")
    parser.add_argument("--brake-fall-rate", type=float, default=10.0, help="Maximum brake release per second")
    parser.add_argument("--gas-after-brake-deadband", type=float, default=4.0, help="Require this much underspeed before reapplying gas after braking")
    parser.add_argument("--brake-after-gas-deadband", type=float, default=0.0, help="Suppress braking after gas until overspeed exceeds this km/h; 0 disables")
    parser.add_argument("--steer-deadband", type=float, default=0.020, help="Zero steering below this output when near the route")
    parser.add_argument("--steer-lateral-deadband", type=float, default=0.30, help="Near-route lateral error window for steering deadband, meters")
    parser.add_argument("--steer-flip-deadband", type=float, default=0.08, help="Suppress small steering sign flips below this output")
    parser.add_argument("--steer-smoothing", type=float, default=0.55, help="Low-pass steering response, 0..1 where lower is smoother")
    parser.add_argument("--steer-high-speed-min", type=float, default=120.0, help="Minimum speed for high-speed steering deadband")
    parser.add_argument("--steer-high-speed-deadband", type=float, default=0.035, help="Zero tiny steering commands at high speed near the route")
    parser.add_argument("--steer-high-speed-lateral-deadband", type=float, default=0.75, help="Route-error window for high-speed steering deadband")
    parser.add_argument("--steer-high-speed-deadband-max-curvature", type=float, default=0.0005, help="Only apply high-speed steering deadband when route curvature stays below this absolute value")
    parser.add_argument("--steer-high-speed-deadband-lookahead", type=float, default=40.0, help="Meters ahead checked before high-speed steering deadband is allowed")
    parser.add_argument("--steer-rate-limit", type=float, default=1.8, help="Maximum steering output change per second")
    parser.add_argument("--steer-rate-limit-bypass-error", type=float, default=1.0, help="Relax steering rate limit above this route error in meters")
    parser.add_argument("--steer-rate-limit-bypass-steer", type=float, default=0.18, help="Relax steering rate limit above this steering output")
    parser.add_argument("--steer-rate-limit-bypass", type=float, default=5.0, help="Steering output change per second while rate limit is relaxed")
    parser.add_argument("--recovery-steer-rate-limit", type=float, default=1.0, help="Maximum steering output change per second during posture recovery")


def _apply_control_profile(config: DriveConfig, args: argparse.Namespace) -> DriveConfig:
    config = replace(
        config,
        track_margin_guard_enabled=not getattr(args, "disable_track_margin_guard", False),
        track_margin_min_m=getattr(args, "track_margin_min", config.track_margin_min_m),
        track_margin_gain=getattr(args, "track_margin_gain", config.track_margin_gain),
        track_margin_steer_limit=getattr(args, "track_margin_steer_limit", config.track_margin_steer_limit),
    )
    if getattr(args, "control_profile", "legacy") != "planner-v2":
        return config
    return replace(
        config,
        longitudinal_controller="accel",
        planner_v2_longitudinal=True,
        full_gas_error_kmh=0.0,
        accel_full_gas_lookahead_m=0.0,
        exit_throttle_lookahead_m=0.0,
        no_brake_ranges=(),
        gas_cap_ranges=(),
        error_slowdown_start_m=max(config.error_slowdown_start_m, 2.5),
        error_throttle_cut_m=max(config.error_throttle_cut_m, 4.0),
        error_brake_start_m=max(config.error_brake_start_m, 4.0),
        accel_feedforward_gain=max(config.accel_feedforward_gain, 1.0),
    )


def analyze_route(args: argparse.Namespace) -> int:
    route = Route.load(args.route, closed=not getattr(args, "open_route", False))
    lap_time_s = _estimate_route_time_s(route, args.speed_scale, args.speed_cap)
    avg_kmh = route.length_m / lap_time_s * 3.6 if lap_time_s > 0 else 0.0
    speeds = [_scaled_speed(point.speed_kmh, args.speed_scale, args.speed_cap) for point in route.points]
    print(
        f"route={args.route} points={len(route.points)} length={route.length_m:.1f}m "
        f"scale={args.speed_scale:.3f} cap={args.speed_cap:.1f}km/h "
        f"target_lap={lap_time_s:.2f}s avg={avg_kmh:.1f}km/h "
        f"min_speed={min(speeds):.1f}km/h max_speed={max(speeds):.1f}km/h"
    )
    return 0


def analyze_log(args: argparse.Namespace) -> int:
    rows = _read_log_rows(args.log)
    if not rows:
        print(f"empty log: {args.log}", file=sys.stderr)
        return 2
    drive_rows = [row for row in rows if row.get("reason") not in ("route_wrap_stop:released", "route_wrap_stop:stopped")]
    max_error = max(drive_rows, key=lambda row: row.get("route_error_m", 0.0))
    avg_error = sum(row.get("route_error_m", 0.0) for row in drive_rows) / len(drive_rows)
    avg_speed = sum(row.get("speed_kmh", 0.0) for row in drive_rows) / len(drive_rows)
    estimated_time_s = len(drive_rows) / max(1e-3, args.loop_hz)
    moving_rows = [row for row in drive_rows if row.get("reason") != "route_wrap_stop:braking"]
    moving_time_s = len(moving_rows) / max(1e-3, args.loop_hz)
    target_rows = [row for row in drive_rows if row.get("target_speed_kmh", 0.0) > 0.0]
    avg_speed_error = 0.0
    if target_rows:
        avg_speed_error = sum(row["target_speed_kmh"] - row.get("speed_kmh", 0.0) for row in target_rows) / len(target_rows)
    print(
        f"log={args.log} rows={len(drive_rows)} idx={drive_rows[0].get('route_index')}->{drive_rows[-1].get('route_index')} "
        f"elapsed_est={estimated_time_s:.2f}s moving_est={moving_time_s:.2f}s avg_speed={avg_speed:.1f}km/h "
        f"avg_error={avg_error:.3f}m max_error={max_error.get('route_error_m', 0.0):.3f}m@{max_error.get('route_index')} "
        f"posture_rows={sum(1 for row in drive_rows if 'posture' in row.get('reason', ''))} "
        f"abort={any('abort' in row.get('reason', '') for row in drive_rows)} "
        f"avg_target_minus_speed={avg_speed_error:.1f}km/h"
    )
    return 0


def analyze_lap_loss(args: argparse.Namespace) -> int:
    route = Route.load(args.route)
    rows = _read_log_rows(args.log)
    if not rows:
        print(f"empty log: {args.log}", file=sys.stderr)
        return 2
    lap_rows, lap_label = _select_complete_route_lap(rows, len(route.points), args.max_valid_route_error)
    if not lap_rows:
        print(f"no complete route lap found in log: {args.log}", file=sys.stderr)
        return 2

    bins = max(1, args.bins)
    actual_times = _log_bin_times(lap_rows, len(route.points), bins, args.loop_hz)
    target_times = _route_bin_target_times(route, bins, args.speed_scale, args.speed_cap)
    bin_stats = _log_bin_stats(lap_rows, len(route.points), bins, route, args.speed_scale, args.speed_cap)
    actual_total = sum(actual_times)
    target_total = sum(target_times)
    avg_error = sum(row.get("route_error_m", 0.0) for row in lap_rows) / len(lap_rows)
    max_error_row = max(lap_rows, key=lambda row: row.get("route_error_m", 0.0))
    avg_speed = sum(row.get("speed_kmh", 0.0) for row in lap_rows) / len(lap_rows)
    loss_rows = []
    for i, (actual_s, target_s) in enumerate(zip(actual_times, target_times)):
        start_idx = round(i * len(route.points) / bins)
        end_idx = round((i + 1) * len(route.points) / bins) - 1
        loss_rows.append((actual_s - target_s, i, start_idx, max(start_idx, end_idx), actual_s, target_s))
    loss_rows.sort(reverse=True)

    print(
        f"log={args.log} route={args.route} lap={lap_label} rows={len(lap_rows)} "
        f"actual={actual_total:.2f}s target={target_total:.2f}s loss={actual_total - target_total:+.2f}s "
        f"avg_speed={avg_speed:.1f}km/h avg_error={avg_error:.3f}m "
        f"max_error={max_error_row.get('route_error_m', 0.0):.3f}m@{max_error_row.get('route_index')}"
    )
    for loss_s, bin_index, start_idx, end_idx, actual_s, target_s in loss_rows[: max(0, args.top)]:
        stats = bin_stats[bin_index]
        print(
            f"idx={start_idx:05d}-{end_idx:05d} actual={actual_s:6.2f}s "
            f"target={target_s:6.2f}s loss={loss_s:+6.2f}s "
            f"target_delta={stats['avg_target_minus_speed_kmh']:+5.1f}km/h "
            f"gas={stats['avg_gas']:.2f} brake={stats['avg_brake']:.2f} "
            f"max_err={stats['max_error_m']:.2f}m"
        )
    return 0


def _read_log_rows(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _select_complete_route_lap(rows: list[dict], route_len: int, max_valid_route_error_m: float = 0.0) -> tuple[list[dict], str]:
    indexed_rows = [
        row
        for row in rows
        if isinstance(row.get("route_index"), int)
        and row.get("reason") not in ("route_wrap_stop:released", "route_wrap_stop:stopped")
    ]
    wraps = []
    previous_index: int | None = None
    for pos, row in enumerate(indexed_rows):
        current_index = int(row["route_index"])
        if previous_index is not None and _route_index_wrapped(previous_index, current_index, route_len):
            wraps.append(pos)
        previous_index = current_index
    for wrap_pair_index in range(len(wraps) - 1, 0, -1):
        start = wraps[wrap_pair_index - 1] + 1
        end = wraps[wrap_pair_index] + 1
        lap_rows = [
            row
            for row in indexed_rows[start:end]
            if row.get("reason") not in ("route_wrap_stop:braking", "route_wrap_stop:released", "route_wrap_stop:stopped")
        ]
        if all(_row_has_valid_lap(row, max_valid_route_error_m) for row in lap_rows):
            return lap_rows, f"wrap{wrap_pair_index}->wrap{wrap_pair_index + 1}"
    return [], "none"


def _row_has_valid_lap(row: dict, max_valid_route_error_m: float = 0.0) -> bool:
    if row.get("is_valid_lap", True) is False:
        return False
    if max_valid_route_error_m > 0.0 and float(row.get("route_error_m", 0.0)) > max_valid_route_error_m:
        return False
    return True


def _log_bin_times(rows: list[dict], route_len: int, bins: int, loop_hz: float) -> list[float]:
    times = [0.0 for _ in range(bins)]
    fallback_dt = 1.0 / max(1e-3, loop_hz)
    for i, row in enumerate(rows):
        if i + 1 < len(rows):
            dt = max(0.0, min(1.0, float(rows[i + 1].get("ts", 0.0)) - float(row.get("ts", 0.0))))
            if dt <= 0.0:
                dt = fallback_dt
        else:
            dt = fallback_dt
        route_index = max(0, min(route_len - 1, int(row.get("route_index", 0))))
        bin_index = min(bins - 1, route_index * bins // max(1, route_len))
        times[bin_index] += dt
    return times


def _log_bin_stats(
    rows: list[dict],
    route_len: int,
    bins: int,
    route: Route | None = None,
    speed_scale: float = 1.0,
    speed_cap_kmh: float = 0.0,
) -> list[dict[str, float]]:
    accum = [
        {
            "rows": 0.0,
            "speed_error_rows": 0.0,
            "target_minus_speed_sum": 0.0,
            "gas_sum": 0.0,
            "brake_sum": 0.0,
            "error_sum": 0.0,
            "max_error_m": 0.0,
        }
        for _ in range(bins)
    ]
    for row in rows:
        route_index = max(0, min(route_len - 1, int(row.get("route_index", 0))))
        bin_index = min(bins - 1, route_index * bins // max(1, route_len))
        stats = accum[bin_index]
        stats["rows"] += 1.0
        target_speed = _row_target_speed(row, route, speed_scale, speed_cap_kmh)
        if target_speed > 0.0:
            stats["speed_error_rows"] += 1.0
            stats["target_minus_speed_sum"] += target_speed - float(row.get("speed_kmh", 0.0))
        stats["gas_sum"] += float(row.get("gas", 0.0))
        stats["brake_sum"] += float(row.get("brake", 0.0))
        route_error = float(row.get("route_error_m", 0.0))
        stats["error_sum"] += route_error
        stats["max_error_m"] = max(stats["max_error_m"], route_error)

    result = []
    for stats in accum:
        row_count = max(1.0, stats["rows"])
        speed_error_count = max(1.0, stats["speed_error_rows"])
        result.append(
            {
                "rows": stats["rows"],
                "avg_target_minus_speed_kmh": stats["target_minus_speed_sum"] / speed_error_count,
                "avg_gas": stats["gas_sum"] / row_count,
                "avg_brake": stats["brake_sum"] / row_count,
                "avg_error_m": stats["error_sum"] / row_count,
                "max_error_m": stats["max_error_m"],
            }
        )
    return result


def _row_target_speed(row: dict, route: Route | None, speed_scale: float, speed_cap_kmh: float) -> float:
    if route is not None:
        route_index = max(0, min(len(route.points) - 1, int(row.get("route_index", 0))))
        return _scaled_speed(route.points[route_index].speed_kmh, speed_scale, speed_cap_kmh)
    return float(row.get("target_speed_kmh", 0.0))


def _route_bin_target_times(route: Route, bins: int, speed_scale: float, speed_cap_kmh: float) -> list[float]:
    times = [0.0 for _ in range(bins)]
    route_len = len(route.points)
    for i, cur in enumerate(route.points):
        if i + 1 < route_len:
            nxt = route.points[i + 1]
            segment_m = max(0.0, nxt.distance_m - cur.distance_m)
        elif route.closed:
            segment_m = max(0.0, route.length_m - cur.distance_m)
        else:
            segment_m = 0.0
        speed_ms = max(1e-3, _scaled_speed(cur.speed_kmh, speed_scale, speed_cap_kmh) / 3.6)
        bin_index = min(bins - 1, i * bins // max(1, route_len))
        times[bin_index] += segment_m / speed_ms
    return times


def _estimate_route_time_s(route: Route, speed_scale: float, speed_cap_kmh: float) -> float:
    total = 0.0
    route_len = len(route.points)
    for i, cur in enumerate(route.points):
        if i + 1 < route_len:
            nxt = route.points[i + 1]
            segment_m = max(0.0, nxt.distance_m - cur.distance_m)
        elif route.closed:
            segment_m = max(0.0, route.length_m - cur.distance_m)
        else:
            segment_m = 0.0
        speed_ms = max(1e-3, _scaled_speed(cur.speed_kmh, speed_scale, speed_cap_kmh) / 3.6)
        total += segment_m / speed_ms
    return total


def _scaled_speed(speed_kmh: float, speed_scale: float, speed_cap_kmh: float) -> float:
    speed = max(8.0, speed_kmh * max(0.0, speed_scale))
    if speed_cap_kmh > 0.0:
        speed = min(speed, speed_cap_kmh)
    return speed


def _parse_index_ranges(values: list[str]) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for value in values:
        if ":" not in value:
            raise ValueError(f"index range must be START:END, got {value!r}")
        start_text, end_text = value.split(":", 1)
        ranges.append((int(start_text), int(end_text)))
    return ranges


def _parse_gas_cap_ranges(values: list[str]) -> list[tuple[int, int, float]]:
    ranges: list[tuple[int, int, float]] = []
    for value in values:
        parts = value.split(":")
        if len(parts) != 3:
            raise ValueError(f"gas cap range must be START:END:CAP, got {value!r}")
        start_text, end_text, cap_text = parts
        ranges.append((int(start_text), int(end_text), float(cap_text)))
    return ranges


def _parse_steer_cap_ranges(values: list[str]) -> list[tuple[int, int, float, float]]:
    ranges: list[tuple[int, int, float, float]] = []
    for value in values:
        parts = value.split(":")
        if len(parts) != 4:
            raise ValueError(f"steer cap range must be START:END:MIN:MAX, got {value!r}")
        start_text, end_text, min_text, max_text = parts
        ranges.append((int(start_text), int(end_text), float(min_text), float(max_text)))
    return ranges


def _parse_lateral_guard_ranges(values: list[str]) -> list[tuple[int, int, float, float, float, float]]:
    ranges: list[tuple[int, int, float, float, float, float]] = []
    for value in values:
        parts = value.split(":")
        if len(parts) != 6:
            raise ValueError(f"lateral guard range must be START:END:MIN_LAT:MAX_LAT:GAIN:LIMIT, got {value!r}")
        start_text, end_text, min_text, max_text, gain_text, limit_text = parts
        ranges.append(
            (
                int(start_text),
                int(end_text),
                float(min_text),
                float(max_text),
                float(gain_text),
                float(limit_text),
            )
        )
    return ranges


def _parse_predictive_lateral_guard_ranges(
    values: list[str],
) -> list[tuple[int, int, float, float, float, float, float]]:
    ranges: list[tuple[int, int, float, float, float, float, float]] = []
    for value in values:
        parts = value.split(":")
        if len(parts) != 7:
            raise ValueError(
                "predictive lateral guard range must be "
                f"START:END:MIN_LAT:MAX_LAT:PREVIEW_S:GAIN:LIMIT, got {value!r}"
            )
        start_text, end_text, min_text, max_text, preview_text, gain_text, limit_text = parts
        ranges.append(
            (
                int(start_text),
                int(end_text),
                float(min_text),
                float(max_text),
                float(preview_text),
                float(gain_text),
                float(limit_text),
            )
        )
    return ranges


def _run_drive_auto_recover(args: argparse.Namespace) -> int:
    recover_args = _drive_auto_recover_args(args)
    recover_config = DriveConfig(
        loop_hz=args.loop_hz,
        max_gas=recover_args.max_gas,
        max_brake=recover_args.max_brake,
        max_steer=recover_args.max_steer,
        route_error_abort_m=recover_args.max_route_error,
        target_speed_cap_kmh=recover_args.recovery_speed,
        capture_speed_cap_kmh=recover_args.recovery_speed,
        capture_max_gas=recover_args.max_gas,
        capture_max_steer=recover_args.max_steer,
        capture_heading_abort_rad=math.pi,
        capture_release_speed_kmh=recover_args.recovery_speed + 5.0,
        error_throttle_cut_min_speed_kmh=recover_args.recovery_speed + 10.0,
        error_brake_min_speed_kmh=recover_args.recovery_speed + 10.0,
        steer_controller=args.steer_controller,
        heading_steer_gain=args.heading_steer_gain,
        heading_lookahead_m=args.heading_lookahead,
        stanley_cross_track_gain=args.stanley_gain,
        stanley_lateral_damping_gain=args.stanley_lateral_damping,
        stanley_softening_speed_ms=args.stanley_softening,
        stanley_curvature_feedforward_gain=args.stanley_curvature_feedforward,
        stanley_low_speed_cross_track_scale=args.stanley_low_speed_cross_track_scale,
        stanley_low_speed_max_kmh=args.stanley_low_speed_max_speed,
        stanley_low_speed_min_error_m=args.stanley_low_speed_min_error,
        hybrid_blend_max_kmh=args.hybrid_blend_max_speed,
        hybrid_blend_min_error_m=args.hybrid_blend_min_error,
        hybrid_blend_full_error_m=args.hybrid_blend_full_error,
        hybrid_pure_pursuit_weight=args.hybrid_pure_pursuit_weight,
        hybrid_tracking_lookahead_min_m=args.hybrid_lookahead_min,
        hybrid_tracking_lookahead_max_m=args.hybrid_lookahead_max,
        hybrid_tracking_lookahead_speed_gain=args.hybrid_lookahead_gain,
        hybrid_lateral_error_gain=args.hybrid_lateral_gain,
        hybrid_lateral_error_limit=args.hybrid_lateral_limit,
        speed_lookahead_min_m=args.speed_lookahead_min,
        speed_lookahead_max_m=min(args.speed_lookahead_max, 16.0),
        speed_lookahead_gain=min(args.speed_lookahead_gain, 0.05),
        longitudinal_controller="speed-pid",
        speed_deadband_kmh=args.speed_deadband,
        brake_deadband_kmh=args.brake_deadband,
        full_gas_error_kmh=0.0,
        error_slowdown_start_m=args.error_slowdown_start,
        error_throttle_cut_m=args.error_throttle_cut,
        gas_rise_rate_per_s=min(args.gas_rise_rate, 1.5),
        gas_fall_rate_per_s=args.gas_fall_rate,
        brake_rise_rate_per_s=min(args.brake_rise_rate, 3.0),
        brake_fall_rate_per_s=args.brake_fall_rate,
        gas_after_brake_deadband_kmh=args.gas_after_brake_deadband,
        brake_after_gas_deadband_kmh=args.brake_after_gas_deadband,
        posture_corner_grace_speed_kmh=args.posture_corner_grace_speed,
        posture_route_error_grace_m=args.posture_route_error_grace,
        posture_severe_heading_error_rad=args.posture_severe_heading_error,
        posture_severe_slip_angle_rad=args.posture_severe_slip_angle,
        posture_severe_yaw_rate_rad_s=args.posture_severe_yaw_rate,
        steer_deadband=args.steer_deadband,
        steer_lateral_deadband_m=args.steer_lateral_deadband,
        steer_flip_deadband=args.steer_flip_deadband,
        steer_smoothing=args.steer_smoothing,
        steer_high_speed_min_kmh=args.steer_high_speed_min,
        steer_high_speed_deadband=args.steer_high_speed_deadband,
        steer_high_speed_lateral_deadband_m=args.steer_high_speed_lateral_deadband,
        steer_high_speed_deadband_max_curvature=args.steer_high_speed_deadband_max_curvature,
        steer_high_speed_deadband_lookahead_m=args.steer_high_speed_deadband_lookahead,
        steer_rate_limit_per_s=args.steer_rate_limit,
        steer_rate_limit_bypass_error_m=args.steer_rate_limit_bypass_error,
        steer_rate_limit_bypass_steer=args.steer_rate_limit_bypass_steer,
        steer_rate_limit_bypass_per_s=args.steer_rate_limit_bypass,
        recovery_steer_rate_limit_per_s=args.recovery_steer_rate_limit,
        predictive_lateral_guard_ranges=tuple(
            _parse_predictive_lateral_guard_ranges(args.predictive_lateral_guard_range)
        ),
    )
    print(
        "auto_recover start "
        f"log={recover_args.log} summary={recover_args.summary} "
        f"reverse={recover_args.allow_reverse_recovery} assume_clear={recover_args.assume_clear}"
    )
    code = recover_pose(recover_args, recover_config)
    if code == 0:
        print("auto_recover ready")
    else:
        print(f"auto_recover failed code={code}", file=sys.stderr)
    return code


def _drive_auto_recover_args(args: argparse.Namespace) -> argparse.Namespace:
    log_path = args.auto_recover_log
    if log_path is None and args.log:
        log_path = _default_recover_log_path(args.log)
    summary_path = args.auto_recover_summary
    if summary_path is None and log_path:
        summary_path = log_path.with_suffix(".summary.json")
    return argparse.Namespace(
        command="recover-pose",
        route=args.route,
        log=log_path,
        summary=summary_path,
        device=args.device,
        timeout=args.auto_recover_timeout,
        recovery_speed=args.auto_recover_speed,
        max_route_error=args.auto_recover_max_error,
        ready_error=args.auto_recover_ready_error,
        ready_heading_deg=args.auto_recover_ready_heading,
        ready_speed=args.auto_recover_ready_speed,
        clearance_check_error=args.auto_recover_clearance_check,
        assume_clear=args.auto_recover_assume_clear,
        settle_brake=0.55,
        launch_speed=3.0,
        launch_gas=0.45,
        allow_reverse_recovery=args.auto_recover_reverse,
        reverse_attempts=args.auto_recover_reverse_attempts,
        reverse_duration=args.auto_recover_reverse_duration,
        reverse_gas=0.30,
        reverse_speed=args.auto_recover_reverse_speed,
        align_heading_deg=55.0,
        align_speed=7.0,
        align_gas=0.20,
        align_brake=0.0,
        max_gas=min(args.max_gas, 0.28),
        max_brake=max(args.max_brake, 0.60),
        max_steer=min(args.max_steer, 0.55),
        obstacle_timeout=args.auto_recover_obstacle_timeout,
        obstacle_min_speed=2.0,
        obstacle_min_error_improvement=0.8,
        obstacle_max_error_growth=1.5,
        print_interval=0.35,
        steer_controller=args.steer_controller,
        heading_steer_gain=args.heading_steer_gain,
        heading_lookahead=args.heading_lookahead,
        stanley_gain=args.stanley_gain,
        stanley_lateral_damping=args.stanley_lateral_damping,
        stanley_softening=args.stanley_softening,
        stanley_low_speed_cross_track_scale=getattr(args, "stanley_low_speed_cross_track_scale", 1.0),
        stanley_low_speed_max_speed=getattr(args, "stanley_low_speed_max_speed", 95.0),
        stanley_low_speed_min_error=getattr(args, "stanley_low_speed_min_error", 0.45),
        hybrid_blend_max_speed=getattr(args, "hybrid_blend_max_speed", 95.0),
        hybrid_blend_min_error=getattr(args, "hybrid_blend_min_error", 0.45),
        hybrid_blend_full_error=getattr(args, "hybrid_blend_full_error", 1.20),
        hybrid_pure_pursuit_weight=getattr(args, "hybrid_pure_pursuit_weight", 0.70),
        hybrid_lookahead_min=getattr(args, "hybrid_lookahead_min", 5.0),
        hybrid_lookahead_max=getattr(args, "hybrid_lookahead_max", 14.0),
        hybrid_lookahead_gain=getattr(args, "hybrid_lookahead_gain", 0.08),
        hybrid_lateral_gain=getattr(args, "hybrid_lateral_gain", 0.16),
        hybrid_lateral_limit=getattr(args, "hybrid_lateral_limit", 0.45),
        speed_lookahead_min=args.speed_lookahead_min,
        speed_lookahead_max=args.speed_lookahead_max,
        speed_lookahead_gain=args.speed_lookahead_gain,
        exit_throttle_lookahead=getattr(args, "exit_throttle_lookahead", 0.0),
        exit_throttle_probe=getattr(args, "exit_throttle_probe", 8.0),
        exit_throttle_min_rise=getattr(args, "exit_throttle_min_rise", 2.0),
        exit_throttle_min_target_gain=getattr(args, "exit_throttle_min_target_gain", 2.0),
        accel_full_gas_lookahead=getattr(args, "accel_full_gas_lookahead", 0.0),
        accel_full_gas_min_rise=getattr(args, "accel_full_gas_min_rise", 3.0),
        accel_full_gas_overspeed=getattr(args, "accel_full_gas_overspeed", 1.0),
        accel_full_gas_max_error=getattr(args, "accel_full_gas_max_error", 1.8),
        accel_no_brake_under_target=getattr(args, "accel_no_brake_under_target", 3.0),
        speed_deadband=args.speed_deadband,
        brake_deadband=args.brake_deadband,
        capture_max_gas=args.capture_max_gas,
        capture_max_steer=args.capture_max_steer,
        capture_heading_abort=args.capture_heading_abort,
        allow_downshift=False,
        follow_route_gears=False,
        route_gear_min_speed=args.route_gear_min_speed,
        max_gear=args.max_gear,
        gas_rise_rate=args.gas_rise_rate,
        gas_fall_rate=args.gas_fall_rate,
        brake_rise_rate=args.brake_rise_rate,
        brake_fall_rate=args.brake_fall_rate,
        gas_after_brake_deadband=args.gas_after_brake_deadband,
        brake_after_gas_deadband=getattr(args, "brake_after_gas_deadband", 0.0),
        steer_deadband=args.steer_deadband,
        steer_lateral_deadband=args.steer_lateral_deadband,
        steer_flip_deadband=args.steer_flip_deadband,
        steer_smoothing=args.steer_smoothing,
    )


def _default_recover_log_path(log_path: Path) -> Path:
    suffix = log_path.suffix or ".jsonl"
    return log_path.with_name(f"{log_path.stem}.recover{suffix}")


def probe_telemetry(config: DriveConfig) -> int:
    stop = StopFlag()
    stop.install()
    reader = AccSharedMemoryReader()
    try:
        while not stop.stop:
            frame = reader.read()
            print(
                f"packet={frame.packet_id} track={frame.track} car={frame.car_model} "
                f"pos=({frame.x:.1f},{frame.z:.1f}) speed={frame.speed_kmh:.1f} "
                f"gear={frame.gear} rpm={frame.rpm}/{frame.max_rpm} "
                f"gas={frame.gas:.2f} brake={frame.brake:.2f} steer={frame.steer_angle:+.2f} "
                f"pit_lane={frame.is_in_pit_lane} valid={frame.is_valid_lap}"
            )
            time.sleep(1.0 / config.loop_hz)
    finally:
        reader.close()
    return 0


def test_vjoy_response(args: argparse.Namespace, config: DriveConfig) -> int:
    reader = AccSharedMemoryReader()
    vjoy = VJoyDevice(args.device)
    command = ControlCommand(args.steer, args.gas, args.brake, reason="test_vjoy").clipped()
    deadline = time.monotonic() + max(0.1, args.seconds)
    try:
        vjoy.acquire()
        while time.monotonic() < deadline:
            vjoy.apply(command)
            frame = reader.read()
            print(
                f"speed={frame.speed_kmh:6.2f} gear={frame.gear} rpm={frame.rpm:5d} "
                f"telemetry_gas={frame.gas:.2f} telemetry_brake={frame.brake:.2f} "
                f"telemetry_steer={frame.steer_angle:+.2f}"
            )
            time.sleep(1.0 / config.loop_hz)
    finally:
        vjoy.release()
        reader.close()
    return 0


def record_route(args: argparse.Namespace, config: DriveConfig) -> int:
    stop = StopFlag()
    stop.install()
    reader = AccSharedMemoryReader()
    recorder = RouteRecorder(min_spacing_m=args.min_spacing)
    start_lap: int | None = None
    start_position: float | None = None
    previous_position: float | None = None
    position_wraps = 0
    try:
        while not stop.stop:
            frame = reader.read()
            if start_lap is None:
                start_lap = frame.completed_laps
                start_position = frame.normalized_car_position
                previous_position = frame.normalized_car_position
            if recorder.points:
                last = recorder.points[-1]
                gap = planar_distance(frame.x, frame.z, last.x, last.z)
                if gap > args.max_gap:
                    print(f"WARNING: telemetry jump {gap:.1f}m; resetting route recording from current position")
                    recorder.points.clear()
                    start_lap = frame.completed_laps
                    start_position = frame.normalized_car_position
                    previous_position = frame.normalized_car_position
                    position_wraps = 0
            if recorder.maybe_add(frame):
                print(
                    f"point={len(recorder.points)} dist={recorder.points[-1].distance_m:.1f}m "
                    f"speed={frame.speed_kmh:.1f} lap={frame.completed_laps}"
                )
            if previous_position is not None and _crossed_start_finish(previous_position, frame.normalized_car_position):
                position_wraps += 1
                print(f"start_finish_wrap={position_wraps} dist={recorder.points[-1].distance_m:.1f}m")
            previous_position = frame.normalized_car_position
            if args.max_points and len(recorder.points) >= args.max_points:
                break
            if args.stop_after_wraps and position_wraps >= args.stop_after_wraps:
                break
            if (
                args.stop_after_laps
                and start_lap is not None
                and start_position is not None
                and _route_laps_since_start(frame, start_lap, start_position) >= args.stop_after_laps
            ):
                break
            time.sleep(1.0 / config.loop_hz)
    finally:
        reader.close()

    if len(recorder.points) < config.min_route_points:
        print(f"ERROR: recorded only {len(recorder.points)} points; need at least {config.min_route_points}", file=sys.stderr)
        return 2
    Route.save(args.output, recorder.points)
    print(f"Wrote route with {len(recorder.points)} points: {args.output}")
    return 0


def _route_laps_since_start(frame: TelemetryFrame, start_lap: int, start_position: float) -> float:
    lap_delta = frame.completed_laps - start_lap
    return lap_delta + frame.normalized_car_position - start_position


def _crossed_start_finish(previous_position: float, current_position: float) -> bool:
    return previous_position > 0.85 and current_position < 0.15


def run_route(args: argparse.Namespace, config: DriveConfig, write_vjoy: bool) -> int:
    if write_vjoy and getattr(args, "auto_recover", False):
        recover_code = _run_drive_auto_recover(args)
        if recover_code != 0:
            return recover_code

    route = Route.load(args.route, closed=not getattr(args, "open_route", False))
    follower = RouteFollower(route, config)
    reader = AccSharedMemoryReader()
    vjoy = VJoyDevice(args.device) if write_vjoy else None
    log_file = _open_log(args.log)
    stop = StopFlag()
    stop.install()
    last_ts = time.monotonic()
    last_packet = -1
    stale_since: float | None = None
    stuck_since: float | None = None
    drive_recover_since: float | None = None
    previous_route_index: int | None = None
    previous_valid_lap: bool | None = None
    valid_lap_seen = False
    route_wraps = 0
    route_started_ts = time.monotonic()

    try:
        if vjoy:
            vjoy.acquire()
        while not stop.stop:
            now = time.monotonic()
            frame = reader.read()
            dt = max(1.0 / config.loop_hz, now - last_ts)
            last_ts = now

            stale_since = _update_stale_timer(stale_since, now, frame.packet_id, last_packet)
            last_packet = frame.packet_id
            stuck_since = _update_stuck_timer(stuck_since, now, frame.speed_kmh, config)

            command, match = follower.compute(frame, dt)
            if previous_route_index is not None and _route_index_wrapped(previous_route_index, match.index, len(route.points)):
                route_wraps += 1
            previous_route_index = match.index

            if stale_since and now - stale_since > config.stale_telemetry_timeout_s:
                command = ControlCommand(0.0, 0.0, 0.0, reason="stale_telemetry")
            if stuck_since and now - stuck_since > config.stuck_timeout_s:
                command = ControlCommand(0.0, 0.0, 0.0, reason="stuck_abort")
            drive_recover_since = _update_drive_recover_timer(drive_recover_since, now, frame, match.distance_m, command, config)
            if (
                write_vjoy
                and getattr(args, "auto_recover", False)
                and drive_recover_since is not None
                and now - drive_recover_since > config.drive_recover_timeout_s
            ):
                command = ControlCommand(0.0, 0.0, config.finish_brake, reason="drive_recover:blocked")
                if vjoy:
                    vjoy.apply(command)
                _log(log_file, frame, command, match.index, match.distance_m, match.signed_lateral_error_m, match=match)
                print(_status_line(frame, command, match.index, match.distance_m))
                if vjoy:
                    vjoy.release()
                    vjoy = None
                recover_code = _run_drive_auto_recover(args)
                if recover_code != 0:
                    return recover_code
                follower = RouteFollower(route, config)
                vjoy = VJoyDevice(args.device)
                vjoy.acquire()
                stale_since = None
                stuck_since = None
                drive_recover_since = None
                previous_route_index = None
                last_packet = -1
                continue
            invalid_lap_abort = False
            if frame.is_valid_lap:
                valid_lap_seen = True
            elif getattr(args, "abort_invalid_lap", False) and valid_lap_seen and previous_valid_lap is True:
                command = ControlCommand(0.0, 0.0, config.finish_brake, reason="invalid_lap_abort")
                invalid_lap_abort = True
            previous_valid_lap = frame.is_valid_lap
            route_error_abort = False
            if command.reason == "route_error_abort":
                command = ControlCommand(0.0, 0.0, config.finish_brake, reason="route_error_abort")
                route_error_abort = True

            if args.stop_after_wraps and route_wraps >= args.stop_after_wraps:
                _finish_stop_after_wrap(
                    reader=reader,
                    follower=follower,
                    vjoy=vjoy,
                    log_file=log_file,
                    config=config,
                    frame=frame,
                    match=match,
                    last_command=command,
                    write_vjoy=write_vjoy,
                )
                print(f"route_wrap_stop wraps={route_wraps} idx={match.index:05d}")
                return 0
            stop_after_seconds = max(0.0, float(getattr(args, "stop_after_seconds", 0.0)))
            if stop_after_seconds > 0.0 and now - route_started_ts >= stop_after_seconds:
                _finish_stop_after_wrap(
                    reader=reader,
                    follower=follower,
                    vjoy=vjoy,
                    log_file=log_file,
                    config=config,
                    frame=frame,
                    match=match,
                    last_command=command,
                    write_vjoy=write_vjoy,
                )
                print(f"route_time_stop seconds={stop_after_seconds:.1f} idx={match.index:05d}")
                return 0
            if vjoy:
                vjoy.apply(command)
            _log(log_file, frame, command, match.index, match.distance_m, match.signed_lateral_error_m, match=match)
            print(_status_line(frame, command, match.index, match.distance_m))
            if invalid_lap_abort:
                _finish_stop_after_wrap(
                    reader=reader,
                    follower=follower,
                    vjoy=vjoy,
                    log_file=log_file,
                    config=config,
                    frame=frame,
                    match=match,
                    last_command=command,
                    write_vjoy=write_vjoy,
                )
                print(f"invalid_lap_abort idx={match.index:05d}")
                return 4
            if route_error_abort:
                _finish_stop_after_wrap(
                    reader=reader,
                    follower=follower,
                    vjoy=vjoy,
                    log_file=log_file,
                    config=config,
                    frame=frame,
                    match=match,
                    last_command=command,
                    write_vjoy=write_vjoy,
                )
                print(f"route_error_abort idx={match.index:05d} err={match.distance_m:.2f}m")
                return 5
            if command.reason.endswith("abort") or command.reason == "stale_telemetry":
                return 3
            _sleep_to_rate(now, config.loop_hz)
    finally:
        if vjoy:
            vjoy.release()
        reader.close()
        if log_file:
            log_file.close()
    return 0


def _finish_stop_after_wrap(
    *,
    reader: AccSharedMemoryReader,
    follower: RouteFollower,
    vjoy: VJoyDevice | None,
    log_file: TextIO | None,
    config: DriveConfig,
    frame: TelemetryFrame,
    match,
    last_command: ControlCommand,
    write_vjoy: bool,
) -> None:
    brake = max(0.0, min(1.0, config.finish_brake))
    finish_steer = _finish_centered_steer(last_command.steer, 1.0 / config.loop_hz)
    command, match = _finish_braking_command(follower, frame, config, brake, finish_steer)
    if not write_vjoy:
        _log(log_file, frame, command, match.index, match.distance_m, match.signed_lateral_error_m, match=match)
        return

    deadline = time.monotonic() + max(0.0, config.finish_stop_timeout_s)
    while time.monotonic() < deadline:
        now = time.monotonic()
        frame = reader.read()
        finish_steer = _finish_centered_steer(finish_steer, 1.0 / config.loop_hz)
        command, match = _finish_braking_command(follower, frame, config, brake, finish_steer)
        if vjoy:
            vjoy.apply(command)
        _log(log_file, frame, command, match.index, match.distance_m, match.signed_lateral_error_m, match=match)
        print(_status_line(frame, command, match.index, match.distance_m))
        if frame.speed_kmh <= config.finish_stop_speed_kmh:
            break
        _sleep_to_rate(now, config.loop_hz)

    final_command = ControlCommand(0.0, 0.0, brake, reason="route_wrap_stop:stopped")
    if vjoy:
        vjoy.apply(final_command)
    _log(log_file, frame, final_command, match.index, match.distance_m, match.signed_lateral_error_m, match=match)


def _finish_braking_command(
    follower: RouteFollower,
    frame: TelemetryFrame,
    config: DriveConfig,
    brake: float,
    steer: float,
) -> tuple[ControlCommand, object]:
    original_config = follower.config
    follower.config = replace(
        original_config,
        route_error_abort_m=max(original_config.route_error_abort_m, 30.0),
    )
    try:
        route_command, match = follower.compute(frame, 1.0 / config.loop_hz)
    finally:
        follower.config = original_config
    command = ControlCommand(steer, 0.0, brake, reason="route_wrap_stop:braking").clipped()
    return command, match


def _finish_centered_steer(steer: float, dt: float) -> float:
    max_delta = 2.5 * max(1e-3, dt)
    if abs(steer) <= max_delta:
        return 0.0
    return steer - math.copysign(max_delta, steer)


def recover_pose(args: argparse.Namespace, config: DriveConfig) -> int:
    route = Route.load(args.route, closed=not getattr(args, "open_route", False))
    follower = RouteFollower(route, config)
    reader = AccSharedMemoryReader()
    vjoy = VJoyDevice(args.device)
    log_file = _open_log(args.log)
    stop = StopFlag()
    stop.install()
    last_ts = time.monotonic()
    last_packet = -1
    stale_since: float | None = None
    deadline = time.monotonic() + max(1.0, args.timeout)
    ready_heading_rad = math.radians(max(0.0, args.ready_heading_deg))
    braking = False
    last_shift_ts = 0.0
    last_print_ts = 0.0
    progress_start_ts: float | None = None
    progress_start_error: float | None = None
    progress_best_error: float | None = None
    progress_max_speed = 0.0
    reverse_until_ts: float | None = None
    reverse_attempt_count = 0
    max_reverse_attempts = max(0, int(getattr(args, "reverse_attempts", 1)))
    acquired_vjoy = False
    summary_path = args.summary or (args.log.with_suffix(".summary.json") if args.log else None)

    def finish_recovery(
        code: int,
        frame: TelemetryFrame,
        match,
        command: ControlCommand,
        heading_error: float | None = None,
    ) -> int:
        if heading_error is None:
            heading_error = _pose_heading_error(route, frame, match.index, config.heading_lookahead_m)
        _write_recovery_summary(
            summary_path,
            frame=frame,
            command=command,
            route_index=match.index,
            route_error_m=match.distance_m,
            lateral_error_m=match.signed_lateral_error_m,
            heading_error_rad=heading_error,
            exit_code=code,
            log_path=args.log,
            reverse_attempted=reverse_attempt_count > 0,
            reverse_attempts=reverse_attempt_count,
        )
        return code

    try:
        initial_frame = reader.read()
        initial_match = route.nearest(initial_frame.x, initial_frame.z, follower.state.nearest_index)
        initial_heading_error = _pose_heading_error(route, initial_frame, initial_match.index, config.heading_lookahead_m)
        if _recovery_requires_clearance(initial_match.distance_m, args.clearance_check_error, args.assume_clear):
            command = ControlCommand(0.0, 0.0, 0.0, reason="recover:clearance_required")
            _log(
                log_file,
                initial_frame,
                command,
                initial_match.index,
                initial_match.distance_m,
                initial_match.signed_lateral_error_m,
                match=initial_match,
            )
            print(
                f"{_status_line(initial_frame, command, initial_match.index, initial_match.distance_m)} "
                f"hdg_err={math.degrees(initial_heading_error):+.1f}deg"
            )
            return finish_recovery(6, initial_frame, initial_match, command, initial_heading_error)
        vjoy.acquire()
        acquired_vjoy = True
        while not stop.stop:
            now = time.monotonic()
            if now > deadline:
                frame = reader.read()
                match = route.nearest(frame.x, frame.z, follower.state.nearest_index)
                command = ControlCommand(0.0, 0.0, 0.0, reason="recover:timeout")
                vjoy.apply(command)
                _log(log_file, frame, command, match.index, match.distance_m, match.signed_lateral_error_m, match=match)
                print(_status_line(frame, command, match.index, match.distance_m))
                return finish_recovery(4, frame, match, command)

            frame = reader.read()
            dt = max(1.0 / config.loop_hz, now - last_ts)
            last_ts = now
            stale_since = _update_stale_timer(stale_since, now, frame.packet_id, last_packet)
            last_packet = frame.packet_id

            command, match = follower.compute(frame, dt)
            heading_error = _pose_heading_error(route, frame, match.index, config.heading_lookahead_m)
            if _pose_is_aligned(match.distance_m, heading_error, args.ready_error, ready_heading_rad):
                braking = True

            if stale_since and now - stale_since > config.stale_telemetry_timeout_s:
                command = ControlCommand(0.0, 0.0, 0.0, reason="recover:stale_telemetry")
            elif command.reason.endswith("abort"):
                command = ControlCommand(0.0, 0.0, 0.0, reason=f"recover:{command.reason}")
            elif braking:
                brake = max(0.0, min(1.0, args.settle_brake))
                command = ControlCommand(
                    command.steer,
                    0.0,
                    brake,
                    gear_up=False,
                    gear_down=False,
                    reason="recover:braking",
                    target_speed_kmh=0.0,
                ).clipped()
            elif reverse_until_ts is not None and now < reverse_until_ts:
                gear_up, gear_down = _reverse_recovery_shift(frame.gear, now, last_shift_ts, config.shift_min_interval_s)
                if gear_up or gear_down:
                    last_shift_ts = now
                if frame.gear > 0:
                    reverse_until_ts = now + max(0.1, args.reverse_duration)
                reverse_steer = (
                    _recovery_reverse_steer_for_pose(route, frame, match.index, config.heading_lookahead_m, args.max_steer)
                    if frame.gear <= 0
                    else 0.0
                )
                command = ControlCommand(
                    reverse_steer,
                    args.reverse_gas if frame.gear <= 0 and frame.speed_kmh <= args.reverse_speed else 0.0,
                    0.0,
                    gear_up=gear_up,
                    gear_down=gear_down,
                    reason="recover:reverse" if frame.gear <= 0 else "recover:reverse_shift",
                    target_speed_kmh=0.0,
                ).clipped()
            elif reverse_until_ts is not None:
                reverse_until_ts = None
                progress_start_ts = None
                progress_start_error = None
                progress_best_error = None
                progress_max_speed = 0.0
                command = ControlCommand(0.0, 0.0, 0.0, reason="recover:reverse_complete")
            else:
                alignment_command = _recovery_alignment_command(
                    args,
                    config,
                    frame,
                    heading_error,
                    now=now,
                    last_shift_ts=last_shift_ts,
                )
                if alignment_command is not None:
                    command = alignment_command
                    if command.gear_up or command.gear_down:
                        last_shift_ts = now
                else:
                    launch = frame.speed_kmh <= args.launch_speed or frame.gear < 2
                    gear_up, gear_down = False, False
                    if launch:
                        gear_up, gear_down = _forward_launch_shift(
                            frame.gear,
                            now,
                            last_shift_ts,
                            config.shift_min_interval_s,
                        )
                    if gear_up or gear_down:
                        last_shift_ts = now
                    gas = _recovery_forward_gas(frame.gear, command.gas, launch, args.launch_gas)
                    command = ControlCommand(
                        command.steer,
                        gas,
                        command.brake,
                        gear_up=gear_up,
                        gear_down=gear_down,
                        reason="recover:launch" if launch else "recover:approach",
                        target_speed_kmh=command.target_speed_kmh,
                    ).clipped()

            if command.reason in ("recover:align_shift", "recover:align_brake"):
                progress_start_ts = None
                progress_start_error = None
                progress_best_error = None
                progress_max_speed = 0.0
            elif command.reason in ("recover:align", "recover:launch", "recover:approach", "recover:reverse"):
                if progress_start_ts is None:
                    progress_start_ts = now
                    progress_start_error = match.distance_m
                    progress_best_error = match.distance_m
                    progress_max_speed = frame.speed_kmh
                progress_best_error = min(progress_best_error, match.distance_m)
                progress_max_speed = max(progress_max_speed, frame.speed_kmh)
                blocked_reason = _recovery_blocked_reason(
                    elapsed_s=now - progress_start_ts,
                    start_error_m=progress_start_error,
                    best_error_m=progress_best_error,
                    current_error_m=match.distance_m,
                    max_speed_kmh=progress_max_speed,
                    timeout_s=args.obstacle_timeout,
                    min_speed_kmh=args.obstacle_min_speed,
                    min_error_improvement_m=args.obstacle_min_error_improvement,
                    max_error_growth_m=args.obstacle_max_error_growth,
                )
                if blocked_reason:
                    if args.allow_reverse_recovery and reverse_attempt_count < max_reverse_attempts:
                        reverse_until_ts = now + max(0.1, args.reverse_duration)
                        reverse_attempt_count += 1
                        progress_start_ts = None
                        progress_start_error = None
                        progress_best_error = None
                        progress_max_speed = 0.0
                        command = ControlCommand(0.0, 0.0, 0.0, reason="recover:reverse_prepare")
                    else:
                        command = ControlCommand(0.0, 0.0, 0.0, reason=blocked_reason)
            else:
                progress_start_ts = None
                progress_start_error = None
                progress_best_error = None
                progress_max_speed = 0.0

            vjoy.apply(command)
            _log(log_file, frame, command, match.index, match.distance_m, match.signed_lateral_error_m, match=match)
            if now - last_print_ts >= max(0.0, args.print_interval):
                print(
                    f"{_status_line(frame, command, match.index, match.distance_m)} "
                    f"hdg_err={math.degrees(heading_error):+.1f}deg"
                )
                last_print_ts = now

            if command.reason in ("recover:stale_telemetry", "recover:route_error_abort", "recover:capture_heading_abort"):
                return finish_recovery(3, frame, match, command, heading_error)
            if command.reason.startswith("recover:blocked"):
                return finish_recovery(5, frame, match, command, heading_error)
            if braking and frame.speed_kmh <= args.ready_speed:
                final = _recovery_ready_command(args)
                vjoy.apply(final)
                _log(log_file, frame, final, match.index, match.distance_m, match.signed_lateral_error_m, match=match)
                print(
                    f"{_status_line(frame, final, match.index, match.distance_m)} "
                    f"hdg_err={math.degrees(heading_error):+.1f}deg"
                )
                return finish_recovery(0, frame, match, final, heading_error)
            _sleep_to_rate(now, config.loop_hz)
    finally:
        if acquired_vjoy:
            vjoy.release()
        reader.close()
        if log_file:
            log_file.close()
    return 0


def _recovery_ready_command(args: argparse.Namespace) -> ControlCommand:
    brake = max(0.0, min(1.0, args.settle_brake))
    return ControlCommand(0.0, 0.0, brake, reason="recover:ready")


def run_pit_exit(args: argparse.Namespace, config: DriveConfig) -> int:
    pit_route = Route.load(args.pit_route, closed=False)
    main_route = Route.load(args.main_route)
    pit_follower = RouteFollower(_with_speed_cap(pit_route, config.pit_speed_kmh), config)
    main_follower = RouteFollower(main_route, config)
    reader = AccSharedMemoryReader()
    vjoy = VJoyDevice(args.device)
    log_file = _open_log(args.log)
    stop = StopFlag()
    stop.install()
    active = "pit"
    last_ts = time.monotonic()

    try:
        vjoy.acquire()
        while not stop.stop:
            now = time.monotonic()
            frame = reader.read()
            dt = max(1.0 / config.loop_hz, now - last_ts)
            last_ts = now
            if active == "pit" and not frame.is_in_pit_lane:
                active = "main"
            follower = pit_follower if active == "pit" else main_follower
            command, match = follower.compute(frame, dt)
            reason = f"{active}:{command.reason}"
            command = ControlCommand(command.steer, command.gas, command.brake, command.gear_up, command.gear_down, reason)
            vjoy.apply(command)
            _log(log_file, frame, command, match.index, match.distance_m, match.signed_lateral_error_m, match=match)
            print(_status_line(frame, command, match.index, match.distance_m))
            if command.reason.endswith("abort"):
                return 3
            _sleep_to_rate(now, config.loop_hz)
    finally:
        vjoy.release()
        reader.close()
        if log_file:
            log_file.close()
    return 0


def _with_speed_cap(route: Route, speed_kmh: float) -> Route:
    points = [
        type(p)(
            p.index,
            p.distance_m,
            p.x,
            p.y,
            p.z,
            p.heading,
            min(p.speed_kmh, speed_kmh),
            p.gear,
            p.rpm,
            p.normalized_car_position,
            p.lap,
            p.curvature,
            p.target_accel_ms2,
            p.track_left_m,
            p.track_right_m,
        )
        for p in route.points
    ]
    return Route(points, closed=route.closed)


def _open_log(path: Path | None) -> TextIO | None:
    if path is None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("a", encoding="utf-8")


def _log(
    f: TextIO | None,
    frame: TelemetryFrame,
    command: ControlCommand,
    route_index: int,
    route_error_m: float,
    lateral_error_m: float,
    match: RouteMatch | None = None,
) -> None:
    if f is None:
        return
    row = {
        "ts": frame.timestamp,
        "packet": frame.packet_id,
        "track": frame.track,
        "car": frame.car_model,
        "x": frame.x,
        "y": frame.y,
        "z": frame.z,
        "heading": frame.heading,
        "speed_kmh": frame.speed_kmh,
        "target_speed_kmh": command.target_speed_kmh,
        "gear": frame.gear,
        "rpm": frame.rpm,
        "current_lap_ms": frame.current_lap_ms,
        "is_valid_lap": frame.is_valid_lap,
        "route_index": route_index,
        "route_error_m": route_error_m,
        "lateral_error_m": lateral_error_m,
        "steer": command.steer,
        "gas": command.gas,
        "brake": command.brake,
        "gear_up": command.gear_up,
        "gear_down": command.gear_down,
        "reason": command.reason,
    }
    if match is not None:
        row["route_projected_s_m"] = match.projected_s_m
        row["route_segment_t"] = match.segment_t
    f.write(
        json.dumps(
            row,
            separators=(",", ":"),
        )
        + "\n"
    )
    f.flush()


def _write_recovery_summary(
    path: Path | None,
    *,
    frame: TelemetryFrame,
    command: ControlCommand,
    route_index: int,
    route_error_m: float,
    lateral_error_m: float,
    heading_error_rad: float,
    exit_code: int,
    log_path: Path | None,
    reverse_attempted: bool,
    reverse_attempts: int = 0,
) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "result": command.reason,
                "success": command.reason == "recover:ready" and exit_code == 0,
                "exit_code": exit_code,
                "ts": frame.timestamp,
                "track": frame.track,
                "car": frame.car_model,
                "x": frame.x,
                "y": frame.y,
                "z": frame.z,
                "speed_kmh": frame.speed_kmh,
                "gear": frame.gear,
                "rpm": frame.rpm,
                "is_valid_lap": frame.is_valid_lap,
                "route_index": route_index,
                "route_error_m": route_error_m,
                "lateral_error_m": lateral_error_m,
                "heading_error_deg": math.degrees(heading_error_rad),
                "reverse_attempted": reverse_attempted,
                "reverse_attempts": reverse_attempts,
                "log": str(log_path) if log_path else None,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def _status_line(frame: TelemetryFrame, command: ControlCommand, route_index: int, route_error_m: float) -> str:
    return (
        f"idx={route_index:05d} err={route_error_m:5.2f}m speed={frame.speed_kmh:6.1f} "
        f"gear={frame.gear} steer={command.steer:+.2f} gas={command.gas:.2f} "
        f"brake={command.brake:.2f} reason={command.reason}"
    )


def _update_stale_timer(stale_since: float | None, now: float, packet_id: int, last_packet: int) -> float | None:
    if packet_id == last_packet:
        return stale_since if stale_since is not None else now
    return None


def _update_stuck_timer(stuck_since: float | None, now: float, speed_kmh: float, config: DriveConfig) -> float | None:
    if speed_kmh <= config.stuck_speed_kmh:
        return stuck_since if stuck_since is not None else now
    return None


def _update_drive_recover_timer(
    recover_since: float | None,
    now: float,
    frame: TelemetryFrame,
    route_error_m: float,
    command: ControlCommand,
    config: DriveConfig,
) -> float | None:
    if (
        command.reason.startswith("track")
        and command.gas >= config.drive_recover_min_gas
        and command.brake <= 0.0
        and frame.speed_kmh <= config.drive_recover_max_speed_kmh
        and route_error_m >= config.drive_recover_min_route_error_m
    ):
        return recover_since if recover_since is not None else now
    return None


def _route_heading_at(route: Route, index: int, ahead_m: float) -> float:
    cur = route.points[index % len(route.points)]
    nxt = route.target_ahead(index, ahead_m)
    return math.atan2(nxt.z - cur.z, nxt.x - cur.x)


def _vehicle_forward_heading(frame: TelemetryFrame) -> float:
    return normalize_angle(frame.heading + math.pi / 2.0)


def _pose_heading_error(route: Route, frame: TelemetryFrame, route_index: int, ahead_m: float) -> float:
    route_heading = _route_heading_at(route, route_index, ahead_m)
    vehicle_yaw = _vehicle_forward_heading(frame)
    return normalize_angle(route_heading - vehicle_yaw)


def _pose_is_aligned(route_error_m: float, heading_error_rad: float, ready_error_m: float, ready_heading_rad: float) -> bool:
    return route_error_m <= ready_error_m and abs(heading_error_rad) <= ready_heading_rad


def _recovery_requires_clearance(route_error_m: float, clearance_check_error_m: float, assume_clear: bool) -> bool:
    return not assume_clear and route_error_m > max(0.0, clearance_check_error_m)


def _forward_launch_shift(
    gear: int,
    now: float,
    last_shift_ts: float,
    shift_min_interval_s: float,
) -> tuple[bool, bool]:
    if now - last_shift_ts < shift_min_interval_s:
        return False, False
    if gear < 2:
        return True, False
    if gear > 2:
        return False, True
    return False, False


def _reverse_recovery_shift(
    gear: int,
    now: float,
    last_shift_ts: float,
    shift_min_interval_s: float,
) -> tuple[bool, bool]:
    if now - last_shift_ts < shift_min_interval_s:
        return False, False
    if gear > 0:
        return False, True
    return False, False


def _recovery_forward_gas(gear: int, follower_gas: float, launch: bool, launch_gas: float) -> float:
    if gear < 2:
        return 0.0
    if launch:
        return max(follower_gas, launch_gas)
    return follower_gas


def _recovery_reverse_steer(heading_error_rad: float, max_steer: float) -> float:
    if abs(heading_error_rad) < math.radians(3.0):
        return 0.0
    return -math.copysign(max(0.0, max_steer), heading_error_rad)


def _recovery_reverse_steer_for_pose(
    route: Route,
    frame: TelemetryFrame,
    route_index: int,
    ahead_m: float,
    max_steer: float,
) -> float:
    route_heading = _route_heading_at(route, route_index, ahead_m)
    vehicle_heading = _vehicle_forward_heading(frame)
    heading_error = normalize_angle(route_heading - vehicle_heading)
    return _recovery_reverse_steer(heading_error, max_steer)


def _recovery_alignment_command(
    args: argparse.Namespace,
    config: DriveConfig,
    frame: TelemetryFrame,
    heading_error_rad: float,
    *,
    now: float,
    last_shift_ts: float,
) -> ControlCommand | None:
    align_heading_rad = math.radians(max(0.0, args.align_heading_deg))
    if abs(heading_error_rad) <= align_heading_rad:
        return None
    gear_up, gear_down = _forward_launch_shift(frame.gear, now, last_shift_ts, config.shift_min_interval_s)
    if gear_up or gear_down:
        return ControlCommand(
            0.0,
            0.0,
            0.0,
            gear_up=gear_up,
            gear_down=gear_down,
            reason="recover:align_shift",
            target_speed_kmh=0.0,
        ).clipped()
    if frame.speed_kmh > max(0.0, args.align_speed):
        return ControlCommand(
            math.copysign(args.max_steer, heading_error_rad),
            0.0,
            max(0.0, min(1.0, args.align_brake)),
            reason="recover:align_brake",
            target_speed_kmh=0.0,
        ).clipped()
    return ControlCommand(
        math.copysign(args.max_steer, heading_error_rad),
        min(args.max_gas, max(0.0, args.align_gas)),
        0.0,
        reason="recover:align",
        target_speed_kmh=max(0.0, args.align_speed),
    ).clipped()


def _recovery_blocked_reason(
    *,
    elapsed_s: float,
    start_error_m: float,
    best_error_m: float,
    current_error_m: float,
    max_speed_kmh: float,
    timeout_s: float,
    min_speed_kmh: float,
    min_error_improvement_m: float,
    max_error_growth_m: float,
) -> str | None:
    if current_error_m - start_error_m >= max(0.0, max_error_growth_m):
        return "recover:blocked_error_growth"
    if elapsed_s < max(0.0, timeout_s):
        return None
    improved = start_error_m - best_error_m >= max(0.0, min_error_improvement_m)
    moved = max_speed_kmh >= max(0.0, min_speed_kmh)
    if not moved and not improved:
        return "recover:blocked_no_motion"
    if current_error_m > start_error_m and not improved:
        return "recover:blocked_no_progress"
    return None


def _route_index_wrapped(previous_index: int, current_index: int, route_len: int) -> bool:
    return previous_index > route_len * 0.8 and current_index < route_len * 0.2


def _sleep_to_rate(loop_started: float, loop_hz: float) -> None:
    delay = max(0.0, (1.0 / loop_hz) - (time.monotonic() - loop_started))
    time.sleep(delay)


if __name__ == "__main__":
    raise SystemExit(main())
