from __future__ import annotations

import argparse
import json
import math
import tempfile
import unittest
from pathlib import Path

from acc_autodrive.cli import (
    _apply_control_profile,
    _crossed_start_finish,
    _default_recover_log_path,
    _drive_auto_recover_args,
    _estimate_route_time_s,
    _finish_stop_after_wrap,
    _forward_launch_shift,
    _log_bin_stats,
    _log_bin_times,
    _parse_gas_cap_ranges,
    _parse_lateral_guard_ranges,
    _parse_predictive_lateral_guard_ranges,
    _pose_heading_error,
    _pose_is_aligned,
    _recovery_alignment_command,
    _recovery_blocked_reason,
    _recovery_forward_gas,
    _recovery_ready_command,
    _recovery_requires_clearance,
    _recovery_reverse_steer,
    _recovery_reverse_steer_for_pose,
    _reverse_recovery_shift,
    _route_bin_target_times,
    _route_index_wrapped,
    _route_laps_since_start,
    _select_complete_route_lap,
    _update_drive_recover_timer,
    _write_recovery_summary,
)
from acc_autodrive.control import RouteFollower
from acc_autodrive.models import ControlCommand, DriveConfig, TelemetryFrame
from acc_autodrive.optimizer import (
    cap_speed_profile,
    generate_physics_speed_profile,
    optimize_lap_profile,
    optimize_line,
    optimize_stability,
    transfer_speed_profile,
)
from acc_autodrive.planning import import_raceline_to_route, load_raceline_csv, resample_raceline_to_route
from acc_autodrive.route import Route, RoutePoint, preprocess_route


def frame(x: float, z: float, speed: float = 40.0, heading: float = 0.0, gear: int = 3) -> TelemetryFrame:
    return TelemetryFrame(
        timestamp=0.0,
        packet_id=1,
        status=2,
        session_type=0,
        track="test",
        car_model="test_car",
        x=x,
        y=0.0,
        z=z,
        velocity_x=speed / 3.6,
        velocity_y=0.0,
        velocity_z=0.0,
        heading=heading,
        pitch=0.0,
        roll=0.0,
        speed_kmh=speed,
        gear=gear,
        rpm=5000,
        max_rpm=8000,
        gas=0.0,
        brake=0.0,
        steer_angle=0.0,
        normalized_car_position=0.0,
        completed_laps=0,
        current_lap_ms=0,
        is_in_pit=False,
        is_in_pit_lane=False,
        is_valid_lap=True,
    )


def sample_route(count: int = 40) -> Route:
    points = [
        RoutePoint(i, float(i * 2), float(i * 2), 0.0, 0.0, 0.0, 45.0, 3, 5000, i / count, 0)
        for i in range(count)
    ]
    return Route(points)


def route_with_far_speed_drop(count: int = 40) -> Route:
    points = [
        RoutePoint(
            i,
            float(i * 2),
            float(i * 2),
            0.0,
            0.0,
            0.0,
            12.0 if i == 18 else 45.0,
            3,
            5000,
            i / count,
            0,
        )
        for i in range(count)
    ]
    return Route(points)


def route_with_speed_profile(speeds: list[float]) -> Route:
    points = [
        RoutePoint(i, float(i * 2), float(i * 2), 0.0, 0.0, 0.0, speed, 3, 5000, i / len(speeds), 0)
        for i, speed in enumerate(speeds)
    ]
    return Route(points)


def route_from_xz(coords: list[tuple[float, float]], speed_kmh: float = 120.0) -> Route:
    points = []
    distance_m = 0.0
    for idx, (x, z) in enumerate(coords):
        if idx > 0:
            prev_x, prev_z = coords[idx - 1]
            distance_m += math.hypot(x - prev_x, z - prev_z)
        points.append(RoutePoint(idx, distance_m, x, 0.0, z, 0.0, speed_kmh, 3, 5000, idx / len(coords), 0))
    return Route(points)


def route_with_quarter_turn(speed_kmh: float = 150.0) -> Route:
    coords = [(float(i * 2), 0.0) for i in range(20)]
    radius = 20.0
    center_x = 38.0
    center_z = 20.0
    for step in range(1, 21):
        angle = -math.pi / 2.0 + step * (math.pi / 2.0) / 20.0
        coords.append((center_x + radius * math.cos(angle), center_z + radius * math.sin(angle)))
    coords.extend((58.0, float(20 + i * 2)) for i in range(1, 20))
    return route_from_xz(coords, speed_kmh)


class RouteControlOptimizerTests(unittest.TestCase):
    def test_route_save_load_and_nearest(self) -> None:
        route = sample_route()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "route.csv"
            Route.save(path, route.points)
            loaded = Route.load(path)
        match = loaded.nearest(10.2, 1.0)
        self.assertEqual(match.index, 5)
        self.assertLess(match.distance_m, 1.1)

    def test_route_save_load_preserves_optional_geometry_fields(self) -> None:
        route = Route(
            [
                RoutePoint(
                    0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    50.0,
                    2,
                    3000,
                    0.0,
                    0,
                    curvature=0.0123,
                    target_accel_ms2=-1.5,
                    track_left_m=4.5,
                    track_right_m=5.5,
                ),
                RoutePoint(
                    1,
                    2.0,
                    2.0,
                    0.0,
                    0.0,
                    0.0,
                    55.0,
                    2,
                    3200,
                    0.5,
                    0,
                    curvature=0.0456,
                    target_accel_ms2=0.8,
                    track_left_m=4.0,
                    track_right_m=6.0,
                ),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "route.csv"
            Route.save(path, route.points)
            loaded = Route.load(path)

        self.assertAlmostEqual(loaded.points[0].curvature, 0.0123)
        self.assertAlmostEqual(loaded.points[1].target_accel_ms2, 0.8)
        self.assertAlmostEqual(loaded.points[0].track_left_m, 4.5)
        self.assertAlmostEqual(loaded.points[1].track_right_m, 6.0)

    def test_import_raceline_v2_schema_to_route_csv(self) -> None:
        csv_text = "\n".join(
            [
                "index,s_m,x,z,y,psi_rad,kappa_radpm,vx_mps,ax_mps2,gear,track_left_m,track_right_m",
                "0,0.0,0.0,0.0,0.0,0.0,0.01,40.0,1.0,3,5.0,5.0",
                "1,10.0,10.0,0.0,0.0,0.0,0.02,35.0,-2.0,3,5.0,5.0",
                "2,20.0,10.0,10.0,0.0,1.5707963268,0.03,30.0,-3.0,2,5.0,5.0",
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "raceline.csv"
            output = Path(tmp) / "route.csv"
            source.write_text(csv_text, encoding="utf-8")

            count = import_raceline_to_route(source, output, default_rpm=6200, speed_scale=0.5)
            route = Route.load(output)

        self.assertEqual(count, 3)
        self.assertAlmostEqual(route.points[0].speed_kmh, 72.0)
        self.assertAlmostEqual(route.points[1].target_accel_ms2, -0.5)
        self.assertAlmostEqual(route.points[0].track_left_m, 5.0)
        self.assertAlmostEqual(route.points[2].track_right_m, 5.0)
        self.assertEqual(route.points[0].rpm, 6200)
        self.assertAlmostEqual(route.points[2].heading, 1.5707963268)
        self.assertAlmostEqual(route.points[2].curvature, 0.03)

    def test_resample_raceline_preserves_planner_fields(self) -> None:
        csv_text = "\n".join(
            [
                "index,s_m,x,z,y,psi_rad,kappa_radpm,vx_mps,ax_mps2,gear,track_left_m,track_right_m",
                "0,0.0,0.0,0.0,0.0,0.0,0.00,20.0,1.0,3,4.0,5.0",
                "1,10.0,10.0,0.0,0.0,0.0,0.10,30.0,-1.0,4,6.0,7.0",
                "2,20.0,10.0,10.0,0.0,1.5707963268,0.20,40.0,-3.0,4,8.0,9.0",
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "raceline.csv"
            output = Path(tmp) / "route.csv"
            source.write_text(csv_text, encoding="utf-8")

            count = resample_raceline_to_route(source, output, spacing_m=5.0, default_rpm=6100, speed_scale=1.0)
            route = Route.load(output)

        self.assertGreater(count, 3)
        self.assertEqual(route.points[0].rpm, 6100)
        self.assertAlmostEqual(route.points[1].curvature, 0.05, delta=0.01)
        self.assertAlmostEqual(route.points[1].target_accel_ms2, 0.0, delta=0.04)
        self.assertAlmostEqual(route.points[1].track_left_m, 5.0, delta=0.04)

    def test_load_raceline_accepts_tum_xy_columns_and_drops_duplicate_closure(self) -> None:
        csv_text = "\n".join(
            [
                "s_m;x_m;y_m;psi_rad;kappa_radpm;vx_mps;ax_mps2",
                "0.0;0.0;0.0;0.0;0.00;20.0;0.0",
                "10.0;10.0;0.0;0.0;0.01;22.0;0.5",
                "20.0;10.0;10.0;1.5707963268;0.02;18.0;-1.0",
                "30.0;0.0;0.0;3.1415926536;0.00;20.0;0.0",
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "tum.csv"
            source.write_text(csv_text, encoding="utf-8")

            points = load_raceline_csv(source, default_gear=4)

        self.assertEqual(len(points), 3)
        self.assertEqual(points[0].gear, 4)
        self.assertAlmostEqual(points[2].z, 10.0)
        self.assertAlmostEqual(points[2].s_m, 20.0)

    def test_preprocess_route_resamples_and_computes_curvature(self) -> None:
        route = route_with_quarter_turn(speed_kmh=120.0)

        processed = preprocess_route(route, spacing_m=1.0, smooth_radius_m=0.0, smooth_speed_radius_m=0.0)
        segment_lengths = [
            math.hypot(
                processed[(idx + 1) % len(processed)].x - processed[idx].x,
                processed[(idx + 1) % len(processed)].z - processed[idx].z,
            )
            for idx in range(len(processed))
        ]

        self.assertGreater(len(processed), len(route.points))
        self.assertLess(max(segment_lengths), 1.25)
        self.assertGreater(max(abs(point.curvature) for point in processed), 0.01)

    def test_route_length_and_sampling_include_closing_segment(self) -> None:
        route = Route(
            [
                RoutePoint(0, 0.0, 0.0, 0.0, 0.0, 0.0, 50.0, 2, 3000, 0.0, 0, curvature=0.0, target_accel_ms2=0.0),
                RoutePoint(1, 10.0, 10.0, 0.0, 0.0, 0.0, 60.0, 2, 3200, 0.25, 0, curvature=0.1, target_accel_ms2=1.0),
                RoutePoint(2, 20.0, 10.0, 0.0, 10.0, 0.0, 70.0, 3, 4200, 0.50, 0, curvature=0.2, target_accel_ms2=2.0),
                RoutePoint(3, 30.0, 0.0, 0.0, 10.0, 0.0, 80.0, 3, 5200, 0.75, 0, curvature=0.3, target_accel_ms2=3.0),
            ]
        )

        sample = route.sample_at_distance(35.0)
        wrapped = route.target_from_s(35.0, 10.0)

        self.assertAlmostEqual(route.length_m, 40.0)
        self.assertAlmostEqual(sample.x, 0.0)
        self.assertAlmostEqual(sample.z, 5.0)
        self.assertAlmostEqual(sample.speed_kmh, 65.0)
        self.assertAlmostEqual(sample.normalized_car_position, 35.0 / 40.0)
        self.assertAlmostEqual(wrapped.x, 5.0)
        self.assertAlmostEqual(wrapped.z, 0.0)

    def test_open_route_does_not_sample_closing_segment(self) -> None:
        route = Route(
            [
                RoutePoint(0, 0.0, 0.0, 0.0, 0.0, 0.0, 50.0, 2, 3000, 0.0, 0),
                RoutePoint(1, 10.0, 10.0, 0.0, 0.0, 0.0, 60.0, 2, 3200, 0.5, 0),
                RoutePoint(2, 20.0, 20.0, 0.0, 0.0, 0.0, 70.0, 3, 4200, 1.0, 0),
            ],
            closed=False,
        )

        sample = route.sample_at_distance(25.0)
        match = route.nearest(20.0, 4.0, start_index=1)

        self.assertFalse(route.closed)
        self.assertAlmostEqual(route.length_m, 20.0)
        self.assertAlmostEqual(sample.x, 20.0)
        self.assertEqual(match.index, 1)

    def test_preprocess_route_preserves_closed_loop_length(self) -> None:
        route = route_from_xz([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)], speed_kmh=80.0)

        processed = preprocess_route(route, spacing_m=5.0, smooth_radius_m=0.0, smooth_speed_radius_m=0.0)
        processed_route = Route(processed)

        self.assertEqual(len(processed), 8)
        self.assertAlmostEqual(processed_route.length_m, 40.0)
        self.assertAlmostEqual(processed[-1].normalized_car_position, 35.0 / 40.0)

    def test_nearest_uses_segment_projection(self) -> None:
        route = sample_route()

        match = route.nearest(11.0, 0.25, start_index=5)

        self.assertEqual(match.index, 5)
        self.assertAlmostEqual(match.distance_m, 0.25, delta=0.01)
        self.assertAlmostEqual(match.signed_lateral_error_m, 0.25, delta=0.01)
        self.assertAlmostEqual(match.projected_s_m, 11.0, delta=0.01)
        self.assertAlmostEqual(match.segment_t, 0.5, delta=0.01)
        self.assertAlmostEqual(match.point.x, 11.0, delta=0.01)

    def test_route_samples_interpolated_targets_by_distance(self) -> None:
        route = Route(
            [
                RoutePoint(0, 0.0, 0.0, 0.0, 0.0, 0.0, 50.0, 2, 3000, 0.0, 0, curvature=0.0, target_accel_ms2=-1.0),
                RoutePoint(1, 10.0, 10.0, 0.0, 0.0, 0.0, 70.0, 3, 5000, 0.5, 0, curvature=0.2, target_accel_ms2=1.0),
                RoutePoint(2, 20.0, 20.0, 0.0, 0.0, 0.0, 90.0, 4, 7000, 1.0, 0, curvature=0.4, target_accel_ms2=3.0),
            ]
        )

        sample = route.sample_at_distance(5.0)
        target = route.target_from_s(3.0, 5.0)

        self.assertAlmostEqual(sample.x, 5.0)
        self.assertAlmostEqual(sample.speed_kmh, 60.0)
        self.assertAlmostEqual(sample.curvature, 0.1)
        self.assertAlmostEqual(sample.target_accel_ms2, 0.0)
        self.assertAlmostEqual(target.x, 8.0)
        self.assertAlmostEqual(target.speed_kmh, 66.0)

    def test_follower_uses_projected_s_for_speed_lookahead(self) -> None:
        route = Route(
            [
                RoutePoint(i, float(i * 10), float(i * 10), 0.0, 0.0, 0.0, 50.0 + i * 20.0, 3, 5000, i / 4, 0)
                for i in range(4)
            ]
        )
        follower = RouteFollower(
            route,
            DriveConfig(
                min_route_points=4,
                speed_lookahead_min_m=4.0,
                speed_lookahead_max_m=4.0,
                speed_lookahead_gain=0.0,
            ),
        )
        follower.state.capture_mode = False

        command, match = follower.compute(frame(1.0, 0.0, speed=40.0, heading=-math.pi / 2.0), dt=0.1)

        self.assertAlmostEqual(match.projected_s_m, 1.0, delta=0.01)
        self.assertAlmostEqual(command.target_speed_kmh, 60.0, delta=0.01)

    def test_follower_outputs_clipped_controls(self) -> None:
        follower = RouteFollower(sample_route(), DriveConfig(max_gas=0.3, max_brake=0.4, max_steer=0.5))
        command, match = follower.compute(frame(2.0, 0.0, speed=20.0), dt=0.1)
        self.assertIn(match.index, (0, 1))
        self.assertGreaterEqual(command.steer, -0.5)
        self.assertLessEqual(command.steer, 0.5)
        self.assertGreaterEqual(command.gas, 0.0)
        self.assertLessEqual(command.gas, 0.3)
        self.assertGreater(command.target_speed_kmh, 0.0)

    def test_route_time_estimate_uses_speed_scale(self) -> None:
        route = sample_route()
        full_speed_time = _estimate_route_time_s(route, speed_scale=1.0, speed_cap_kmh=0.0)
        scaled_time = _estimate_route_time_s(route, speed_scale=0.5, speed_cap_kmh=0.0)

        self.assertGreater(scaled_time, full_speed_time)

    def test_route_time_estimate_includes_closing_segment(self) -> None:
        route = Route(
            [
                RoutePoint(0, 0.0, 0.0, 0.0, 0.0, 0.0, 36.0, 2, 3000, 0.0, 0),
                RoutePoint(1, 10.0, 10.0, 0.0, 0.0, 0.0, 36.0, 2, 3000, 0.25, 0),
                RoutePoint(2, 20.0, 10.0, 0.0, 10.0, 0.0, 36.0, 2, 3000, 0.50, 0),
                RoutePoint(3, 30.0, 0.0, 0.0, 10.0, 0.0, 36.0, 2, 3000, 0.75, 0),
            ]
        )
        open_route = Route(route.points, closed=False)

        self.assertAlmostEqual(_estimate_route_time_s(route, 1.0, 0.0), 4.0)
        self.assertAlmostEqual(_estimate_route_time_s(open_route, 1.0, 0.0), 3.0)

    def test_stanley_steer_is_quiet_when_aligned_on_route(self) -> None:
        follower = RouteFollower(sample_route(), DriveConfig())
        command, _match = follower.compute(frame(2.0, 0.0, speed=50.0, heading=-math.pi / 2.0), dt=0.1)

        self.assertAlmostEqual(command.steer, 0.0, delta=0.03)

    def test_stanley_steer_corrects_lateral_error(self) -> None:
        follower = RouteFollower(sample_route(), DriveConfig())
        command, match = follower.compute(frame(2.0, 1.0, speed=50.0, heading=-math.pi / 2.0), dt=0.1)

        self.assertGreater(match.signed_lateral_error_m, 0.0)
        self.assertLess(command.steer, 0.0)

    def test_follower_cuts_throttle_when_far_from_route(self) -> None:
        follower = RouteFollower(sample_route(), DriveConfig(max_gas=0.6, max_brake=0.6, max_steer=0.7))
        command, match = follower.compute(frame(10.0, 8.0, speed=70.0), dt=0.1)

        self.assertGreater(match.distance_m, 5.0)
        self.assertEqual(command.gas, 0.0)
        self.assertGreater(command.brake, 0.0)

    def test_follower_can_creep_back_to_route_from_standstill(self) -> None:
        follower = RouteFollower(
            sample_route(),
            DriveConfig(max_gas=0.6, max_brake=0.6, max_steer=0.7, capture_max_gas=0.35, capture_max_steer=0.45),
        )
        command, match = follower.compute(frame(10.0, 4.0, speed=0.0, heading=-math.pi / 2.0), dt=0.1)

        self.assertGreater(match.distance_m, 3.0)
        self.assertGreater(command.gas, 0.0)
        self.assertLessEqual(command.gas, 0.35)
        self.assertLessEqual(abs(command.steer), 0.45)
        self.assertEqual(command.brake, 0.0)

    def test_capture_aborts_when_heading_is_too_far_off_route(self) -> None:
        follower = RouteFollower(sample_route(), DriveConfig(capture_heading_abort_rad=0.5))

        command, _match = follower.compute(frame(10.0, 0.5, speed=0.0, heading=0.0), dt=0.1)

        self.assertEqual(command.reason, "capture_heading_abort")
        self.assertEqual(command.gas, 0.0)

    def test_downshift_is_disabled_by_default(self) -> None:
        follower = RouteFollower(sample_route(), DriveConfig())
        low_rpm = frame(10.0, 0.0, speed=80.0, heading=-math.pi / 2.0)
        object.__setattr__(low_rpm, "gear", 4)
        object.__setattr__(low_rpm, "rpm", 2000)
        object.__setattr__(low_rpm, "max_rpm", 8000)

        self.assertEqual(follower._shift_decision(low_rpm), (False, False))

    def test_upshift_uses_configured_max_gear(self) -> None:
        follower = RouteFollower(sample_route(), DriveConfig(max_gear=7))
        high_rpm = frame(10.0, 0.0, speed=230.0, heading=-math.pi / 2.0)
        object.__setattr__(high_rpm, "gear", 6)
        object.__setattr__(high_rpm, "rpm", 7600)
        object.__setattr__(high_rpm, "max_rpm", 8000)

        self.assertEqual(follower._shift_decision(high_rpm), (True, False))

    def test_route_gear_target_can_request_downshift(self) -> None:
        follower = RouteFollower(sample_route(), DriveConfig(follow_route_gears=True))
        current = frame(10.0, 0.0, speed=95.0, heading=-math.pi / 2.0)
        object.__setattr__(current, "gear", 6)

        self.assertEqual(follower._shift_decision(current, target_gear=4), (False, True))

    def test_route_gear_target_does_not_request_upshift(self) -> None:
        follower = RouteFollower(sample_route(), DriveConfig(follow_route_gears=True, max_gear=7))
        current = frame(10.0, 0.0, speed=160.0, heading=-math.pi / 2.0)
        object.__setattr__(current, "gear", 4)

        self.assertEqual(follower._shift_decision(current, target_gear=5), (False, False))

    def test_speed_gear_assist_requests_downshift_for_low_speed_high_gear(self) -> None:
        follower = RouteFollower(sample_route(), DriveConfig(speed_gear_assist=True))
        current = frame(10.0, 0.0, speed=92.0, heading=-math.pi / 2.0)
        object.__setattr__(current, "gear", 5)
        object.__setattr__(current, "rpm", 3600)
        object.__setattr__(current, "max_rpm", 8000)

        command, _match = follower.compute(current, dt=0.1)

        self.assertFalse(command.gear_up)
        self.assertTrue(command.gear_down)

    def test_speed_gear_assist_does_not_force_unsafe_high_speed_downshift(self) -> None:
        follower = RouteFollower(sample_route(), DriveConfig(speed_gear_assist=True))
        current = frame(10.0, 0.0, speed=232.0, heading=-math.pi / 2.0)
        object.__setattr__(current, "gear", 6)
        object.__setattr__(current, "rpm", 5200)
        object.__setattr__(current, "max_rpm", 8000)

        command, _match = follower.compute(current, dt=0.1)

        self.assertFalse(command.gear_up)
        self.assertFalse(command.gear_down)

    def test_route_gear_target_is_ignored_during_low_speed_capture(self) -> None:
        route = sample_route()
        follower = RouteFollower(route, DriveConfig(follow_route_gears=True, route_gear_min_speed_kmh=80.0))
        low_speed = frame(0.0, 0.0, speed=20.0, heading=-math.pi / 2.0)
        object.__setattr__(low_speed, "gear", 2)
        object.__setattr__(low_speed, "rpm", 3000)
        object.__setattr__(route.points[5], "gear", 7)

        command, _match = follower.compute(low_speed, dt=0.1)

        self.assertFalse(command.gear_up)
        self.assertFalse(command.gear_down)

    def test_steer_stabilizer_suppresses_small_sign_flips(self) -> None:
        follower = RouteFollower(sample_route(), DriveConfig())
        follower.state.last_steer = 0.12

        steer = follower._stabilize_steer(-0.08, lateral_error_abs=0.2, recovery_active=False)

        self.assertGreaterEqual(steer, 0.0)

    def test_high_speed_steer_stabilizer_suppresses_tiny_flips(self) -> None:
        follower = RouteFollower(
            sample_route(),
            DriveConfig(steer_high_speed_min_kmh=120.0, steer_high_speed_deadband=0.04),
        )
        follower.state.last_steer = 0.05

        steer = follower._stabilize_steer(-0.05, lateral_error_abs=0.4, speed_kmh=180.0, recovery_active=False)

        self.assertGreaterEqual(steer, 0.0)

    def test_high_speed_steer_deadband_can_be_disabled_for_curves(self) -> None:
        follower = RouteFollower(
            sample_route(),
            DriveConfig(
                steer_high_speed_min_kmh=120.0,
                steer_high_speed_deadband=0.04,
                steer_smoothing=1.0,
            ),
        )

        steer = follower._stabilize_steer(
            0.03,
            lateral_error_abs=0.2,
            speed_kmh=180.0,
            recovery_active=False,
            high_speed_deadband_allowed=False,
        )

        self.assertAlmostEqual(steer, 0.03)

    def test_high_speed_steer_deadband_requires_straight_route_ahead(self) -> None:
        route = Route(
            [
                RoutePoint(0, 0.0, 0.0, 0.0, 0.0, 0.0, 180.0, 5, 6500, 0.0, 0, curvature=0.0),
                RoutePoint(1, 10.0, 10.0, 0.0, 0.0, 0.0, 180.0, 5, 6500, 0.25, 0, curvature=0.0010),
                RoutePoint(2, 20.0, 20.0, 0.0, 0.0, 0.0, 180.0, 5, 6500, 0.50, 0, curvature=0.0),
                RoutePoint(3, 30.0, 30.0, 0.0, 0.0, 0.0, 180.0, 5, 6500, 0.75, 0, curvature=0.0),
            ]
        )
        follower = RouteFollower(
            route,
            DriveConfig(
                min_route_points=4,
                steer_high_speed_deadband_max_curvature=0.0005,
                steer_high_speed_deadband_lookahead_m=20.0,
            ),
        )

        self.assertFalse(follower._allow_high_speed_steer_deadband(0.0))

    def test_steer_rate_limit_relaxes_for_large_corrections(self) -> None:
        follower = RouteFollower(
            sample_route(),
            DriveConfig(
                steer_rate_limit_per_s=0.5,
                steer_rate_limit_bypass_error_m=1.0,
                steer_rate_limit_bypass_steer=0.18,
                steer_rate_limit_bypass_per_s=5.0,
            ),
        )
        follower.state.last_steer = 0.0

        small_limit = follower._steer_rate_limit(0.10, lateral_error_abs=0.2, recovery_active=False)
        small_step = follower._limit_steer_rate(0.10, dt=0.1, limit_per_s=small_limit)
        error_limit = follower._steer_rate_limit(0.10, lateral_error_abs=1.2, recovery_active=False)
        error_step = follower._limit_steer_rate(0.10, dt=0.1, limit_per_s=error_limit)
        steer_limit = follower._steer_rate_limit(0.50, lateral_error_abs=0.2, recovery_active=False)
        steer_step = follower._limit_steer_rate(0.50, dt=0.1, limit_per_s=steer_limit)

        self.assertLess(small_step, 0.10)
        self.assertAlmostEqual(error_step, 0.10)
        self.assertAlmostEqual(steer_step, 0.50)

    def test_stanley_lateral_rate_damps_overshoot(self) -> None:
        follower = RouteFollower(sample_route(), DriveConfig(stanley_lateral_damping_gain=0.50))
        current = frame(2.0, 1.0, speed=50.0, heading=-math.pi / 2.0)

        steady = follower._stanley_steer(current, route_index=1, lateral_error=1.0, lateral_rate_m_s=0.0)
        worsening = follower._stanley_steer(current, route_index=1, lateral_error=1.0, lateral_rate_m_s=3.0)
        recovering = follower._stanley_steer(current, route_index=1, lateral_error=1.0, lateral_rate_m_s=-3.0)

        self.assertLess(worsening, steady)
        self.assertGreater(recovering, steady)

    def test_stanley_curvature_feedforward_is_enabled_by_default_and_optional(self) -> None:
        route = Route(
            [
                RoutePoint(i, float(i * 2), float(i * 2), 0.0, 0.0, 0.0, 70.0, 3, 5000, i / 20, 0, curvature=0.04)
                for i in range(20)
            ]
        )
        current = frame(2.0, 0.0, speed=70.0, heading=-math.pi / 2.0)

        disabled = RouteFollower(route, DriveConfig(stanley_curvature_feedforward_gain=0.0))._stanley_steer(
            current,
            route_index=1,
            lateral_error=0.0,
            lateral_rate_m_s=0.0,
        )
        default = RouteFollower(route, DriveConfig())._stanley_steer(
            current,
            route_index=1,
            lateral_error=0.0,
            lateral_rate_m_s=0.0,
        )
        with_feedforward = RouteFollower(
            route,
            DriveConfig(stanley_curvature_feedforward_gain=1.0),
        )._stanley_steer(current, route_index=1, lateral_error=0.0, lateral_rate_m_s=0.0)

        self.assertAlmostEqual(disabled, 0.0, delta=0.01)
        self.assertNotAlmostEqual(default, disabled, delta=0.01)
        self.assertGreater(abs(with_feedforward), abs(default))

    def test_low_speed_stanley_scale_strengthens_large_error_correction(self) -> None:
        route = sample_route()
        current = frame(2.0, 1.0, speed=65.0, heading=-math.pi / 2.0)
        baseline = RouteFollower(route, DriveConfig())._stanley_steer(
            current,
            route_index=1,
            lateral_error=1.0,
            lateral_rate_m_s=0.0,
        )
        scaled = RouteFollower(
            route,
            DriveConfig(
                stanley_low_speed_cross_track_scale=1.6,
                stanley_low_speed_max_kmh=95.0,
                stanley_low_speed_min_error_m=0.45,
            ),
        )._stanley_steer(current, route_index=1, lateral_error=1.0, lateral_rate_m_s=0.0)

        self.assertLess(scaled, baseline)

    def test_low_speed_stanley_scale_does_not_affect_small_errors(self) -> None:
        route = sample_route()
        current = frame(2.0, 0.2, speed=65.0, heading=-math.pi / 2.0)
        baseline = RouteFollower(route, DriveConfig())._stanley_steer(
            current,
            route_index=1,
            lateral_error=0.2,
            lateral_rate_m_s=0.0,
        )
        scaled = RouteFollower(
            route,
            DriveConfig(
                stanley_low_speed_cross_track_scale=1.6,
                stanley_low_speed_max_kmh=95.0,
                stanley_low_speed_min_error_m=0.45,
            ),
        )._stanley_steer(current, route_index=1, lateral_error=0.2, lateral_rate_m_s=0.0)

        self.assertAlmostEqual(scaled, baseline)

    def test_hybrid_steer_prioritizes_lateral_recovery_in_slow_large_error(self) -> None:
        route = sample_route()
        current = frame(2.0, -3.0, speed=20.0, heading=-math.pi / 2.0 + 0.45)
        follower = RouteFollower(
            route,
            DriveConfig(
                steer_controller="hybrid",
                hybrid_blend_max_kmh=95.0,
                hybrid_blend_min_error_m=0.45,
                hybrid_pure_pursuit_weight=0.70,
                hybrid_lateral_error_gain=0.16,
                hybrid_lateral_error_limit=0.45,
            ),
        )

        stanley = follower._stanley_steer(
            current,
            route_index=1,
            lateral_error=-3.0,
            lateral_rate_m_s=0.0,
            route_s_m=2.0,
        )
        hybrid = follower._hybrid_steer(
            current,
            route_index=1,
            route_s_m=2.0,
            lateral_error=-3.0,
            lateral_rate_m_s=0.0,
        )

        self.assertLess(stanley, 0.0)
        self.assertGreater(hybrid, 0.0)

    def test_pedal_stabilizer_limits_gas_brake_flip(self) -> None:
        follower = RouteFollower(
            sample_route(),
            DriveConfig(gas_fall_rate_per_s=5.0, brake_rise_rate_per_s=2.0),
        )
        follower.state.last_gas = 0.8

        gas, brake = follower._stabilize_pedals(gas=0.0, brake=0.7, speed_error_kmh=-8.0, dt=0.1)

        self.assertLess(gas, 0.8)
        self.assertLessEqual(brake, 0.2)
        self.assertFalse(gas > 0.02 and brake > 0.02)

    def test_pedal_stabilizer_blocks_early_gas_after_brake(self) -> None:
        follower = RouteFollower(sample_route(), DriveConfig(gas_after_brake_deadband_kmh=4.0))
        follower.state.last_brake = 0.4

        gas, brake = follower._stabilize_pedals(gas=0.5, brake=0.0, speed_error_kmh=1.0, dt=0.1)

        self.assertEqual(gas, 0.0)
        self.assertLess(brake, 0.4)

    def test_pedal_stabilizer_blocks_early_brake_after_gas(self) -> None:
        follower = RouteFollower(sample_route(), DriveConfig(brake_after_gas_deadband_kmh=4.0))
        follower.state.last_gas = 0.4

        gas, brake = follower._stabilize_pedals(gas=0.0, brake=0.5, speed_error_kmh=-2.0, dt=0.1)

        self.assertLess(gas, 0.4)
        self.assertEqual(brake, 0.0)

    def test_pedal_stabilizer_allows_hard_brake_after_gas(self) -> None:
        follower = RouteFollower(
            sample_route(),
            DriveConfig(brake_after_gas_deadband_kmh=4.0, gas_fall_rate_per_s=20.0, brake_rise_rate_per_s=20.0),
        )
        follower.state.last_gas = 0.4

        gas, brake = follower._stabilize_pedals(gas=0.0, brake=0.5, speed_error_kmh=-8.0, dt=0.1)

        self.assertEqual(gas, 0.0)
        self.assertGreater(brake, 0.0)

    def test_no_brake_range_suppresses_small_overspeed_brake(self) -> None:
        route = route_with_speed_profile([220.0] * 12 + [205.0] * 28)
        follower = RouteFollower(
            route,
            DriveConfig(
                max_gas=1.0,
                max_brake=1.0,
                speed_kp=0.02,
                speed_ki=0.0,
                speed_kd=0.0,
                speed_deadband_kmh=0.0,
                brake_deadband_kmh=1.0,
                brake_gain=0.1,
                gas_rise_rate_per_s=20.0,
                brake_rise_rate_per_s=20.0,
                no_brake_ranges=((5, 14),),
                no_brake_max_overspeed_kmh=12.0,
                no_brake_max_route_error_m=1.0,
            ),
        )
        follower.state.capture_mode = False

        command, match = follower.compute(frame(20.0, 0.0, speed=213.0, heading=-math.pi / 2.0), dt=0.1)

        self.assertIn(match.index, range(9, 12))
        self.assertEqual(command.brake, 0.0)
        self.assertGreater(command.gas, 0.0)

    def test_no_brake_range_allows_large_overspeed_brake(self) -> None:
        route = route_with_speed_profile([220.0] * 12 + [205.0] * 28)
        follower = RouteFollower(
            route,
            DriveConfig(
                max_gas=1.0,
                max_brake=1.0,
                speed_kp=0.02,
                speed_ki=0.0,
                speed_kd=0.0,
                speed_deadband_kmh=0.0,
                brake_deadband_kmh=1.0,
                brake_gain=0.1,
                gas_rise_rate_per_s=20.0,
                brake_rise_rate_per_s=20.0,
                no_brake_ranges=((5, 14),),
                no_brake_max_overspeed_kmh=4.0,
                no_brake_max_route_error_m=1.0,
            ),
        )
        follower.state.capture_mode = False

        command, _match = follower.compute(frame(20.0, 0.0, speed=213.0, heading=-math.pi / 2.0), dt=0.1)

        self.assertGreater(command.brake, 0.0)

    def test_gas_cap_range_limits_local_full_throttle(self) -> None:
        follower = RouteFollower(
            sample_route(),
            DriveConfig(
                max_gas=1.0,
                speed_kp=0.02,
                speed_ki=0.0,
                speed_kd=0.0,
                speed_deadband_kmh=0.0,
                full_gas_error_kmh=4.0,
                gas_rise_rate_per_s=20.0,
                gas_cap_ranges=((8, 12, 0.42),),
            ),
        )
        follower.state.capture_mode = False

        command, match = follower.compute(frame(20.0, 0.0, speed=30.0, heading=-math.pi / 2.0), dt=0.1)

        self.assertIn(match.index, range(9, 12))
        self.assertAlmostEqual(command.gas, 0.42)

    def test_steer_cap_range_limits_local_steer(self) -> None:
        follower = RouteFollower(
            sample_route(),
            DriveConfig(
                max_steer=1.0,
                steer_controller="pure-pursuit",
                steer_cap_ranges=((8, 12, -0.05, 1.0),),
                steer_rate_limit_per_s=20.0,
                steer_smoothing=1.0,
            ),
        )
        follower.state.capture_mode = False

        command, match = follower.compute(frame(20.0, -4.0, speed=50.0, heading=-math.pi / 2.0), dt=0.1)

        self.assertIn(match.index, range(8, 13))
        self.assertGreaterEqual(command.steer, -0.05)

    def test_lateral_guard_adds_boundary_correction(self) -> None:
        follower = RouteFollower(
            sample_route(),
            DriveConfig(
                max_steer=0.8,
                lateral_guard_ranges=((8, 12, -0.7, 1.2, 0.5, 0.3),),
            ),
        )

        self.assertGreater(follower._lateral_guard_steer(10, -1.1, 0.0), 0.0)
        self.assertLess(follower._lateral_guard_steer(10, 1.8, 0.0), 0.0)
        self.assertEqual(follower._lateral_guard_steer(3, -1.1, 0.0), 0.0)

    def test_predictive_lateral_guard_uses_lateral_rate(self) -> None:
        follower = RouteFollower(
            sample_route(),
            DriveConfig(
                max_steer=0.8,
                predictive_lateral_guard_ranges=((8, 12, -0.7, 1.2, 0.5, 0.4, 0.25),),
            ),
        )

        self.assertGreater(follower._predictive_lateral_guard_steer(10, 0.2, -3.0, 0.0), 0.0)
        self.assertLess(follower._predictive_lateral_guard_steer(10, 0.2, 3.0, 0.0), 0.0)
        self.assertEqual(follower._predictive_lateral_guard_steer(3, 0.2, -3.0, 0.0), 0.0)

    def test_track_margin_guard_uses_route_corridor(self) -> None:
        follower = RouteFollower(
            sample_route(),
            DriveConfig(max_steer=0.8, track_margin_min_m=0.7, track_margin_gain=0.5, track_margin_steer_limit=0.3),
        )
        point = RoutePoint(0, 0.0, 0.0, 0.0, 0.0, 0.0, 80.0, 3, 5000, 0.0, 0, track_left_m=1.0, track_right_m=1.0)

        self.assertLess(follower._track_margin_guard_steer(point, 0.6, 0.0), 0.0)
        self.assertGreater(follower._track_margin_guard_steer(point, -0.6, 0.0), 0.0)

    def test_planner_v2_profile_enables_single_accel_longitudinal_channel(self) -> None:
        args = argparse.Namespace(
            control_profile="planner-v2",
            disable_track_margin_guard=False,
            track_margin_min=0.7,
            track_margin_gain=0.25,
            track_margin_steer_limit=0.25,
        )
        config = _apply_control_profile(
            DriveConfig(
                min_route_points=20,
                max_gas=1.0,
                max_brake=1.0,
                longitudinal_controller="speed-pid",
                full_gas_error_kmh=5.0,
                accel_full_gas_lookahead_m=20.0,
                exit_throttle_lookahead_m=20.0,
                no_brake_ranges=((1, 5),),
                gas_cap_ranges=((1, 5, 0.1),),
                error_slowdown_start_m=1.0,
                error_brake_start_m=2.0,
            ),
            args,
        )

        self.assertEqual(config.longitudinal_controller, "accel")
        self.assertTrue(config.planner_v2_longitudinal)
        self.assertEqual(config.no_brake_ranges, ())
        self.assertEqual(config.gas_cap_ranges, ())
        self.assertEqual(config.accel_full_gas_lookahead_m, 0.0)

    def test_planner_v2_longitudinal_skips_legacy_route_error_throttle_cut(self) -> None:
        points = [
            RoutePoint(i, float(i * 2), float(i * 2), 0.0, 0.0, 0.0, 80.0, 3, 5000, i / 20, 0, target_accel_ms2=3.0)
            for i in range(20)
        ]
        legacy = RouteFollower(
            Route(points),
            DriveConfig(
                longitudinal_controller="accel",
                max_gas=1.0,
                accel_speed_kp=0.0,
                accel_speed_kd=0.0,
                throttle_accel_ms2=6.0,
                error_slowdown_start_m=1.0,
                error_throttle_cut_m=3.0,
                gas_rise_rate_per_s=20.0,
            ),
        )
        planner = RouteFollower(
            Route(points),
            DriveConfig(
                longitudinal_controller="accel",
                planner_v2_longitudinal=True,
                max_gas=1.0,
                accel_speed_kp=0.0,
                accel_speed_kd=0.0,
                throttle_accel_ms2=6.0,
                error_slowdown_start_m=1.0,
                error_throttle_cut_m=3.0,
                gas_rise_rate_per_s=20.0,
            ),
        )
        legacy.state.capture_mode = False
        planner.state.capture_mode = False

        legacy_command, _legacy_match = legacy.compute(frame(4.0, 2.5, speed=80.0, heading=-math.pi / 2.0), dt=0.1)
        planner_command, _planner_match = planner.compute(frame(4.0, 2.5, speed=80.0, heading=-math.pi / 2.0), dt=0.1)

        self.assertLess(legacy_command.gas, 0.5)
        self.assertAlmostEqual(planner_command.gas, 0.5, delta=0.01)

    def test_parse_gas_cap_ranges(self) -> None:
        self.assertEqual(_parse_gas_cap_ranges(["390:430:0.55", "431:455:0.80"]), [(390, 430, 0.55), (431, 455, 0.80)])

    def test_parse_lateral_guard_ranges(self) -> None:
        self.assertEqual(
            _parse_lateral_guard_ranges(["860:890:-0.70:1.80:0.55:0.35"]),
            [(860, 890, -0.70, 1.80, 0.55, 0.35)],
        )

    def test_parse_predictive_lateral_guard_ranges(self) -> None:
        self.assertEqual(
            _parse_predictive_lateral_guard_ranges(["830:900:-0.80:1.30:0.45:0.30:0.18"]),
            [(830, 900, -0.80, 1.30, 0.45, 0.30, 0.18)],
        )

    def test_speed_deadband_coasts_near_target(self) -> None:
        follower = RouteFollower(sample_route(), DriveConfig(speed_deadband_kmh=2.0))

        command, _match = follower.compute(frame(2.0, 0.0, speed=44.0, heading=-math.pi / 2.0), dt=0.1)

        self.assertEqual(command.gas, 0.0)
        self.assertEqual(command.brake, 0.0)

    def test_accel_longitudinal_controller_uses_negative_target_accel(self) -> None:
        points = [
            RoutePoint(i, float(i * 2), float(i * 2), 0.0, 0.0, 0.0, 100.0, 4, 6000, i / 20, 0, target_accel_ms2=-5.0)
            for i in range(20)
        ]
        follower = RouteFollower(
            Route(points),
            DriveConfig(
                longitudinal_controller="accel",
                max_brake=1.0,
                accel_speed_kp=0.0,
                accel_speed_kd=0.0,
                brake_decel_ms2=10.0,
                brake_rise_rate_per_s=20.0,
            ),
        )
        follower.state.capture_mode = False

        command, _match = follower.compute(frame(2.0, 0.0, speed=100.0, heading=-math.pi / 2.0), dt=0.1)

        self.assertEqual(command.gas, 0.0)
        self.assertAlmostEqual(command.brake, 0.5, delta=0.01)

    def test_accel_longitudinal_controller_uses_positive_target_accel(self) -> None:
        points = [
            RoutePoint(i, float(i * 2), float(i * 2), 0.0, 0.0, 0.0, 100.0, 4, 6000, i / 20, 0, target_accel_ms2=3.0)
            for i in range(20)
        ]
        follower = RouteFollower(
            Route(points),
            DriveConfig(
                longitudinal_controller="accel",
                max_gas=1.0,
                accel_speed_kp=0.0,
                accel_speed_kd=0.0,
                throttle_accel_ms2=6.0,
                gas_rise_rate_per_s=20.0,
            ),
        )
        follower.state.capture_mode = False

        command, _match = follower.compute(frame(2.0, 0.0, speed=100.0, heading=-math.pi / 2.0), dt=0.1)

        self.assertAlmostEqual(command.gas, 0.5, delta=0.01)
        self.assertEqual(command.brake, 0.0)

    def test_accel_longitudinal_controller_uses_lookahead_target_accel(self) -> None:
        points = [
            RoutePoint(i, float(i * 2), float(i * 2), 0.0, 0.0, 0.0, 150.0, 4, 6000, i / 20, 0, target_accel_ms2=-4.0)
            for i in range(20)
        ]
        for i in range(4, len(points)):
            points[i] = RoutePoint(
                points[i].index,
                points[i].distance_m,
                points[i].x,
                points[i].y,
                points[i].z,
                points[i].heading,
                points[i].speed_kmh,
                points[i].gear,
                points[i].rpm,
                points[i].normalized_car_position,
                points[i].lap,
                points[i].curvature,
                target_accel_ms2=2.0,
            )
        follower = RouteFollower(
            Route(points),
            DriveConfig(
                longitudinal_controller="accel",
                speed_lookahead_min_m=8.0,
                speed_lookahead_max_m=8.0,
                speed_lookahead_gain=0.0,
                max_gas=1.0,
                max_brake=1.0,
                accel_speed_kp=0.0,
                accel_speed_kd=0.0,
                throttle_accel_ms2=4.0,
                brake_decel_ms2=10.0,
                gas_rise_rate_per_s=20.0,
                brake_rise_rate_per_s=20.0,
            ),
        )
        follower.state.capture_mode = False

        command, _match = follower.compute(frame(0.0, 0.0, speed=120.0, heading=-math.pi / 2.0), dt=0.1)

        self.assertGreater(command.gas, 0.0)
        self.assertEqual(command.brake, 0.0)

    def test_accel_longitudinal_controller_does_not_brake_when_under_target(self) -> None:
        points = [
            RoutePoint(i, float(i * 2), float(i * 2), 0.0, 0.0, 0.0, 150.0, 4, 6000, i / 20, 0, target_accel_ms2=-7.5)
            for i in range(20)
        ]
        follower = RouteFollower(
            Route(points),
            DriveConfig(
                longitudinal_controller="accel",
                speed_lookahead_min_m=8.0,
                speed_lookahead_max_m=8.0,
                speed_lookahead_gain=0.0,
                max_gas=1.0,
                max_brake=1.0,
                accel_speed_kp=0.45,
                accel_speed_kd=0.0,
                throttle_accel_ms2=5.5,
                brake_decel_ms2=10.0,
                gas_rise_rate_per_s=20.0,
                brake_rise_rate_per_s=20.0,
            ),
        )
        follower.state.capture_mode = False

        command, _match = follower.compute(frame(0.0, 0.0, speed=120.0, heading=-math.pi / 2.0), dt=0.1)

        self.assertGreater(command.gas, 0.0)
        self.assertEqual(command.brake, 0.0)

    def test_full_gas_error_forces_max_gas_when_well_below_target(self) -> None:
        follower = RouteFollower(
            sample_route(),
            DriveConfig(
                max_gas=0.7,
                speed_kp=0.01,
                speed_ki=0.0,
                speed_kd=0.0,
                speed_deadband_kmh=0.0,
                full_gas_error_kmh=4.0,
                gas_rise_rate_per_s=20.0,
            ),
        )

        command, _match = follower.compute(frame(2.0, 0.0, speed=40.0, heading=-math.pi / 2.0), dt=0.1)

        self.assertAlmostEqual(command.gas, 0.7)

    def test_full_gas_error_does_not_override_low_speed_capture(self) -> None:
        follower = RouteFollower(
            sample_route(),
            DriveConfig(
                max_gas=0.7,
                speed_kp=0.01,
                speed_ki=0.0,
                speed_kd=0.0,
                speed_deadband_kmh=0.0,
                full_gas_error_kmh=4.0,
                capture_max_gas=0.35,
                gas_rise_rate_per_s=20.0,
            ),
        )

        command, _match = follower.compute(frame(2.0, 0.0, speed=20.0, heading=-math.pi / 2.0), dt=0.1)

        self.assertLessEqual(command.gas, 0.35)

    def test_accel_full_gas_holds_throttle_on_rising_route_speed(self) -> None:
        route = route_with_speed_profile([45.0] * 9 + [90.0] * 16)
        follower = RouteFollower(
            route,
            DriveConfig(
                max_gas=0.8,
                speed_kp=0.0,
                speed_ki=0.0,
                speed_kd=0.0,
                speed_deadband_kmh=0.0,
                accel_full_gas_lookahead_m=20.0,
                accel_full_gas_min_rise_kmh=3.0,
                gas_rise_rate_per_s=20.0,
            ),
        )
        follower.state.capture_mode = False

        command, _match = follower.compute(frame(10.0, 0.0, speed=45.0, heading=-math.pi / 2.0), dt=0.1)

        self.assertAlmostEqual(command.gas, 0.8)

    def test_accel_full_gas_does_not_trigger_on_falling_route_speed(self) -> None:
        route = route_with_speed_profile([90.0] * 9 + [45.0] * 16)
        follower = RouteFollower(
            route,
            DriveConfig(
                max_gas=0.8,
                speed_kp=0.0,
                speed_ki=0.0,
                speed_kd=0.0,
                speed_deadband_kmh=0.0,
                accel_full_gas_lookahead_m=20.0,
                accel_full_gas_min_rise_kmh=3.0,
                gas_rise_rate_per_s=20.0,
            ),
        )
        follower.state.capture_mode = False

        command, _match = follower.compute(frame(10.0, 0.0, speed=45.0, heading=-math.pi / 2.0), dt=0.1)

        self.assertEqual(command.gas, 0.0)

    def test_accel_full_gas_respects_lateral_error_limit(self) -> None:
        route = route_with_speed_profile([45.0] * 9 + [90.0] * 16)
        follower = RouteFollower(
            route,
            DriveConfig(
                max_gas=0.8,
                route_error_abort_m=10.0,
                speed_kp=0.0,
                speed_ki=0.0,
                speed_kd=0.0,
                speed_deadband_kmh=0.0,
                accel_full_gas_lookahead_m=20.0,
                accel_full_gas_min_rise_kmh=3.0,
                accel_full_gas_max_error_m=1.0,
                error_slowdown_start_m=5.0,
                gas_rise_rate_per_s=20.0,
            ),
        )
        follower.state.capture_mode = False

        command, _match = follower.compute(frame(10.0, 2.0, speed=45.0, heading=-math.pi / 2.0), dt=0.1)

        self.assertEqual(command.gas, 0.0)

    def test_wider_error_throttle_cut_preserves_more_gas(self) -> None:
        route = sample_route()
        fast_points = [
            RoutePoint(
                p.index,
                p.distance_m,
                p.x,
                p.y,
                p.z,
                p.heading,
                110.0,
                p.gear,
                p.rpm,
                p.normalized_car_position,
                p.lap,
            )
            for p in route.points
        ]
        fast_route = Route(fast_points)
        tight = RouteFollower(
            fast_route,
            DriveConfig(
                max_gas=1.0,
                speed_kp=0.2,
                speed_ki=0.0,
                speed_kd=0.0,
                speed_deadband_kmh=0.0,
                error_slowdown_start_m=1.0,
                error_throttle_cut_m=2.0,
                gas_rise_rate_per_s=20.0,
            ),
        )
        loose = RouteFollower(
            fast_route,
            DriveConfig(
                max_gas=1.0,
                speed_kp=0.2,
                speed_ki=0.0,
                speed_kd=0.0,
                speed_deadband_kmh=0.0,
                error_slowdown_start_m=2.5,
                error_throttle_cut_m=4.0,
                gas_rise_rate_per_s=20.0,
            ),
        )
        tight.state.capture_mode = False
        loose.state.capture_mode = False
        current = frame(10.0, 2.0, speed=80.0, heading=-math.pi / 2.0)

        tight_command, _ = tight.compute(current, dt=0.1)
        loose_command, _ = loose.compute(current, dt=0.1)

        self.assertGreater(loose_command.gas, tight_command.gas)

    def test_error_throttle_min_gas_preserves_underspeed_drive(self) -> None:
        route = sample_route()
        fast_points = [
            RoutePoint(
                p.index,
                p.distance_m,
                p.x,
                p.y,
                p.z,
                p.heading,
                130.0,
                p.gear,
                p.rpm,
                p.normalized_car_position,
                p.lap,
            )
            for p in route.points
        ]
        follower = RouteFollower(
            Route(fast_points),
            DriveConfig(
                max_gas=1.0,
                speed_kp=0.2,
                speed_ki=0.0,
                speed_kd=0.0,
                speed_deadband_kmh=0.0,
                error_slowdown_start_m=1.0,
                error_throttle_cut_m=2.0,
                error_throttle_min_gas=0.35,
                error_throttle_min_gas_speed_error_kmh=8.0,
                gas_rise_rate_per_s=20.0,
            ),
        )
        follower.state.capture_mode = False

        command, _ = follower.compute(frame(10.0, 2.0, speed=90.0, heading=-math.pi / 2.0), dt=0.1)

        self.assertGreaterEqual(command.gas, 0.35)

    def test_speed_target_uses_shorter_lookahead_than_steering(self) -> None:
        follower = RouteFollower(route_with_far_speed_drop(), DriveConfig(lookahead_max_m=45.0))

        command, _match = follower.compute(frame(0.0, 0.0, speed=30.0, heading=-math.pi / 2.0), dt=0.1)

        self.assertGreater(command.target_speed_kmh, 40.0)

    def test_posture_recovery_ignores_near_route_slow_corner_yaw(self) -> None:
        follower = RouteFollower(route_with_speed_profile([120.0] * 40), DriveConfig())
        follower.state.capture_mode = False

        command, _match = follower.compute(frame(10.0, 0.2, speed=65.0, heading=-math.pi / 2.0 - 0.50), dt=0.1)

        self.assertEqual(command.reason, "track")
        self.assertGreater(command.target_speed_kmh, 100.0)

    def test_posture_recovery_still_triggers_on_severe_slow_corner_slip(self) -> None:
        follower = RouteFollower(route_with_speed_profile([120.0] * 40), DriveConfig())
        follower.state.capture_mode = False

        command, _match = follower.compute(frame(10.0, 0.2, speed=65.0, heading=-math.pi / 2.0 - 0.80), dt=0.1)

        self.assertEqual(command.reason, "track:posture_recovery")
        self.assertEqual(command.target_speed_kmh, 48.0)

    def test_exit_throttle_target_anticipates_rising_route_speed(self) -> None:
        route = route_with_speed_profile([45.0] * 9 + [60.0] * 4 + [90.0] * 12)
        follower = RouteFollower(
            route,
            DriveConfig(
                exit_throttle_lookahead_m=20.0,
                exit_throttle_probe_m=8.0,
                exit_throttle_min_rise_kmh=2.0,
                exit_throttle_min_target_gain_kmh=2.0,
            ),
        )

        target = follower._exit_throttle_target(route_index=5, target_speed_kmh=45.0)

        self.assertEqual(target, 90.0)

    def test_exit_throttle_target_does_not_boost_on_falling_route_speed(self) -> None:
        route = route_with_speed_profile([90.0] * 9 + [60.0] * 4 + [45.0] * 12)
        follower = RouteFollower(
            route,
            DriveConfig(
                exit_throttle_lookahead_m=20.0,
                exit_throttle_probe_m=8.0,
                exit_throttle_min_rise_kmh=2.0,
                exit_throttle_min_target_gain_kmh=2.0,
            ),
        )

        target = follower._exit_throttle_target(route_index=5, target_speed_kmh=90.0)

        self.assertEqual(target, 90.0)

    def test_stability_optimizer_lowers_bad_segments(self) -> None:
        route = sample_route()
        with tempfile.TemporaryDirectory() as tmp:
            route_path = Path(tmp) / "route.csv"
            log_path = Path(tmp) / "drive.jsonl"
            output_path = Path(tmp) / "optimized.csv"
            Route.save(route_path, route.points)
            log_path.write_text(json.dumps({"route_index": 10, "route_error_m": 5.0, "reason": "track"}) + "\n", encoding="utf-8")
            count = optimize_stability(route_path, log_path, output_path)
            optimized = Route.load(output_path)
        self.assertEqual(count, len(route.points))
        self.assertLess(optimized.points[10].speed_kmh, route.points[10].speed_kmh)

    def test_line_optimizer_shifts_route_toward_consistent_lateral_error(self) -> None:
        route = sample_route()
        with tempfile.TemporaryDirectory() as tmp:
            route_path = Path(tmp) / "route.csv"
            log_path = Path(tmp) / "drive.jsonl"
            output_path = Path(tmp) / "line.csv"
            Route.save(route_path, route.points)
            rows = [
                {
                    "route_index": 10,
                    "reason": "track",
                    "lateral_error_m": 1.0,
                    "route_error_m": 1.0,
                    "target_speed_kmh": 120.0,
                    "speed_kmh": 100.0,
                    "brake": 0.0,
                }
                for _ in range(8)
            ]
            log_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

            count = optimize_line(route_path, log_path, output_path, gain=0.3, max_shift_m=0.4, smooth_radius=1)
            optimized = Route.load(output_path)

        self.assertEqual(count, len(route.points))
        self.assertGreater(optimized.points[10].z, route.points[10].z)
        self.assertGreater(optimized.points[11].distance_m, optimized.points[10].distance_m)

    def test_transfer_speed_profile_preserves_line_and_uses_reference_speed(self) -> None:
        target = Route(
            [
                RoutePoint(0, 0.0, 10.0, 1.0, 20.0, 0.1, 30.0, 2, 3000, 0.25, 4),
                RoutePoint(1, 2.0, 12.0, 1.0, 22.0, 0.2, 35.0, 2, 3500, 0.75, 4),
            ]
        )
        reference = Route(
            [
                RoutePoint(0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0, 3, 5000, 0.0, 4),
                RoutePoint(1, 2.0, 2.0, 0.0, 0.0, 0.0, 140.0, 4, 6000, 0.5, 4),
                RoutePoint(2, 4.0, 4.0, 0.0, 0.0, 0.0, 180.0, 5, 7000, 1.0, 4),
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            route_path = Path(tmp) / "target.csv"
            reference_path = Path(tmp) / "reference.csv"
            output_path = Path(tmp) / "output.csv"
            Route.save(route_path, target.points)
            Route.save(reference_path, reference.points)
            count = transfer_speed_profile(route_path, reference_path, output_path)
            output = Route.load(output_path)

        self.assertEqual(count, len(target.points))
        self.assertEqual(output.points[0].x, target.points[0].x)
        self.assertEqual(output.points[0].z, target.points[0].z)
        self.assertAlmostEqual(output.points[0].speed_kmh, 120.0, delta=0.001)
        self.assertAlmostEqual(output.points[1].speed_kmh, 160.0, delta=0.001)
        self.assertEqual(output.points[1].gear, 5)
        self.assertEqual(output.points[1].rpm, 6500)

    def test_cap_speed_profile_only_caps_selected_ranges(self) -> None:
        route = route_with_speed_profile([100.0, 120.0, 140.0, 160.0])
        reference = route_with_speed_profile([90.0, 130.0, 110.0, 170.0])

        with tempfile.TemporaryDirectory() as tmp:
            route_path = Path(tmp) / "route.csv"
            reference_path = Path(tmp) / "reference.csv"
            output_path = Path(tmp) / "capped.csv"
            Route.save(route_path, route.points)
            Route.save(reference_path, reference.points)
            count = cap_speed_profile(route_path, reference_path, output_path, ranges=[(1, 2)])
            output = Route.load(output_path)

        self.assertEqual(count, len(route.points))
        self.assertEqual(output.points[0].speed_kmh, 100.0)
        self.assertEqual(output.points[1].speed_kmh, 120.0)
        self.assertEqual(output.points[2].speed_kmh, 110.0)
        self.assertEqual(output.points[3].speed_kmh, 160.0)
        self.assertEqual(output.points[2].x, route.points[2].x)

    def test_generate_physics_speed_profile_limits_curved_segments(self) -> None:
        route = Route(preprocess_route(route_with_quarter_turn(speed_kmh=160.0), spacing_m=1.0))
        with tempfile.TemporaryDirectory() as tmp:
            route_path = Path(tmp) / "route.csv"
            output_path = Path(tmp) / "profile.csv"
            Route.save(route_path, route.points)
            count = generate_physics_speed_profile(
                route_path,
                output_path,
                lateral_accel_ms2=8.0,
                brake_accel_ms2=6.0,
                accel_ms2=3.0,
                min_speed_kmh=30.0,
                max_speed_kmh=160.0,
                smooth_radius=0,
            )
            output = Route.load(output_path)

        corner_index = max(range(len(output.points)), key=lambda idx: abs(output.points[idx].curvature))
        straight_index = min(range(len(output.points)), key=lambda idx: abs(output.points[idx].curvature))
        self.assertEqual(count, len(route.points))
        self.assertLess(output.points[corner_index].speed_kmh, output.points[straight_index].speed_kmh)
        self.assertLessEqual(max(point.speed_kmh for point in output.points), 160.0)
        self.assertGreater(max(abs(point.target_accel_ms2) for point in output.points), 0.0)

    def test_generate_physics_speed_profile_reapplies_curve_caps_after_smoothing(self) -> None:
        route = Route(preprocess_route(route_with_quarter_turn(speed_kmh=180.0), spacing_m=1.0))
        lateral_accel_ms2 = 7.0
        min_speed_kmh = 30.0
        max_speed_kmh = 180.0
        curvature_epsilon = 1e-4
        with tempfile.TemporaryDirectory() as tmp:
            route_path = Path(tmp) / "route.csv"
            output_path = Path(tmp) / "profile.csv"
            Route.save(route_path, route.points)
            generate_physics_speed_profile(
                route_path,
                output_path,
                lateral_accel_ms2=lateral_accel_ms2,
                brake_accel_ms2=6.0,
                accel_ms2=3.0,
                min_speed_kmh=min_speed_kmh,
                max_speed_kmh=max_speed_kmh,
                curvature_epsilon=curvature_epsilon,
                smooth_radius=8,
            )
            output = Route.load(output_path)

        for point in output.points:
            curve_cap_ms = math.sqrt(max(0.1, lateral_accel_ms2) / (abs(point.curvature) + curvature_epsilon))
            curve_cap_kmh = max(min_speed_kmh, min(max_speed_kmh, curve_cap_ms * 3.6))
            self.assertLessEqual(point.speed_kmh, curve_cap_kmh + 0.001)

    def test_lap_optimizer_updates_line_and_speed_profile(self) -> None:
        route = sample_route()
        with tempfile.TemporaryDirectory() as tmp:
            route_path = Path(tmp) / "route.csv"
            log_path = Path(tmp) / "drive.jsonl"
            output_path = Path(tmp) / "lap.csv"
            Route.save(route_path, route.points)
            rows = []
            for _ in range(8):
                rows.append(
                    {
                        "route_index": 10,
                        "reason": "track",
                        "lateral_error_m": 0.4,
                        "route_error_m": 0.4,
                        "target_speed_kmh": 120.0,
                        "speed_kmh": 100.0,
                        "gas": 0.9,
                        "brake": 0.0,
                    }
                )
                rows.append(
                    {
                        "route_index": 20,
                        "reason": "track",
                        "lateral_error_m": 0.1,
                        "route_error_m": 2.0,
                        "target_speed_kmh": 100.0,
                        "speed_kmh": 100.0,
                        "gas": 0.2,
                        "brake": 0.4,
                    }
                )
            log_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

            count = optimize_lap_profile(
                route_path,
                log_path,
                output_path,
                line_gain=0.3,
                max_shift_m=0.4,
                line_smooth_radius=1,
                speed_smooth_radius=1,
            )
            optimized = Route.load(output_path)

        self.assertEqual(count, len(route.points))
        self.assertGreater(optimized.points[10].z, route.points[10].z)
        self.assertGreater(optimized.points[10].speed_kmh, route.points[10].speed_kmh)
        self.assertLess(optimized.points[20].speed_kmh, route.points[20].speed_kmh)

    def test_lap_optimizer_ignores_invalid_lap_rows(self) -> None:
        route = sample_route()
        with tempfile.TemporaryDirectory() as tmp:
            route_path = Path(tmp) / "route.csv"
            log_path = Path(tmp) / "drive.jsonl"
            output_path = Path(tmp) / "lap.csv"
            Route.save(route_path, route.points)
            rows = [
                {
                    "route_index": 10,
                    "reason": "track",
                    "is_valid_lap": False,
                    "lateral_error_m": 0.5,
                    "route_error_m": 0.5,
                    "target_speed_kmh": 120.0,
                    "speed_kmh": 90.0,
                    "gas": 0.9,
                    "brake": 0.0,
                }
                for _ in range(8)
            ]
            log_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

            optimize_lap_profile(route_path, log_path, output_path, line_smooth_radius=1, speed_smooth_radius=1)
            optimized = Route.load(output_path)

        self.assertAlmostEqual(optimized.points[10].z, route.points[10].z)
        self.assertAlmostEqual(optimized.points[10].speed_kmh, route.points[10].speed_kmh)

    def test_lap_optimizer_respects_include_ranges(self) -> None:
        route = sample_route()
        with tempfile.TemporaryDirectory() as tmp:
            route_path = Path(tmp) / "route.csv"
            log_path = Path(tmp) / "drive.jsonl"
            output_path = Path(tmp) / "lap.csv"
            Route.save(route_path, route.points)
            rows = []
            for _ in range(8):
                rows.append(
                    {
                        "route_index": 10,
                        "reason": "track",
                        "lateral_error_m": 0.5,
                        "route_error_m": 0.5,
                        "target_speed_kmh": 120.0,
                        "speed_kmh": 100.0,
                        "gas": 0.9,
                        "brake": 0.0,
                    }
                )
                rows.append(
                    {
                        "route_index": 20,
                        "reason": "track",
                        "lateral_error_m": 0.5,
                        "route_error_m": 0.5,
                        "target_speed_kmh": 120.0,
                        "speed_kmh": 100.0,
                        "gas": 0.9,
                        "brake": 0.0,
                    }
                )
            log_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

            optimize_lap_profile(
                route_path,
                log_path,
                output_path,
                include_ranges=[(8, 12)],
                line_smooth_radius=1,
                speed_smooth_radius=1,
            )
            optimized = Route.load(output_path)

        self.assertGreater(optimized.points[10].z, route.points[10].z)
        self.assertGreater(optimized.points[10].speed_kmh, route.points[10].speed_kmh)
        self.assertAlmostEqual(optimized.points[20].z, route.points[20].z)
        self.assertAlmostEqual(optimized.points[20].speed_kmh, route.points[20].speed_kmh)

    def test_lap_optimizer_respects_wrapped_exclude_ranges(self) -> None:
        route = sample_route()
        with tempfile.TemporaryDirectory() as tmp:
            route_path = Path(tmp) / "route.csv"
            log_path = Path(tmp) / "drive.jsonl"
            output_path = Path(tmp) / "lap.csv"
            Route.save(route_path, route.points)
            rows = [
                {
                    "route_index": 2,
                    "reason": "track",
                    "lateral_error_m": 0.5,
                    "route_error_m": 0.5,
                    "target_speed_kmh": 120.0,
                    "speed_kmh": 100.0,
                    "gas": 0.9,
                    "brake": 0.0,
                }
                for _ in range(8)
            ]
            log_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

            optimize_lap_profile(
                route_path,
                log_path,
                output_path,
                exclude_ranges=[(35, 5)],
                line_smooth_radius=1,
                speed_smooth_radius=1,
            )
            optimized = Route.load(output_path)

        self.assertAlmostEqual(optimized.points[2].z, route.points[2].z)
        self.assertAlmostEqual(optimized.points[2].speed_kmh, route.points[2].speed_kmh)

    def test_route_lap_progress_records_full_loop_from_mid_lap(self) -> None:
        start_lap = 4
        start_position = 0.079

        started = frame(0.0, 0.0, heading=0.0)
        object.__setattr__(started, "completed_laps", 4)
        object.__setattr__(started, "normalized_car_position", 0.079)
        self.assertLess(_route_laps_since_start(started, start_lap, start_position), 1.0)

        at_finish = frame(0.0, 0.0, heading=0.0)
        object.__setattr__(at_finish, "completed_laps", 5)
        object.__setattr__(at_finish, "normalized_car_position", 0.0)
        self.assertLess(_route_laps_since_start(at_finish, start_lap, start_position), 1.0)

        back_at_start = frame(0.0, 0.0, heading=0.0)
        object.__setattr__(back_at_start, "completed_laps", 5)
        object.__setattr__(back_at_start, "normalized_car_position", 0.081)
        self.assertGreaterEqual(_route_laps_since_start(back_at_start, start_lap, start_position), 1.0)

    def test_start_finish_wrap_detection(self) -> None:
        self.assertTrue(_crossed_start_finish(0.99, 0.01))
        self.assertFalse(_crossed_start_finish(0.40, 0.41))
        self.assertFalse(_crossed_start_finish(0.10, 0.99))

    def test_route_index_wrap_detection(self) -> None:
        self.assertTrue(_route_index_wrapped(950, 50, 1000))
        self.assertFalse(_route_index_wrapped(450, 500, 1000))
        self.assertFalse(_route_index_wrapped(50, 950, 1000))

    def test_select_complete_route_lap_uses_last_full_wrap_pair(self) -> None:
        rows = []
        indices = [80, 90, 5, 20, 80, 95, 4, 25, 70, 98, 3, 30]
        for i, route_index in enumerate(indices):
            rows.append({"ts": float(i), "route_index": route_index, "reason": "track"})

        lap_rows, label = _select_complete_route_lap(rows, route_len=100)

        self.assertEqual(label, "wrap2->wrap3")
        self.assertEqual([row["route_index"] for row in lap_rows], [25, 70, 98, 3])

    def test_select_complete_route_lap_skips_latest_invalid_lap(self) -> None:
        rows = []
        indices = [80, 90, 5, 20, 80, 95, 4, 25, 70, 98, 3, 30]
        for i, route_index in enumerate(indices):
            rows.append(
                {
                    "ts": float(i),
                    "route_index": route_index,
                    "reason": "track",
                    "is_valid_lap": i < 7,
                }
            )

        lap_rows, label = _select_complete_route_lap(rows, route_len=100)

        self.assertEqual(label, "wrap1->wrap2")
        self.assertEqual([row["route_index"] for row in lap_rows], [20, 80, 95, 4])

    def test_select_complete_route_lap_can_reject_route_error_risk(self) -> None:
        rows = []
        indices = [80, 90, 5, 20, 80, 95, 4, 25, 70, 98, 3, 30]
        for i, route_index in enumerate(indices):
            rows.append(
                {
                    "ts": float(i),
                    "route_index": route_index,
                    "reason": "track",
                    "route_error_m": 2.2 if i == 8 else 0.4,
                }
            )

        lap_rows, label = _select_complete_route_lap(rows, route_len=100, max_valid_route_error_m=2.0)

        self.assertEqual(label, "wrap1->wrap2")
        self.assertEqual([row["route_index"] for row in lap_rows], [20, 80, 95, 4])

    def test_select_complete_route_lap_detects_final_wrap_during_finish_braking(self) -> None:
        rows = []
        indices = [80, 90, 5, 20, 80, 95, 4, 25, 70, 98, 3]
        for i, route_index in enumerate(indices):
            rows.append({"ts": float(i), "route_index": route_index, "reason": "track"})
        rows[-1]["reason"] = "route_wrap_stop:braking"
        rows.append({"ts": 12.0, "route_index": 4, "reason": "route_wrap_stop:stopped"})

        lap_rows, label = _select_complete_route_lap(rows, route_len=100)

        self.assertEqual(label, "wrap2->wrap3")
        self.assertEqual([row["route_index"] for row in lap_rows], [25, 70, 98])
        self.assertTrue(all(row["reason"] == "track" for row in lap_rows))

    def test_lap_loss_helpers_bin_log_and_route_time(self) -> None:
        route = sample_route(count=4)
        rows = [
            {"ts": 0.0, "route_index": 0},
            {"ts": 0.5, "route_index": 1},
            {"ts": 1.0, "route_index": 2},
            {"ts": 1.5, "route_index": 3},
        ]

        actual = _log_bin_times(rows, route_len=4, bins=2, loop_hz=2.0)
        target = _route_bin_target_times(route, bins=2, speed_scale=1.0, speed_cap_kmh=0.0)

        self.assertAlmostEqual(actual[0], 1.0, delta=0.01)
        self.assertAlmostEqual(actual[1], 1.0, delta=0.01)
        self.assertEqual(len(target), 2)
        self.assertGreater(target[0], 0.0)

    def test_log_bin_stats_summarizes_controls_and_errors(self) -> None:
        rows = [
            {"route_index": 0, "target_speed_kmh": 50.0, "speed_kmh": 45.0, "gas": 0.6, "brake": 0.0, "route_error_m": 0.4},
            {"route_index": 1, "target_speed_kmh": 50.0, "speed_kmh": 47.0, "gas": 0.4, "brake": 0.1, "route_error_m": 0.8},
            {"route_index": 3, "target_speed_kmh": 80.0, "speed_kmh": 90.0, "gas": 0.0, "brake": 0.5, "route_error_m": 1.2},
        ]

        stats = _log_bin_stats(rows, route_len=4, bins=2)

        self.assertAlmostEqual(stats[0]["avg_target_minus_speed_kmh"], 4.0)
        self.assertAlmostEqual(stats[0]["avg_gas"], 0.5)
        self.assertAlmostEqual(stats[1]["avg_brake"], 0.5)
        self.assertAlmostEqual(stats[1]["max_error_m"], 1.2)

    def test_log_bin_stats_can_use_route_target_speed(self) -> None:
        route = route_with_speed_profile([100.0, 120.0, 140.0, 160.0])
        rows = [
            {"route_index": 0, "target_speed_kmh": 10.0, "speed_kmh": 90.0, "gas": 0.6, "brake": 0.0, "route_error_m": 0.4},
            {"route_index": 1, "target_speed_kmh": 10.0, "speed_kmh": 100.0, "gas": 0.4, "brake": 0.1, "route_error_m": 0.8},
        ]

        stats = _log_bin_stats(rows, route_len=4, bins=2, route=route)

        self.assertAlmostEqual(stats[0]["avg_target_minus_speed_kmh"], 15.0)

    def test_dry_run_finish_stop_logs_braking_command(self) -> None:
        route = sample_route()
        follower = RouteFollower(route, DriveConfig(finish_brake=0.7))
        first = frame(0.0, 0.0, speed=30.0)
        command, match = follower.compute(first, dt=0.1)
        with tempfile.TemporaryFile("w+", encoding="utf-8") as log_file:
            _finish_stop_after_wrap(
                reader=None,
                follower=follower,
                vjoy=None,
                log_file=log_file,
                config=DriveConfig(finish_brake=0.7),
                frame=first,
                match=match,
                last_command=command,
                write_vjoy=False,
            )
            log_file.seek(0)
            row = json.loads(log_file.readline())
        self.assertEqual(row["reason"], "route_wrap_stop:braking")
        self.assertEqual(row["gas"], 0.0)
        self.assertEqual(row["brake"], 0.7)

    def test_finish_stop_centers_previous_steer_while_braking(self) -> None:
        route = sample_route()
        follower = RouteFollower(route, DriveConfig(loop_hz=10.0, finish_brake=0.7))
        first = frame(0.0, 1.0, speed=30.0, heading=-math.pi / 2.0)
        match = route.nearest(first.x, first.z, -1)
        last_command = ControlCommand(0.8, 0.0, 0.0, reason="track")
        with tempfile.TemporaryFile("w+", encoding="utf-8") as log_file:
            _finish_stop_after_wrap(
                reader=None,
                follower=follower,
                vjoy=None,
                log_file=log_file,
                config=DriveConfig(loop_hz=10.0, finish_brake=0.7),
                frame=first,
                match=match,
                last_command=last_command,
                write_vjoy=False,
            )
            log_file.seek(0)
            row = json.loads(log_file.readline())
        self.assertGreater(row["steer"], 0.0)
        self.assertLess(row["steer"], last_command.steer)

    def test_finish_stop_brakes_past_normal_route_error_abort(self) -> None:
        route = sample_route()
        follower = RouteFollower(route, DriveConfig(loop_hz=10.0, finish_brake=0.7, route_error_abort_m=1.0))
        first = frame(0.0, 3.0, speed=80.0, heading=-math.pi / 2.0)
        match = route.nearest(first.x, first.z, -1)
        with tempfile.TemporaryFile("w+", encoding="utf-8") as log_file:
            _finish_stop_after_wrap(
                reader=None,
                follower=follower,
                vjoy=None,
                log_file=log_file,
                config=DriveConfig(loop_hz=10.0, finish_brake=0.7, route_error_abort_m=1.0),
                frame=first,
                match=match,
                last_command=ControlCommand(0.0, 0.0, 0.0, reason="route_error_abort"),
                write_vjoy=False,
            )
            log_file.seek(0)
            row = json.loads(log_file.readline())

        self.assertEqual(row["reason"], "route_wrap_stop:braking")
        self.assertEqual(row["steer"], 0.0)
        self.assertEqual(row["brake"], 0.7)

    def test_finish_stop_holds_brake_after_stopping(self) -> None:
        class Reader:
            def read(self) -> TelemetryFrame:
                return frame(0.0, 0.0, speed=0.2, heading=-math.pi / 2.0)

        class VJoy:
            def __init__(self) -> None:
                self.commands: list[ControlCommand] = []

            def apply(self, command: ControlCommand) -> None:
                self.commands.append(command)

        route = sample_route()
        follower = RouteFollower(route, DriveConfig(loop_hz=10.0, finish_brake=0.7, finish_stop_speed_kmh=0.3))
        first = frame(0.0, 0.0, speed=0.2, heading=-math.pi / 2.0)
        match = route.nearest(first.x, first.z, -1)
        vjoy = VJoy()
        with tempfile.TemporaryFile("w+", encoding="utf-8") as log_file:
            _finish_stop_after_wrap(
                reader=Reader(),
                follower=follower,
                vjoy=vjoy,
                log_file=log_file,
                config=DriveConfig(loop_hz=10.0, finish_brake=0.7, finish_stop_speed_kmh=0.3),
                frame=first,
                match=match,
                last_command=ControlCommand(0.0, 0.0, 0.0, reason="track"),
                write_vjoy=True,
            )
            log_file.seek(0)
            rows = [json.loads(line) for line in log_file if line.strip()]

        self.assertEqual(vjoy.commands[-1].reason, "route_wrap_stop:stopped")
        self.assertEqual(vjoy.commands[-1].steer, 0.0)
        self.assertEqual(vjoy.commands[-1].gas, 0.0)
        self.assertAlmostEqual(vjoy.commands[-1].brake, 0.7)
        self.assertEqual(rows[-1]["reason"], "route_wrap_stop:stopped")
        self.assertAlmostEqual(rows[-1]["brake"], 0.7)

    def test_drive_recover_timer_detects_low_speed_throttle_mismatch(self) -> None:
        config = DriveConfig(
            drive_recover_min_gas=0.25,
            drive_recover_max_speed_kmh=12.0,
            drive_recover_min_route_error_m=2.5,
        )
        command = ControlCommand(0.3, 0.35, 0.0, reason="track")

        since = _update_drive_recover_timer(None, 10.0, frame(0.0, 0.0, speed=4.0), 3.0, command, config)

        self.assertEqual(since, 10.0)
        self.assertEqual(_update_drive_recover_timer(since, 11.0, frame(0.0, 0.0, speed=4.0), 3.0, command, config), 10.0)

    def test_drive_recover_timer_ignores_normal_speed_or_braking(self) -> None:
        config = DriveConfig(drive_recover_min_gas=0.25, drive_recover_max_speed_kmh=12.0)

        self.assertIsNone(
            _update_drive_recover_timer(
                None,
                10.0,
                frame(0.0, 0.0, speed=40.0),
                3.0,
                ControlCommand(0.3, 0.35, 0.0, reason="track"),
                config,
            )
        )
        self.assertIsNone(
            _update_drive_recover_timer(
                None,
                10.0,
                frame(0.0, 0.0, speed=4.0),
                3.0,
                ControlCommand(0.3, 0.35, 0.2, reason="track"),
                config,
            )
        )

    def test_pose_ready_requires_route_and_heading_alignment(self) -> None:
        self.assertTrue(_pose_is_aligned(0.5, math.radians(5.0), 0.8, math.radians(10.0)))
        self.assertFalse(_pose_is_aligned(1.2, math.radians(5.0), 0.8, math.radians(10.0)))
        self.assertFalse(_pose_is_aligned(0.5, math.radians(15.0), 0.8, math.radians(10.0)))

    def test_pose_heading_error_uses_vehicle_yaw(self) -> None:
        route = sample_route()

        aligned = _pose_heading_error(route, frame(0.0, 0.0, heading=-math.pi / 2.0), 0, 10.0)
        turned_left = _pose_heading_error(route, frame(0.0, 0.0, heading=0.0), 0, 10.0)

        self.assertAlmostEqual(aligned, 0.0, delta=0.01)
        self.assertAlmostEqual(turned_left, -math.pi / 2.0, delta=0.01)

    def test_recovery_blocked_reason_requires_progress(self) -> None:
        kwargs = dict(
            start_error_m=12.0,
            best_error_m=12.0,
            current_error_m=12.1,
            max_speed_kmh=0.8,
            timeout_s=8.0,
            min_speed_kmh=2.0,
            min_error_improvement_m=1.0,
            max_error_growth_m=1.5,
        )

        self.assertIsNone(_recovery_blocked_reason(elapsed_s=2.0, **kwargs))
        self.assertEqual(_recovery_blocked_reason(elapsed_s=9.0, **kwargs), "recover:blocked_no_motion")
        self.assertEqual(
            _recovery_blocked_reason(elapsed_s=2.0, current_error_m=13.6, **{k: v for k, v in kwargs.items() if k != "current_error_m"}),
            "recover:blocked_error_growth",
        )
        self.assertIsNone(
            _recovery_blocked_reason(
                elapsed_s=9.0,
                start_error_m=12.0,
                best_error_m=10.8,
                current_error_m=10.9,
                max_speed_kmh=3.0,
                timeout_s=8.0,
                min_speed_kmh=2.0,
                min_error_improvement_m=1.0,
                max_error_growth_m=1.5,
            )
        )

    def test_recovery_requires_clearance_when_far_from_route(self) -> None:
        self.assertFalse(_recovery_requires_clearance(2.0, 4.0, assume_clear=False))
        self.assertTrue(_recovery_requires_clearance(12.0, 4.0, assume_clear=False))
        self.assertFalse(_recovery_requires_clearance(12.0, 4.0, assume_clear=True))

    def test_recovery_shift_helpers_use_acc_shared_memory_gear_numbers(self) -> None:
        self.assertEqual(_forward_launch_shift(1, now=1.0, last_shift_ts=0.0, shift_min_interval_s=0.3), (True, False))
        self.assertEqual(_forward_launch_shift(2, now=1.0, last_shift_ts=0.0, shift_min_interval_s=0.3), (False, False))
        self.assertEqual(_forward_launch_shift(3, now=1.0, last_shift_ts=0.0, shift_min_interval_s=0.3), (False, True))
        self.assertEqual(_reverse_recovery_shift(2, now=1.0, last_shift_ts=0.0, shift_min_interval_s=0.3), (False, True))
        self.assertEqual(_reverse_recovery_shift(0, now=1.0, last_shift_ts=0.0, shift_min_interval_s=0.3), (False, False))

    def test_recovery_forward_gas_waits_for_forward_gear(self) -> None:
        self.assertEqual(_recovery_forward_gas(0, follower_gas=0.3, launch=True, launch_gas=0.45), 0.0)
        self.assertEqual(_recovery_forward_gas(1, follower_gas=0.3, launch=True, launch_gas=0.45), 0.0)
        self.assertAlmostEqual(_recovery_forward_gas(2, follower_gas=0.3, launch=True, launch_gas=0.45), 0.45)
        self.assertAlmostEqual(_recovery_forward_gas(2, follower_gas=0.3, launch=False, launch_gas=0.45), 0.3)

    def test_recovery_reverse_steer_uses_opposite_heading_sign(self) -> None:
        self.assertAlmostEqual(_recovery_reverse_steer(math.radians(40.0), 0.55), -0.55)
        self.assertAlmostEqual(_recovery_reverse_steer(math.radians(-40.0), 0.55), 0.55)
        self.assertEqual(_recovery_reverse_steer(math.radians(1.0), 0.55), 0.0)

    def test_recovery_reverse_steer_for_pose_uses_front_heading_against_route(self) -> None:
        route = sample_route()
        front_heading_left_of_route = math.radians(-40.0) - math.pi / 2.0
        front_heading_right_of_route = math.radians(40.0) - math.pi / 2.0

        self.assertAlmostEqual(
            _recovery_reverse_steer_for_pose(route, frame(0.0, 0.0, heading=front_heading_left_of_route), 0, 10.0, 0.55),
            -0.55,
        )
        self.assertAlmostEqual(
            _recovery_reverse_steer_for_pose(route, frame(0.0, 0.0, heading=front_heading_right_of_route), 0, 10.0, 0.55),
            0.55,
        )

    def test_recovery_alignment_command_turns_large_heading_error(self) -> None:
        args = argparse.Namespace(align_heading_deg=55.0, align_speed=7.0, align_gas=0.20, align_brake=0.0, max_gas=0.28, max_steer=0.55)

        command = _recovery_alignment_command(
            args,
            DriveConfig(),
            frame(0.0, 0.0, speed=2.0, heading=0.0, gear=2),
            math.radians(100.0),
            now=1.0,
            last_shift_ts=0.0,
        )

        self.assertIsNotNone(command)
        self.assertEqual(command.reason, "recover:align")
        self.assertAlmostEqual(command.steer, 0.55)
        self.assertAlmostEqual(command.gas, 0.20)

    def test_recovery_alignment_command_brakes_when_too_fast(self) -> None:
        args = argparse.Namespace(align_heading_deg=55.0, align_speed=7.0, align_gas=0.20, align_brake=0.40, max_gas=0.28, max_steer=0.55)

        command = _recovery_alignment_command(
            args,
            DriveConfig(),
            frame(0.0, 0.0, speed=12.0, heading=0.0, gear=2),
            math.radians(-90.0),
            now=1.0,
            last_shift_ts=0.0,
        )

        self.assertIsNotNone(command)
        self.assertEqual(command.reason, "recover:align_brake")
        self.assertAlmostEqual(command.steer, -0.55)
        self.assertAlmostEqual(command.brake, 0.40)

    def test_recovery_ready_command_holds_brake_and_centers_controls(self) -> None:
        command = _recovery_ready_command(argparse.Namespace(settle_brake=0.55))

        self.assertEqual(command.reason, "recover:ready")
        self.assertEqual(command.steer, 0.0)
        self.assertEqual(command.gas, 0.0)
        self.assertAlmostEqual(command.brake, 0.55)

    def test_recovery_alignment_command_ignores_small_heading_error(self) -> None:
        args = argparse.Namespace(align_heading_deg=55.0, align_speed=7.0, align_gas=0.20, align_brake=0.0, max_gas=0.28, max_steer=0.55)

        command = _recovery_alignment_command(
            args,
            DriveConfig(),
            frame(0.0, 0.0, speed=2.0, heading=0.0, gear=2),
            math.radians(35.0),
            now=1.0,
            last_shift_ts=0.0,
        )

        self.assertIsNone(command)

    def test_recovery_summary_records_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "recover.summary.json"
            _write_recovery_summary(
                path,
                frame=frame(1.0, 2.0, speed=0.5, heading=-math.pi / 2.0),
                command=ControlCommand(0.0, 0.0, 0.0, reason="recover:ready"),
                route_index=12,
                route_error_m=0.4,
                lateral_error_m=0.2,
                heading_error_rad=math.radians(4.0),
                exit_code=0,
                log_path=Path("recover.jsonl"),
                reverse_attempted=True,
            )

            data = json.loads(path.read_text(encoding="utf-8"))

        self.assertTrue(data["success"])
        self.assertEqual(data["result"], "recover:ready")
        self.assertTrue(data["reverse_attempted"])

    def test_default_recover_log_path_is_next_to_drive_log(self) -> None:
        drive_log = Path("logs") / "run.jsonl"

        self.assertEqual(_default_recover_log_path(drive_log), Path("logs") / "run.recover.jsonl")

    def test_drive_auto_recover_args_are_self_contained(self) -> None:
        args = argparse.Namespace(
            route=Path("route.csv"),
            log=Path("drive.jsonl"),
            auto_recover_log=None,
            auto_recover_summary=None,
            device=1,
            auto_recover_timeout=45.0,
            auto_recover_speed=18.0,
            auto_recover_max_error=30.0,
            auto_recover_ready_error=0.8,
            auto_recover_ready_heading=10.0,
            auto_recover_ready_speed=1.5,
            auto_recover_clearance_check=4.0,
            auto_recover_assume_clear=True,
            auto_recover_reverse=True,
            auto_recover_obstacle_timeout=8.0,
            auto_recover_reverse_attempts=4,
            auto_recover_reverse_duration=4.0,
            auto_recover_reverse_speed=5.0,
            max_gas=1.0,
            max_brake=0.55,
            max_steer=0.85,
            steer_controller="stanley",
            heading_steer_gain=0.85,
            heading_lookahead=10.0,
            stanley_gain=1.10,
            stanley_lateral_damping=0.35,
            stanley_softening=9.0,
            speed_lookahead_min=4.0,
            speed_lookahead_max=24.0,
            speed_lookahead_gain=0.08,
            speed_deadband=1.5,
            brake_deadband=2.0,
            capture_max_gas=0.35,
            capture_max_steer=0.45,
            capture_heading_abort=0.90,
            route_gear_min_speed=100.0,
            max_gear=7,
            gas_rise_rate=3.0,
            gas_fall_rate=8.0,
            brake_rise_rate=4.0,
            brake_fall_rate=10.0,
            gas_after_brake_deadband=6.0,
            steer_deadband=0.020,
            steer_lateral_deadband=0.30,
            steer_flip_deadband=0.08,
            steer_smoothing=0.55,
        )

        recover_args = _drive_auto_recover_args(args)

        self.assertEqual(recover_args.log, Path("drive.recover.jsonl"))
        self.assertEqual(recover_args.summary, Path("drive.recover.summary.json"))
        self.assertTrue(recover_args.assume_clear)
        self.assertTrue(recover_args.allow_reverse_recovery)
        self.assertEqual(recover_args.reverse_attempts, 4)
        self.assertEqual(recover_args.reverse_duration, 4.0)
        self.assertEqual(recover_args.reverse_speed, 5.0)
        self.assertEqual(recover_args.max_gas, 0.28)
        self.assertEqual(recover_args.max_steer, 0.55)


if __name__ == "__main__":
    unittest.main()
