from __future__ import annotations

import json
import math
from pathlib import Path

from .models import RoutePoint
from .route import Route, planar_distance, recompute_route_geometry


def optimize_stability(route_path: Path, log_path: Path, output_path: Path) -> int:
    route = Route.load(route_path)
    factors = [1.0 for _ in route.points]

    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            idx = int(row.get("route_index", 0)) % len(route.points)
            error = abs(float(row.get("route_error_m", 0.0)))
            brake = float(row.get("brake", 0.0))
            reason = str(row.get("reason", ""))
            if not _row_has_valid_lap(row):
                continue
            if reason != "track" or error > 4.0:
                factor = 0.82
            elif error > 2.0 or brake > 0.45:
                factor = 0.92
            else:
                factor = 1.0
            for offset in range(-6, 7):
                j = (idx + offset) % len(route.points)
                factors[j] = min(factors[j], factor)

    optimized = []
    for point, factor in zip(route.points, factors):
        new_speed = max(12.0, min(point.speed_kmh, point.speed_kmh * factor))
        optimized.append(
            type(point)(
                index=point.index,
                distance_m=point.distance_m,
                x=point.x,
                y=point.y,
                z=point.z,
                heading=point.heading,
                speed_kmh=new_speed,
                gear=point.gear,
                rpm=point.rpm,
                normalized_car_position=point.normalized_car_position,
                lap=point.lap,
            )
        )

    Route.save(output_path, optimized)
    return len(optimized)


def transfer_speed_profile(route_path: Path, reference_route_path: Path, output_path: Path) -> int:
    route = Route.load(route_path)
    reference = Route.load(reference_route_path)
    reference_points = sorted(reference.points, key=lambda point: point.normalized_car_position)
    normalized = [point.normalized_car_position for point in reference_points]

    transferred = []
    for point in route.points:
        speed_kmh, gear, rpm = _interpolate_reference_speed(reference_points, normalized, point.normalized_car_position)
        transferred.append(
            RoutePoint(
                index=point.index,
                distance_m=point.distance_m,
                x=point.x,
                y=point.y,
                z=point.z,
                heading=point.heading,
                speed_kmh=speed_kmh,
                gear=gear,
                rpm=rpm,
                normalized_car_position=point.normalized_car_position,
                lap=point.lap,
            )
        )

    Route.save(output_path, transferred)
    return len(transferred)


def cap_speed_profile(
    route_path: Path,
    reference_route_path: Path,
    output_path: Path,
    *,
    ranges: list[tuple[int, int]] | None = None,
) -> int:
    route = Route.load(route_path)
    reference = Route.load(reference_route_path)
    size = len(route.points)
    if len(reference.points) != size:
        raise ValueError("route and reference route must have the same number of points")

    capped = []
    for point, reference_point in zip(route.points, reference.points):
        if _index_is_allowed(point.index, size, ranges, None):
            speed_kmh = min(point.speed_kmh, reference_point.speed_kmh)
            gear = reference_point.gear if reference_point.speed_kmh < point.speed_kmh else point.gear
            rpm = reference_point.rpm if reference_point.speed_kmh < point.speed_kmh else point.rpm
        else:
            speed_kmh = point.speed_kmh
            gear = point.gear
            rpm = point.rpm
        capped.append(
            RoutePoint(
                index=point.index,
                distance_m=point.distance_m,
                x=point.x,
                y=point.y,
                z=point.z,
                heading=point.heading,
                speed_kmh=speed_kmh,
                gear=gear,
                rpm=rpm,
                normalized_car_position=point.normalized_car_position,
                lap=point.lap,
            )
        )

    Route.save(output_path, capped)
    return len(capped)


def generate_physics_speed_profile(
    route_path: Path,
    output_path: Path,
    *,
    lateral_accel_ms2: float = 0.0,
    lateral_accel_percentile: float = 0.92,
    lateral_accel_scale: float = 0.92,
    brake_accel_ms2: float = 8.5,
    accel_ms2: float = 4.0,
    min_speed_kmh: float = 40.0,
    max_speed_kmh: float = 0.0,
    curvature_epsilon: float = 1e-4,
    smooth_radius: int = 5,
) -> int:
    route = Route.load(route_path)
    if len(route.points) < 3:
        raise ValueError("route must contain at least three points")

    curvatures = [route.curvature_at(idx) for idx in range(len(route.points))]
    if lateral_accel_ms2 <= 0.0:
        lateral_accel_ms2 = _estimate_lateral_accel(route, curvatures, lateral_accel_percentile, lateral_accel_scale)

    max_speed_ms = max(point.speed_kmh for point in route.points) / 3.6 if max_speed_kmh <= 0.0 else max_speed_kmh / 3.6
    min_speed_ms = max(1.0, min_speed_kmh / 3.6)
    brake_accel_ms2 = max(0.1, brake_accel_ms2)
    accel_ms2 = max(0.1, accel_ms2)
    curvature_epsilon = max(1e-8, curvature_epsilon)

    curve_caps = []
    for curvature in curvatures:
        curve_speed = math.sqrt(max(0.1, lateral_accel_ms2) / (abs(curvature) + curvature_epsilon))
        curve_caps.append(max(min_speed_ms, min(max_speed_ms, curve_speed)))
    speeds = list(curve_caps)

    segment_lengths = _segment_lengths(route)
    for _ in range(2):
        for idx in reversed(range(len(speeds))):
            nxt = (idx + 1) % len(speeds)
            speeds[idx] = min(
                speeds[idx],
                math.sqrt(speeds[nxt] * speeds[nxt] + 2.0 * brake_accel_ms2 * segment_lengths[idx]),
            )
        for idx in range(len(speeds)):
            nxt = (idx + 1) % len(speeds)
            speeds[nxt] = min(
                speeds[nxt],
                math.sqrt(speeds[idx] * speeds[idx] + 2.0 * accel_ms2 * segment_lengths[idx]),
            )

    if smooth_radius > 0:
        speeds = _smooth_circular(speeds, smooth_radius)
        speeds = [min(speed, curve_cap) for speed, curve_cap in zip(speeds, curve_caps)]
        for _ in range(2):
            for idx in reversed(range(len(speeds))):
                nxt = (idx + 1) % len(speeds)
                speeds[idx] = min(
                    speeds[idx],
                    math.sqrt(speeds[nxt] * speeds[nxt] + 2.0 * brake_accel_ms2 * segment_lengths[idx]),
                )
            for idx in range(len(speeds)):
                nxt = (idx + 1) % len(speeds)
                speeds[nxt] = min(
                    speeds[nxt],
                    math.sqrt(speeds[idx] * speeds[idx] + 2.0 * accel_ms2 * segment_lengths[idx]),
                )

    profiled = []
    for point, speed_ms in zip(route.points, speeds):
        profiled.append(
            RoutePoint(
                index=point.index,
                distance_m=point.distance_m,
                x=point.x,
                y=point.y,
                z=point.z,
                heading=point.heading,
                speed_kmh=speed_ms * 3.6,
                gear=point.gear,
                rpm=point.rpm,
                normalized_car_position=point.normalized_car_position,
                lap=point.lap,
                curvature=point.curvature,
            )
        )

    Route.save(output_path, recompute_route_geometry(profiled))
    return len(profiled)


def _estimate_lateral_accel(
    route: Route,
    curvatures: list[float],
    percentile: float,
    scale: float,
) -> float:
    samples = []
    for point, curvature in zip(route.points, curvatures):
        speed_ms = max(0.0, point.speed_kmh / 3.6)
        lateral_accel = speed_ms * speed_ms * abs(curvature)
        if lateral_accel > 0.5:
            samples.append(lateral_accel)
    if not samples:
        return 9.0
    return max(3.0, _percentile(samples, percentile) * max(0.1, scale))


def _segment_lengths(route: Route) -> list[float]:
    result = []
    for idx, point in enumerate(route.points):
        nxt = route.points[(idx + 1) % len(route.points)]
        result.append(max(1e-6, planar_distance(point.x, point.z, nxt.x, nxt.z)))
    return result


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        raise ValueError("percentile requires at least one value")
    percentile = max(0.0, min(1.0, percentile))
    ordered = sorted(values)
    pos = (len(ordered) - 1) * percentile
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    ratio = pos - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * ratio


def optimize_line(
    route_path: Path,
    log_path: Path,
    output_path: Path,
    *,
    gain: float = 0.22,
    max_shift_m: float = 0.35,
    min_abs_error_m: float = 0.18,
    min_samples: int = 5,
    smooth_radius: int = 8,
    include_ranges: list[tuple[int, int]] | None = None,
    exclude_ranges: list[tuple[int, int]] | None = None,
) -> int:
    route = Route.load(route_path)
    count = [0 for _ in route.points]
    signed_error_sum = [0.0 for _ in route.points]
    target_deficit_sum = [0.0 for _ in route.points]
    brake_sum = [0.0 for _ in route.points]

    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("reason") != "track":
                continue
            if not _row_has_valid_lap(row):
                continue
            idx = int(row.get("route_index", 0)) % len(route.points)
            signed_error = float(row.get("lateral_error_m", 0.0))
            route_error = abs(float(row.get("route_error_m", 0.0)))
            if route_error > 3.0:
                continue
            count[idx] += 1
            signed_error_sum[idx] += signed_error
            target_speed = float(row.get("target_speed_kmh", 0.0))
            speed = float(row.get("speed_kmh", 0.0))
            target_deficit_sum[idx] += max(0.0, target_speed - speed)
            brake_sum[idx] += float(row.get("brake", 0.0))

    raw_shift = [0.0 for _ in route.points]
    for idx in range(len(route.points)):
        if not _index_is_allowed(idx, len(route.points), include_ranges, exclude_ranges):
            continue
        if count[idx] < min_samples:
            continue
        avg_error = signed_error_sum[idx] / count[idx]
        if abs(avg_error) < min_abs_error_m:
            continue
        avg_target_deficit = target_deficit_sum[idx] / count[idx]
        avg_brake = brake_sum[idx] / count[idx]
        if avg_target_deficit < 4.0 and avg_brake < 0.05 and abs(avg_error) < 0.45:
            continue
        raw_shift[idx] = max(-max_shift_m, min(max_shift_m, avg_error * gain))

    smoothed_shift = _smooth_circular(raw_shift, smooth_radius)
    optimized = _offset_route(route, smoothed_shift)
    Route.save(output_path, optimized)
    return len(optimized)


def optimize_lap_profile(
    route_path: Path,
    log_path: Path,
    output_path: Path,
    *,
    line_gain: float = 0.30,
    max_shift_m: float = 0.30,
    min_abs_error_m: float = 0.16,
    min_samples: int = 5,
    line_smooth_radius: int = 10,
    speed_up_gain: float = 0.0012,
    max_speed_up: float = 0.03,
    max_speed_down: float = 0.08,
    risk_error_m: float = 1.80,
    risk_avg_error_m: float = 1.20,
    speed_smooth_radius: int = 10,
    include_ranges: list[tuple[int, int]] | None = None,
    exclude_ranges: list[tuple[int, int]] | None = None,
) -> int:
    route = Route.load(route_path)
    size = len(route.points)
    count = [0 for _ in route.points]
    signed_error_sum = [0.0 for _ in route.points]
    abs_error_sum = [0.0 for _ in route.points]
    max_error = [0.0 for _ in route.points]
    target_deficit_sum = [0.0 for _ in route.points]
    gas_sum = [0.0 for _ in route.points]
    brake_sum = [0.0 for _ in route.points]

    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("reason") != "track":
                continue
            if not _row_has_valid_lap(row):
                continue
            idx = int(row.get("route_index", 0)) % size
            route_error = abs(float(row.get("route_error_m", 0.0)))
            if route_error > 3.0:
                continue
            signed_error = float(row.get("lateral_error_m", 0.0))
            target_speed = float(row.get("target_speed_kmh", 0.0))
            speed = float(row.get("speed_kmh", 0.0))
            count[idx] += 1
            signed_error_sum[idx] += signed_error
            abs_error_sum[idx] += route_error
            max_error[idx] = max(max_error[idx], route_error)
            target_deficit_sum[idx] += max(0.0, target_speed - speed)
            gas_sum[idx] += float(row.get("gas", 0.0))
            brake_sum[idx] += float(row.get("brake", 0.0))

    raw_shift = [0.0 for _ in route.points]
    raw_speed_factor = [1.0 for _ in route.points]
    for idx in range(size):
        if not _index_is_allowed(idx, size, include_ranges, exclude_ranges):
            continue
        if count[idx] < min_samples:
            continue
        avg_signed_error = signed_error_sum[idx] / count[idx]
        avg_abs_error = abs_error_sum[idx] / count[idx]
        avg_deficit = target_deficit_sum[idx] / count[idx]
        avg_gas = gas_sum[idx] / count[idx]
        avg_brake = brake_sum[idx] / count[idx]

        if abs(avg_signed_error) >= min_abs_error_m:
            line_pressure = avg_deficit >= 4.0 or avg_brake >= 0.04 or avg_abs_error >= 0.45
            if line_pressure:
                raw_shift[idx] = max(-max_shift_m, min(max_shift_m, avg_signed_error * line_gain))

        if max_error[idx] >= risk_error_m or avg_abs_error >= risk_avg_error_m or avg_brake >= 0.30:
            pressure = max(avg_abs_error - 0.75, max_error[idx] - risk_error_m + 0.25, avg_brake * 1.8)
            raw_speed_factor[idx] = max(1.0 - max_speed_down, 1.0 - min(max_speed_down, pressure * 0.045))
        elif avg_abs_error <= 0.55 and avg_brake <= 0.03 and avg_gas >= 0.68 and avg_deficit >= 5.0:
            raw_speed_factor[idx] = min(1.0 + max_speed_up, 1.0 + avg_deficit * speed_up_gain)

    smoothed_shift = _smooth_circular(raw_shift, line_smooth_radius)
    smoothed_speed_factor = _smooth_circular(raw_speed_factor, speed_smooth_radius)
    shifted = _offset_route(route, smoothed_shift)
    optimized = []
    for point, factor in zip(shifted, smoothed_speed_factor):
        optimized.append(
            RoutePoint(
                index=point.index,
                distance_m=point.distance_m,
                x=point.x,
                y=point.y,
                z=point.z,
                heading=point.heading,
                speed_kmh=max(12.0, point.speed_kmh * factor),
                gear=point.gear,
                rpm=point.rpm,
                normalized_car_position=point.normalized_car_position,
                lap=point.lap,
            )
        )

    Route.save(output_path, optimized)
    return len(optimized)


def _smooth_circular(values: list[float], radius: int) -> list[float]:
    if not values:
        return []
    radius = max(0, radius)
    if radius == 0:
        return list(values)
    result = []
    size = len(values)
    for idx in range(size):
        weighted_sum = 0.0
        weight_total = 0.0
        for offset in range(-radius, radius + 1):
            distance = abs(offset)
            weight = radius + 1 - distance
            weighted_sum += values[(idx + offset) % size] * weight
            weight_total += weight
        result.append(weighted_sum / max(1e-9, weight_total))
    return result


def _row_has_valid_lap(row: dict) -> bool:
    return row.get("is_valid_lap", True) is not False


def _interpolate_reference_speed(
    reference_points: list[RoutePoint],
    normalized: list[float],
    position: float,
) -> tuple[float, int, int]:
    if not reference_points:
        raise ValueError("reference route must contain at least one point")
    if len(reference_points) == 1:
        point = reference_points[0]
        return point.speed_kmh, point.gear, point.rpm

    position = position % 1.0
    lo = 0
    hi = len(reference_points) - 1
    if position <= normalized[0]:
        lo = 0
        hi = 1
    elif position >= normalized[-1]:
        lo = len(reference_points) - 2
        hi = len(reference_points) - 1
    else:
        left = 0
        right = len(normalized) - 1
        while left + 1 < right:
            mid = (left + right) // 2
            if normalized[mid] <= position:
                left = mid
            else:
                right = mid
        lo = left
        hi = right

    lower = reference_points[lo]
    upper = reference_points[hi]
    span = max(1e-9, upper.normalized_car_position - lower.normalized_car_position)
    ratio = max(0.0, min(1.0, (position - lower.normalized_car_position) / span))
    speed = lower.speed_kmh + (upper.speed_kmh - lower.speed_kmh) * ratio
    rpm = round(lower.rpm + (upper.rpm - lower.rpm) * ratio)
    gear = lower.gear if ratio < 0.5 else upper.gear
    return speed, gear, rpm


def _index_is_allowed(
    idx: int,
    size: int,
    include_ranges: list[tuple[int, int]] | None = None,
    exclude_ranges: list[tuple[int, int]] | None = None,
) -> bool:
    if size <= 0:
        return False
    idx %= size
    if include_ranges and not any(_index_in_range(idx, start, end, size) for start, end in include_ranges):
        return False
    if exclude_ranges and any(_index_in_range(idx, start, end, size) for start, end in exclude_ranges):
        return False
    return True


def _index_in_range(idx: int, start: int, end: int, size: int) -> bool:
    start %= size
    end %= size
    if start <= end:
        return start <= idx <= end
    return idx >= start or idx <= end


def _offset_route(route: Route, signed_offsets_m: list[float]) -> list[RoutePoint]:
    shifted_xy = []
    size = len(route.points)
    for idx, point in enumerate(route.points):
        prev_point = route.points[(idx - 1) % size]
        next_point = route.points[(idx + 1) % size]
        tx = next_point.x - prev_point.x
        tz = next_point.z - prev_point.z
        norm = math.hypot(tx, tz)
        if norm < 1e-9:
            shifted_xy.append((point.x, point.z))
            continue
        left_x = -tz / norm
        left_z = tx / norm
        offset = signed_offsets_m[idx] if idx < len(signed_offsets_m) else 0.0
        shifted_xy.append((point.x + left_x * offset, point.z + left_z * offset))

    distances = [0.0 for _ in route.points]
    for idx in range(1, size):
        prev_x, prev_z = shifted_xy[idx - 1]
        cur_x, cur_z = shifted_xy[idx]
        distances[idx] = distances[idx - 1] + math.hypot(cur_x - prev_x, cur_z - prev_z)

    optimized = []
    for idx, point in enumerate(route.points):
        x, z = shifted_xy[idx]
        next_x, next_z = shifted_xy[(idx + 1) % size]
        heading = math.atan2(next_z - z, next_x - x)
        optimized.append(
            RoutePoint(
                index=point.index,
                distance_m=distances[idx],
                x=x,
                y=point.y,
                z=z,
                heading=heading,
                speed_kmh=point.speed_kmh,
                gear=point.gear,
                rpm=point.rpm,
                normalized_car_position=point.normalized_car_position,
                lap=point.lap,
            )
        )
    return optimized
