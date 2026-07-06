from __future__ import annotations

import csv
import math
import bisect
from pathlib import Path
from typing import Iterable, Sequence

from .models import RouteMatch, RoutePoint, TelemetryFrame


CSV_FIELDS = [
    "index",
    "distance_m",
    "x",
    "y",
    "z",
    "heading",
    "speed_kmh",
    "gear",
    "rpm",
    "normalized_car_position",
    "lap",
]

OPTIONAL_CSV_FIELDS = [
    "curvature",
    "target_accel_ms2",
    "track_left_m",
    "track_right_m",
]


def planar_distance(ax: float, az: float, bx: float, bz: float) -> float:
    return math.hypot(ax - bx, az - bz)


def normalize_angle(rad: float) -> float:
    while rad > math.pi:
        rad -= 2.0 * math.pi
    while rad < -math.pi:
        rad += 2.0 * math.pi
    return rad


def route_point_from_frame(index: int, distance_m: float, frame: TelemetryFrame) -> RoutePoint:
    return RoutePoint(
        index=index,
        distance_m=distance_m,
        x=frame.x,
        y=frame.y,
        z=frame.z,
        heading=frame.heading,
        speed_kmh=frame.speed_kmh,
        gear=frame.gear,
        rpm=frame.rpm,
        normalized_car_position=frame.normalized_car_position,
        lap=frame.completed_laps,
    )


class Route:
    def __init__(self, points: Sequence[RoutePoint], *, closed: bool = True) -> None:
        if not points:
            raise ValueError("route must contain at least one point")
        self.closed = closed
        self.points = list(points)
        self._distances = [point.distance_m for point in self.points]
        self._closing_segment_m = 0.0
        if self.closed and len(self.points) > 1:
            first = self.points[0]
            last = self.points[-1]
            self._closing_segment_m = planar_distance(last.x, last.z, first.x, first.z)
        self.length_m = max(self._distances[-1] + self._closing_segment_m, max(self._distances))

    @classmethod
    def load(cls, path: Path, *, closed: bool = True) -> "Route":
        with path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            missing = set(CSV_FIELDS) - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"route file is missing columns: {', '.join(sorted(missing))}")
            points = [
                RoutePoint(
                    index=int(row["index"]),
                    distance_m=float(row["distance_m"]),
                    x=float(row["x"]),
                    y=float(row["y"]),
                    z=float(row["z"]),
                    heading=float(row["heading"]),
                    speed_kmh=float(row["speed_kmh"]),
                    gear=int(float(row["gear"])),
                    rpm=int(float(row["rpm"])),
                    normalized_car_position=float(row["normalized_car_position"]),
                    lap=int(float(row["lap"])),
                    curvature=float(row.get("curvature") or 0.0),
                    target_accel_ms2=float(row.get("target_accel_ms2") or 0.0),
                    track_left_m=float(row.get("track_left_m") or 0.0),
                    track_right_m=float(row.get("track_right_m") or 0.0),
                )
                for row in reader
            ]
        return cls(points, closed=closed)

    @staticmethod
    def save(path: Path, points: Iterable[RoutePoint]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS + OPTIONAL_CSV_FIELDS)
            writer.writeheader()
            for point in points:
                writer.writerow(
                    {
                        "index": point.index,
                        "distance_m": f"{point.distance_m:.4f}",
                        "x": f"{point.x:.6f}",
                        "y": f"{point.y:.6f}",
                        "z": f"{point.z:.6f}",
                        "heading": f"{point.heading:.8f}",
                        "speed_kmh": f"{point.speed_kmh:.4f}",
                        "gear": point.gear,
                        "rpm": point.rpm,
                        "normalized_car_position": f"{point.normalized_car_position:.8f}",
                        "lap": point.lap,
                        "curvature": f"{point.curvature:.8f}",
                        "target_accel_ms2": f"{point.target_accel_ms2:.6f}",
                        "track_left_m": f"{point.track_left_m:.4f}",
                        "track_right_m": f"{point.track_right_m:.4f}",
                    }
                )

    def nearest(self, x: float, z: float, start_index: int = 0, window: int = 250) -> RouteMatch:
        segment_count = len(self.points) if self.closed else max(1, len(self.points) - 1)
        if start_index < 0 or segment_count <= window:
            indices = range(segment_count)
        else:
            if self.closed:
                indices = [(start_index + offset) % segment_count for offset in range(-window // 12, window)]
            else:
                lo = max(0, start_index - window // 12)
                hi = min(segment_count, start_index + window)
                indices = range(lo, hi)

        def score(index: int) -> tuple[float, float]:
            distance, _signed_error, _projected_s, _segment_t = self._segment_projection(x, z, index)
            progress_penalty = 0.0
            if start_index >= 0:
                if self.closed:
                    delta = (index - start_index) % len(self.points)
                    if delta > len(self.points) // 2:
                        progress_penalty = 0.05
                elif index < start_index:
                    progress_penalty = 0.05
            return distance + progress_penalty, progress_penalty

        nearest_index = min(indices, key=score)
        distance, signed_error, projected_s_m, segment_t = self._segment_projection(x, z, nearest_index)
        return RouteMatch(
            self.sample_at_distance(projected_s_m),
            nearest_index,
            distance,
            signed_error,
            projected_s_m,
            segment_t,
        )

    def target_ahead(self, index: int, lookahead_m: float) -> RoutePoint:
        if len(self.points) == 1:
            return self.points[0]

        base = self.points[index % len(self.points)]
        return self.sample_at_distance(base.distance_m + max(0.0, lookahead_m))

    def target_from_s(self, projected_s_m: float, lookahead_m: float) -> RoutePoint:
        return self.sample_at_distance(projected_s_m + max(0.0, lookahead_m))

    def sample_at_distance(self, distance_m: float) -> RoutePoint:
        if len(self.points) == 1 or self.length_m <= 0.0:
            return self.points[0]

        if self.closed:
            distance_m = distance_m % self.length_m
        else:
            distance_m = max(self._distances[0], min(self.length_m, distance_m))
        hi = bisect.bisect_right(self._distances, distance_m)
        if hi <= 0:
            return self.points[0]
        if hi >= len(self.points):
            if not self.closed:
                return self.points[-1]
            lower = self.points[-1]
            upper = self.points[0]
            span = max(1e-9, self.length_m - lower.distance_m)
            ratio = max(0.0, min(1.0, (distance_m - lower.distance_m) / span))
            return self._interpolate_route_points(lower, upper, distance_m, ratio)

        lower = self.points[hi - 1]
        upper = self.points[hi]
        span = max(1e-9, upper.distance_m - lower.distance_m)
        ratio = max(0.0, min(1.0, (distance_m - lower.distance_m) / span))
        return self._interpolate_route_points(lower, upper, distance_m, ratio)

    def _interpolate_route_points(
        self,
        lower: RoutePoint,
        upper: RoutePoint,
        distance_m: float,
        ratio: float,
    ) -> RoutePoint:
        gear = lower.gear if ratio < 0.5 else upper.gear
        rpm = round(lower.rpm + (upper.rpm - lower.rpm) * ratio)
        return RoutePoint(
            index=lower.index if ratio < 0.5 else upper.index,
            distance_m=distance_m,
            x=lower.x + (upper.x - lower.x) * ratio,
            y=lower.y + (upper.y - lower.y) * ratio,
            z=lower.z + (upper.z - lower.z) * ratio,
            heading=lower.heading + normalize_angle(upper.heading - lower.heading) * ratio,
            speed_kmh=lower.speed_kmh + (upper.speed_kmh - lower.speed_kmh) * ratio,
            gear=gear,
            rpm=rpm,
            normalized_car_position=distance_m / self.length_m,
            lap=lower.lap,
            curvature=lower.curvature + (upper.curvature - lower.curvature) * ratio,
            target_accel_ms2=lower.target_accel_ms2 + (upper.target_accel_ms2 - lower.target_accel_ms2) * ratio,
            track_left_m=lower.track_left_m + (upper.track_left_m - lower.track_left_m) * ratio,
            track_right_m=lower.track_right_m + (upper.track_right_m - lower.track_right_m) * ratio,
        )

    def curvature_at(self, index: int) -> float:
        point = self.points[index % len(self.points)]
        if point.curvature != 0.0:
            return point.curvature
        return _curvature_from_points(self.points, index, closed=self.closed)

    def _signed_lateral_error(self, x: float, z: float, index: int) -> float:
        return self._segment_error(x, z, index)[1]

    def _segment_error(self, x: float, z: float, index: int) -> tuple[float, float]:
        distance, signed_error, _projected_s, _segment_t = self._segment_projection(x, z, index)
        return distance, signed_error

    def _segment_projection(self, x: float, z: float, index: int) -> tuple[float, float, float, float]:
        cur = self.points[index % len(self.points)]
        if not self.closed and index >= len(self.points) - 1:
            distance = planar_distance(x, z, cur.x, cur.z)
            return distance, distance, cur.distance_m, 0.0
        nxt = self.points[(index + 1) % len(self.points)]
        tx = nxt.x - cur.x
        tz = nxt.z - cur.z
        length_sq = tx * tx + tz * tz
        if length_sq < 1e-12:
            distance = planar_distance(x, z, cur.x, cur.z)
            return distance, distance, cur.distance_m, 0.0
        vx = x - cur.x
        vz = z - cur.z
        t = max(0.0, min(1.0, (vx * tx + vz * tz) / length_sq))
        px = cur.x + tx * t
        pz = cur.z + tz * t
        distance = planar_distance(x, z, px, pz)
        norm = math.sqrt(length_sq)
        cross = tx * vz - tz * vx
        projected_s_m = cur.distance_m + norm * t
        if self.closed and self.length_m > 0.0:
            projected_s_m = projected_s_m % self.length_m
        elif self.length_m > 0.0:
            projected_s_m = max(self._distances[0], min(self.length_m, projected_s_m))
        return distance, cross / norm, projected_s_m, t


class RouteRecorder:
    def __init__(self, min_spacing_m: float) -> None:
        self.min_spacing_m = min_spacing_m
        self.points: list[RoutePoint] = []

    def maybe_add(self, frame: TelemetryFrame) -> bool:
        if self.points:
            last = self.points[-1]
            segment = planar_distance(frame.x, frame.z, last.x, last.z)
            if segment < self.min_spacing_m:
                return False
            distance_m = last.distance_m + segment
        else:
            distance_m = 0.0
        self.points.append(route_point_from_frame(len(self.points), distance_m, frame))
        return True


def preprocess_route(
    route: Route,
    *,
    spacing_m: float = 1.0,
    smooth_radius_m: float = 0.0,
    smooth_speed_radius_m: float = 0.0,
) -> list[RoutePoint]:
    if len(route.points) < 2:
        raise ValueError("route must contain at least two points")
    if route.length_m <= 0.0:
        raise ValueError("route length must be positive")

    spacing_m = max(0.1, spacing_m)
    sample_count = max(2, int(round(route.length_m / spacing_m)))
    effective_spacing = route.length_m / sample_count
    source = Route(_dedupe_by_distance(sorted(route.points, key=lambda point: point.distance_m)), closed=route.closed)

    sampled = [_copy_sampled_point(source.sample_at_distance(i * effective_spacing), i, i * effective_spacing, sample_count) for i in range(sample_count)]
    smooth_radius = int(round(max(0.0, smooth_radius_m) / effective_spacing))
    speed_smooth_radius = int(round(max(0.0, smooth_speed_radius_m) / effective_spacing))
    if smooth_radius > 0 or speed_smooth_radius > 0:
        xs = _smooth_circular([point.x for point in sampled], smooth_radius)
        ys = _smooth_circular([point.y for point in sampled], smooth_radius)
        zs = _smooth_circular([point.z for point in sampled], smooth_radius)
        speeds = _smooth_circular([point.speed_kmh for point in sampled], speed_smooth_radius)
        sampled = [
            RoutePoint(
                index=point.index,
                distance_m=point.distance_m,
                x=xs[idx],
                y=ys[idx],
                z=zs[idx],
                heading=point.heading,
                speed_kmh=speeds[idx],
                gear=point.gear,
                rpm=point.rpm,
                normalized_car_position=point.normalized_car_position,
                lap=point.lap,
                curvature=point.curvature,
                target_accel_ms2=point.target_accel_ms2,
                track_left_m=point.track_left_m,
                track_right_m=point.track_right_m,
            )
            for idx, point in enumerate(sampled)
        ]
    return recompute_route_geometry(sampled, closed=route.closed)


def recompute_route_geometry(points: Sequence[RoutePoint], *, closed: bool = True) -> list[RoutePoint]:
    if len(points) < 2:
        return list(points)

    distances = [0.0 for _ in points]
    for idx in range(1, len(points)):
        prev = points[idx - 1]
        cur = points[idx]
        distances[idx] = distances[idx - 1] + planar_distance(prev.x, prev.z, cur.x, cur.z)
    close_m = planar_distance(points[-1].x, points[-1].z, points[0].x, points[0].z) if closed else 0.0
    length_m = max(distances[-1] + close_m, 1e-9)

    rebuilt = []
    for idx, point in enumerate(points):
        if idx + 1 < len(points):
            nxt = points[idx + 1]
        elif closed:
            nxt = points[0]
        else:
            nxt = point
        heading = math.atan2(nxt.z - point.z, nxt.x - point.x)
        rebuilt.append(
            RoutePoint(
                index=idx,
                distance_m=distances[idx],
                x=point.x,
                y=point.y,
                z=point.z,
                heading=heading,
                speed_kmh=point.speed_kmh,
                gear=point.gear,
                rpm=point.rpm,
                normalized_car_position=distances[idx] / length_m,
                lap=point.lap,
                track_left_m=point.track_left_m,
                track_right_m=point.track_right_m,
            )
        )

    with_geometry = []
    for idx, point in enumerate(rebuilt):
        if idx + 1 < len(rebuilt):
            nxt = rebuilt[idx + 1]
        elif closed:
            nxt = rebuilt[0]
        else:
            nxt = point
        ds = max(1e-6, planar_distance(point.x, point.z, nxt.x, nxt.z))
        cur_v = max(0.0, point.speed_kmh / 3.6)
        next_v = max(0.0, nxt.speed_kmh / 3.6)
        with_geometry.append(
            RoutePoint(
                index=point.index,
                distance_m=point.distance_m,
                x=point.x,
                y=point.y,
                z=point.z,
                heading=point.heading,
                speed_kmh=point.speed_kmh,
                gear=point.gear,
                rpm=point.rpm,
                normalized_car_position=point.normalized_car_position,
                lap=point.lap,
                curvature=_curvature_from_points(rebuilt, idx, closed=closed),
                target_accel_ms2=(next_v * next_v - cur_v * cur_v) / (2.0 * ds),
                track_left_m=point.track_left_m,
                track_right_m=point.track_right_m,
            )
        )
    return with_geometry


def _dedupe_by_distance(points: Sequence[RoutePoint]) -> list[RoutePoint]:
    result = []
    last_distance: float | None = None
    for point in points:
        if last_distance is None or abs(point.distance_m - last_distance) > 1e-6:
            result.append(point)
            last_distance = point.distance_m
    return result


def _copy_sampled_point(point: RoutePoint, index: int, distance_m: float, sample_count: int) -> RoutePoint:
    return RoutePoint(
        index=index,
        distance_m=distance_m,
        x=point.x,
        y=point.y,
        z=point.z,
        heading=point.heading,
        speed_kmh=point.speed_kmh,
        gear=point.gear,
        rpm=point.rpm,
        normalized_car_position=(index / max(1, sample_count)) % 1.0,
        lap=point.lap,
        curvature=point.curvature,
        target_accel_ms2=point.target_accel_ms2,
        track_left_m=point.track_left_m,
        track_right_m=point.track_right_m,
    )


def _curvature_from_points(points: Sequence[RoutePoint], index: int, *, closed: bool = True) -> float:
    if len(points) < 3:
        return 0.0
    cur = points[index % len(points)]
    if not closed and (index <= 0 or index >= len(points) - 1):
        return 0.0
    prev = points[(index - 1) % len(points)]
    nxt = points[(index + 1) % len(points)]
    prev_len = planar_distance(prev.x, prev.z, cur.x, cur.z)
    next_len = planar_distance(cur.x, cur.z, nxt.x, nxt.z)
    if prev_len < 1e-6 or next_len < 1e-6:
        return 0.0
    heading_in = math.atan2(cur.z - prev.z, cur.x - prev.x)
    heading_out = math.atan2(nxt.z - cur.z, nxt.x - cur.x)
    return normalize_angle(heading_out - heading_in) / max(1e-6, (prev_len + next_len) * 0.5)


def _smooth_circular(values: Sequence[float], radius: int) -> list[float]:
    if not values:
        return []
    if radius <= 0:
        return list(values)
    result = []
    size = len(values)
    for idx in range(size):
        weighted_sum = 0.0
        weight_total = 0.0
        for offset in range(-radius, radius + 1):
            weight = radius + 1 - abs(offset)
            weighted_sum += values[(idx + offset) % size] * weight
            weight_total += weight
        result.append(weighted_sum / max(1e-9, weight_total))
    return result
