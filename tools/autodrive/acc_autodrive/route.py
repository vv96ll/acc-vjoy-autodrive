from __future__ import annotations

import csv
import math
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


def planar_distance(ax: float, az: float, bx: float, bz: float) -> float:
    return math.hypot(ax - bx, az - bz)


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
    def __init__(self, points: Sequence[RoutePoint]) -> None:
        if not points:
            raise ValueError("route must contain at least one point")
        self.points = list(points)
        self.length_m = max(point.distance_m for point in self.points)

    @classmethod
    def load(cls, path: Path) -> "Route":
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
                )
                for row in reader
            ]
        return cls(points)

    @staticmethod
    def save(path: Path, points: Iterable[RoutePoint]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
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
                    }
                )

    def nearest(self, x: float, z: float, start_index: int = 0, window: int = 250) -> RouteMatch:
        if start_index < 0 or len(self.points) <= window:
            indices = range(len(self.points))
        else:
            indices = [(start_index + offset) % len(self.points) for offset in range(-window // 12, window)]

        def score(index: int) -> tuple[float, float]:
            distance, _signed_error = self._segment_error(x, z, index)
            progress_penalty = 0.0
            if start_index >= 0:
                delta = (index - start_index) % len(self.points)
                if delta > len(self.points) // 2:
                    progress_penalty = 0.05
            return distance + progress_penalty, progress_penalty

        nearest_index = min(indices, key=score)
        distance, signed_error = self._segment_error(x, z, nearest_index)
        return RouteMatch(self.points[nearest_index], nearest_index, distance, signed_error)

    def target_ahead(self, index: int, lookahead_m: float) -> RoutePoint:
        if len(self.points) == 1:
            return self.points[0]

        base = self.points[index % len(self.points)]
        target_distance = base.distance_m + max(0.0, lookahead_m)
        if self.length_m > 0:
            target_distance = target_distance % self.length_m

        for offset in range(len(self.points)):
            point = self.points[(index + offset) % len(self.points)]
            if index + offset >= len(self.points):
                wrapped_distance = point.distance_m + self.length_m
            else:
                wrapped_distance = point.distance_m
            if wrapped_distance >= base.distance_m + lookahead_m:
                return point
        return self.points[index % len(self.points)]

    def _signed_lateral_error(self, x: float, z: float, index: int) -> float:
        return self._segment_error(x, z, index)[1]

    def _segment_error(self, x: float, z: float, index: int) -> tuple[float, float]:
        cur = self.points[index % len(self.points)]
        nxt = self.points[(index + 1) % len(self.points)]
        tx = nxt.x - cur.x
        tz = nxt.z - cur.z
        length_sq = tx * tx + tz * tz
        if length_sq < 1e-12:
            distance = planar_distance(x, z, cur.x, cur.z)
            return distance, distance
        vx = x - cur.x
        vz = z - cur.z
        t = max(0.0, min(1.0, (vx * tx + vz * tz) / length_sq))
        px = cur.x + tx * t
        pz = cur.z + tz * t
        distance = planar_distance(x, z, px, pz)
        norm = math.sqrt(length_sq)
        cross = tx * vz - tz * vx
        return distance, cross / norm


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
