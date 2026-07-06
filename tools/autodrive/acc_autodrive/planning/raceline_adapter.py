from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from ..models import RoutePoint
from ..route import Route, planar_distance


RACELINE_V2_FIELDS = [
    "index",
    "s_m",
    "x",
    "z",
    "y",
    "psi_rad",
    "kappa_radpm",
    "vx_mps",
    "ax_mps2",
    "gear",
    "track_left_m",
    "track_right_m",
]


@dataclass(frozen=True)
class RacelinePoint:
    index: int
    s_m: float
    x: float
    z: float
    y: float
    psi_rad: float
    kappa_radpm: float
    vx_mps: float
    ax_mps2: float
    gear: int
    track_left_m: float = 0.0
    track_right_m: float = 0.0


def import_raceline_to_route(
    source_path: Path,
    output_path: Path,
    *,
    default_gear: int = 3,
    default_rpm: int = 5000,
    speed_scale: float = 1.0,
) -> int:
    raceline = load_raceline_csv(source_path, default_gear=default_gear)
    points = raceline_to_route_points(raceline, default_rpm=default_rpm, speed_scale=speed_scale)
    Route.save(output_path, points)
    return len(points)


def resample_raceline_to_route(
    source_path: Path,
    output_path: Path,
    *,
    spacing_m: float = 1.0,
    default_gear: int = 3,
    default_rpm: int = 5000,
    speed_scale: float = 1.0,
) -> int:
    raceline = load_raceline_csv(source_path, default_gear=default_gear)
    resampled = resample_raceline(raceline, spacing_m=spacing_m)
    points = raceline_to_route_points(resampled, default_rpm=default_rpm, speed_scale=speed_scale)
    Route.save(output_path, points)
    return len(points)


def load_raceline_csv(path: Path, *, default_gear: int = 3) -> list[RacelinePoint]:
    text = path.read_text(encoding="utf-8-sig")
    lines = [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if not lines:
        raise ValueError(f"raceline file is empty: {path}")
    sample = "\n".join(lines[:5])
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t ")
    except csv.Error:
        dialect = csv.excel
    reader = csv.DictReader(lines, dialect=dialect)
    if not reader.fieldnames:
        raise ValueError(f"raceline file has no header: {path}")
    fieldnames = {name.strip(): name for name in reader.fieldnames if name is not None}

    rows = []
    for fallback_index, raw_row in enumerate(reader):
        row = {key.strip(): value for key, value in raw_row.items() if key is not None}
        rows.append(
            RacelinePoint(
                index=int(_float_field(row, fieldnames, ["index", "idx"], default=float(fallback_index))),
                s_m=_float_field(row, fieldnames, ["s_m", "s", "distance_m", "dist_m"], default=math.nan),
                x=_float_field(row, fieldnames, ["x", "x_m", "pos_x_m"]),
                z=_float_field(row, fieldnames, ["z", "z_m", "y_m", "pos_z_m", "pos_y_m"]),
                y=_float_field(row, fieldnames, ["y", "height_m"], default=0.0),
                psi_rad=_float_field(row, fieldnames, ["psi_rad", "heading", "heading_rad"], default=math.nan),
                kappa_radpm=_float_field(row, fieldnames, ["kappa_radpm", "curvature", "curvature_radpm"], default=0.0),
                vx_mps=_float_field(row, fieldnames, ["vx_mps", "v_mps", "speed_mps", "vx"], default=0.0),
                ax_mps2=_float_field(row, fieldnames, ["ax_mps2", "a_mps2", "target_accel_ms2", "ax"], default=0.0),
                gear=int(_float_field(row, fieldnames, ["gear"], default=float(default_gear))),
                track_left_m=_float_field(row, fieldnames, ["track_left_m", "w_tr_left_m"], default=0.0),
                track_right_m=_float_field(row, fieldnames, ["track_right_m", "w_tr_right_m"], default=0.0),
            )
        )
    if len(rows) < 2:
        raise ValueError("raceline must contain at least two points")
    return _normalize_raceline(rows)


def raceline_to_route_points(
    points: Sequence[RacelinePoint],
    *,
    default_rpm: int = 5000,
    speed_scale: float = 1.0,
) -> list[RoutePoint]:
    if len(points) < 2:
        raise ValueError("raceline must contain at least two points")
    speed_scale = max(0.0, speed_scale)
    length_m = _closed_length(points)
    route_points = []
    for index, point in enumerate(points):
        heading = point.psi_rad
        if math.isnan(heading):
            nxt = points[(index + 1) % len(points)]
            heading = math.atan2(nxt.z - point.z, nxt.x - point.x)
        route_points.append(
            RoutePoint(
                index=index,
                distance_m=point.s_m,
                x=point.x,
                y=point.y,
                z=point.z,
                heading=heading,
                speed_kmh=max(0.0, point.vx_mps * 3.6 * speed_scale),
                gear=max(1, point.gear),
                rpm=max(0, default_rpm),
                normalized_car_position=(point.s_m / length_m) % 1.0 if length_m > 0.0 else 0.0,
                lap=0,
                curvature=point.kappa_radpm,
                target_accel_ms2=point.ax_mps2 * speed_scale * speed_scale,
                track_left_m=point.track_left_m,
                track_right_m=point.track_right_m,
            )
        )
    return route_points


def resample_raceline(points: Sequence[RacelinePoint], *, spacing_m: float = 1.0) -> list[RacelinePoint]:
    if len(points) < 2:
        raise ValueError("raceline must contain at least two points")
    spacing_m = max(0.1, spacing_m)
    length_m = _closed_length(points)
    sample_count = max(2, int(round(length_m / spacing_m)))
    effective_spacing = length_m / sample_count
    return [_sample_raceline_at_s(points, index * effective_spacing, index) for index in range(sample_count)]


def _normalize_raceline(points: Sequence[RacelinePoint]) -> list[RacelinePoint]:
    deduped = _drop_duplicate_closure(list(points))
    if any(math.isnan(point.s_m) for point in deduped):
        return _with_geometry_s(deduped)
    base_s = deduped[0].s_m
    normalized = [
        RacelinePoint(
            index=idx,
            s_m=max(0.0, point.s_m - base_s),
            x=point.x,
            z=point.z,
            y=point.y,
            psi_rad=point.psi_rad,
            kappa_radpm=point.kappa_radpm,
            vx_mps=point.vx_mps,
            ax_mps2=point.ax_mps2,
            gear=point.gear,
            track_left_m=point.track_left_m,
            track_right_m=point.track_right_m,
        )
        for idx, point in enumerate(deduped)
    ]
    if any(normalized[idx].s_m <= normalized[idx - 1].s_m for idx in range(1, len(normalized))):
        return _with_geometry_s(normalized)
    return normalized


def _with_geometry_s(points: Sequence[RacelinePoint]) -> list[RacelinePoint]:
    distance_m = 0.0
    normalized = []
    for idx, point in enumerate(points):
        if idx > 0:
            prev = points[idx - 1]
            distance_m += planar_distance(prev.x, prev.z, point.x, point.z)
        normalized.append(
            RacelinePoint(
                index=idx,
                s_m=distance_m,
                x=point.x,
                z=point.z,
                y=point.y,
                psi_rad=point.psi_rad,
                kappa_radpm=point.kappa_radpm,
                vx_mps=point.vx_mps,
                ax_mps2=point.ax_mps2,
                gear=point.gear,
                track_left_m=point.track_left_m,
                track_right_m=point.track_right_m,
            )
        )
    return normalized


def _drop_duplicate_closure(points: list[RacelinePoint]) -> list[RacelinePoint]:
    if len(points) < 3:
        return points
    first = points[0]
    last = points[-1]
    if planar_distance(first.x, first.z, last.x, last.z) <= 1e-3:
        return points[:-1]
    return points


def _closed_length(points: Sequence[RacelinePoint]) -> float:
    if not points:
        return 0.0
    if len(points) == 1:
        return 0.0
    return points[-1].s_m + planar_distance(points[-1].x, points[-1].z, points[0].x, points[0].z)


def _sample_raceline_at_s(points: Sequence[RacelinePoint], s_m: float, index: int) -> RacelinePoint:
    length_m = max(1e-9, _closed_length(points))
    s_m = s_m % length_m
    for hi in range(1, len(points)):
        if points[hi].s_m >= s_m:
            lower = points[hi - 1]
            upper = points[hi]
            span = max(1e-9, upper.s_m - lower.s_m)
            ratio = max(0.0, min(1.0, (s_m - lower.s_m) / span))
            return _interpolate_raceline(lower, upper, index, s_m, ratio)

    lower = points[-1]
    upper = points[0]
    span = max(1e-9, length_m - lower.s_m)
    ratio = max(0.0, min(1.0, (s_m - lower.s_m) / span))
    return _interpolate_raceline(lower, upper, index, s_m, ratio)


def _interpolate_raceline(
    lower: RacelinePoint,
    upper: RacelinePoint,
    index: int,
    s_m: float,
    ratio: float,
) -> RacelinePoint:
    gear = lower.gear if ratio < 0.5 else upper.gear
    return RacelinePoint(
        index=index,
        s_m=s_m,
        x=lower.x + (upper.x - lower.x) * ratio,
        z=lower.z + (upper.z - lower.z) * ratio,
        y=lower.y + (upper.y - lower.y) * ratio,
        psi_rad=_interp_angle(lower.psi_rad, upper.psi_rad, ratio),
        kappa_radpm=lower.kappa_radpm + (upper.kappa_radpm - lower.kappa_radpm) * ratio,
        vx_mps=lower.vx_mps + (upper.vx_mps - lower.vx_mps) * ratio,
        ax_mps2=lower.ax_mps2 + (upper.ax_mps2 - lower.ax_mps2) * ratio,
        gear=gear,
        track_left_m=lower.track_left_m + (upper.track_left_m - lower.track_left_m) * ratio,
        track_right_m=lower.track_right_m + (upper.track_right_m - lower.track_right_m) * ratio,
    )


def _interp_angle(lower: float, upper: float, ratio: float) -> float:
    if math.isnan(lower) or math.isnan(upper):
        return math.nan
    delta = upper - lower
    while delta > math.pi:
        delta -= 2.0 * math.pi
    while delta < -math.pi:
        delta += 2.0 * math.pi
    return lower + delta * ratio


def _float_field(
    row: dict[str, str | None],
    fieldnames: dict[str, str],
    aliases: Iterable[str],
    *,
    default: float | None = None,
) -> float:
    for alias in aliases:
        field = fieldnames.get(alias)
        if field is None:
            continue
        raw = row.get(field)
        if raw is None or str(raw).strip() == "":
            continue
        return float(str(raw).strip())
    if default is not None:
        return default
    raise ValueError(f"raceline file is missing required column: {'/'.join(aliases)}")
