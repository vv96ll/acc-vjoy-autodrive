from __future__ import annotations

import mmap
import struct
import time
from dataclasses import dataclass

from .models import TelemetryFrame, Vec3


class TelemetryUnavailable(RuntimeError):
    pass


class _MapReader:
    def __init__(self, size: int, tagname: str) -> None:
        self.map = mmap.mmap(-1, size, tagname=tagname, access=mmap.ACCESS_WRITE)

    def close(self) -> None:
        self.map.close()

    def seek(self, offset: int) -> None:
        self.map.seek(offset)

    def read_i32(self) -> int:
        return struct.unpack("=i", self.map.read(4))[0]

    def read_f32(self) -> float:
        return struct.unpack("=f", self.map.read(4))[0]

    def read_i32_array(self, count: int) -> tuple[int, ...]:
        return struct.unpack(f"={count}i", self.map.read(4 * count))

    def read_f32_array(self, count: int) -> tuple[float, ...]:
        return struct.unpack(f"={count}f", self.map.read(4 * count))

    def read_string(self, count: int, padding: int = 0) -> str:
        raw = self.map.read(2 * count + padding)
        return raw.decode("utf-16", errors="ignore").split("\x00", 1)[0]

    def skip(self, count: int) -> None:
        self.map.seek(self.map.tell() + count)


@dataclass(frozen=True)
class _Physics:
    packet_id: int
    gas: float
    brake: float
    gear: int
    rpm: int
    steer_angle: float
    speed_kmh: float
    velocity: Vec3
    heading: float
    pitch: float
    roll: float


@dataclass(frozen=True)
class _Graphics:
    status: int
    session_type: int
    completed_laps: int
    current_lap_ms: int
    is_in_pit: bool
    normalized_car_position: float
    car_coordinates: tuple[Vec3, ...]
    car_ids: tuple[int, ...]
    player_car_id: int
    is_in_pit_lane: bool
    is_valid_lap: bool


@dataclass(frozen=True)
class _Static:
    track: str
    car_model: str
    max_rpm: int


class AccSharedMemoryReader:
    """Minimal ACC shared-memory reader for the fields needed by autodrive.

    The field order follows ACC shared memory documentation and was cross-checked
    against the MIT-licensed pyaccsharedmemory project by Ryan Rennoir.
    """

    def __init__(self) -> None:
        try:
            self.physics = _MapReader(800, "Local\\acpmf_physics")
            self.graphics = _MapReader(1588, "Local\\acpmf_graphics")
            self.static = _MapReader(784, "Local\\acpmf_static")
        except OSError as exc:
            raise TelemetryUnavailable(
                "ACC shared memory is not available. Start ACC and enter a driving session first."
            ) from exc

    def close(self) -> None:
        self.physics.close()
        self.graphics.close()
        self.static.close()

    def read(self) -> TelemetryFrame:
        physics = self._read_physics()
        graphics = self._read_graphics()
        static = self._read_static()
        position = self._player_position(graphics)
        return TelemetryFrame(
            timestamp=time.time(),
            packet_id=physics.packet_id,
            status=graphics.status,
            session_type=graphics.session_type,
            track=static.track,
            car_model=static.car_model,
            x=position.x,
            y=position.y,
            z=position.z,
            velocity_x=physics.velocity.x,
            velocity_y=physics.velocity.y,
            velocity_z=physics.velocity.z,
            heading=physics.heading,
            pitch=physics.pitch,
            roll=physics.roll,
            speed_kmh=physics.speed_kmh,
            gear=physics.gear,
            rpm=physics.rpm,
            max_rpm=static.max_rpm,
            gas=physics.gas,
            brake=physics.brake,
            steer_angle=physics.steer_angle,
            normalized_car_position=graphics.normalized_car_position,
            completed_laps=graphics.completed_laps,
            current_lap_ms=graphics.current_lap_ms,
            is_in_pit=graphics.is_in_pit,
            is_in_pit_lane=graphics.is_in_pit_lane,
            is_valid_lap=graphics.is_valid_lap,
        )

    def _read_physics(self) -> _Physics:
        m = self.physics
        m.seek(0)
        packet_id = m.read_i32()
        gas = m.read_f32()
        brake = m.read_f32()
        m.skip(4)
        gear = m.read_i32()
        rpm = m.read_i32()
        steer_angle = m.read_f32()
        speed_kmh = m.read_f32()
        velocity = Vec3(*m.read_f32_array(3))
        m.skip(3 * 4)  # acceleration G
        m.skip(4 * 4)  # wheel slip
        m.skip(4 * 4)  # wheel load
        m.skip(4 * 4)  # wheels pressure
        m.skip(4 * 4)  # wheel angular speed
        m.skip(4 * 4)  # tyre wear
        m.skip(4 * 4)  # tyre dirty level
        m.skip(4 * 4)  # tyre core temperature
        m.skip(4 * 4)  # camber
        m.skip(4 * 4)  # suspension travel
        m.skip(4)  # drs
        m.skip(4)  # tc
        heading = m.read_f32()
        pitch = m.read_f32()
        roll = m.read_f32()
        return _Physics(packet_id, gas, brake, gear, rpm, steer_angle, speed_kmh, velocity, heading, pitch, roll)

    def _read_graphics(self) -> _Graphics:
        m = self.graphics
        m.seek(0)
        m.skip(4)  # packet id
        status = m.read_i32()
        session_type = m.read_i32()
        m.read_string(15)
        m.read_string(15)
        m.read_string(15)
        m.read_string(15)
        completed_laps = m.read_i32()
        m.skip(4)  # position
        current_lap_ms = m.read_i32()
        m.skip(4)  # last time
        m.skip(4)  # best time
        m.skip(4)  # session time left
        m.skip(4)  # distance travelled
        is_in_pit = bool(m.read_i32())
        m.skip(4)  # current sector
        m.skip(4)  # last sector time
        m.skip(4)  # number of laps
        m.read_string(33, padding=2)
        m.skip(4)  # replay time multiplier
        normalized_car_position = m.read_f32()
        active_cars = max(0, min(60, m.read_i32()))
        coords = []
        for _ in range(60):
            x, y, z = m.read_f32_array(3)
            coords.append(Vec3(x, y, z))
        car_ids = m.read_i32_array(60)
        player_car_id = m.read_i32()
        m.skip(4)  # penalty time
        m.skip(4)  # flag
        m.skip(4)  # penalty
        m.skip(4)  # ideal line
        is_in_pit_lane = bool(m.read_i32())
        m.skip(4)  # surface grip
        m.skip(4)  # mandatory pit done
        m.skip(4)  # wind speed
        m.skip(4)  # wind direction
        m.skip(4)  # setup menu
        m.skip(4)  # main display index
        m.skip(4)  # secondary display index
        m.skip(4)  # TC
        m.skip(4)  # TCCUT
        m.skip(4)  # engine map
        m.skip(4)  # ABS
        m.skip(4)  # fuel/lap
        m.skip(4)  # rain lights
        m.skip(4)  # flashing lights
        m.skip(4)  # light stage
        m.skip(4)  # exhaust temp
        m.skip(4)  # wiper
        m.skip(4)  # stint total
        m.skip(4)  # stint left
        m.skip(4)  # rain tyres
        m.skip(4)  # session index
        m.skip(4)  # used fuel
        m.read_string(15, padding=2)
        m.skip(4)  # delta lap int
        m.read_string(15, padding=2)
        m.skip(4)  # estimated lap
        m.skip(4)  # is delta positive
        m.skip(4)  # split
        is_valid_lap = bool(m.read_i32())
        return _Graphics(
            status=status,
            session_type=session_type,
            completed_laps=completed_laps,
            current_lap_ms=current_lap_ms,
            is_in_pit=is_in_pit,
            normalized_car_position=normalized_car_position,
            car_coordinates=tuple(coords[:active_cars] or coords[:1]),
            car_ids=tuple(car_ids[:active_cars] or car_ids[:1]),
            player_car_id=player_car_id,
            is_in_pit_lane=is_in_pit_lane,
            is_valid_lap=is_valid_lap,
        )

    def _read_static(self) -> _Static:
        m = self.static
        m.seek(0)
        m.read_string(15)
        m.read_string(15)
        m.skip(4)
        m.skip(4)
        car_model = m.read_string(33)
        track = m.read_string(33)
        m.read_string(33)
        m.read_string(33)
        m.read_string(33, padding=2)
        m.skip(4)
        m.skip(4)
        m.skip(4)
        max_rpm = m.read_i32()
        return _Static(track=track, car_model=car_model, max_rpm=max_rpm)

    @staticmethod
    def _player_position(graphics: _Graphics) -> Vec3:
        for index, car_id in enumerate(graphics.car_ids):
            if car_id == graphics.player_car_id and index < len(graphics.car_coordinates):
                return graphics.car_coordinates[index]
        if 0 <= graphics.player_car_id < len(graphics.car_coordinates):
            return graphics.car_coordinates[graphics.player_car_id]
        return graphics.car_coordinates[0]
