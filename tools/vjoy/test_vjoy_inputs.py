#!/usr/bin/env python3
"""Cycle vJoy inputs for ACC binding verification."""

from __future__ import annotations

import argparse
import ctypes
import sys
import time
from pathlib import Path


DEFAULT_DLL = Path(r"C:\Program Files\vJoy\x64\vJoyInterface.dll")

HID_USAGE_X = 0x30
HID_USAGE_Z = 0x32
HID_USAGE_RZ = 0x35

AXIS_MIN = 0
AXIS_CENTER = 16384
AXIS_MAX = 32767

STATUS_NAMES = {
    0: "VJD_STAT_OWN",
    1: "VJD_STAT_FREE",
    2: "VJD_STAT_BUSY",
    3: "VJD_STAT_MISS",
    4: "VJD_STAT_UNKN",
}


class VJoy:
    def __init__(self, dll_path: Path, device_id: int) -> None:
        if not dll_path.exists():
            raise FileNotFoundError(f"vJoyInterface.dll not found: {dll_path}")

        self.dll = ctypes.CDLL(str(dll_path))
        self.device_id = ctypes.c_uint(device_id)
        self._bind_functions()

    def _bind_functions(self) -> None:
        self.dll.GetvJoyVersion.argtypes = []
        self.dll.GetvJoyVersion.restype = ctypes.c_short

        self.dll.GetVJDStatus.argtypes = [ctypes.c_uint]
        self.dll.GetVJDStatus.restype = ctypes.c_int

        self.dll.AcquireVJD.argtypes = [ctypes.c_uint]
        self.dll.AcquireVJD.restype = ctypes.c_bool

        self.dll.RelinquishVJD.argtypes = [ctypes.c_uint]
        self.dll.RelinquishVJD.restype = None

        self.dll.ResetVJD.argtypes = [ctypes.c_uint]
        self.dll.ResetVJD.restype = ctypes.c_bool

        self.dll.SetAxis.argtypes = [ctypes.c_long, ctypes.c_uint, ctypes.c_uint]
        self.dll.SetAxis.restype = ctypes.c_bool

        self.dll.SetBtn.argtypes = [ctypes.c_bool, ctypes.c_uint, ctypes.c_ubyte]
        self.dll.SetBtn.restype = ctypes.c_bool

        self.dll.GetVJDAxisExist.argtypes = [ctypes.c_uint, ctypes.c_uint]
        self.dll.GetVJDAxisExist.restype = ctypes.c_bool

        self.dll.GetVJDButtonNumber.argtypes = [ctypes.c_uint]
        self.dll.GetVJDButtonNumber.restype = ctypes.c_int

    def status(self) -> int:
        return int(self.dll.GetVJDStatus(self.device_id))

    def acquire(self) -> None:
        status = self.status()
        print(f"vJoy version: {self.dll.GetvJoyVersion()}")
        print(f"Device {self.device_id.value} status: {status} ({STATUS_NAMES.get(status, 'unknown')})")

        if status == 0:
            print("Device is already owned by this feeder.")
            return

        if status != 1:
            raise RuntimeError(f"Device is not available: {STATUS_NAMES.get(status, status)}")

        if not self.dll.AcquireVJD(self.device_id):
            raise RuntimeError("AcquireVJD failed")

    def release(self) -> None:
        self.neutral()
        self.dll.RelinquishVJD(self.device_id)

    def ensure_capabilities(self) -> None:
        missing_axes = [
            name
            for name, usage in (("X/Steer", HID_USAGE_X), ("Z/Gas", HID_USAGE_Z), ("RZ/Brake", HID_USAGE_RZ))
            if not self.dll.GetVJDAxisExist(self.device_id, ctypes.c_uint(usage))
        ]
        if missing_axes:
            raise RuntimeError(f"Missing vJoy axes: {', '.join(missing_axes)}")

        button_count = self.dll.GetVJDButtonNumber(self.device_id)
        print(f"Buttons: {button_count}")
        if button_count < 2:
            raise RuntimeError("Need at least 2 vJoy buttons for GearUp/GearDown")

    def axis(self, usage: int, value: int) -> None:
        if not self.dll.SetAxis(ctypes.c_long(value), self.device_id, ctypes.c_uint(usage)):
            raise RuntimeError(f"SetAxis failed for usage 0x{usage:X}")

    def button(self, button_number: int, pressed: bool) -> None:
        if not self.dll.SetBtn(ctypes.c_bool(pressed), self.device_id, ctypes.c_ubyte(button_number)):
            raise RuntimeError(f"SetBtn failed for button {button_number}")

    def neutral(self) -> None:
        self.axis(HID_USAGE_X, AXIS_CENTER)
        self.axis(HID_USAGE_Z, AXIS_MIN)
        self.axis(HID_USAGE_RZ, AXIS_MIN)
        self.button(1, False)
        self.button(2, False)


def hold(name: str, seconds: float, action) -> None:
    print(f"{name}: {seconds:.1f}s")
    action()
    time.sleep(seconds)


def main() -> int:
    parser = argparse.ArgumentParser(description="Cycle vJoy inputs for ACC binding tests.")
    parser.add_argument("--device", type=int, default=1, help="vJoy device id, default: 1")
    parser.add_argument("--duration", type=float, default=3.0, help="Seconds per test input, default: 3")
    parser.add_argument("--settle", type=float, default=0.5, help="Neutral pause between tests, default: 0.5")
    parser.add_argument("--dll", type=Path, default=DEFAULT_DLL, help="Path to vJoyInterface.dll")
    args = parser.parse_args()

    if args.duration <= 0:
        raise ValueError("--duration must be positive")
    if args.settle < 0:
        raise ValueError("--settle must be zero or positive")

    vjoy = VJoy(args.dll, args.device)
    vjoy.acquire()
    vjoy.ensure_capabilities()

    try:
        vjoy.neutral()
        time.sleep(args.settle)

        tests = [
            ("Steer left", lambda: vjoy.axis(HID_USAGE_X, AXIS_MIN)),
            ("Steer right", lambda: vjoy.axis(HID_USAGE_X, AXIS_MAX)),
            ("Gas full", lambda: vjoy.axis(HID_USAGE_Z, AXIS_MAX)),
            ("Brake full", lambda: vjoy.axis(HID_USAGE_RZ, AXIS_MAX)),
            ("Gear up button 1", lambda: vjoy.button(1, True)),
            ("Gear down button 2", lambda: vjoy.button(2, True)),
        ]

        for name, action in tests:
            vjoy.neutral()
            time.sleep(args.settle)
            hold(name, args.duration, action)

        print("Done. Resetting vJoy to neutral.")
        return 0
    finally:
        vjoy.release()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
