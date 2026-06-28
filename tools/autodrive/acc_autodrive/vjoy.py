from __future__ import annotations

import ctypes
import time
from pathlib import Path

from .models import ControlCommand


DEFAULT_DLL = Path(r"C:\Program Files\vJoy\x64\vJoyInterface.dll")

HID_USAGE_X = 0x30
HID_USAGE_Z = 0x32
HID_USAGE_RZ = 0x35

AXIS_MIN = 0
AXIS_CENTER = 16384
AXIS_MAX = 32767


class VJoyDevice:
    def __init__(self, device_id: int = 1, dll_path: Path = DEFAULT_DLL) -> None:
        if not dll_path.exists():
            raise FileNotFoundError(f"vJoyInterface.dll not found: {dll_path}")
        self.device_id = ctypes.c_uint(device_id)
        self.dll = ctypes.CDLL(str(dll_path))
        self._bind()

    def _bind(self) -> None:
        self.dll.GetVJDStatus.argtypes = [ctypes.c_uint]
        self.dll.GetVJDStatus.restype = ctypes.c_int
        self.dll.AcquireVJD.argtypes = [ctypes.c_uint]
        self.dll.AcquireVJD.restype = ctypes.c_bool
        self.dll.RelinquishVJD.argtypes = [ctypes.c_uint]
        self.dll.RelinquishVJD.restype = None
        self.dll.SetAxis.argtypes = [ctypes.c_long, ctypes.c_uint, ctypes.c_uint]
        self.dll.SetAxis.restype = ctypes.c_bool
        self.dll.SetBtn.argtypes = [ctypes.c_bool, ctypes.c_uint, ctypes.c_ubyte]
        self.dll.SetBtn.restype = ctypes.c_bool
        self.dll.GetVJDAxisExist.argtypes = [ctypes.c_uint, ctypes.c_uint]
        self.dll.GetVJDAxisExist.restype = ctypes.c_bool
        self.dll.GetVJDButtonNumber.argtypes = [ctypes.c_uint]
        self.dll.GetVJDButtonNumber.restype = ctypes.c_int

    def acquire(self) -> None:
        status = self.dll.GetVJDStatus(self.device_id)
        if status == 0:
            return
        if status != 1:
            raise RuntimeError(f"vJoy device is not available, status={status}")
        if not self.dll.AcquireVJD(self.device_id):
            raise RuntimeError("AcquireVJD failed")
        self.ensure_capabilities()
        self.neutral()

    def release(self) -> None:
        self.neutral()
        self.dll.RelinquishVJD(self.device_id)

    def ensure_capabilities(self) -> None:
        missing = []
        for name, usage in (("X", HID_USAGE_X), ("Z", HID_USAGE_Z), ("RZ", HID_USAGE_RZ)):
            if not self.dll.GetVJDAxisExist(self.device_id, ctypes.c_uint(usage)):
                missing.append(name)
        if missing:
            raise RuntimeError(f"vJoy device is missing axes: {', '.join(missing)}")
        if self.dll.GetVJDButtonNumber(self.device_id) < 2:
            raise RuntimeError("vJoy device needs at least 2 buttons")

    def set_axis(self, usage: int, value: int) -> None:
        value = max(AXIS_MIN, min(AXIS_MAX, int(value)))
        if not self.dll.SetAxis(ctypes.c_long(value), self.device_id, ctypes.c_uint(usage)):
            raise RuntimeError(f"SetAxis failed for usage 0x{usage:X}")

    def set_button(self, button: int, pressed: bool) -> None:
        if not self.dll.SetBtn(ctypes.c_bool(pressed), self.device_id, ctypes.c_ubyte(button)):
            raise RuntimeError(f"SetBtn failed for button {button}")

    def neutral(self) -> None:
        self.set_axis(HID_USAGE_X, AXIS_CENTER)
        self.set_axis(HID_USAGE_Z, AXIS_MIN)
        self.set_axis(HID_USAGE_RZ, AXIS_MIN)
        self.set_button(1, False)
        self.set_button(2, False)

    def apply(self, command: ControlCommand, shift_press_s: float = 0.07) -> None:
        command = command.clipped()
        steer_axis = AXIS_CENTER + int(command.steer * AXIS_CENTER)
        gas_axis = int(command.gas * AXIS_MAX)
        brake_axis = int(command.brake * AXIS_MAX)
        self.set_axis(HID_USAGE_X, steer_axis)
        self.set_axis(HID_USAGE_Z, gas_axis)
        self.set_axis(HID_USAGE_RZ, brake_axis)
        if command.gear_up:
            self._tap(1, shift_press_s)
        if command.gear_down:
            self._tap(2, shift_press_s)

    def _tap(self, button: int, seconds: float) -> None:
        self.set_button(button, True)
        time.sleep(seconds)
        self.set_button(button, False)
