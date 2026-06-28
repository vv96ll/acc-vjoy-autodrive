# ACC vJoy Setup

This document records the local vJoy setup used for ACC automation testing.

## Scope

- Game: Assetto Corsa Competizione
- OS: Windows 11 x64
- vJoy version: 2.2.2.0
- vJoy device: device ID 1
- Intended use: offline/private automation testing

Avoid using automation in public multiplayer or any context where it violates game or server rules.

## Installed vJoy

Installed package:

```text
D:\work\acc\tools\vjoy\vJoySetup_v2.2.2.0_Win10_Win11.exe
```

SDK package:

```text
D:\work\acc\tools\vjoy\SDK_v2.2.2.0
```

Installed runtime files:

```text
C:\Program Files\vJoy\
C:\Program Files\vJoy\x64\vJoyInterface.dll
```

The chosen upstream is `BrunnerInnovation/vJoy` because its release targets Windows 10/11 and ships a Win11-compatible signed driver. The older `jshafer817/vJoy` release is `2.1.9.1` and is less suitable for the current Windows 11 setup.

## ACC Configuration Files

Active ACC control config:

```text
C:\Users\vv96\Documents\Assetto Corsa Competizione\Config\controls.json
```

Custom ACC control preset:

```text
C:\Users\vv96\Documents\Assetto Corsa Competizione\Customs\Controls\vJoy.json
```

Backups created during setup:

```text
C:\Users\vv96\Documents\Assetto Corsa Competizione\Config\controls.json.bak-vjoy-20260627-150101
C:\Users\vv96\Documents\Assetto Corsa Competizione\Config\controls.json.bak-shift-20260627-150451
C:\Users\vv96\Documents\Assetto Corsa Competizione\Customs\Controls\vJoy.json.bak-shift-20260627-150451
```

If ACC is running while editing these files, restart ACC or reload the `vJoy` preset in the control settings.

## ACC Device Identity

ACC detects vJoy as:

```json
{
  "productName": "vJoy Device",
  "productId": "3199013428-0-0-00807368867368",
  "instanceGuid": "{23C2CCA0-7238-11F1-8002-444553540000}"
}
```

The `productId` corresponds to the vJoy HID identity:

```text
VID_1234&PID_BEAD&REV_0222
```

## ACC Binding Map

Current ACC bindings:

| ACC action | ACC index | vJoy control |
| --- | ---: | --- |
| Steer | axis 0 | X axis |
| Gas | axis 2 | Z axis |
| Brake | axis 5 | RZ axis |
| GearUp | button 0 | Button 1 |
| GearDown | button 1 | Button 2 |

vJoy SDK axis usages:

| vJoy axis | HID usage | Range |
| --- | ---: | --- |
| X | `0x30` | `0..32767` |
| Z | `0x32` | `0..32767` |
| RZ | `0x35` | `0..32767` |

The vJoy device was verified to expose 8 buttons.

## SDK Control Calls

Typical control calls for vJoy device 1:

```cpp
AcquireVJD(1);

SetAxis(steerValue, 1, HID_USAGE_X);
SetAxis(gasValue,   1, HID_USAGE_Z);
SetAxis(brakeValue, 1, HID_USAGE_RZ);

SetBtn(TRUE,  1, 1); // gear up press
SetBtn(FALSE, 1, 1); // gear up release

SetBtn(TRUE,  1, 2); // gear down press
SetBtn(FALSE, 1, 2); // gear down release
```

Use a short press duration for gear shifts, typically 50-100 ms.

## Input Test Script

The vJoy input test script is:

```text
D:\work\acc\tools\vjoy\test_vjoy_inputs.py
```

Run the default 3-second-per-input test:

```powershell
python D:\work\acc\tools\vjoy\test_vjoy_inputs.py
```

The script tests inputs in this order:

| Step | vJoy output | ACC binding |
| ---: | --- | --- |
| 1 | X axis minimum | Steer left |
| 2 | X axis maximum | Steer right |
| 3 | Z axis maximum | Gas full |
| 4 | RZ axis maximum | Brake full |
| 5 | Button 1 held | GearUp |
| 6 | Button 2 held | GearDown |

Each step holds the input for 3 seconds by default, then returns to neutral before the next step.

Useful options:

```powershell
python D:\work\acc\tools\vjoy\test_vjoy_inputs.py --duration 1
python D:\work\acc\tools\vjoy\test_vjoy_inputs.py --device 1 --duration 3 --settle 0.5
```

## Neutral Values

For vJoy's `0..32767` axis range:

```text
minimum = 0
center  = 16384
maximum = 32767
```

Recommended neutral state:

```text
steer = 16384
gas   = 0
brake = 0
```

Confirm pedal direction in ACC before using automation. If gas or brake is inverted in game, adjust either the ACC binding range or the values sent by the feeder program.

## Restore Previous ACC Controls

To restore the pre-vJoy active ACC controls, close ACC and copy the backup over `controls.json`:

```powershell
Copy-Item `
  -LiteralPath "C:\Users\vv96\Documents\Assetto Corsa Competizione\Config\controls.json.bak-vjoy-20260627-150101" `
  -Destination "C:\Users\vv96\Documents\Assetto Corsa Competizione\Config\controls.json" `
  -Force
```

Then start ACC again.
