# ACC vJoy Autodrive

This is a local/offline automation toolkit for Assetto Corsa Competizione.
Use it only in private testing contexts where automation is allowed.

## What Was Implemented

- ACC shared-memory telemetry reader.
- Seed route recorder for manual low-speed laps.
- Route follower using Stanley steering by default, with pure-pursuit available as a fallback.
- PID speed control from the route speed profile.
- Steering stabilization for near-line deadband, small sign-flip suppression, and low-pass smoothing.
- vJoy output for steer, gas, brake, gear up, and gear down.
- Dry-run mode that prints control outputs without touching vJoy.
- Pit-exit route mode that follows a pit route, then switches to a main route after leaving pit lane.
- Stability optimizer that lowers target speeds around high-error segments.
- Exit-throttle target anticipation for rising speed zones, disabled unless explicitly configured.

The real-time driver is algorithmic. It does not use a language model for control.

## Commands

Run from the workspace root:

```powershell
python D:\work\acc\tools\autodrive\run.py probe-telemetry
```

Record a seed route while driving manually:

```powershell
python D:\work\acc\tools\autodrive\run.py record-route `
  --output D:\work\acc\data\routes\spa_seed.csv `
  --min-spacing 1.0 `
  --stop-after-laps 1
```

Preprocess a recorded route into an even spatial trajectory with curvature and target-acceleration columns:

```powershell
python D:\work\acc\tools\autodrive\run.py preprocess-route `
  --route D:\work\acc\data\routes\monza_valid_flying_lap_v78_manualspeed_invalid_guards.csv `
  --output D:\work\acc\data\routes\monza_valid_flying_lap_v80_v78_preprocessed_1m.csv `
  --spacing 1.0 `
  --smooth-radius 1.0 `
  --smooth-speed-radius 3.0
```

Generate a curvature/braking/acceleration-limited speed profile:

```powershell
python D:\work\acc\tools\autodrive\run.py generate-speed-profile `
  --route D:\work\acc\data\routes\monza_valid_flying_lap_v80_v78_preprocessed_1m.csv `
  --output D:\work\acc\data\routes\monza_valid_flying_lap_v82_v80_physics_speed_balanced.csv `
  --lat-accel 16.0 `
  --brake-accel 11.0 `
  --accel 5.5 `
  --min-speed 45.0 `
  --max-speed 268.0 `
  --smooth-radius 8
```

Test the generated acceleration profile with target-acceleration longitudinal control:

```powershell
python D:\work\acc\tools\autodrive\run.py dry-run `
  --route D:\work\acc\data\routes\monza_valid_flying_lap_v82_v80_physics_speed_balanced.csv `
  --log D:\work\acc\data\logs\monza_valid_flying_lap_v82_accel_dryrun.jsonl `
  --longitudinal-controller accel `
  --accel-feedforward 1.0 `
  --accel-speed-kp 0.45 `
  --accel-speed-kd 0.04 `
  --throttle-accel 5.5 `
  --brake-decel 11.0 `
  --accel-deadband 0.20 `
  --brake-accel-deadband 0.30
```

Dry-run the controller without writing vJoy:

```powershell
python D:\work\acc\tools\autodrive\run.py dry-run `
  --route D:\work\acc\data\routes\spa_seed.csv `
  --log D:\work\acc\data\logs\spa_dryrun.jsonl
```

Drive the route through vJoy:

```powershell
python D:\work\acc\tools\autodrive\run.py drive-route `
  --route D:\work\acc\data\routes\spa_seed.csv `
  --log D:\work\acc\data\logs\spa_drive.jsonl `
  --max-gas 0.35 `
  --max-brake 0.45 `
  --max-steer 0.60 `
  --steer-controller stanley `
  --heading-steer-gain 0.85 `
  --heading-lookahead 10.0 `
  --stanley-gain 1.10 `
  --stanley-softening 9.0
```

Generate a conservative optimized route from a drive log:

```powershell
python D:\work\acc\tools\autodrive\run.py optimize-route `
  --route D:\work\acc\data\routes\spa_seed.csv `
  --log D:\work\acc\data\logs\spa_drive.jsonl `
  --output D:\work\acc\data\routes\spa_stable_v2.csv
```

Run pit-exit mode after recording a separate pit route:

```powershell
python D:\work\acc\tools\autodrive\run.py pit-exit `
  --pit-route D:\work\acc\data\routes\spa_pit.csv `
  --main-route D:\work\acc\data\routes\spa_stable_v2.csv `
  --log D:\work\acc\data\logs\spa_pit_exit.jsonl
```

## Recommended First Run

1. Start ACC and enter a private practice session.
2. Load the vJoy control preset documented in `docs/acc-vjoy-setup.md`.
3. Run `probe-telemetry` and confirm speed, position, gear, RPM, track, and car are updating.
4. Drive one slow, clean manual lap and record it with `record-route`.
5. Run `dry-run` while driving near the line and check that steer/gas/brake outputs are smooth.
6. Run `drive-route` with low caps such as `--max-gas 0.25 --max-brake 0.35 --max-steer 0.50`.
7. Use `optimize-route` only after collecting a drive log.

## Monza Current Best

Current verified best for the recorded Monza flying-lap route:

- Route: `D:\work\acc\data\routes\monza_valid_flying_lap_v59_v57_t1_local_line.csv`
- Log: `D:\work\acc\data\logs\monza_valid_flying_lap_v59_v57_t1_local_line_two_wraps.jsonl`
- Result: valid lap, `119.22s`, average speed `174.5 km/h`, maximum route error `2.121m`.
- Gear control: disabled with `--max-gear 0`; the run sent no gear-up or gear-down commands.
- Straight-line finding: Parabolica exit through the T1 braking zone is full throttle before braking and reaches shared-memory `gear=7`, which corresponds to in-game 6th gear on this telemetry mapping. The current loss is not caused by missing shift commands.
- Main finding: T1-local line optimization improved v57 from `119.26s` to `119.22s`, but the target recorded lap is still `114.40s`. The largest remaining losses are T1 exit into Curva Grande and Ascari entry/exit, where the car is already full throttle but still slower than the recorded target because the preceding corner exit speed and route error are not good enough.
- Invalid experiment: global line optimization v58 was rejected because it caused an invalid lap around Roggia. Continue with local `--include-range` optimization only.

One-line rerun command:

```powershell
$env:PYTHONPATH='D:\work\acc\tools\autodrive'; python D:\work\acc\tools\autodrive\run.py drive-route --route D:\work\acc\data\routes\monza_valid_flying_lap_v59_v57_t1_local_line.csv --log D:\work\acc\data\logs\monza_valid_flying_lap_v59_v57_t1_local_line_two_wraps.jsonl --device 1 --max-gas 1.0 --max-brake 0.95 --max-steer 0.75 --route-error-abort 2.8 --stop-after-wraps 2 --abort-invalid-lap --finish-brake 0.80 --finish-stop-speed 2.0 --finish-stop-timeout 12.0 --speed-scale 1.035 --auto-recover --auto-recover-reverse --auto-recover-assume-clear --auto-recover-timeout 75 --auto-recover-speed 18 --auto-recover-ready-error 0.80 --auto-recover-ready-heading 10 --auto-recover-ready-speed 1.5 --steer-controller stanley --heading-steer-gain 0.85 --heading-lookahead 10.0 --stanley-gain 1.10 --stanley-lateral-damping 0.35 --stanley-softening 9.0 --speed-lookahead-min 3.0 --speed-lookahead-max 18.0 --speed-lookahead-gain 0.06 --exit-throttle-lookahead 48.0 --exit-throttle-probe 8.0 --exit-throttle-min-rise 1.0 --exit-throttle-min-target-gain 3.0 --accel-full-gas-lookahead 36.0 --accel-full-gas-min-rise 3.0 --accel-full-gas-overspeed 1.0 --accel-full-gas-max-error 1.8 --speed-kp 0.055 --speed-ki 0.006 --speed-kd 0.012 --speed-deadband 0.5 --brake-deadband 4.5 --brake-gain 0.075 --full-gas-error 2.5 --error-slowdown-start 2.25 --error-throttle-cut 3.2 --error-throttle-min-gas 0.35 --error-throttle-min-gas-speed-error 8.0 --error-brake-start 3.0 --error-brake-gain 0.18 --error-brake-min-speed 25 --gas-rise-rate 8.0 --gas-fall-rate 8.0 --brake-rise-rate 4.0 --brake-fall-rate 10.0 --gas-after-brake-deadband 0.0 --brake-after-gas-deadband 5.0 --steer-deadband 0.020 --steer-lateral-deadband 0.30 --steer-flip-deadband 0.08 --steer-smoothing 0.55 --posture-corner-grace-speed 95 --posture-route-error-grace 0.90 --posture-severe-heading-error 0.75 --posture-severe-slip-angle 0.65 --posture-severe-yaw-rate 2.20 --max-gear 0
```

## Safety Behavior

`drive-route` releases controls when:

- route error exceeds the configured abort threshold;
- telemetry stops changing for too long;
- the car remains nearly stationary for too long;
- the process receives Ctrl+C or termination.

When `--stop-after-wraps` is used, `drive-route` now brakes after the final route wrap before releasing controls. The defaults are `--finish-brake 0.80`, `--finish-stop-speed 2.0`, and `--finish-stop-timeout 10.0`. On final release it sends neutral steering, zero gas, zero brake, and clears shift buttons.

Small steering oscillation is reduced by default with Stanley steering plus mild `--steer-deadband`, `--steer-lateral-deadband`, `--steer-flip-deadband`, and `--steer-smoothing`. Pure pursuit can still be tested with `--steer-controller pure-pursuit`, but it is no longer the recommended default for this route.

## Notes

- Route files are CSV and can be inspected or edited manually.
- Logs are JSONL and are intended for analysis and optimization.
- The pit-exit mode expects a separate pit route. It is not a full parking-stall planner.
- Fully automatic track exploration is not implemented; this toolkit starts from a manual seed route.
