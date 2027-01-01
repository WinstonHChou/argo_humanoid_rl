# Argo V4.2B checkpoint 319 | experimental Jetson handoff

Contract `argo.v42b.319.support.right.v1`. Integrate separately from V4.1B 200. On screen seed 4221, native right60 median peak yaw fell from 6.47° to 5.60° nominal and from 5.65° to 3.31° under a hypothetical 1° play model. In the latter condition, strict transfer fell from 258 to 241 of 320, median support was 64.69%, and final stagger remained 8.72 mm. Not a guaranteed improvement or a measured hardware result.

**Offline integration only until the independent command-age safety review passes.** This is a candidate for a supervised identification experiment, not autonomous qualification. See `policy.json` for exact contract, checkpoint and filenames. Keep the B200 runner and artifacts separate and available for rollback.

## Offline acceptance (no robot I/O)

Extract into a fresh directory, check the separately supplied ZIP SHA-256, then run:

```bash
sha256sum -c SHA256SUMS
python3 -B verify_v42b_offline.py
```

Requires NumPy and ONNX Runtime CPU. Verify all files and graph metadata before integration. Repeat all four fixture streams through the actual Jetson controller's offline observation/history implementation, without servo access. `parity.npz`: time-major `obs[540,4,43]`, `actions[540,4,10]`, profiles `[stand,right60,stand,right60]`. Require finite values, absolute errors ≤1e-5 for action/history, ≤1e-7 command, clocks exactly zero. Report zero-input parity, direct/integrated parity, timing mean/p99/max and hashes. Stop on mismatch.

## Controller contract

Use the exact native right branch for all 540 frames, 30 Hz. No reflection, external normalization, gait phase, offset, smoothing, play filter or online adaptation. Play is a simulator sensitivity only. ONNX float32 `obs[1,43]` → `actions[1,10]`, normalization embedded. Follow `policy.json` for canonical joint order and calibrated defaults. Inputs: FLU gyro, projected gravity, [0,s,0], measured relative joint angles, velocities, previous clipped action, four exact zeros. Initialize history to zeros once, never clear at command return. Clip raw action to ±4 before history, apply default + 0.25 × clipped action, existing ±0.35 rad slew, joint limits and exact parallel-ankle projection. Keep command_time_ms=0 and existing bus timing.

Only `support_v42b.support_command(i, profile)` with `stand` (all zero) or `right60` (0–179 neutral, 180–239 smooth ramp to −0.2, 240–329 hold, 330–389 return, 390–539 neutral). This is a dimensionless request for 60% right support, not measured force. Both feet should stay planted. No higher command, side switching, walking or deliberate lift.

## Powered operation remains on hold

The previous B200 neutral log had a 2.702 s decision gap despite ordinary cycle durations. Before requesting a powered trial, establish the cause or containment, demonstrate independent stale-command supervision and a safe response during a controller stall with motors disabled, and review timeouts. A watchdog on the blocked policy thread is insufficient. Preserve the independent 35° tilt stop, fall protection, existing fault handling and calibration. Require separate powered-test approval, a conservative upright start and a clean neutral-only test before considering one supervised right60 trial. No pushes. Preserve the same surface, pads and tether configuration and record them.

Retain the B200 JSONL schema, with new policy version/contract and hashes. Include monotonic decision and send times, command age, watchdog events, native timestamped gyro samples, IMU age and orientation, fresh/stale masks, raw servo readings, measured q/qdot, exact actor input, raw/clipped actions, requested/applied targets, servo writes, all limiting, timing, interventions and stops. Save an external video with a synchronization event if possible. Flag any catch or operator touch; do not score later frames as autonomous. Compare steps 120–179, 240–329, 480–539. Report residual heading, relative ankle stagger and differential hip pitch; none measures actual load.
