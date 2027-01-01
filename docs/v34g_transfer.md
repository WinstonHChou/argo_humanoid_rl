# Argo V3.4G-Cushion 5920 — offline transfer

Not a drop-in replacement for 41-D policies. Keep the V3.3B runner and all previous profiles unchanged. Do not connect to the servo bus for offline checks. This export is not hardware authorization.

## Jetson CPU preflight

In a new directory extract the ZIP. With NumPy and the Jetson-compatible ONNX Runtime installed, run:

```sh
sha256sum -c SHA256SUMS
python3 verify_v34g_offline.py
```

Require all hashes and PASS. This checks the exported graph at batch 1, not the robot's runner. Separately replay the same data through a new runner in offline mode with no actuator access. Compare the runner's independently constructed clock to the fixtures (absolute error ≤1e-6), raw output and clipped previous action to source (≤1e-5); report CPU p50/p99 and maximum errors. Verify canonical mapping, history initialization, reset, cancellation and normal stop. Do not change physical code without permission.

## Contract

- Source SHA256 `0a1307856dc0459b18b812a08a438e614e067d4a9d5efb4cf26a40cf928bb6d8`; opset 17. `obs` float32 [1,43] → `actions` float32 [1,10]. Normalization embedded. No external normalization, filters, offsets or artificial delay. JSON source path is provenance only.
- Same first 39 inputs as V3.3B: FLU gyro 0:3 rad/s, projected gravity 3:6 (upright 0,0,−1), body command 6:9, relative joint angles 9:19 rad, raw finite differences 19:29 rad/s, previous action clipped ±4 at 29:39. Left then right, each hip pitch, hip roll, knee pitch, ankle pitch, ankle roll. Joint order is not servo polling order. Default `[-0.2,0,0.4,-0.2,0]` rad repeated.
- Initialize age = −1, previous action = zeros. At each 30 Hz decision update age **before** inference: age = age + 1 if current ramped vx > 0, otherwise −1. Rest: 39:43 all zero. Ages 0–5: `[0,0,(age+1)/36,+1]`. Ages ≥6: `[sin(theta),cos(theta),min(1,(age+1)/36),0]`, theta = 2π ((age−6) mod 30)/30. Left swing first. No extra delay of the command. Clock advances on positive ramp-down. Do not reset action history when vx returns to zero.
- Clip raw output ±4 and save for history **before** slew/projection. Request q0 + 0.25 × clipped action. Preserve existing ±0.35 rad/decision slew relative to previous applied target, joint limits, 14-iteration CAD/EEPROM radial parallel-ankle projection, hardware safety clamps and command_time_ms=0. Never send the graph outputs directly to servos.
- Reference command: forward 0.18 m/s plateau only, vy=wz=0. Fixture NPZ `obs`, `actions` (source raw) interleaves four independent 720-frame streams. Use `[j::4]` for profile j, never feed history across streams. j=0 stand. j=1 short and j=2 extended: at zero-based decision i, vx = 0.18 × max(0,min(i−179,end−i,30))/30 with end=270 or 480 respectively. j=3 short but cancel to zero from i=186 onward. Initial hold 180 frames. First positive vx is 0.006 at i=180; first active phase is i=186 for noncancelled walks.

## Limitations

`transfer.json` records a separate 24 s closed-loop TorchScript simulation in randomized nominal V3.4B physics (seed 1063), not a Jetson run. Two simulated trials failed; numerical parity is not physical reliability. Actual sole compliance, load transfer, landing impacts and correlated timeouts remain risks. Maintain independent tilt E-stop, overhead protection and protected standing review as separate gates before any authorized physical walking. No physical testing is part of this archive.
