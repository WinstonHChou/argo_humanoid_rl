# Argo V4.0B 498 • experimental offline package

Contract `argo.v40b.498.fixed.side.v1`. No powered test or physical qualification. Create an isolated adapter and keep all forward runners intact. This is NOT a forward or adaptive clock. Standing and walking in each direction use the SAME selected graph for that entire trial.

## Verify on Jetson before integration

Check the archive SHA256 against the separate handoff, extract into a new directory and run there with NumPy and ONNX Runtime:

```sh
sha256sum -c SHA256SUMS
python3 verify_v40b_offline.py
```

Compare the integrated adapter against `parity.npz`: time-major observations [420,4,43], expected raw physical actions [420,4,10]. Streams in order: left stand, left walk, right stand, right walk. Use four separate histories. Verify direct and reconstructed actions (absolute tolerance 1e-5), clock (1e-6), previous clipped actions (1e-5) and commands (1e-7). Report CPU latency, hashes and errors. No motors needed. `transfer.json` identifies the simulated fixtures and source comparisons. Each walking profile had 127/128 survivors in this fixture run; fixture parity does not establish safety.

## Fixed direction

Select `left` or `right` from `policy.json` BEFORE the standing hold, and retain it through stopping and settling. Do not infer direction from a zero command. Do not switch direction mid-trial. Left is +Y and right is −Y, FLU. Each direction has one ONNX opset 17 graph and a matching TorchScript alternative. Both accept physical-frame float32 `obs` [batch,43] and return physical-order `actions` [batch,10]. Normalization is built in. **Rightward reflection is already built into the right graph. Never externally mirror sensors, joints, actions or history. Never swap servo IDs.**

Use the unmodified physical gyro, projected gravity, relative joint positions, joint velocities and previous clipped physical actions in V3.4G ordering. Commands are `[0, signed_vy, 0]`. Initialize previous action to zero only at trial reset. Instantiate `SideClock(direction)` from `side_clock.py` once. Before each inference append `clock.step(signed_vy)` as channels 39:43. Zero resets the clock only. Six preparation frames have sign +1 left, −1 right. Progress denominator 36; active phase offset 0 for left, 15 for right, period 30. Do not use the previous vx-gated clock. Offline walking fixture at decision i=0…419: `vy = sign * 0.04 * max(0, min(i-179, 306-i, 30)) / 30`; first nonzero 180, first swing 186, zero again 306. No arbitrary command speeds or reversals have been qualified.

At 30 Hz clip actions to ±4 and store those clipped values for next history before projection. Requested joint target = default + 0.25 × clipped action in radians. Preserve ±0.35 rad/decision slew, joint limits, CAD/EEPROM ankle projection, calibration, command_time_ms=0, communications safeguards and independent 35° tilt stop. Preserve overhead protection for any separately reviewed powered work. The package does not control hardware. No physical lateral trials have been validated; first-step travel, heading and standing reliability remain open concerns.
