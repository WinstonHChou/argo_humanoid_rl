# V4.1B checkpoint 200 — native right-support identification

Contract `argo.v41b.200.support.right.v1`. Experimental, offline integration only. This is not walking, rightward travel, measured load control, a single-leg hold, or a V4.1D checkpoint. Use an isolated adapter and preserve existing runners. Do not run a powered trial without separate safety review and authorization.

## Offline verification on Jetson

Check the external archive digest, extract into a new directory, then run with NumPy and CPU ONNX Runtime:

```sh
sha256sum -c SHA256SUMS
python3 verify_v41b_offline.py
```

Use `policy.json` and `support_v41b.py`. Both allowed profiles use the same native ONNX graph, `obs` float32 [batch,43] → `actions` float32 [batch,10], opset 17. TorchScript is an alternative, not a second inference pass. Observation normalization is embedded. **No mirroring, no gait clock, no velocity command, no external normalization.** The graph is a raw actor; profile restrictions and history must be enforced by the runner.

## Integration contract

Choose `stand` or `right60` before the episode. Use zero-based decisions, 30 Hz, 540 decisions per fixture. For each decision `i`, use `s = support_command(i, profile)` exactly once before inference. No automatic repeats, arbitrary speeds, switching sides, or sign reversal. `s` is dimensionless. In training the desired right share is `(1-s)/2`, not a measured physical load.

| Decisions inclusive | right60 |
|---|---|
| 0–179 | neutral, s=0 |
| 180–239 | smoothstep toward s=−0.2, reaches target at 239 |
| 240–329 | 3 s plateau |
| 330–389 | smoothstep to zero, reaches zero at 389 |
| 390–539 | 5 s neutral |

`stand` remains zero throughout. Preserve physical FLU gyro, projected gravity, relative joint positions, joint velocities and canonical joint order as in the earlier hardware interface. Populate `[6:9]=[0,s,0]`, `[29:39]` with the previous physical clipped action (zero only at initialization), `[39:43]` with four **exact zeros** even during transfer. Never reset history when s reaches zero. Clip raw output to ±4 and use that clipped action for history before downstream processing. Target = default + 0.25 × clipped action radians. Preserve ±0.35 rad/decision slew from previous applied target, joint limits, 14-iteration CAD/EEPROM ankle projection, existing calibration and `command_time_ms=0`. Do not bypass communications checks or independent 35° E-stop. Keep overhead fall protection for any separately authorized experiment.

Replay the actual integrated adapter against `parity.npz` before any physical work. `obs[540,4,43]`, `actions[540,4,10]` in time-major order; streams `[stand,right60,stand,right60]` from four different simulated worlds. Feed recorded sensor channels, reconstruct command, zeros and separate histories. Absolute tolerances: raw actions and history 1e−5, command 1e−7, final four channels exactly zero. Report hashes, integrated errors and batch-one CPU latency. Record `s` separately from physical velocity for future telemetry. Verification does not test servo actuation or establish hardware safety.

Simulation context: under the extended weak-hip profile, native right support at s=−0.2 survived 320/320, returned quietly 319/320, and met the stricter load, displacement and return criteria 302/320. Median peak foot yaw 6.58° exceeded the 3° target. Real load and response are unverified. No 70/30 or walking deployment.
