# Argo V3.7E 6199 — experimental, offline only

This is the V3.7E-Compliance student, not V3.4G, not Adaptive 5920 and not its teacher D6080. Contract `argo.v37e.6199.fixed.left.v1`. The source checkpoint hash is pinned in the JSON. Keep existing installations intact. Export does not authorize enabling motors. Walking qualification **failed**: stressed/soft initial pairs were below 95%, and only 543/1280 grounded step-231 reconstructions survived; 1156/1280 turned below −20° by 245. Those are simulation sensitivities, not physical probabilities.

## Jetson verification, no robot access

Extract to a new directory, verify the archive digest independently, then run from the extracted directory with NumPy and ONNX Runtime installed:

```sh
sha256sum -c SHA256SUMS
python3 verify_v37e_offline.py
```

Use CPUExecutionProvider. Test the integrated runner offline too: fixtures are time-major interleaved 720 frames × 4 independent histories (stand, short, long, cancel). Compare raw outputs within 1e-5 absolute error; reconstruct clock within 1e-6. Do not bypass a runner's checkpoint/contract guard; use a separate adapter for this identity. Do not overwrite the G or adaptive runners. No adaptive timing, history extension, extra normalization, teacher, smoothing or gain changes.

## Fixed interface

ONNX opset 17 `obs` float32 [N,43] → `actions` [N,10], 30 Hz. Normalization embedded. Use the JSON joint order and offsets. The runner supplies the 4 clock channels and previous clipped action; the graph has no state. Initialize age −1, previous action zero. Before inference increment once if ramped vx>0, otherwise age=−1. Clock at rest all zero. At ages 0–5 use [0,0,(age+1)/36,+1]. Thereafter θ=2π((age−6) mod 30)/30; [sin θ,cos θ,min(1,(age+1)/36),0]. Left first. vx=0 resets only clock, not action history. For the supplied offline fixtures the positive ramp starts at frame 180 and reaches .18 m/s over 30 decisions, vy=wz=0.

Clip to ±4 and store that action for history before target limiting. Request q0 + .25 × clipped action. Keep ±.35 rad/decision slew from previous applied targets, joint limits, exact CAD/EEPROM parallel ankle projection and command_time_ms=0. Preserve calibration, fault handling, independent 35° tilt stop and overhead protection. No powered test is included or approved. Report hashes, clock/action errors, runtime version and latency for review.
