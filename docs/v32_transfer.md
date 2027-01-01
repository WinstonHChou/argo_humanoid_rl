# Argo V3.2 transfer candidate — iteration 2397

Protected tests only, PLA + EVA pads, level floor, no pushes. Retain V2 Stand and existing 39-input path unchanged. This is not a drop-in V2 policy. Add a separate 41-input path keyed by the metadata. No autonomous switch between policies. No direct tests on the Jetson or hardware have been performed here.

## 1. Offline gate, motors disabled

Verify SHA256SUMS in the extracted directory, then run this on the Jetson using the deployment ONNX Runtime build. Also check provider selection, batch-1 latency, and every runner input against the JSON contract. Stop if dimensions, order, parity or timing fail.

```python
import numpy as np
import onnxruntime as ort
p = 'argo_sim2real_v32_30hz'
s = ort.InferenceSession(p+'.onnx', providers=['CPUExecutionProvider'])
f = np.load(p+'.parity.npz')
y = np.concatenate([s.run(['actions'], {'obs': row[None,:]})[0] for row in f['obs']])
np.testing.assert_allclose(y, f['actions'], atol=1e-4, rtol=1e-5)
print('max abs error', np.max(np.abs(y-f['actions'])))
```

Fixtures interleave stand, 0.20, 0.25 every frame for 210 decisions. Do not treat adjacent rows as one episode. Reference outputs are raw actions. Compare the runner-generated phase against each sequence separately. Verify sensor signs and neutral positions independently; the fixture bypasses sensors.

## 2. Runner contract

30 Hz, float32 [1,41] -> [1,10], normalization embedded. V2 columns 0:39 unchanged; append [sin, cos] at 39:41. Gravity upright (0,0,-1), FLU gyro rad/s, body command [vx,0,0], encoder-relative joint positions, consecutive 30 Hz finite-difference velocities, previous clipped action before slew/projection. Use the metadata joint order, not servo number order. Initial action history and initial joint velocity zero. Start from the existing ramped neutral pose.

```python
# k = 0 on reset; vx is this decision's ramped command, also in obs[6].
if vx <= 0:
    k = 0
    phase = (0.0, 0.0)
else:
    angle = 2 * math.pi * k / 30
    phase = (math.sin(angle), math.cos(angle))
    k = (k + 1) % 30
```

Advance once per policy decision, not wall time. First positive frame = (0,1); tick 15 = (0,-1). Keep advancing through positive ramp-down frames. Do not add simulation delays or reset action history at a normal zero-command transition. Keep command_time_ms=0, clip action ±4, q0 + 0.25*a, slew ±0.35 rad relative to previous applied target, existing joint clamps, CAD + EEPROM ankle projection, communication safeguards and tilt E-stop.

## 3. Supervised tests, one at a time

Use overhead fall protection, clear space, operator on independent stop. Stop immediately for foot drag, growing oscillation, loss of support, bad telemetry or timing. E-stop takes priority over any ramp. No push testing. First check V3.2 standing only for 20 seconds. Review the log before walking. If stable, start a fresh run from neutral, using this exact 600-frame test (zero-based i):

```python
vx = 0.20 * max(0, min(i-59, 150-i, 30)) / 30.0
```

This is 60 frames at rest, 30 up, 60 plateau, 30 down, then 420 at rest. Do not end recording just after ramp-down. No 0.25 trial until reviewing 0.20. In simulation 256/256 survived stand, 255/256 survived 0.20 and 248/256 survived 0.25. Some failures were after stopping. These are not hardware success rates.

Save `logs/stand_v32_pla.jsonl` and `logs/walk_v32_020_pla.jsonl` in the hardware repo. Preserve V2 fields, add phase tick used, full observation, raw/clipped action, requested and sent targets, limiting flags, measured joints, IMU, command, packet status, loop/inference timing, stop reason and any operator assistance. Record front/side video if possible. Do not overwrite existing logs.
