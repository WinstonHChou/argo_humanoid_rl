# Argo Adaptive 5920 — experimental evaluation only

Contract `argo.adaptive5920.left.v1`. Not qualified for autonomous walking. No physical run is authorized by unpacking this archive. Keep the existing V3.4G runner and deployment intact; use an isolated new adapter. Never load this as a fixed six-frame G policy. The ONNX and JIT bytes are deliberately unchanged from G; **the new controller is the actor PLUS the external stateful clock**. Do not use E or D retrained weights.

## Offline acceptance first

Extract into a fresh directory. Compare ZIP SHA256 to the supplied handoff separately. From the extracted directory run `sha256sum -c SHA256SUMS`, then `python3 verify_adaptive5920.py` with NumPy and ONNX Runtime. No robot connection needed. Test the actual new adapter on the fixtures too, not just the supplied reference. Do not proceed on a mismatch. Log hashes, versions, parity, and timing. The fixtures are replay tests, not physical rollouts.

`adaptive5920.parity.npz` arrays `[720,15,43]` obs, `[720,15,10]` raw actions and `[720,15]` effective age and extension delay. One independent state per column. Columns 0–3 standing, short, extended, six-decision cancellation; 4–13 synthetic gyro variations forcing delays 0–9, restart and interrupted preparation; 14 recorded failed walk gyro at steps 180–186 embedded in an otherwise simulated input stream. Rebuild channels 39:43, do not reuse fixture clock fields. Check exact effective age/delay, max clock error ≤1e-6, raw action error ≤1e-5. Column 14 must select nine at step 186, effective age 5 through 194, age 6 at 195. Other sensors after input changes are not closed-loop predictions.

## Integration

- Read `adaptive5920.json` and explicitly check contract. Feed float32 `[1,43]` input `obs` to `adaptive5920.onnx` (or supplied JIT). No extra normalization. Output is 10 raw actions. Metadata `source_checkpoint` is provenance on the training host only.
- One `AdaptiveClock()` from `adaptive5920.py` per independent stream. Before every inference assemble the original G channels 0:39, then **replace**, do not supplement, the old phase logic with `obs[39:43] = clock.step(float(obs[6]), obs[:3])`. Pass the same current unnormalized FLU body gyro in rad/s as the actor. Do not call on IMU packets or twice on one decision. Left-first only. Log wall_age, age, delay, distance, features, final observations, actions, targets and original timing/freshness fields.
- First positive vx has wall age 0. The decision at wall age 6 uses roll-rate means at ages 2–3 and 5–6 and yaw-rate mean at 3–6. Compute Mahalanobis distance D from the supplied mean/precision, extra frames = clip(round-to-nearest-even(2*(D−4)),0,9). Hold effective age 5 during the extension. Thereafter use wall age minus delay. No mid-walk reassessment, phase rewind, filtering, command hold or delay applied to actuation. Normal 30-frame cycle and 36-frame progress denominator. Zero vx clears the clock only; never reset previous action on stop.
- Preserve 30 Hz, 180 initial zero decisions in the offline profile, 30-decision ramp to 0.18 m/s, lateral and yaw commands zero. Preserve original G joint order, offsets, velocities, clipped previous action before projection, ±4 clip, 0.25 action scale, 0.35 rad slew, limits, exact ankle projection and command_time_ms=0. Do not add smoothing or offsets. Retain independent 35° tilt E-stop and overhead fall protection. Review communications and post-fall hardware condition separately before any powered evaluation.

## Limitations

Nominal simulated long walk and stop: 320/320 survived; first pairs 310/320. Broad reconstructed starts, seeds 3701/3702: 2637/3200 survived, 1542/3200 completed controlled pairs, peak launch yaw p95 27.1°. Simulation stress distribution, not hardware odds. The late physical forward fall remains unresolved. No Jetson verification is implied. Report offline parity to the operator before any separate protected hardware decision.
