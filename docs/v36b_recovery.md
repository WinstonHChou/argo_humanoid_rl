# V3.6B — frozen 5920 recovery feasibility

**Decision:** do not deploy a clock reset. The 189 cancellation improves aggregate results for states initialized directly at 189 but this does not translate into a reliable closed-loop rescue starting at 186. No training, pushes, asset or physical changes.

```bash
mkdir -p outputs/v36b
for s in 3621 3622; do
  .venv/bin/python scripts/eval_v36b.py --seed $s --starts 186 189 192 0
  .venv/bin/python scripts/eval_v36b.py --seed $s --grounded --starts 186 189 192
  .venv/bin/python scripts/eval_v36b.py --seed $s --detector --starts 186 0
  .venv/bin/python scripts/eval_v36b.py --seed $s --detector --grounded --starts 186
 done
.venv/bin/python scripts/report_v36b.py >outputs/v36b/report.txt
```

## Design

18 schedules/start combinations × 640 envs × two seeds = 23,040 rollouts. `outputs/v36b/[grounded/]SEED/START_STOP.npz`; `comparison.csv`, `report.txt`. START=0 means ordinary hold and launch. STOP=270 follows the deployed short profile; 186 cancels at the trained boundary; 189/192 cancel after swing commands. Cancellation sets command and clock to rest before that decision, retains previous action, projection and pending targets, and runs the standing actor through 359. STOP=−1 applies the V3.6A six-sample yaw/relative-roll flag online at 189–191; first hit latches rest for the remainder. No 185 warning prerequisite. The earlier warning cannot discriminate among 186 implants because their observed prehistory is identical. Detector implementation independently checked against recorded input frames on reconstructed starts.

Implants use the actual pre-action observation, pose relative to heading at 179, encoder minus randomized zero, recorded joint velocities and body gyro, previous clipped action and three applied targets. Verify the first continuing action reproduces the recorded actor output. From the next decision use simulated observations only. Contact preload, IMU phase/mount, actual translational velocity, unmodeled elasticity, motor states and cable tension are unknown; the reset may introduce artificial transients. Root height places the lowest CAD hull point on the floor. Two sensitivity assumptions for world torso COM velocity (not whole-robot COM):

- Broad: uniform x −.10…+.22, y ±.22, z ±.12 m/s, independent of foot motion. May imply initial slip.
- Grounded: minimize squared instantaneous speeds of CAD sole vertices within 2 mm of ground, then add ±.025 m/s per axis. A kinematic initialization, not a measured no-slip constraint.

Matched static draws checked across alternatives, but these are separate simulations, not bit-identical branches. In 186 detector runs the 95th percentile absolute heading mismatch before action 189 was <.026°. Some unflagged pairs change outcomes; differences of a few trials are not meaningful. `frames`: post-action gap L/R, force L/R, advance L/R, cumulative failure, **pre-action** relative yaw, post tilt/speed/angular speed/max target change/limiting, **pre-action** gyro/gravity. Survival excludes termination, truncation and tilt ≥35°. Quiet = survival plus final 30 frames peak tilt <6°, mean planar speed <.05 m/s, mean angular speed <.15 rad/s and both feet >1 N for ≥90%. This does not qualify long-term safety.

## Findings

Ordinary launches, 1,280 each: continuation / boundary cancel / late 189 cancel survival 1279 / 1279 / 1270; quiet 1279 / 1276 / 1270. Late cancellation increased six-frame peak target change p95 from 2.65° to 6.91° among common survivors. No online detector hits in the ordinary controls.

| Restart | Broad survival go → immediate cancel | Grounded go → immediate cancel |
|---|---:|---:|
|186|1018 → 1070|1148 → 1138|
|189|1052 → 1154|1045 → 1226|
|192|1119 → 1179|1113 → 1206|

Each cell out of 1,280. Different restarts already contain different amounts of physical disturbance. Do not interpret rows as a timing optimization.

**Retrospective similarity screen** on continuation: through 200 valid, peak left hull height <8 mm from restart through action 199, pre-action roll at 192 within 3° of −2.19°, yaw within 5° of 12.03° at 192 and 8° of 25.71° at 200. This is a descriptive subset, not a sensor or matched physical force trace. `low_yaw` in CSV means low clearance plus high positive yaw (>15°). Only the 186 starts predict the complete first swing. Of broad 186 restarts 34 meet all criteria (median left peak 3.38 mm, yaw 23.53°); zero grounded. Median initial lateral torso COM velocity in 34 matches +.160 m/s (left), vs grounded median −.138 m/s (right). Strong dependence on unmeasured initial motion. Reproducing these kinematic features does not establish the cause. Direct 189 implants give 274 broad / 79 grounded matches, partly by construction.

**Closed loop from 186:** broad detector hits 268/1280 (261 at 189); among flagged, survival continuation 190 vs stop 177, direction differs by seed. Final quiet plus <10° heading improves 100 → 134, but not sufficient to justify failures. Of 34 retrospective matches, 32 flagged and survival 18 → 14. Grounded detector hits only 15/1280; survival 10 → 11 among flagged. These counts do not establish physical detection sensitivity. Reject automatic cancellation.

## Next decision

Keep 5920 as control, V3.6A for diagnostic logging only. Favor a short-history recovery policy rather than a binary stop. Before PPO, verify that naturally generated prelaunch states can reach the difficult regime continuously, using support-relative motion/impulse and held-out initial-velocity ranges. Do not optimize on a single injected pose, prescribe an external push, or promote a policy merely for stopping frequently. Compare both commanded walking and survival against continuation, ordinary cancellations and conditional cancellation.
