# V3.4B physics screen — checkpoint 3895, no PPO

Task: `ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.4B-Physics`. Uses V3.3B observations (41/44), rewards, 30 Hz decisions, 30-tick clock and CAD target projection. Physics performs eight individually observable substeps per decision. No USD, firmware, or hardware changes.

## Assumptions

- The explicit queue samples integer 240 Hz ticks 6–12 (25–50 ms), not the old 2–3 control frames. Effective delay also includes the motor and sampling age. Do not infer transport delay alone from this model.
- Physical slots are IDs 11–15 then 21–25. Pose sampling interpolates history with 1.76 ms slot spacing and a linearized two-actuator ankle observation (not exact nonlinear FK). The IMU uses a randomized phase on a 20 ms sampling clock, common for gyro and gravity, ±1° mounting. Quantization, stale ankle pairs, velocity reconstruction and previous action follow the V2 interface.
- `fault` injects noncontiguous masks based on the standing trace, including adjacent-frame patterns. 8.4 ms per missed read affects later sample ages and write availability. Late writes are capped at 16 ticks total; this is fixed-step emulation, not a real variable-duration serial loop. The probability, not calibrated from a single trace, is a sensitivity setting.
- All profiles retain four-dimensional foot contacts with torsional parameter 1–14 mm. Hip roll is a distinct motor group, no-load speed 2.66 rad/s. Nominal stall parameter 3.43 N·m. Reduced torque/gain stress changes **both** saturation to 2.8 and gain randomization. No 1.51 rad/s speed clamp.
- The static load is a gravity-equivalent body moment `offset × (19.13 N * projected_gravity)` in place of the old random bias. X −10…+20 mm, Y ±15 mm, **not** a measured mass redistribution or changed inertia. The optional front-left tether uses a guessed [75,45,75] mm lever, unilateral horizontal spring (6 N/m, 1 N cap), 0.8 m initial horizontal anchor distance, 0.72–1.05 m slack length and up to 1.5 N downward load; about one third disconnected. Updated each decision. Not a cable/pendulum simulation. The ranges are challenges, not a hardware probability distribution.

## Reproduction

Requires exported V3.3B JIT and `outputs/v34a/replay.npz` (see `docs/v34a_identification.md`). Each invocation runs 256 closed-loop trials and three independent 256-world recorded-target groups. Profiles: `timing` no polling/IMU age; `poll` adds both; `load` adds hip stress; `mass` adds static load; `full` adds tether; `fault` adds timeouts. `nominal` is `full` without reduced hip torque/gain stress and is the default task model. Seeds fix initial draws, not trajectories after resets.

```bash
for p in timing poll load mass full fault nominal; do .venv/bin/python scripts/eval_v34b.py --profile "$p"; done
for p in load mass full fault nominal; do .venv/bin/python scripts/eval_v34b.py --profile "$p" --seed 284; done
.venv/bin/python scripts/report_v34b.py outputs/v34b/{timing,poll,load,mass,full,fault,nominal}_151_256.npz
.venv/bin/python scripts/report_v34b.py outputs/v34b/{load,mass,full,fault,nominal}_284_256.npz --out outputs/v34b/repeat
```

Historical 0.20 m/s profile, frames 0–269 through ramp-down, **no post-stop hold**. Failure includes termination or true tilt ≥35°. Only the policy group is scored for survival. Replay uses saved target rows from frame 0; shorter traces padded only for batch stepping. Scores use fresh joints at 181–206 against 170–179 means, excluding failed worlds through 206; the separate right hip-roll check at 209–215 requires valid through 215. Survivor counts differ: compare residuals with caution. Angle traces in plots use simulated delayed actor gravity. Closed-loop roll columns use physical simulator gravity. First swing heights count only supported clearance among survivors.

## Decision

| Profile | Seed 151 | Seed 284 |
|---|---:|---:|
| timing / poll | 256 each | — |
| load | 256 | 256 |
| mass | 237 | 244 |
| full | 220 | 226 |
| fault | 223 | 225 |
| nominal | 219 | 224 |

Nominal: 500/512 held to launch, 443/512 survived through ramp-down. Failures by forward-equivalent offset were 10/369 below 10 mm, 17/82 at 10–15 mm and 42/61 at 15–20 mm. These stress cases expose sensitivity, not proof of physical CoM or tether causation. Nominal replay right hip-roll peak over 209–215 was 1.51 rad/s median on both seeds vs 1.51 measured; weakened profile 1.26. Keep weakening for stress only. Nominal frame 186 roll change +3.45/+3.48° vs physical +1.08° and frame 206 −3.69/−3.65° vs −6.86°. Roll mismatch remains and the pitch fit worsens under broad offsets. Do not qualify hardware from this screen. Preserve a separate easy reference and stress suite for later policy training.
