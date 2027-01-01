# V4.0B — lateral launch and settling pilot

Simulation only. No new runner, export, hardware trial or asset change. `ArgoHumanoidRl-Locomotion-Argo-Sim2RealV4.0B-Settle` starts with Lead 339, fresh optimizer, 4096 environments × 160 iterations, LR 0.00004. Fixed 0.04 m/s magnitude; each trial's direction is chosen before the standing hold and retained through the stop. No within-episode reversal. The actor sees only the left-leading representation, including when evaluating the rightward gait. Rightward reflection is applied to all observation channels including previous action and clock, and inversely to raw actions before the real-side limit and projection logic. Do not send a signed rightward command directly to the unwrapped network.

## Changes

The A heading penalty was inactive once the clock stopped. Replace it with a sign-invariant quaternion heading penalty against the standing reference throughout the movement and subsequent hold. After the last positive lateral-speed magnitude, add a second penalty for rotation away from the heading at the stop boundary. Apply a cost to both feet's sagittal displacement individually, not just the midpoint. Reward a 36 mm outward leading displacement in the final six decisions of the first swing. Retain A's foot height and contact objectives. Increase the episode and command interval to 9 s to allow more settling time. No additional actor channels or clock changes.

## Screen

All motion is relative to the heading and foot positions at the end of the six-second hold. Fixed-clock physics evaluator, 320 worlds per condition (standing, left, right) with five friction settings. Four complete pairs with six preparation decisions and 30-decision ramps, command integral 129.3 mm, then 114 settling decisions. Stress is a 2.8 N·m hip-roll limit with randomized stiffness/damping and/or burst probability 0.002. Compare the exact parent from the A run, not a resumed copy. Static settings matched across checkpoints within each case. Independent screens are not physical probabilities.

Metrics use V4.0A strict criteria (`docs/v40a_side.md`): 15 mm for two consecutive supported samples, >25 mm directional travel and touchdown in the window. `middle_pairs` out of 640; `first_pair`, `all_pairs`, `controlled` out of 320. `controlled` includes two strict middle pairs, quiet settling, no crossed foot order, at least 75% command distance, <50 mm fore/aft drift and <10° peak heading change. Continuous metrics on survivors. Heading p95 is peak absolute change across walking and settling. Turn is peak absolute excursion from the last active frame through settling, not final orientation. Reversal count requires a sign change and >10° net rotation from stop to end. Force p95 uses per-world peak foot normal force across eight substeps per moving decision. Power is mean summed absolute joint mechanical power over middle cycles, not electrical power. Limiting is percent of active decisions with target saturation.

## Decision — retain 498 for further review, not hardware deployment

Training 152.12 s. Seed 4021 screened A339, B360/400/440/480/498; B498 had 640/640 walking survivors and quiet stops, 343 controlled vs 43 parent. On fresh seed 4022 across nominal, weak, burst and combined cases, B498 had 2560/2560 walking survivors and quiet stops vs A339 2535/2560 surviving, 2533 quiet. The four cases reuse a seed and are not independent physical estimates. Stand-only 319/320 per case vs A339 320/320. No crossed foot order observed. Reversal >10° 2233/2535 survivors → 0/2560. Composite controlled 159→1297 of 2560. All four strict pairs 350→425; strict initial pair 480→482, middle 3690→3422 of 5120. All four compact pairs (separate diagnostic with ≥10 mm clearance, >10 mm travel) 1323→1973. Do not equate quiet stops with successful stepping.

Nominal 4022 B498 left/right: median displacement 128.2/131.0 mm vs requested 129.3, fore/aft drift 22.0/22.7 mm. Peak yaw median 4.69/5.30°, p95 10.93/11.10° vs parent 21.94/22.25°. Median turn after stop 2.54/2.93° vs 17.08/17.34°, net additional motion 2.19/2.12 mm. First lead advance 18.9/18.8 mm vs 13.0/14.5 mm; the 25 mm criterion is longer than half of a full steady step. At that scheduled window's end the ramp has requested only 10.27 mm of midpoint motion. A staged review should check true loaded foot slip and per-foot travel vs ramp phase before trying to force a longer launch. Keep strict counts visible. Combined stress B498 peak force p95 39.68/42.31 N and mechanical power 1.42/1.44 W, trailing clearance 19.64/18.97 mm. No claim of physical transfer.

## Reproduction

```bash
# From repo root with .venv/bin on PATH
ck=logs/rsl_rl/argo_sim2real_v40a_lead/2026-12-16_23-41-52_reflected/model_339.pt
isaaclab train --rl_library rsl_rl --task ArgoHumanoidRl-Locomotion-Argo-Sim2RealV4.0B-Settle --num_envs 4096 --run_name square --checkpoint "$ck" --no-resume_optimizer_state env.commands.base_velocity.random_start=true
run=logs/rsl_rl/argo_sim2real_v40b_settle/2026-12-16_23-47-31_square
python scripts/eval_v40a.py "$run" --v40b nominal --seed 4021 --models 339 360 400 440 480 498
for case in nominal weak burst combined; do
  python scripts/eval_v40a.py "$run" --v40b "$case" --seed 4022 --models 339 498
done
python scripts/report_v40b.py "$run"
python scripts/plot_v40b.py outputs/v40b/$(basename "$run")/nominal/4022
```
