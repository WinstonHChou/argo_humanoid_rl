# V3.6E — pitch and preparation, deployment review

**No-go.** No new package, runner or canonical asset changes. Keep G 5920 frozen. Its adaptive clock remains a simulation experiment and is not interchangeable with the deployed clock. No new physical walk is recommended. The reconstructed distributions are stress tests, not hardware success probabilities.

## What failed

`outputs/v36e/discovery.txt`: 3,200 broad step-186 restarts from the single physical recording, seeds 3691/3692, 5920 with nine additional preparation frames. 513 failures: 215 before completion of the two landing windows, 114 later on the plateau, 67 on ramp-down and 117 after zero command. 208 failures had a successful initial pair; 102 of those were after zero. Two decisions before the failure mark, pitch dominated roll toward the front in 150/215 early failures; backward pitch dominated in 88/117 stopped failures. This describes orientation, not contact cause. At 215, median absolute pitch among eventual failures still alive vs survivors was 4.65° vs 0.95°, planar speed .26 vs .16 m/s. The highest initial forward velocity quintile survived 71%, as did the highest forward equivalent-load quintile, versus 84% overall. Both are simulated assumptions, not physical measurements. The specific physical event at 240 remains unresolved.

## Timing interventions

Same static draws and broad initial velocities for extra 6/9/12/15/18/21 frames; s9/s15 also hold ramp progress to match delayed gait age. These are counterfactual diagnostics only. Across those eight schedules even an oracle selecting any surviving outcome per start reaches just 90.59% (not a bound on other policies). A depth-three tree chosen on the six d schedules selects remaining time at 192 from gyro/gravity history, not pose labels, using survival, quiet, pair, controlled pair, yaw and time cost. New seeds 3695/3696: original / +9 / tree survival 2527 / 2667 / 2731 of 3200; controlled pair 402 / 1505 / 1614; yaw p95 through 239 among valid 30.81 / 29.79 / 30.36°. The 62 source-like cases gave +9 and tree identical 44 survivors and 17 controlled pairs; tree yaw tail worsened. Do not promote. Tree trained only for this left-first reconstructed branch. See `outputs/v36e/{tree.json,fit.txt,holdout.txt}`.

## Pitch training

`ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.6E-Pitch`, 4096 worlds, 160 iterations, LR .000025, fresh optimizer, 205.35 s. From original bilateral 5920, not a recovery checkpoint. Inherits V3.6D adaptive timing. Add symmetric projected pitch cost with .14 s rate term, vary initial velocity at episode reset and available settling time, no pushes, no physical pose implants during PPO. Neither an abort nor automatic cancellation. The pitch predictor is an approximation, not an identified fall model.

Seeds 3701/3702: 640 per continuous profile and 3200 broad recorded restarts per model. `scripts/report_v36d.py` uses the common absolute horizon through 224, distinct from timing study through 239. All restarts give +9 frames for adaptive clocks. Counts below are not independent physical experiments.

|Model|Normal pairs /640|Broad alive /3200|Controlled pairs /3200|Broad yaw p95|
|---|---:|---:|---:|---:|
|G original|620|2505|392|31.0°|
|G adaptive|623|2637|1542|27.1°|
|E 5960|619|2649|1526|27.8°|
|E 6000|612|2665|1500|27.7°|
|E 6040|607|2694|1465|28.0°|
|E 6079|607|2677|1401|28.0°|

Best survival 84.2%, below 95%. No E checkpoint beats G adaptive on controlled pairs. These require both scheduled supported landings, >.15 m mean foot travel by decision 269, quiet standing after stop and <10° launch and final heading. See `outputs/v36e/screen.txt` and `outputs/v36d/screen/2026-12-15_20-54-52_reserve/` (shared evaluator).

## Independent qualification

`outputs/v36e/qualification/2026-12-15_20-54-52_reserve/summary.json`: five 24 s profiles × 320 per model, nominal seed 3711 and combined weak hip + burst seed 3712. Original, adaptive and 6079. Nominal left-first extended walking + stop 320/320 each, initial pairs 310/310/307 respectively out of 320. G adaptive speed .158 m/s, steady supported clearance median 22.1/20.4 mm, simulated absolute mechanical power 1.50 W, 95th percentile of maximum sampled foot force 46.6 N vs original 47.4 N. These are survivor summaries, not measured force or electrical power. E 6079 combined long pairs 301/320, vs adaptive 304/320. Right-first timer activation 42/320 nominal vs 1/320 left-first extended; left-fitted features do not generalize symmetrically. Combined stress uses existing simulator and does not fix partial ankle-read mismatch. Numerical checks alone never authorize deployment.

## Reproduce from repo root

```bash
for s in 3691 3692; do .venv/bin/python scripts/eval_v36e.py --seed $s; done
.venv/bin/python scripts/report_v36e.py
.venv/bin/python scripts/fit_v36e.py
for s in 3695 3696; do .venv/bin/python scripts/eval_v36e.py --seed $s --models d0 d9 tree; done
.venv/bin/python scripts/report_v36e.py --models d0 d9 tree --seeds 3695 3696
.venv/bin/isaaclab train --rl_library rsl_rl --task ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.6E-Pitch --num_envs 4096 --run_name reserve --checkpoint logs/rsl_rl/argo_sim2real_v34g_cushion/2026-12-15_14-44-59_bilateral/model_5920.pt --no-resume_optimizer_state env.commands.base_velocity.random_start=true
run=logs/rsl_rl/argo_sim2real_v36e_pitch/2026-12-15_20-54-52_reserve
models='source timer 5960 6000 6040 6079'
for s in 3701 3702; do .venv/bin/python scripts/eval_v36d.py "$run" --seed $s --models $models; done
.venv/bin/python scripts/report_v36d.py "${run##*/}" --seeds 3701 3702 --models $models
.venv/bin/python scripts/qualify_v36e.py "$run" --seed 3711
.venv/bin/python scripts/qualify_v36e.py "$run" --seed 3712 --combined
.venv/bin/python scripts/summary_v36e.py "${run##*/}"
```
