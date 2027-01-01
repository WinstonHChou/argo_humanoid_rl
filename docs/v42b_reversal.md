# V4.2B reversal-aware planted transfer

B200 student initialization and frozen teacher (same reference hook as V4.2A). 120 iterations, 4,096 envs, LR 2e-5, fresh optimizer, 137.68 s. Only neutral and native right60; smooth ramps 60 decisions, hold 90, no preload. Play radius per episode shared by both hip pitches: 40% zero, 25% 1°, 35% uniform 0.3–1°. After the first write, clamp the previous effective write into the new target ±radius. Apply before transport, preserving history, previous delayed writes and the rest of the joint chain. No physical compensation. Penalize torso heading, stagger, pitch split and deviation from settled posture especially near neutral. Heading is privileged training feedback, not a new actor input.

## Evidence and limits

Seed 4221 screen B200 and 240/280/319. Seed 4222 weak hip-roll stress B200 and 319. Each checkpoint/seed: three play levels (0, 0.6, 1°), 320 neutral and 320 right60 each, 540 steps. Different draws across levels; identical logged draws across models within each seed. 11,520 total trials excluding export fixtures. `outputs/v42b/{screen,weak}.txt`. Strict as V4.1D (including <10 mm foot drift). Aligned adds peak torso yaw <5°, final yaw <2°, final stagger <5 mm, final measured hip pitch split <0.75°, tilt <6°, no limiting. Posture from 30 pre-ramp frames to last 30; peak/limit metrics from ramp onward; survival includes initial neutral. Aggregate counts are not physical probabilities.

|Right60, pooled /1920|Survived|Quiet|Strict|Aligned|
|---|---:|---:|---:|---:|
|B200|1910|1875|1654|70|
|319|1912|1874|1670|415|

319 selected for experimental identification on heading/geometry, not pure load accuracy. 280 had more strict screen successes (847 vs 824), but fewer aligned (124 vs 199). Strong play reduces 319 strict success vs B200 on both seeds, despite improving residual posture. Seed 4222 high play: strict 259→253, median final stagger 14.08→8.70 mm, pitch split 2.24→1.20°, yaw 3.56→2.06°. In zero play peak yaw still >5° median and final yaw slightly higher. Not autonomous qualification. See [handoff](v42b_transfer.md) for powered-test hold.

```bash
ck=$PWD/logs/rsl_rl/argo_sim2real_v41b_planted/2026-12-18_23-12-18_planted/model_200.pt
.venv/bin/isaaclab train --rl_library rsl_rl --task ArgoHumanoidRl-Locomotion-Argo-Sim2RealV4.2B-Reversal --num_envs 4096 --run_name return60 --checkpoint "$ck" --no-resume_optimizer_state env.commands.base_velocity.random_start=true
run=logs/rsl_rl/argo_sim2real_v42b_reversal/2026-12-19_15-35-09_return60
root=outputs/v42b/$(basename "$run")
.venv/bin/python scripts/eval_v41d.py "$run" --long --reversal --seed 4221 --models 200 240 280 319
.venv/bin/python scripts/eval_v41d.py "$run" --long --reversal --weak --seed 4222 --models 200 319
.venv/bin/python scripts/report_v42b.py "$root/4221/nominal_long" 200 240 280 319
.venv/bin/python scripts/report_v42b.py "$root/4222/weak_long" 200 319
```

`scripts/export_v42b.py` pins checkpoint and exclusively creates the artifact; do not rerun over the existing directory. ZIP SHA-256 `9d64bdd08e6f9bf5f69c9fedd54185a7022136f8425810f71b5b3ce25ca4addb`. Verified extracted files and CPU parity locally, not on Jetson.
