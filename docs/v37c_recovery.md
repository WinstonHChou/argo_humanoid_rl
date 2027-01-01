# V3.7C — recovery from recorded second-cycle states

**Research only.** The fixed-clock V3.7B 6040 parent is the comparison for this training run. `source` is the original V3.4G 5920. No adaptive timing, push, export, robot asset or hardware change.

## What changed

`v37c_cfg.py` subclasses the V3.7B task and Isaac reset path. Initial reset is ordinary; on subsequent training resets, 25% probability of a recorded start, otherwise ordinary. Episode limit 150 decisions to sample more starts and cover the normal compressed training launch, walking, stop and settling sequence. This also changes the training mix, so this is not a causal ablation of just the recorded states. Retain V3.7B support and walking rewards, lateral load sampling and mirror loss. Actor/critic 43/46, actions 10, 30 Hz, six nominal preparation decisions, 30 decisions/cycle. Start from `logs/rsl_rl/argo_sim2real_v37b_support/2026-12-15_21-44-35_edges/model_6040.pt`, fresh optimizer, LR 0.000025, 4096 environments, 200 PPO iterations (272.18 s including concurrent evaluation).

The derived bank in `outputs/v37c/starts.npz` contains 19 fresh snapshots from both physical 5920 walks: 220–222, 226–229, 232, 235 and Adaptive 236. No start at 224 or 231. The surrounding frames are correlated, including some common command history. **Not held-out hardware trials.** Rotate each pose into the heading at 179, subtract sampled encoder bias, use observed joint rates and rotated gyro, find minimum actual USD hull height using FK, leave a 0–0.5 mm gap. Mix root translation estimates from near-floor point velocity cancellation and a broad prior (15–85% weight on the former). Keep timed bus, restore the three previous applied targets and previous action, use the recorded hardware vector only on the first observation and independently advance the clock and ramp through stop. Do not carry across unmeasured pressure, contact impulses or pre-start reward credit. These starts have no tether load. Mount, joint rates and unobserved velocities are approximate, and reconstruction can cause artificial contact transients. No physical force or motion capture was used.

`check_v37c.py` exercised 512 live environments over 320 decisions, 291 recorded of 1054 autoresets. Tested the observation, phase, contact height, queue head, mixed reset selection, command and rescheduled stop. Maximum first observation error 1.20e−7. This uses the G actor as a probe, not as a performance test.

## Decision: do not promote 6239

Two seeds 3772/3781, 2560 per row and model. Values parent 6040 → 6239. Negative turn means heading change below −20° from start to frame 245. All trials were valid to 245. Survival is through the 359 endpoint.

|Start, velocity assumption|Survive|Negative turn|Scheduled R landing|Quiet R landing with <20° peak change|
|---|---:|---:|---:|---:|
|224, grounded|2193→2330|864→594|2251→2453|1252→1615|
|224, broad|2244→2318|798→616|2293→2393|1460→1662|
|231, grounded|931→1060|2286→2282|980→820|91→89|
|231, broad|1944→2069|479→369|351→378|277→306|

At 224 the composite improved for each trace and seed under both assumptions. First burst below −10° by 230: 442→301 grounded, 861→637 broad. At 231 the grounded survival gain comes with fewer genuine landings and essentially no change to severe rotation. Differences between starts also reflect different pose, velocities and contact initialization. This does not establish a specific physical point of no return.

Continuous screen seed 3774: nominal severe spins G/parent/6239 4/1/0 (valid 4096/4095/4089), right-heavy 11/7/6 (4095/4095/4086), each from 4096 starts. No physical-like early burst. Right-heavy survivors through 258 parent 4093 vs 4085; ordinary four supported ≥15 mm lifts 4048 vs 3991. Low event counts, no claim of an improved natural spin rate.

24 s nominal seed 3773 parent→6239: stand 319→318, cancel 319→319, short 320→320, long 319→318, right-first 320→317 of 320. Long pairs 309→311, speed .159→.160 m/s, launch yaw p95 5.63→8.39°, mechanical power 1.505→1.550 W. On combined weak-hip/communication stress seed 3782, long pairs **308→261/320**. First L landing 316→265, first supported peak height median 22.9→19.7 mm, p5 17.6→12.5 mm. Losses in all five friction groups. Short pairs 307→245. Earlier 6080 retained combined long pairs 310/320 but grounded 231 survival remained 504/1280 on seed 3772 and nominal stand was 318/320. By 6160 combined long pairs had declined to 267/320. The learned response is not safe to substitute for ordinary initiation. Keep the parent for research and G as the physical reference. Next isolate whether constraining the policy near the parent on normal and weak launches can preserve initiation while allowing recovery changes later. No further powered test recommended.

## Reproduction

Run from repository root using `.venv/bin` on PATH. Physical input logs are read only by the bank builder and restart evaluator. Never point the parent at a different run with the same iteration number.

```bash
parent=logs/rsl_rl/argo_sim2real_v37b_support/2026-12-15_21-44-35_edges/model_6040.pt
python scripts/prepare_v37c.py
python scripts/check_v37c.py
isaaclab train --rl_library rsl_rl --task ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.7C-Recovery --num_envs 4096 --run_name mixed --checkpoint "$parent" --no-resume_optimizer_state env.commands.base_velocity.random_start=true
run=logs/rsl_rl/argo_sim2real_v37c_recovery/2026-12-15_22-11-56_mixed
models='source parent 6080 6160 6239'
for flag in '' --broad; do
  python scripts/restart_v37b.py "$run" --parent "$parent" --output outputs/v37c --models $models --seed 3772 $flag
  python scripts/restart_v37b.py "$run" --parent "$parent" --output outputs/v37c --models parent 6239 --seed 3781 $flag
done
python scripts/qualify_v36e.py "$run" --output outputs/v37c/qualification --parent "$parent" --fixed-clock --models $models --seed 3773
python scripts/qualify_v36e.py "$run" --output outputs/v37c/qualification --parent "$parent" --fixed-clock --models parent 6239 6080 6160 --seed 3782 --combined
python scripts/eval_v37b.py "$run" --parent "$parent" --output outputs/v37c/screen --seeds 3774 --models $models --cases base tail
python scripts/report_v37c.py "$run"
python scripts/report_v37c.py "$run" --seeds 3772 3781 --models parent 6239
python scripts/report_v37c.py "$run" --screen-seed 3774
```

Seed 3772 and nominal qualification actually ran in two groups (source/parent/6080 and 6160/6239), matching settings checked across groups by the reporter. No restored actor from the resumed run at iteration 6040 is used as the parent. Restart samples are 640 per trace, step, velocity assumption and seed. Grounded and broad are separate sensitivity tests, not probability bounds. `quiet_right20` requires survival through stop, quiet settling, a genuine scheduled right landing at 231–245 (two consecutive supported ≥15 mm samples then contact with >25 mm advance), and peak absolute heading change from the restart below 20° through 245. This is not a full pair or a deployment threshold. Continuous evaluations begin from rest with no recorded history.
