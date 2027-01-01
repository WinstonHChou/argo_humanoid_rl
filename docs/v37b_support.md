# V3.7B — stance support PPO pilot

**Do not deploy.** The rare simulated large negative spin responds to the training change, but moderate yaw, physical-state recovery and steady clearance do not improve consistently. Retain 5920 as control; keep 6040 and 6079 for follow-up, not as hardware replacements.

## Method

`ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.7B-Support` starts from the original G bilateral 5920 actor/critic, fresh optimizer, 4096 environments × 160 iterations, LR 0.000025, 239.58 s. Six fixed preparation decisions (both real trials actually used this), 30-frame gait, 43 actor/46 critic, unchanged 10 actions. No pushes, new sensors, timing edits, external corrective action or altered robot assets. Keep bilateral G reward overrides. In training oversample both tails of the existing ±15 mm equivalent lateral gravity load, not actual mass displacement. No change to assessment loads.

On the final physics substep of each decision, aggregate MJWarp ground contact wrenches by foot. Normal-force-weighted local contact center and tangential point speeds, tilt, loaded yaw rate, ankle error/effort and deep stance knee bend enter a soft load-weighted cost. Corner cost is strongest when both lateral and longitudinal margin are small; ordinary centerline rollover is allowed. Penalize insufficient stance-directed CoM velocity during the first five decisions of each swing, yaw moment amplifying large whole-body yaw momentum and projected pitch. The reward is sampled at 30 Hz; detailed evaluation uses 240 Hz. No explicit hard stance rule.

## Results

`outputs/v37b/screen.txt` and `outputs/v37b/2026-12-15_21-44-35_edges/screen_3741_3742.csv`: matched static settings (including material and mass) on 8192 nominal and 8192 right-heavy starts per model. Right-heavy Y offset −15 to −10 mm. Spin = heading change below −20° from 224 to 245 among valid cases. Corner = ≥25 ms total above 5 N at local X>60 mm, Y<−21 mm during [232,237). Four lifts = all four original swing windows reach ≥15 mm while unloaded and opposite foot supported; not a landing count. Right twist uses total absolute loaded increments 224–230; left twist is magnitude of net loaded rotation 232–237. Compare within columns, not across feet.

|Model|Nominal spins /valid|Right-heavy spins /valid|Right-heavy below −10°|Corner|All four lifts /8192|
|---|---:|---:|---:|---:|---:|
|G 5920|6/8186|32/8182|103|214|8006|
|6000|4/8187|21/8187|87|154|8001|
|6040|6/8188|15/8188|82|148|7908|
|6079|4/8187|11/8188|104|127|7990|

6079 severe events dropped by seed 18→9 and 14→2. But p95 absolute rotation 6.09→6.31° and p95 loaded left twist 2.71→2.80°. 6040 instead 6.06° and 2.36°. None reproduced the physical first burst (<−10° 224→230) in either full screen. In one world-419 replay (seed 151, 1024 worlds), G → 6079 late yaw −50.57→−7.79°, stance-directed velocity 46.6→123.3 mm/s, corner 166.7→16.7 ms, knee 33.6→15.6°. This sensitive example is not a reliable stand-alone ranking. See `world419.txt`.

`outputs/v37b/review.txt`: nominal 24 s seed 3751 × 320/profile. All four models survived short, long and right-first walking incl stop 320/320 each. G and 6000 survived 320/320 standing and cancellation; 6040 and 6079 319/320 each. Long initial scheduled pairs 310/312/315/315. G → 6079 mechanical power 1.515→1.486 W, speed .157→.160 m/s, steady supported medians L/R 22.18/20.52→21.38/19.93 mm; bilateral ≥20 mm cycles 47.7→31.7%. 6000 retained 47.0% but performed less well on the spin stress. No new combined-fault qualification.

## Local sensitivity, not hardware outcomes

No tether during restarts. At 224 and 231 reconstruct each physical log separately with actual first observation, queue and gyro, hull grounded, follow policy to 359 including stop. Seed 3761 × 640 per recording, per start, per velocity assumption. Source first action parity asserted. Velocity from minimizing near-floor point speed plus ±.025 m/s (`restarts`) vs broad prior (`broad`); neither is measured. In particular 231 grounded gives median forward torso CoM speed about .42/.47 m/s vs broad upper bound .22. Do not pool the velocity assumptions or treat the two starting times as a controlled timing comparison.

Survival /1280, G→6079: grounded 224 1117→1079; 231 403→390; broad 224 1146→1137; 231 990→1003. First burst at 224 did appear in restarts (grounded 272→209, broad 524→442), but fewer first bursts did not translate to better survival. At 231 grounded 1174→1177 negative spins, broad 240→273. 6040 grounded 231 survival 435, broad 993. No robust recovery. Investigate approach to right support earlier in the cycle, not just the left-foot pivot.

## Reproduction

```bash
.venv/bin/isaaclab train --rl_library rsl_rl --task ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.7B-Support --num_envs 4096 --run_name edges --checkpoint logs/rsl_rl/argo_sim2real_v34g_cushion/2026-12-15_14-44-59_bilateral/model_5920.pt --no-resume_optimizer_state env.commands.base_velocity.random_start=true
run=logs/rsl_rl/argo_sim2real_v37b_support/2026-12-15_21-44-35_edges
models='source 6000 6040 6079'
for s in 3741 3742; do .venv/bin/python scripts/eval_v37b.py "$run" --models $models --seeds $s --detail; done
.venv/bin/python scripts/report_v37b.py "$run" --models $models
.venv/bin/python scripts/eval_v37b.py "$run" --models $models --worlds 1024 --seeds 151 --cases base --detail
.venv/bin/python scripts/report_v37b.py "$run" --models $models --worlds 1024 --seeds 151 --cases base
.venv/bin/python scripts/qualify_v36e.py "$run" --models $models --fixed-clock --output outputs/v37b/qualification --seed 3751
.venv/bin/python scripts/restart_v37b.py "$run"
.venv/bin/python scripts/restart_v37b.py "$run" --broad
.venv/bin/python scripts/review_v37b.py "$run"
```

One seed per process is required: material and mass are sampled at simulator startup, not env reset. First 3742 runs of 6040/6079 used 3741 materials; excluded, recaptured under `outputs/v37b/matched/` with `--output outputs/v37b/matched`, checked by exact static array equality. Report prefers these recaptures when present. 5960 was exploratory on 3741 only. No changes to existing deployment packages.
