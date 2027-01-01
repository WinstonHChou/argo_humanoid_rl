# V3.6D — bounded preparation pilot (simulation only)

No promotion. V3.4G 5920 remains the original reference, not a recommendation to retry hardware. 43/46 network channels remain, but timing is a different contract. No hardware code, USD or export changes.

## Algorithm

Fit the mean and inverse covariance of three gyro features on successful first pairs in V3.6C nominal 3651. At decision 186 before inference, summarize roll rate at 182–183 and 185–186 and yaw rate at 183–186, all means, reflected for right-first. Compute Mahalanobis distance D. Extend by `clip(round(2*(D-4)),0,9)` decisions (heuristic scale, not learned readiness probability). Hold startup age 5 while extending; retain the command ramp, applied action history and previous observations. Then start the normal 30-decision cycle. Zero command clears timing. No detector cancellation, external perturbation or mid-swing reset. This is a single pre-swing decision, **not** repeated readiness checking or learned abort. A longer delay can be counterproductive. Training uses mounted, bus-timed gyro with an independent .005 rad/s noise draw; evaluation uses the actual policy gyro. No extra actor features. Timer statistics are from left-first only; independent right-first qualification remains outstanding.

The physical recording requests 9 additional frames (300 ms); 101 earlier IMU lookup offsets spanning 0–20 ms request 7/8/9 in 30/35/36 cases. In existing V3.6A held-out successful first steps, 9/3160 nominal and 9/3139 combined are delayed; adding correlated stand movement snippets gives ~0.51% and ~0.46% delayed on synthetic combinations. Not a real false-positive estimate.

## Training and comparison

From bilateral G 5920, V3.6C redirection and rewards + adaptive training clock, 4096 envs, 120 iterations .000025, fresh optimizer, 166.76 s. Use only `2026-12-15_20-43-59_timely` (earlier setup attempts excluded; explicit bus sampling before clock computation). `source` = frozen 5920 original; `timer` = same weights adaptive; `nine` = same weights with 9 extra frames always; numbered = adaptive PPO; `fixed6039` = trained actor without extension. 44,800 rollouts seeds 3681/3682 + 4800 grounded seed 3683. Matched static draws per group, grounded velocity tolerance 2e-7 m/s. As elsewhere, dynamics not bit-identical.

Scores count two consecutive supported ≥15 mm samples then >1 N touchdown and >25 mm advance in each scheduled 15-frame window. Subtract pre-commit travel, and independently report the **original** schedule. Controlled = quiet after scheduled stop, mean foot travel >150 mm at 269, peak heading <10° through 224 and final <10°. Controlled pair requires both. Peak yaw and target change percentiles conditional on validity through 224. Different horizons and advance baseline from C; do not compare directly. For implanted starts travel begins at 186. Handoff uses source through 185. Short suppresses the first five prep decisions. Similar subset selected retrospectively on source outcomes.

|Group|Controlled pair, source → timer → 6039|Survival, source → timer → 6039|
|---|---:|---:|
|Normal /640|598 → 596 → 593|637 → 636 → 638|
|Switched /640|0 → 327 → 420|468 → 625 → 629|
|Handoff /640|0 → 336 → 375|457 → 629 → 635|
|Short /640|519 → 515 → 386|638 → 637 → 637|
|Broad reconstruction /3200|416 → 1599 → 1420|2537 → 2720 → 2728|
|Source-like subset /57|0 → 22 → 19|29 → 43 → 43|
|Grounded /1600|530 → 887 → 740|1444 → 1452 → 1455|

Every recorded restart shares one prehistory, so `timer` always applies nine extra frames. The fixed-nine result (1598/3200 controlled pairs) confirms extra preparation, not evidence of individualized timing. Zero pairs on the original schedule for these extended starts. Normal fixed-nine controlled pairs fell to 525/640. Removing the extension from 6039 gives zero switched pairs and 423/3200 controlled broad pairs. PPO helps switched starts but regresses short starts and reconstructed control vs timer alone. Broad timer yaw p95 still 27.2°. A successful delayed pair does not guarantee successful stopping. The physical late pitch event has not been explained. Not an endurance, right-first, hardware or standing qualification.

## Reproduction

```bash
.venv/bin/python scripts/fit_v36d.py
.venv/bin/python scripts/check_v36d.py
.venv/bin/isaaclab train --rl_library rsl_rl --task ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.6D-Adaptive --num_envs 4096 --run_name timely --checkpoint logs/rsl_rl/argo_sim2real_v34g_cushion/2026-12-15_14-44-59_bilateral/model_5920.pt --no-resume_optimizer_state env.commands.base_velocity.random_start=true
run=logs/rsl_rl/argo_sim2real_v36d_adaptive/2026-12-15_20-43-59_timely
models='source timer nine 5960 6000 6039 fixed6039'
for s in 3681 3682; do .venv/bin/python scripts/eval_v36d.py "$run" --models $models --seed $s; done
.venv/bin/python scripts/report_v36d.py "${run##*/}" --models $models --seeds 3681 3682
.venv/bin/python scripts/eval_v36d.py "$run" --models source timer 6039 --starts 186 --grounded --seed 3683
.venv/bin/python scripts/report_v36d.py "${run##*/}_grounded" --models source timer 6039 --starts 186 --seeds 3683
```

Outputs: `outputs/v36d/{fit.txt,sensitivity.txt,timely.log,results.txt,screen/*/scores_*.csv}`. Exact seeds can vary with simulated resets. Next isolate post-pair instability and determine whether observed response during extension predicts when to commit rather than automatically proceeding at the bound.
