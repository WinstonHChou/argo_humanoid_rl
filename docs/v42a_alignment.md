# V4.2A — posture-preserving support experiment

Simulation only. Anchor and initialize from **V4.1B 200** (`4078316b51c34f1617deb9b60568244490aa179b0683c22ffc0e5c09918bba64`). No V4.1D checkpoint, new hardware offsets, pushes, or changes to the robot. Run `2026-12-19_15-16-58_geometry`, 160 iterations × 4,096 environments, 173.28 s, fresh optimizer, LR 0.000035. The continuation's first save numbered 200 is not the reference file.

`AlignedCommand` records the torso-frame ankle separation vector and initial posture through age 25. Penalize changes in fore-aft stagger, lateral separation and differential hip pitch with smooth robust costs. Increase return penalties and compare all joints near zero command. Keep planted load tracking, bilateral contact and horizontal displacement penalties from B. Reuse the canonical right support schedule (emphasize −0.2) but not D's scrub penalty. `ReferencePPO` replaces the symmetry loss callback with an action-mean anchor to the frozen B200 network including its normalizer: coefficient 160 at rest, 32 at |s|≥0.2. The logged symmetry loss is this anchor, not an additional mirror objective. No data augmentation. Evaluate both signs via fixed reflection for left as before.

## Metrics and selection

Each checkpoint faces 320 per profile: two neutral, ±0.2 and ±0.4. See [V4.1D](v41d_stationary.md) for strict control and direct 240 Hz contacts. In addition, `_posture.npy` contains true torso-frame inter-ankle X,Y, true hip pitch split, torso yaw and 10 relative encoder positions before each decision, starting one second before ramp onset. Changes use the mean of that second. `dx`/width are maximum absolute changes; `split` is the absolute change in mean measured L−R hip pitch during hold; final means use last second. Continuous statistics among survivors. Screen 4211: 3 s neutral, 2 s ramp, 3 s hold, 2 s return, 1 s neutral. Seed 4212: 6 s initial and 5 s final neutral like physical trial. Compare within seed. Targets are simulated support fractions, not measured physical loads.

|4211|60/40 strict /640|70/30 strict /640|60/40 median peak stagger mm|Peak torso yaw °|Peak foot drift mm|
|---|---:|---:|---:|---:|---:|
|B200|579|510|28.02|6.64|5.46|
|A240|517|178|39.51|9.49|7.53|
|A280|503|41|32.21|7.68|7.33|
|A320|533|100|22.98|5.21|6.77|
|A359|524|114|22.56|5.12|7.40|

Retain 359 as a geometry diagnostic, not a replacement. In extended nominal 60/40 B200→359: strict 574→544, centered return 635→611, peak stagger 26.60→22.32 mm, hip pitch split 6.49→5.00°, torso yaw 6.41→5.18°, peak drift 5.12→6.69 mm, ankle roll effort 0.31→0.43 N·m, final absolute yaw 0.23→0.34°. Of surviving transfers, 4→26 missed the 40–60% return load window. 70/30 strict 534→160. No promotion or export.

## Hip-pitch hysteresis sensitivity

Approximation: for each hip pitch write only, clamp the last effective command to the new target ±radius, keeping the other eight commands intact. No alteration of clipped action history. Test radii, not measured gear clearances. Replaying post-mount B200 physical targets from frame 60 in physics, 1,489 common survivors of 1,600 per case, frame windows 120–179, 240–329, 480–539 as in [physical analysis](v41b_physical.md). No external load or contact data from hardware. Median final signed L−R hip pitch split and yaw: 0° play +0.78°/−1.67°, 0.6° +0.82°/−1.76°, 1° +1.81°/−3.42°, physical +2.14°/−6.26°. Jointly within 0.5° split and 2° yaw in both hold and final windows: 0, 0, 70. At 1° hold yaw worsens (−7.40→−6.84° vs −9.39°), and the simple play-filtered standing target change is −0.19° vs measured −0.65°. This is a sensitivity test using one history, not a calibrated model or a reason to apply offsets.

## Closed-loop sensitivity (4212)

Logged static draws identical across nominal and 1° runs. With play, the native right60 B200 final two-second signed stagger / encoder hip split / torso yaw changes are −14.89 mm / +2.40° / −3.79° vs nominal −0.18 mm / +0.01° / +0.06°. Physical estimates −15.32 mm / +2.14° / −6.26° (two-second rather than one-second pre-window). A359 with play gives −8.15 mm / +1.29° / −1.84°; no physical test. B200 hold yaw with play is −5.15° vs nominal −6.32° and physical −9.39°, so this is a partial analogue, not a fit to both phases. Pooled 60/40 strict B200 490/640 vs A359 464/640. Pooled 70/30 survival 639/640 vs 594/640; stay at the smaller command. Retain B200. Investigate recovery without sacrificing balance rather than increasing amplitude.

## Reproduction

```bash
ck=$PWD/logs/rsl_rl/argo_sim2real_v41b_planted/2026-12-18_23-12-18_planted/model_200.pt
.venv/bin/isaaclab train --rl_library rsl_rl --task ArgoHumanoidRl-Locomotion-Argo-Sim2RealV4.2A-Aligned --num_envs 4096 --run_name geometry --checkpoint "$ck" --no-resume_optimizer_state env.commands.base_velocity.random_start=true
run=logs/rsl_rl/argo_sim2real_v42a_aligned/2026-12-19_15-16-58_geometry
root=outputs/v42a/$(basename "$run")
.venv/bin/python scripts/eval_v41d.py "$run" --aligned --seed 4211 --models 200 240 280 320 359
.venv/bin/python scripts/report_v42a.py "$root/4211/nominal" 200 240 280 320 359
for r in 0 1; do .venv/bin/python scripts/eval_v41d.py "$run" --aligned --long --seed 4212 --play-deg "$r" --models 200 359; done
for dir in "$root"/4212/nominal_long*; do .venv/bin/python scripts/report_v42a.py "$dir" 200 359; MPLBACKEND=Agg .venv/bin/python scripts/plot_v42a.py "$dir" 200 359; done
.venv/bin/python scripts/identify_v41b.py --play
.venv/bin/python scripts/replay_v42a.py
```
