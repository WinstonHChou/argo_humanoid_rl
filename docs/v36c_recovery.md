# V3.6C — continuous redirection pilot, not for deployment

**Decision:** retain V3.4G 5920 as the reference. No candidate passed. No canonical asset, export, or physical runner changes. This was a launch feasibility pilot, not full standing, endurance or actuator qualification.

## Continuous challenge discovery

Frozen 5920, nominal left-first .18, seeds 3651/3652, 1600 worlds each across five friction values. Nine conditions, 28,800 launches. Start from normal reset, hold 180 decisions, change only preparation, no mid-step state writes or external pushes. `scripts/launch_v36c.py` controls: original, attenuate lateral/whole/hip-roll/ankle-roll action excursions from last standing target, abbreviate preparation, extrapolate lateral excursions in reverse (diagnostic only). These controls produced no V3.6B matches. Additionally prepare the opposite leg for 1–6 frames (`partial` includes zero), or all six (`switch`), then request the normal left swing. This is an intentional task change, **not** a theory that the hardware clock was wrong.

`switch`: 157/3,200 matched physical-like roll/yaw at 192, heading at 200 and <8 mm peak left sole height through 199. `partial`: 29/3,200. `scripts/check_v36c.py` estimates impulse using 30 Hz observation velocities, calibrated USD, simulated true yaw and observed gravity, three-decision endpoint means. 122/157 full-switch matches also had negative roll and positive yaw impulse from 186 to 191. Median lateral torso velocity +.206 m/s at 186 vs −.157 nominal. Important mismatch: median joint displacement RMSE 2.53° for these matches; none below 1.5°. A related state distribution, not a physical reconstruction or calibrated fault model.

## Pilot

`ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.6C-Recovery`, initialized from `logs/rsl_rl/argo_sim2real_v34g_cushion/2026-12-15_14-44-59_bilateral/model_5920.pt`. 43/46 channels, nominal six-frame clock, random first side. When training with randomized side, redirect on 20% of noncancelled commands (12% at swing boundary, 4% each after four or five decisions); standing remains inactive. Phase offset changes once. Retain G bilateral reward overrides, add heading and excessive yaw-rate cost for redirected launches only. No reset, new actor input, detector rule or scripted cancellation. 160 iterations, 4096 worlds, fixed LR .000025, fresh optimizer, 200.11 s. Output `logs/rsl_rl/argo_sim2real_v36c_recovery/2026-12-15_20-12-30_redirect`. Its model_5920 is not the source checkpoint; use the bilateral run or frozen G JIT as control.

## Evaluation

`outputs/v36c/pilot/2026-12-15_20-12-30_redirect/summary_3671_3672.csv`. Source and four checkpoints 5960/6000/6040/6079, 32,000 trials overall. Matched static draws by profile, 360 decisions ending three seconds after zero command. Modes: normal; full switch; handoff (source does hold + opposite prep, evaluated actor takes over at 186); early (redirect after four); short (only final preparation action); separate 186 broad-velocity reconstruction as in V3.6B (no joint history beyond the logged state and command queue, displacements referenced to restart). Five friction groups balanced per profile. Quiet follows V3.6B. Controlled = quiet + mean forward foot advance >150 mm at 269 + peak absolute launch and final yaw both <10°. This does not imply valid landing. Yaw is pre-action, peak through 215 among valid through 200; target p95 is trial peak requested-applied target change after limiting in the launch window, among the same valid set. Landing uses the original two consecutive supported ≥15 mm samples then contact >1 N and >25 mm advance in the scheduled window.

|Profile|Survival 5920 → 6079|Controlled|First pair|Peak yaw p95|
|---|---:|---:|---:|---:|
|Normal /640|640 → 640|610 → 604|621 → 613|2.82 → 3.00°|
|Switch /640|460 → 627|109 → 391|0 → 0|28.82 → 17.08°|
|Handoff /640|470 → 612|108 → 331|0 → 0|27.10 → 18.81°|
|Short /640|629 → 634|578 → 586|516 → 482|4.67 → 3.96°|
|Reconstructed /3200|2536 → 2542|1088 → 1179|922 → 849|34.77 → 38.96°|

All candidates missed every scheduled first landing on full switch, handoff and early redirect. The apparent benefit is later recovery, not fixing transfer. In 61 reconstructed starts retrospectively selected by source likeness, 35 → 33 survived, zero controlled for every candidate. Subset selection is descriptive only. Do not optimize for synthetic redirection alone. Next investigate a preparation controller trained to re-establish support before committing, with a bounded restart/cancellation objective, keeping nominal pair and reconstructed tail metrics as independent gates.

## Reproduce

```bash
for s in 3651 3652; do
  .venv/bin/python scripts/launch_v36c.py --seed $s --modes normal lateral whole hip ankle short reverse switch partial
done
.venv/bin/python scripts/check_v36c.py
.venv/bin/isaaclab train --rl_library rsl_rl --task ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.6C-Recovery --num_envs 4096 --run_name redirect --checkpoint logs/rsl_rl/argo_sim2real_v34g_cushion/2026-12-15_14-44-59_bilateral/model_5920.pt --no-resume_optimizer_state env.commands.base_velocity.random_start=true
run=logs/rsl_rl/argo_sim2real_v36c_recovery/2026-12-15_20-12-30_redirect
for s in 3671 3672; do
  .venv/bin/python scripts/eval_v36c.py "$run" --models source 5960 6000 6040 6079 --seed $s
done
.venv/bin/python scripts/report_v36c.py "${run##*/}" --seeds 3671 3672
```
