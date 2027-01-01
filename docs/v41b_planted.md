# V4.1B — partial transfer with both feet planted

Simulation-only experiment `ArgoHumanoidRl-Locomotion-Argo-Sim2RealV4.1B-Planted`. Parent: original V4.1 160, SHA256 `aae951ef5a7a480807dedff7518fa1b01c837d7b97ee456d7ff588ea817ca8fe`. Continuation: `logs/rsl_rl/argo_sim2real_v41b_planted/2026-12-18_23-12-18_planted/`, 160 PPO iterations × 4,096 environments, 164.55 seconds, fresh optimizer. Always compare against the original parent file, **not** the continuation's first save named 160.

## Intervention

Same zero-clock 43-channel observation and physical interface as V4.1. Slot 7 is a support request s, not a velocity; positive loads the left leg. Limit magnitude to 0.6, requesting at most 80% left or right. Train with 1.5–3 s smooth ramps, 2–5 s holds, return and neutral. In 40% of nonzero episodes first request ±0.5 for a 2 s ramp and 1 s hold, then transition to the goal. Extend the transition by up to 38 frames for large reversals. The 18 s horizon covers the longest schedule. No forced base rotations, sensor offsets beyond existing DR, new pushes or changes to robot assets. The preloaded pose comes from the policy and contacts, **not** from an imposed angle. It is not an exact recreation of the physical neutral-stance bias.

Remove lift bonus, discourage loss of either contact and horizontal foot-origin motion beyond 3 mm, weight load tracking more at larger commands, increase PPO mirror loss from 0.25 to 1. Signed inference in both directions without switching graphs.

## Screening

Same metrics as [V4.1](v41_transfer.md). Seven levels including zero, 320 worlds at each level including five friction settings. Counts below exclude zero: 1,920 transfer trials per policy. Control = survivor with quiet centered return, stable load tracking within ±10 percentage points for ≥90% of the hold, mean angular speed <0.15 rad/s during hold, and peak planar displacement of either foot origin <15 mm (original) or <10 mm (tight). Error is median absolute error of integrated left share, not median instantaneous error. Continuous summaries among survivors only. Logged randomization arrays matched across checkpoints within each screen, not between seeds.

Nominal seed 4111: 3 s neutral, 2 s rise, 3 s hold, 2 s return, 1 s neutral.

|Model|Survived|Returned|Control 15|Control 10|Median error pp|Median peak mm|
|---|---:|---:|---:|---:|---:|---:|
|Parent 160|1917|1769|1090|847|6.28|8.24|
|200|1909|1792|1328|924|4.47|9.01|
|240|1904|1818|1403|822|4.03|9.88|
|280|1904|1854|1364|739|3.96|10.39|
|319|1902|1864|1335|752|4.22|10.37|

200 leads the tight criterion; 240 leads the original one. For 200 at ±0.4, left and right support medians 71.09% and 67.75%, but tight results 94/320 and 267/320. The 200 median peak of 9.01 mm falls to 3.31 mm median residual displacement at the last frame. Neither quantity measures actual surface slip. Among all 2,240 nominal trials, 200 had 4 failures by ramp start and 7 more by hold end. Parent 160 had only 3, all by ramp start. Do not infer improved safety from the lower load error.

## Preloaded test

Seed 4112: 3 s neutral, 2 s ramp to alternating ±0.5 within every friction/goal group, 1 s plateau, 3.5 s blend to main target, 3 s hold, 2 s return, 1 s neutral. Drift is measured over the entire sequence from before preloading, not reset at the second transition. Roll is sensed just before the second transition. Zero main command excluded from transfer counts.

|Model|Survived|Returned|Control 15|Control 10|Median error pp|Median peak mm|
|---|---:|---:|---:|---:|---:|---:|
|Parent 160|1911|1743|976|477|6.26|10.60|
|200|1901|1778|1118|416|4.63|12.00|
|240|1897|1799|1164|207|4.03|12.52|
|319|1896|1862|1179|129|4.05|12.98|

At 200 the left preload produced median −6.09° sensed roll versus +2.28° for right preload. Among nonzero goals alive through the preload, 758/955 left vs 68/959 right had already reached ≥10 mm drift before the second request. Only 44 left vs 372 right passed tight control. Do not attribute all failures to the subsequent reversal or to roll itself. This asymmetry motivates testing a reflected version of the better right-support branch on matched physics and measuring loaded contact-point speed before changing friction. Keep 200 as the small-command diagnostic candidate, not a deployment selection. No powered test or export.

## Reproduction

```bash
ck=$PWD/logs/rsl_rl/argo_sim2real_v41_transfer/2026-12-18_23-04-05_bilateral/model_160.pt
.venv/bin/isaaclab train --rl_library rsl_rl --task ArgoHumanoidRl-Locomotion-Argo-Sim2RealV4.1B-Planted --num_envs 4096 --run_name planted --checkpoint "$ck" --no-resume_optimizer_state env.commands.base_velocity.random_start=true
run=logs/rsl_rl/argo_sim2real_v41b_planted/2026-12-18_23-12-18_planted
.venv/bin/python scripts/eval_v41.py "$run" --planted --seed 4111 --models 160 200 240 280 319
.venv/bin/python scripts/eval_v41.py "$run" --planted --seed 4112 --preload --models 160 200 240 319
.venv/bin/python scripts/report_v41b.py outputs/v41b/$(basename "$run")/41*/*/
MPLBACKEND=Agg .venv/bin/python scripts/plot_v41b.py outputs/v41b/$(basename "$run")/4111/nominal 160 200 240 319
```
