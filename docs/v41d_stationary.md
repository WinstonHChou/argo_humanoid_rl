# V4.1D — stationary support, one training pass

**Not promoted.** Retain V4.1B checkpoint 200 with the right-support branch fixed at trial start as the diagnostic baseline, not the similarly numbered first D save. No graph export or robot changes. Parent SHA256 `4078316b51c34f1617deb9b60568244490aa179b0683c22ffc0e5c09918bba64`.

## Design

Task `ArgoHumanoidRl-Locomotion-Argo-Sim2RealV4.1D-Stationary`. Run `2026-12-18_23-27-00_anchored`, 4,096 environments, 160 iterations from B200 with fresh optimizer, LR 0.00007, no mirror loss, 166.43 s. This is a single continuation, not a teacher loss. Only negative support commands in training (right support): 35% at −0.2, 35% at −0.4, otherwise uniformly −0.4…−0.1 among active trials. Retain 8% neutral and optional same-side −0.3 preload, 2–3 s smooth transitions, 2–5 s holds and neutral return. No walking, lifting objective, pushes or change to actuator physics. Keep the 43 inputs and no clock; channel 7 is a support request, not a speed.

`v41d_cfg.py` adds a privileged per-foot cost sampled at decision rate: wrapped heading relative to each foot at age 25, rotational velocity, load-weighted tangential contact-point speed and lateral edge loading. V4.1B load, bilateral contact, foot displacement and body motion terms remain. Training penalties are not measurements of physical sliding. The comparison changes multiple training choices, so does not establish which caused a regression.

## Independent evaluation

Both parent and children use the same canonical branch. Native for right support; mirror the entire physical input and raw action for left support, before downstream clipping/projection. Lock the transform through neutral and return. Two separate stand controls, two transfer magnitudes and two signs, 320 trials each at five friction levels. Logged static draws matched exactly within each seed. Reuse [V4.1C](v41c_contact.md) substep contact mechanics. `scripts/eval_v41d.py` records post-step observations/loads and 240 Hz contact data from ramp onset; cumulative failure includes earlier neutral. The 30 Hz frame layout is V4.1 with 3:5 reserved zeros, no clearance test. The comparison uses direct substep force rather than the one-tick delayed sensor. `scripts/report_v41d.py` uses hold indices 60:150, independent of the final neutral duration.

Strict = survive, keep either foot's peak planar displacement below 10 mm, maintain load within 10 percentage points of target for ≥90% of hold decisions with combined force >8 N, mean angular speed <0.15 rad/s during hold, and return for final second with both feet loaded >1 N for ≥90% of frames, integrated left share 40–60%, peak tilt <6° and mean angular speed <0.15 rad/s. Measures of motion are medians among survivors. Separate goals: ≥95% strict at 60/40, ≥90% at 70/30, median peak foot yaw <3°, peak foot displacement <5 mm and no increase in demand.

### Seed 4131 nominal

Three seconds neutral, two ramp up, three hold, two ramp back, one neutral. Each transfer column out of 640; return and medians pooled across 1,280 transfers, excluding both stand controls.

|Model|Strict 60/40|Strict 70/30|Quiet return|Peak yaw °|Peak drift mm|Peak hip-roll effort N·m|
|---|---:|---:|---:|---:|---:|---:|
|B200|571|512|1261|7.10|6.47|0.49|
|D240|461|52|1258|10.92|10.36|0.67|
|D280|218|2|1199|10.96|13.08|0.89|
|D320|132|7|1193|9.49|14.30|1.04|
|D359|138|12|1134|8.47|13.85|0.99|

At 60/40, D240 improved median load error from 3.96 to 3.51 pp, but more trials displaced a foot by ≥10 mm. At 70/30 D359 achieved 69.94% median requested-side share yet only 12/640 strict passes. Its median residual displacement was 8.78 mm vs B200's 2.55 mm. Median does not imply individual load accuracy. No D checkpoint met the decision criteria.

### Seed 4132 extended, weak hip rolls

Six-second initial neutral, 2 s smooth ramp, 3 s hold, 2 s return and 5 s neutral. Established weak-hip gain draws and 2.8 N·m limit. Other task properties unchanged. This differs from 4131 in seed, duration and actuator settings; compare policies within each screen, not stress effects between screens. Each row is 640 trials.

|Model / target|Survival|Quiet return|Strict|Median loaded side|Peak drift mm|Peak yaw °|
|---|---:|---:|---:|---:|---:|---:|
|B200 60/40|639|638|583|60.33%|5.16|6.53|
|D240 60/40|637|628|494|59.66%|8.32|10.90|
|B200 70/30|638|631|517|66.93%|7.26|9.37|
|D240 70/30|635|624|59|64.78%|11.61|11.33|

B200's three transfer failures were already flagged by the first ramp decision. B200 native right support s=−0.2: 320 alive, 319 quiet, 302 strict. Median right share 59.92%, peak yaw 6.58°, peak displacement 5.06 mm, residual 1.36 mm. Both controllers survived all 640 extended neutral-only controls. No export in this stage. If independently authorized for offline evaluation, prefer B200 right support only at −0.2. Not autonomous qualification: simulated load is unmeasured on hardware, initial stance coverage remains incomplete, and yaw exceeds target. No 70/30, side switching or single support recommended.

## Reproduction

```bash
ck=$PWD/logs/rsl_rl/argo_sim2real_v41b_planted/2026-12-18_23-12-18_planted/model_200.pt
.venv/bin/isaaclab train --rl_library rsl_rl --task ArgoHumanoidRl-Locomotion-Argo-Sim2RealV4.1D-Stationary --num_envs 4096 --run_name anchored --checkpoint "$ck" --no-resume_optimizer_state env.commands.base_velocity.random_start=true
run=logs/rsl_rl/argo_sim2real_v41d_stationary/2026-12-18_23-27-00_anchored
root=outputs/v41d/$(basename "$run")
.venv/bin/python scripts/eval_v41d.py "$run" --seed 4131 --models 200 240 280 320 359
.venv/bin/python scripts/eval_v41d.py "$run" --seed 4132 --weak --long --models 200 240
.venv/bin/python scripts/report_v41d.py "$root/4131/nominal" 200 240 280 320 359
.venv/bin/python scripts/report_v41d.py "$root/4132/weak" 200 240
MPLBACKEND=Agg .venv/bin/python scripts/plot_v41d.py "$root/4131/nominal"
```
