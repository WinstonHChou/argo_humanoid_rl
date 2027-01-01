# V4.0A — lateral step-together pilot (simulation only)

The old coursework SideWalk actuator and observation contract is **not** used. Neither the V3.7E forward runner nor the Adaptive timer can run these policies. Preserve 6199 and all released packages. No powered test, export or asset change.

## Method

Both tasks use the V3.7B hardware physics: nominal actuator limits, timed 30 Hz bus over 240 Hz physics, parallel ankle projection, delayed sensing, asymmetric equivalent load, communication and contact randomization. No pushes, recorded forward fall implants or teacher. Initialize from the V3.7E 6199 crouch and gait weights. Because `vy` was constant during forward training, zero only its first-layer column and initialize its normalization scale to .05 in the actor and critic. Reduce running statistics count, reset exploration to .09, start at iteration 0 without optimizer state. The original checkpoint is read-only.

`Side` trains signed lateral commands in the launch heading (+Y left, −Y right) with vx=wz=0. Training holds 30 decisions, samples .04–.075 m/s magnitude, six preparation actions then 2–4 cycles of 30 decisions, ramping over 30 decisions at each end. Rest or zero command means inactive clock. For nonzero vy, increment age from −1 before inference. Use `startup_channels(age,15 if vy<0 else 0,6)` so the outward leg leads. Stop after a complete pair. 13% standing. Updated objectives track signed displacement of the mean of both feet and suppress sagittal drift, enforce supported lift and landing, outward width expansion then return, avoid crossing, and settle with bilateral support. Keep heading, impact, actuator, pitch and support costs. The scheduled displacement target for each foot at plateau is one second of lateral travel, not half a second.

`Lead` fine-tunes Side 180 on left-leading motion only with a stronger heading and twist cost and a supported mid-swing height deficit. Right evaluation reflects the entire 43-D actor input (including phase, gyro and action history) and reflects all 10 raw actions back **before** the physical actuator path. Use a single direction for an episode, including standing and stopping. Never swap hardware addresses or reflect measured joint arrays in the simulator itself. No in-motion reversal or switching the reflection at zero speed has been tested. The RSL mirror loss alone did not enforce directional equivalence.

## Evaluation

Unmodified V3.4B timed-bus physics, from neutral pose. 160 trials per profile (five frictions ×32), six seconds standing then 126 lateral decisions (including six preparation decisions), then 114 decisions at zero. Compare zero and ±.04, ±.06, ±.075 m/s. No reward or training command at inference. A .06 command integrates to .194 m including ramps. Positive displacement/speed reported by the CSV means requested direction, measured from the foot midpoint in the launch frame. No credit for displacement after the stop command. Continuous metrics are survivor medians except p95 peak absolute heading change. Quiet requires surviving, final second peak tilt <6°, mean planar speed <.05 m/s, angular speed <.15 rad/s and bilateral loads >1 N for ≥90%. Width is the difference in foot-link Y coordinates, not a direct toe collision measurement.

Strict scheduled landing: two consecutive samples at least 15 mm high with swing <1 N and stance >5 N, contact >1 N after >25 mm signed displacement in that half-cycle. Each pair requires both feet. Counts use all starts. Two middle cycles give 320 opportunities per direction. Separately report a lower 10 mm clearance and >10 mm displacement test (`compact_*`); never use this for strict pass/fail. `controlled` requires both strict middle pairs, quiet stop, ≥75% nominal distance, <50 mm fore/aft drift, peak yaw <10° and no reversed foot order. A surviving trial or a sliding foot is not proof of stepping.

## Findings

Side 240 iterations, 235.22 s. Native right motion failed: at −.06 m/s checkpoint 180 moved a median 2 mm in the wrong direction vs 161 mm correctly to the left at +.06. In the reflection control (same startup draws) the rightward median became 167 mm in the correct direction. Lead refinement from 180 took 160 iterations, 150.05 s. Select Lead 339 for simulation study only. The reflected controller requires direction selection before standing and holding it fixed through stop; the network alone is not a signed controller.

`outputs/v40a/pooled.txt` pools trials from 4001 and 4011 for 339 (160 per profile per seed). At ±.04, left/right survival and quiet stop 319/320 each, 314/318 trials with both feet advancing >50 mm and surviving, no observed reversed lateral order. Median displacement 165/165 mm vs 129 requested, steady speed .046/.045 m/s, median absolute sagittal drift 28/21 mm. Middle lead/trail lift peaks 26.5/20.2 and 27.1/19.5 mm. Strict middle pairs 490/640 and 496/640, first pairs only 58/320 and 71/320. First lead cleared 15 mm twice consecutively in 320/320 each direction but its median signed advance over that first window was just 13.8/12.7 mm; the fixed 25 mm test is especially demanding during the ramp. Report this separately from clearance. Only 19/320 and 14/320 met the full controlled criterion. Peak yaw p95 20.3/20.8°. Median signed heading at movement end +9.2/−10.6° became −7.6/+6.9° by the end of settling. The yaw reversal warrants investigation despite low final angular velocity. Higher commands did not translate to more travel: at ±.06, 139/140 mm vs 194 requested; ±.075, 135/139 mm vs 243 requested. No physical or comparative sim-to-real success claim.

## Reproduction

From repository root with `.venv/bin` on PATH. `init_v40a.py` exclusively creates the derived init file; skip if already present.

```bash
python scripts/init_v40a.py
prefix=ArgoHumanoidRl-Locomotion-Argo-Sim2RealV4.0A
isaaclab train --rl_library rsl_rl --task $prefix-Side --num_envs 4096 --run_name sidestep --checkpoint outputs/v40a/init/model_0.pt --no-resume_optimizer_state env.commands.base_velocity.random_start=true
side=logs/rsl_rl/argo_sim2real_v40a_side/2026-12-16_23-36-04_sidestep
python scripts/eval_v40a.py "$side" --models 60 120 180 239
python scripts/eval_v40a.py "$side" --reflect --models 180 239
isaaclab train --rl_library rsl_rl --task $prefix-Lead --num_envs 4096 --run_name reflected --checkpoint "$side/model_180.pt" --no-resume_optimizer_state env.commands.base_velocity.random_start=true
lead=logs/rsl_rl/argo_sim2real_v40a_lead/2026-12-16_23-41-52_reflected
python scripts/eval_v40a.py "$lead" --reflect --models 200 240 280 320 339
python scripts/eval_v40a.py "$lead" --reflect --models 339 --seed 4011
python scripts/report_v40a.py outputs/v40a/reflect/$(basename "$lead")/4001
python scripts/plot_v40a.py outputs/v40a/reflect/$(basename "$lead")/4011/339.npz --speed .04
```

`outputs/v40a/{eval,reflect}/<run>/<seed>` stores frames, draws, CSV and optional plots. Run `python scripts/plot_v40a.py PATH_TO_NPZ` to plot the trial nearest median signed displacement at ±.06 m/s. Slight run-to-run variation is expected even with matched settings. This is screening, not physical qualification.
