# V3.5C.1 and V3.5D — first-swing angular impulse

Diagnostic only. Frozen V3.4G 5920 hardware commands. No training, USD edits, export or robot changes. Run after the V3.5C controls, from the RL root:

```bash
for m in cross shin_z intermediate together; do
  .venv/bin/python scripts/identify_v35c.py "$m" >"outputs/v35c/$m.log" || exit 1
done
.venv/bin/python scripts/report_v35c.py
mkdir -p outputs/v35d
.venv/bin/python scripts/capture_v35d.py >outputs/v35d/capture.log
.venv/bin/python scripts/report_v35d.py >outputs/v35d/report.txt
.venv/bin/python scripts/plot_v35d.py
```

## Isolated inertia changes

V3.5C fixed control (canonical masses, COMs, geometry, armatures, no torso/foot mass randomization). Four additional conditions × 2 seeds × 320 = 2,560 replays. Scale straight CAD central tensors by USD/CAD body mass. Test only off-diagonals, only shank Izz, only intermediate ankle tensors, and all three. Check principal moment triangle inequalities and verify live tensors. `outputs/v35c/isolated.csv`: 351 matched valid worlds through 200 across five conditions. Combined vs control medians: joint RMSE 0.777 vs 0.778°, roll change at 192 +9.164 vs +9.157°, yaw at 200 +2.072 vs +2.008°, left gap at 192 26.224 vs 26.167 mm. No variant matches hardware. No basis for canonical changes to solve this launch.

## Momentum reconstruction

Re-capture 640 fixed controls with MJWarp subtree angular momentum and ground wrenches, 353 valid through 200. World axes aligned to torso heading at 179, positive X forward and Z upward. Compute H about instantaneous whole-body COM using rigid-body spin plus orbital terms. Unknown common translation/velocity cancels. H difference is net external angular impulse if the articulated-body model is accurate; no force-plate data. No internal rotor motion in reconstruction. Capture arrays: q 0:10, dq 10:20, root rotation 20:29, body gyro 29:32, MJWarp H 32:35, ground force 35:38, ground torque around COM 38:41. Max absolute component error against MJWarp <1.39e−6 kg m²/s. Ground torque is not necessarily net torque (simulated equivalent offset and tether wrenches, numerical discretization). No hardware contact label inferred.

Hardware: origin at step 179 estimated poll end (IMU orientation host timestamp plus age), resample 240 Hz. Align native ~50 Hz gyro timestamps, quaternion SLERP, 30 Hz encoder readings at approximate poll midpoints (mean for each coupled ankle pair). Differentiate smoothed interpolated positions, no dropped reads near the identification window. 240 sensitivity draws: ±16 ms joint skew, ±10 ms IMU timing, 9–25 ms Gaussian sigma, per-joint ±1.5° bias, ±1° roll/pitch mounting, three inertia assumptions (USD, combined corrections, equal-total redistributed CAD). These are not independent hardware trials or confidence intervals. Sparse simulation check uses ~50 Hz gyro and staggered 30 Hz quantized joint samples but true attitude; no proprietary fusion or linkage-error model. Its 95th percentile absolute 186–191 impulse error is 5.60 roll and 1.91 yaw mN·m·s.

## Result

25 ms centered endpoint averages, 186→191 (167 ms). Units mN·m·s. Simulation medians across 353; physical estimates from a single trial.

|Axis|Physical estimate|Sensitivity p5–95|Simulation median|Simulation p5–95|Simulated ground median|
|---|---:|---:|---:|---:|---:|
|Roll|−20.35|−35.42…−7.61|+24.55|+11.48…+38.19|+29.69|
|Yaw|+8.73|+7.70…+11.91|−8.66|−13.29…−2.63|−8.64|

Signs persist using 67 ms endpoint averages through 189, 190 or 191. Roll no longer separates at 192 under this wider averaging, so this is not a constant torque bias. Equivalent 186–191 mean net moment hardware minus simulation: −0.269 N·m roll and +0.104 N·m yaw. Do not inject these as constant forces or infer a contact location.

Integrate the exact heading rate decomposition `yaw_dot = H_z/Izz − H_relative,z/Izz + tilt/coupling remainder` over 179–200. Physical estimate +12.78° +11.52° +1.65° = +25.95° (aligned attitude +25.91°). Simulated component medians −4.22°, +9.21°, −2.58°, median total +2.07° (medians not additive). The relative-motion term is similar; net yaw momentum has opposite sign. This is accounting, not a causal partition. A separate kinematic check subtracts frozen CAD horn/rod contributions and adds their moving counterparts, solving each branch closure with minimum-rotation rod spin. Changes 186–191 roll/yaw impulse by −0.052/+0.001 mN·m·s only. Does not identify loaded flex, friction, drive torque coupling or output-link pose errors.

## Decision

Do not promote an inertia variant. Next V3.6 design target: detect unsuccessful transfer from existing roll/yaw gyro and gravity history and condition continuation on recovery, not a blind clock transition. First test offline whether existing channels distinguish bad transfer early without rejecting normal launches. Use physical discrepancy to screen simulation cases, not as a prescribed push. No proof which combination of contact, linkage, external loads or sensing causes the sign change. No hardware trial or PPO authorized here.
