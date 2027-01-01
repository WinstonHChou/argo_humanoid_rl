# V4.2C — neutral posture and planted right60

Selected **418** for experimental review, not physical qualification. SHA-256 `19ca2f1e0c877322355ca2d81c62e865b38be513417344910c29c9e2d48096dc`. Initialize from V4.2B 319 and use its frozen normalized network as the teacher. The base reference class keeps B200 defaults for older tasks. Same action timing, reversal uncertainty, 43 actor inputs, no clocks or pushes, native stand and right60 only. Add an absolute posture cost beyond small allowances for differential hip pitch and knee, summed hip roll and torso-frame ankle X stagger. Reduce it under load and keep previous recovery, heading and load rewards. No hard angle corrections. 100 iterations, 4,096 environments, LR 0.000018, fresh optimizer, 114.16 seconds.

## Matched evaluation

`outputs/v42c/{screen,weak}.txt`: 4231 nominal, 4232 weak hip roll, 320 trials per profile and play radius (0/0.6/1°), 15,360 total including controls. Same logged draws across models within each seed. See [V4.2B](v42b_reversal.md) for scoring. Strict requires survival, quiet centered return, stable load and <10 mm drift. Aligned adds tilt <6°, peak yaw <5°, final yaw <2°, final stagger change <5 mm, pitch difference change <0.75° and no limiting. These are changes from the pre-ramp stance, not absolute symmetry. Medians among survivors; counts include failures.

|Right60 / 1,920|Live|Quiet|Strict|Aligned|Peak yaw median|
|---|---:|---:|---:|---:|---:|
|B319|1915|1867|1645|389|4.94°|
|C360|1915|1884|1693|1173|3.56°|
|C400|1917|1887|1769|1404|2.97°|
|C418|1917|1887|1788|1465|2.64°|

No-play strict 617→616/640 but aligned 73→615. High-play strict 464→570, aligned 84→349, final stagger 8.56→4.06 mm, residual yaw 2.09→0.88°, final hip split change 1.20→0.53°. No limiting in scored windows. Neutral-only B319/C418 survival 1917/1917 of 1920, quiet 1901/1899. Nominal stand median final absolute hip/knee asymmetry 0.93/1.25→0.72/0.84°. Weak stand 0.96/1.21→0.75/0.91°. Physical B319 drift is much larger than typical simulations. Pooled transfer quiet (98.3%) and strict (93.1%) miss 99% and 95% targets.

## Hardware trace probe

B319 replay checks both the original observations and a second stream that recomputes action history. C418 sees the same recorded B319 sensors, not a closed physical trajectory. In final stand frames 480–539, commanded R−L hip/knee and R+L roll in degrees: logged +4.06/−7.08/+6.73; C418 using logged history +3.59/−7.13/+6.79; C418 using its own history +3.15/−6.61/+6.37. Hold R−L hip pitch −4.52→−3.09 or −1.85 respectively. No evidence yet of eliminating physical knee bias. Retain the stand-first review and independent watchdog. Do not increase load or add clearance based on these results.

```bash
ck=$PWD/logs/rsl_rl/argo_sim2real_v42b_reversal/2026-12-19_15-35-09_return60/model_319.pt
.venv/bin/isaaclab train --rl_library rsl_rl --task ArgoHumanoidRl-Locomotion-Argo-Sim2RealV4.2C-Neutral --num_envs 4096 --run_name posture --checkpoint "$ck" --no-resume_optimizer_state env.commands.base_velocity.random_start=true
run=logs/rsl_rl/argo_sim2real_v42c_neutral/2026-12-19_16-11-33_posture
root=outputs/v42c/$(basename "$run")
.venv/bin/python scripts/eval_v41d.py "$run" --long --neutral --seed 4231 --models 319 360 400 418
.venv/bin/python scripts/eval_v41d.py "$run" --long --neutral --weak --seed 4232 --models 319 360 400 418
for d in "$root/4231/nominal_long" "$root/4232/weak_long"; do
  .venv/bin/python scripts/report_v42c.py "$d" 319 360 400 418
  MPLBACKEND=Agg .venv/bin/python scripts/plot_v42c.py "$d"
done
```
