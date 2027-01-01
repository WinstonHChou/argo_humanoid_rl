# V3.7A — second-cycle spin identification

Frozen V3.4G 5920, original 6-frame left-first clock (both walks actually used this schedule), .18 m/s. Diagnostic only. No training, export, robot or asset changes. `outputs/v37a/{spin.png,report.txt}`.

## Comparison

Signed unwrapped torso yaw change at pre-action 224→245. 419 archived −53.72°, recapture −62.20°, without modeled cord −58.93°, repeated original settings −12.61°. Repeated static settings do not guarantee the same numerical contact trajectory. No causal inference from a single ablation. Archived world remained upright to 258, not a stop test.

|Window|Physical G|Physical adaptive (delay 0)|419 recapture|
|---|---:|---:|---:|
|224→230|−13.83°|−23.27°|−1.99°|
|235→245|−22.32°|−46.07°|−43.18°|
|224→245|−38.16°|−70.64°|−62.20°|

This is a **partial** analogue. During 224→230 the simulated right foot rotated only −1.43° with mean load 18.85 N. During [232,237) the left foot loaded >5 N at every substep, yawed −33.65°, with mean load 17.84 N. Normal-force-weighted local contact center (+66.23,−25.95) mm is at the front inside edge of the flat sole, not the extreme end of the raised toe. Tangential speed is force-weighted rigid-body point velocity at contact, not integrated displacement. The negative left ground yaw impulse about the whole-body CoM (−23.55 mN·m·s) already includes **positive** direct torsional friction (+4.49); the force lever arm dominated. Right impulse +0.99, measured simulator ΔH_z −23.64; balance not exact because ground excludes other loads and discretization. Correlation of differentiated H_z with total ground yaw moment over the detailed window .9991.

Compared with valid-world medians, leftward whole-body CoM velocity at 232 was 29 vs 138 mm/s, left contact speed 35.8 vs 6.5 mm/s, peak absolute left ankle motor torque 1.43 vs .80 N·m and target error 5.34 vs 2.50°. Error uses delayed, bias-adjusted drive target vs post-substep joint position. Left observed knee at 245 was 38.4 vs 12.7°. The repeat had similar ankle demands yet much less spin. Not evidence of servo failure.

Both hardware traces place the lowest CAD point near (+66.6,−26) mm at 236. Left foot world roll/pitch +19.0/+8.0° and +21.9/+10.3°. At 236, 2048/2048 sensitivity samples per trace stayed above X=60 and below Y=−21 mm with ±1.5° joint bias, ±1° mount and independent ±0.5-decision interpolation. This does not measure ground contact, pressure, flexure or slip. Timing 236 is prior to the later unloading and pitch surge. See `scripts/review_adaptive5920.py` for physical yaw decomposition.

## Independent screen

3×1024 reproductions, 4×3×4096 discovery and 2×4×4096 follow-up = **84,992** total. Six nominal seeds excluding 151: 21/24,559 valid through 245 turned below −20° over 224→245; 11 below −35°, zero above +20°, 16/21 survived through 258. No nominal 224→230 decrease exceeded 5.55°. Of those 21, 17 had simulated equivalent gravity offset Y below −10 mm (4,151/24,559 overall). Offset is a load proxy, not measured CoM. No basis for changing mass calibration. Follow-up identical initial random draws verified: nominal 5/8185, zero Y offset 0/8188, tail Y −15…−10 mm 9/8181. Small counts and common seeds; these are diagnostics, not physical probabilities.

In five nominal detailed spins vs 7895 valid |yaw change|<5° controls, median [232,237) loaded left yaw −10.33 vs −.83°, contact speed 83.6 vs 6.44 mm/s, ankle error 5.68 vs 2.50°. Only 2/5 had ≥25 ms total at the front inner corner (vs 44/7895); the corner is not a universal prerequisite. Medial edge loading alone also occurs extensively in ordinary gait. Look for the combination of poor lateral transfer, loaded twisting, concentrated support and loss of pitch reserve.

Removing tether produced 16/16,380 spins vs 16/16,374 baseline in discovery. The `rear` case mirrors the attachment anchor around the **torso**, increasing preload; 1058 failed before launch and positive spins dominated. Do not interpret this as a direction-only test. The corrected `aft` case mirrors about the attachment, same initial slack geometry: 1 negative vs 33 positive spins out of 8179 valid. Neither represents measured floor drag. The model does not require a cable to spin.

## Reproduction and layout

```bash
.venv/bin/python scripts/capture_v37a.py --detail --cases base off repeat
.venv/bin/python scripts/capture_v37a.py --worlds 4096 --seeds 3721 3722 3723 3724 --cases base off rear
.venv/bin/python scripts/capture_v37a.py --worlds 4096 --seeds 3731 3732 --cases base center tail aft --detail
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/report_v37a.py
.venv/bin/python scripts/plot_v37a.py
```

`screen.npz`: pre-action 160–258, columns 0:43 actor, 43 yaw, 44:46 gaps, 46:48 normal loads, 48 prior failure, 49:59 targets after action. `static` sampled at 160 (reset worlds may differ); `draw` added for matched follow-up. `physics.npy`: 240 Hz, 210–247, CoM position/velocity/H each xyz, torso/left/right yaw, then 11 per foot (ground force xyz, moment about CoM xyz, normal-weighted local contact xy, tangential speed, direct yaw torque, contacts >.05 N), 4 ankle torques, 4 ankle errors. Mask unladen contact coordinates. Kinematic solver stage for contacts/CoM and actuator telemetry from step callback.

Next: test right support during the first burst before assuming both pivots share a cause. Use continuous trajectories and both phase windows as separate validation targets; avoid fixed ankle offsets, single-corner penalties in isolation or reinforcing standing instead of stepping.
