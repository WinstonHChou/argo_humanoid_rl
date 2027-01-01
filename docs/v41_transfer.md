# V4.1 — stationary support identification

Simulation only. A signed support request is not an estimate of hardware foot load. The purpose is to obtain repeatable relationships between command, posture, joint motion and **simulated** vertical load. No physical force measurement, proof of transfer to hardware or single-leg feasibility is implied.

## Controller

Task `ArgoHumanoidRl-Locomotion-Argo-Sim2RealV4.1-Transfer`, run `2026-12-18_23-04-05_bilateral`. The initializer pins the SHA256 of B498, reuses the standing representation, zeros actor/critic first-layer input 7 and resets that channel's normalization. The four gait channels remain zero, as at rest in B498. The new actor accepts `[0, s, 0]` at indices 6:9, where s = +1 requests left support and −1 right support. Desired left share is (1+s)/2. No gait clock, no external mirroring, no desired translation and no switch of graph. **Do not use a walking runner.** Hardware-equivalent 30 Hz timing and 240 Hz physics remain unchanged. No new sensors or pushes.

`SupportCommand` samples both signs, 8% stand episodes, magnitudes 0.1–1 with a 30% atom at 1 for nonzero episodes. It uses a one-second neutral start, smoothstep ramp (36–66 decisions), plateau (30–90), same-duration ramp back, then neutral to 10 s. Rewards use both feet's normal loads, penalize horizontal foot-origin drift and base motion, discourage loss of contact below 0.85 magnitude, and give optional clearance credit above 0.97 with the other foot loaded. The inherited signed-command symmetry loss remains active. Existing reset, inertial/load, mount, timing, sensor and foot randomizations remain; no new forced ±5° torso rotations or orientation offsets. The first run tests controllability, not coverage of all physical launch attitudes.

## Independent evaluation

The evaluator uses the timed-bus physics harness, bypasses training command generation and sets the last four actor channels to zero. Each checkpoint faces 11 signed levels from −1 to +1, 160 worlds per level (32 each at friction 0.4/0.7/1/1.4/1.8). Three seconds neutral, two-second smooth ramp, three seconds at target, two seconds back and one second neutral. Each level has different worlds; ordered population medians are not proof of monotonic response in each individual robot. Weak stress uses the established random hip gains and 2.8 N·m hip-roll limit.

- A failure includes termination, truncation, invalid gravity or crossing 35° tilt, including initial neutral. All counts include failures in their denominator. Continuous summaries use survivors.
- Hold share = left vertical impulse / bilateral vertical impulse, integrated over the hold using eight physics samples per decision. This differs from instantaneous load, tilt, or CoM displacement.
- Return: survive, final second mean angular speed <0.15 rad/s, peak tilt <6°, both feet >1 N for ≥90% of frames, integrated left share 40–60%.
- Controlled: also within 10 percentage points of desired share with >8 N combined force on ≥90% of hold frames, hold mean angular speed <0.15 rad/s, maximum planar displacement of either foot origin <15 mm from ramp start through return. Origin movement is not necessarily contact slip.
- Air10: survive and for ≥90% of hold frames attain ≥10 mm swing clearance with <1 N on that foot and >8 N on the other. This is separate from the controlled criterion.

`frames` after each step, starting at decision 90: command 0, mean normal loads 1:3, hull clearances 3:5, planar drift 5:7, gravity 7:10, angular velocity 10:13, limiting 13, failure latch 14, **pre-step** sensed gyro/gravity 15:21, relative encoder positions 21:31, applied targets 31:41. The first sensed frame is the neutral reference. Keep simulated traces for eventual comparison with measured roll, pitch, gyro and joints rather than treating commanded percentages as measured.

## Results

320 iterations × 4,096 environments, 304.15 s. Seed 4101 logged static draws identical across four checkpoints. Counts out of 1,760 per row, including the zero command.

|Iteration|Survived|Returned|Controlled|Air10|
|---|---:|---:|---:|---:|
|80|1739|1601|451|0|
|160|1752|1621|685|0|
|240|1755|1623|583|0|
|319|1754|1672|435|0|
|160 weak, seed 4102|1758|1612|727|0|

Keep 160 as the partial-transfer baseline (SHA256 `aae951ef5a7a480807dedff7518fa1b01c837d7b97ee456d7ff588ea817ca8fe`). At ±0.2 the requested foot carried a median 59.77% left / 58.08% right; 244/320 controlled. At ±0.4: 69.14% / 62.96%, 196/320 controlled. At ±1: 81.82% / 70.13%, no controlled trials. At 319 the last pair improved to 85.67% / 78.29%, but peak foot drift at +0.2 regressed from 6.64 to 19.14 mm. Weak 160 produced similar saturation (81.72% / 69.86%); different seed, not a matched causal comparison. Initial sensed roll at ramp onset (160, nominal, 1st–99th percentiles across all probes) −1.74° to +0.83° does not cover the physical −4.32° example. No export. Prioritize bilateral low-amplitude control with planted feet and posture coverage before increasing maximum transfer.

## Reproduction

```bash
# Initializer creates a new file exclusively. Reuse the existing initializer output if present.
.venv/bin/python scripts/init_v41.py
.venv/bin/isaaclab train --rl_library rsl_rl --task ArgoHumanoidRl-Locomotion-Argo-Sim2RealV4.1-Transfer --num_envs 4096 --run_name bilateral --checkpoint "$PWD/outputs/v41/init/model_0.pt" --no-resume_optimizer_state env.commands.base_velocity.random_start=true
run=logs/rsl_rl/argo_sim2real_v41_transfer/2026-12-18_23-04-05_bilateral
.venv/bin/python scripts/eval_v41.py "$run" --models 80 160 240 319 --seed 4101
.venv/bin/python scripts/eval_v41.py "$run" --models 160 --weak --seed 4102
.venv/bin/python scripts/report_v41.py outputs/v41/$(basename "$run")/*/*/*.npz
MPLBACKEND=Agg .venv/bin/python scripts/plot_v41.py outputs/v41/$(basename "$run")/4101/nominal/160.npz
```
