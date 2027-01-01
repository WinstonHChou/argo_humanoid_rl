# V3.7D — protecting initiation during recovery training

Task `ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.7D-Anchored`. Start the student and independent fixed teacher at the **original B6040** including its observation normalizer. No optimizer restore. 4096 environments, 160 iterations, LR 0.000025. Keep C's 25% recorded autoreset probability, 150-decision episodes, V3.7B support rewards, and existing symmetry loss. Use hip-roll response randomization (0.65–1.10 stiffness, 0.85–1.15 damping) and 2.8 N·m simulated hip-roll limit throughout training; standard qualification still uses nominal actuators. No pushes, robot changes, additional sensors or runtime teacher.

`AnchoredPPO` adds `12 * mean(weight * mean_joint((student_mean - teacher_mean)^2))` to PPO using the existing RSL-RL symmetry loss callback. Weight 0.35 at rest (including after stops), 1 from positive-command age 0 through 34, zero when progress saturates at age 35. Thus no direct imitation term during the moving recorded resets. It's a soft penalty, not a constraint on the applied joint targets. Mirror logging includes this term divided by the original mirror coefficient. Teacher frozen, independent of student updates and not part of the saved actor. The algorithm, weak training model and number of updates differ from C; not an ablation of teacher loss alone.

## Decision: early checkpoint for research, no deployment

Training took 305.5 s including concurrent evaluation. `outputs/v37d/main.txt` and `outputs/v37d/2026-12-16_22-11-45_teacher/local_3793_restarts_broad.csv` contain the results. At 6080, nominal survival 320/320 stand, cancel, short; 317/320 long and right. Left-first long pairs 313/320; speed .157 m/s, L/R clearance 21.52/20.53 mm, launch yaw p95 5.42°. Combined stress long pairs 310/320 vs B6040 306/320. Right-first stressed pairs 299/320. By 6120 and 6199, stressed left-first long pairs 298 and 276. An additional combined run (`--seed 3782 --models 6080 6160 6199`) matched V3.7C static arrays: C→D long pairs 310→307 at 6080, 267→280 at 6160 and 261→277 at the respective endpoints (different training duration). Same-input RMS requested angle drift during physical preparation at iteration 6160 was .777° C vs .664° D; see `anchor.txt`. These are pre-projection differences, not closed-loop performance. Weak training plus teacher partially mitigated the regression but did not prevent it.

Local tests B6040 → D6080 → D6199, 1280 per start and model. Grounded 224 controlled R landing and quiet stop with peak change <20°: 645→705→755; broad 781→817→840. Grounded 231 survival 471→502→532, but controlled R landing only 48→56→60 and >20° negative spins 1144→1152→1134. Broad 231 controlled R 143→158→170. Neither velocity model establishes reliable recovery. Retain D6080 only as the early compromise. Next test a stricter launch-preservation method (for example explicit replay of weak-hip first-step states with a separate launch error budget) rather than simply training longer.

## Would TPU 95A help?

**Keep PLA + ~1 mm EVA as the experimental baseline.** A softer or better conforming pad could reduce landing peaks and spread local loading. A high-rebound spring is not equivalent to damping; vertical travel or differential compression can also change timing, tilt the ankle and reduce swing clearance. Grip and resistance to twisting on hardwood can change independently. Shore 95A does not specify printed part stiffness, hysteresis or friction. The existing pad has no purpose-designed spring feature. The comparison is to EVA over PLA, not bare PLA. The old TPU V2 walks and the newer PLA walks used different controllers, so do not isolate the material.

At ~19–22° reconstructed left-foot roll at decision 236, opposing points across a 52 mm sole would differ in height by roughly 17–19 mm from roll alone. A millimetre-scale compliance change cannot flatten that pose by itself. This geometric illustration does not measure pressure or exclude helpful compliance *earlier* in stance. More important is preventing the foot from arriving there with insufficient lateral transfer.

Seed 3791, same nominal qualification protocol and friction assignments, two frozen policies. Repeat with the V3.5B softer contact proxy on ground and both feet: solver time constant .025 s, damping 1, impedance .65/.93/.002 m. Verified solver fields at end and matched startup observation/bus/load draws across runs. **No mapping of solver parameters to a physical polymer.** These are numerical contact sensitivities, not fitted TPU/EVA, material-specific mass, friction or bending. Force statistic is p95 across surviving worlds of maximum absolute net normal force on either foot over 180–419 at 240 Hz. Supported clearance is from the collision hull; softer numerical contacts can change penetration as well as motion.

|Left-first extended, 320 each|Force p95 N|Launch yaw p95 °|Scheduled pairs|Steady cycles both ≥20 mm|
|---|---:|---:|---:|---:|
|G5920 default → softer|47.5 → 37.2|5.74 → 7.12|307 → 303|46.0 → 23.9%|
|B6040 default → softer|44.7 → 35.2|6.50 → 6.85|306 → 298|32.3 → 16.2%|

Right-first directions also agree (`outputs/v37d/contact.txt`). No evidence here to select TPU 95A. Lower landing force alone is not a sufficient criterion.

## Reproduction

Use `.venv/bin` on PATH and the bank from `scripts/prepare_v37c.py`. Run from the RL repository root. No robot dependencies at policy inference.

```bash
ck=logs/rsl_rl/argo_sim2real_v37b_support/2026-12-15_21-44-35_edges/model_6040.pt
isaaclab train --rl_library rsl_rl --task ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.7D-Anchored --num_envs 4096 --run_name teacher --checkpoint "$ck" --no-resume_optimizer_state env.commands.base_velocity.random_start=true
run=logs/rsl_rl/argo_sim2real_v37d_anchored/2026-12-16_22-11-45_teacher
out=outputs/v37d
models='source parent 6080 6120 6199'
python scripts/qualify_v36e.py "$run" --output $out/qualification --fixed-clock --parent "$ck" --models $models --seed 3791
python scripts/qualify_v36e.py "$run" --output $out/qualification --fixed-clock --parent "$ck" --models source parent --soft-contact --seed 3791
python scripts/contact_v37d.py "$run"
python scripts/qualify_v36e.py "$run" --output $out/qualification --fixed-clock --parent "$ck" --models $models --seed 3792 --combined
for flag in '' --broad; do python scripts/restart_v37b.py "$run" --output $out --seed 3793 --parent "$ck" --models $models $flag; done
python scripts/report_v37c.py "$run" --output $out --seeds 3793 --models $models
python scripts/anchor_v37d.py "$run"
```

Actual order split source/parent/6080 and 6120/6199 in separate processes; reporter checks static settings and fixed clock across groups. `source` = G5920, `parent` = B6040. Qualification includes standing, cancellation, short, long and right-first, each 320 worlds. Local sensitivity uses 640 worlds per trace (two recordings), per start, per velocity assumption as in `v37c_recovery.md`. Adjacent recorded frames are correlated with training. Do not interpret probabilities as physical success rates.
