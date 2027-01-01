# V3.7E — compliant contact, launch reserve and predeployment screen

**Hold.** No new policy was deployed, exported or approved for a powered walk. The unchanged G and Adaptive archives are experimental historical references, not fallbacks for walking.

## Controller and training

Start from V3.7D `2026-12-16_22-11-45_teacher/model_6080.pt` for both teacher and student. Retain the 43/46 observations, 10 actions, 30 Hz six-frame preparation and one-second fixed clock. No teacher at inference. Training only: 4096 environments × 120 PPO iterations at 0.000020, fresh optimizer (171.37 seconds including concurrent assessment). Keep D's weak hip response and 25% recorded second-cycle reset probability. Increase mean-action anchor coefficient 12→120. Add a deficit cost after `dynamic_launch` on each scheduled leg at within-swing ticks 8–14 of the first pair, using the best two-consecutive-sample supported lift, target 21 mm. This does not replace the actual landing or stepping criteria.

Use environment-specific solver values on ground and both sole geoms. At reset, 35% chance of baseline, otherwise interpolate from original settings toward V3.5B soft proxy, with damping variation ±0.15 scaled by interpolation amount. Nominal solver reference time .020 s, damping ground 1 and feet .288675, impedance .90/.95/.001; soft endpoint .025 s, damping 1, impedance .65/.93/.002. Proxy changes model contact response and numerical penetration, not the foot mesh. These are **not** PLA, EVA or TPU material calibrations. No change to mass, friction distribution, USD or robot code. Multiple training changes preclude attributing differences to compliance alone.

## Assessment design

- `parent` is the actual D6080, not the resumed 6080 in the new run. Evaluate E6120, E6160 and E6199. One seed per setting, a screen not evidence of a small statistically reliable ranking.
- 24 s, 320 per profile (stand, cancel, short, long and right-first), 5 friction bands. Nominal, halfway and soft use seed 3801; weak-hip plus burst uses 3802 at default contact. Fixed clock. Compare identical static bus/load draws and check overridden solver settings persist. Gait reported using the same supported gap, scheduled touchdown and survival definitions as V3.7D. A first pair must land each foot after consecutive supported lifts ≥15 mm with >25 mm advance, in its own scheduled window. Survival alone is insufficient.
- Restart each physical recording at decision 186 (seed 3804) and 224/231 (3803), 640 worlds per recording and velocity assumption. No tether; real queue, observed action history, reconstructed pose and unknown translation. Neither the near-ground velocity estimate (`restarts`) nor bounded uniform prior (`broad`) is truth. These are not independent physical trials. Adjacent states to 224/231 are in training. For 186, controlled count requires both scheduled landings, quiet stop, >150 mm mean foot advance at 269 and peak absolute heading change <10° through 245. Report yaw p95 among valid through 245, not post-reset yaw. Later starts use the V3.7C right-landing metric with a looser 20° cap, not a pair.
- `scripts/gate_v37e.py` is a **rejection screen**. Minimum 99.5% stand, 99% other survival/settling, 95% scheduled pairs, launch yaw p95 <10°, limiting <1%, speed .15–.17 m/s, power ≤1.85 W, nominal bilateral median clearances ≥20 mm; later restart survival ≥95%, yaw p95 <10°. Passing would still need review of first-cycle restarts, independent long-duration qualification, natural spins, drift, symmetry, parity and hardware safety. Do not infer qualification from rewards.

## Results and decision

25,600 continuous profiles plus 30,720 local restarts across the four policies. All failed screening. Keep E6199 for further research: it passed every nominal and midpoint screen, but missed three pair checks (combined long 302, soft short 303, soft long 298; need 304/320) and all eight later-restart survival/yaw checks. Nominal long 319 survived, 310 pairs, .157 m/s, 22.61/20.67 mm clearance, yaw p95 6.65°, 1.538 W and 46.77 N force p95. Soft long 319 survived but right median clearance 19.51 mm and launch yaw p95 8.20° despite reduced force p95 35.58 N. E6120 and E6160 had 301 and 296 combined long pairs; soft long 301 and 300. Do not select on nominal survival alone.

D6080 → E6199, out of 1280 each. At 186, scheduled pairs 648→695 grounded and 357→370 broad. At 224, grounded survival 1127→1160 and quiet R landing with <20° peak yaw change 695→776. At 231, grounded survival 502→543, controlled R 46→52, broad survival 987→1019 and controlled R 167→191. The timing diagnostic shows that grounded R-swing restarts already have median yaw change −8.3° by 235 and −18.5° by 237 with E6199; 1239/1280 are below −10° at 237, identical count to parent. By 245, E6199 has 1156/1280 below −20°. The next experiment should target prevention *before* right swing and distinguish weak incoming transfer from restart artifacts, not keep tuning contact softness. This is a sensitivity finding, not proof the physical state at 231 is unrecoverable.

## Reproduction

Run from repo root with `.venv/bin` on PATH. Use the V3.7C training bank, regenerated if needed using `python scripts/prepare_v37c.py`.

```bash
ck=logs/rsl_rl/argo_sim2real_v37d_anchored/2026-12-16_22-11-45_teacher/model_6080.pt
isaaclab train --rl_library rsl_rl --task ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.7E-Compliance --num_envs 4096 --run_name contact --checkpoint "$ck" --no-resume_optimizer_state env.commands.base_velocity.random_start=true
run=logs/rsl_rl/argo_sim2real_v37e_compliance/2026-12-16_22-28-20_contact
out=outputs/v37e
models='parent 6120 6160 6199'
for mode in '' --mid-contact --soft-contact; do
  python scripts/qualify_v36e.py "$run" --output $out/qualification --seed 3801 --fixed-clock --parent "$ck" --models $models $mode
done
python scripts/qualify_v36e.py "$run" --output $out/qualification --seed 3802 --fixed-clock --parent "$ck" --models $models --combined
for mode in '' --broad; do
  python scripts/restart_v37b.py "$run" --parent "$ck" --output $out --seed 3803 --models $models $mode
  python scripts/restart_v37b.py "$run" --parent "$ck" --output $out --seed 3804 --starts 186 --models $models $mode
done
python scripts/report_v37c.py "$run" --models $models --seeds 3803 --output $out
python scripts/launch_v37e.py "$run"
python scripts/launch_v37e.py "$run" --step 231
python scripts/gate_v37e.py "$run"
```

In the actual run combined and soft used separate processes for parent/6120 and 6160/6199, with matching checked across processes. Primary outputs under `outputs/v37e/`: `launch.txt`, `local.txt`, `timing.txt`, `gate.txt`, and run-specific `gate.json` plus per-recording CSV.
