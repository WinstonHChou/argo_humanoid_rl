# V3.4D-Shift — Stage A only, not a walking policy

Run `logs/rsl_rl/argo_sim2real_v34d_shift/2026-12-15_11-59-05_weight_shift` from V3.4C prepared 4300; 400 iterations, 4096 environments, fresh optimizer, LR 0.00015, 446.01 s. Training samples either leg, 30–45 frame ramp, goal 0.18–0.22, 10% stand. Only the first nine positive decisions are used, then velocity and clock return to zero. No swing or walking rewards. V3.4C 43/46 channels unchanged, no force observations. Do not export or continue a walking command with this policy.

## Test

Run `.venv/bin/python scripts/eval_v34d_shift.py PATH --seed 151` (repeat with 284), then `.venv/bin/python scripts/report_v34d_shift.py outputs/v34d/151_30` for each seed directory. Model 4300 is from V3.4C. Separate 320-world groups: 24 s stand, right stance, left stance. After 6 s, emulate the first nine positive commands of the 0.20/30-frame ramp, then cancel and observe until 24 s. Match recorded static randomization across policies within each seed, not identical trajectories. Forces are simulated, averaged over eight physics substeps per decision. The first three tenths of a second test a preparation hypothesis, not actual walking. Load fraction is not a CoM position or proof of dynamic balance.

Pass: stance fraction ≥80% on each of the last three preparation frames, both feet >0.6 N and total 13–26 N during preparation, max sole gap <2 mm, horizontal foot-link excursion <4 mm, tilt <5° through one second after cancellation, no prep limiting, and survive to 24 s. Link excursion is a motion proxy, not direct slip measurement. The 80% criterion is an engineering screen, not a measured physical requirement.

| Model | Stand | Right stance pass | Left stance pass | Right / left survive cancellation |
|---|---:|---:|---:|---:|
| C 4300 | 631/640 | 0/640 | 0/640 | 637 / 631 |
| D 4600 | 638/640 | 85/640 | 114/640 | 637 / 637 |
| D 4699 | 639/640 | 75/640 | 158/640 | 636 / 638 |

Keep 4600 as the more balanced reference. Median final right/left stance share 74.7/74.9%; 173/156 trials reached 80% on the final frame alone, far fewer sustained it. Within six decisions after cancellation, the previously loaded right side dipped under 20% in 138/640 trials vs 0/640 for left, worsening to 204/640 right at 4699. This asymmetry is specific to the cancellation test. No Stage B. Next isolate the transient with phase-aligned motion and force traces before changing duration or rewards; verify that a load peak corresponds to motion toward support, not merely a force impulse.
