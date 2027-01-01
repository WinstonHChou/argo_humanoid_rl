# V3.4C — simulation only, not qualified

From V3.4B-Transfer 4000, `scripts/expand_v34c.py` pads actor/critic inputs and normalizer statistics, without optimizer state. Maximum discrepancy 0 for each network on 8,192 random inputs. This is network migration parity, not trajectory parity. Run `logs/rsl_rl/argo_sim2real_v34c_launch/2026-12-15_03-23-56_prepared`, 600 iterations with randomized start side, fresh optimizer, 4,096 environments, 778.47 s. No deployment artifacts.

## Contract

The original 39 actor / 42 critic non-clock features are followed by sin, cos, progress, signed preparation. Count consecutive positive vx decisions from zero. Rest: all four zero, age -1. Ages 0–8: phase zero vector, preparation +1 (left swing first) or −1 (right swing first). From age 9: phase angle 2π(age−9+offset)/30, offset 0 or 15; preparation zero. Progress is min(1,(age+1)/39), including prep. Command ramp starts at age 0; do not delay it. The default is left first. `scripts/check_v34c_clock.py` independently reconstructed the training environment channels on 29,440 decisions at checkpoint 4300, 128 starts, 63 non-reset stops, max discrepancy 3.74e−7. This is not Jetson verification. Do not feed these checkpoints to the existing 41-D runner.

## Decision

See `outputs/v34c/screen/{151,284}/launch.csv`, `outputs/v34c/screen/right/151/launch.csv` and `outputs/v34c/motion/417/motion.csv`. Default evaluation: five friction values × 64 worlds per profile per seed, 720 decisions including post-stop; fixed static draws within each seed, not identical trajectories. Compare V3.4B-Transfer 4000 and V3.4C 4300 (selected after seed 151) on both seeds. Scheduled landing requires two consecutive supported samples ≥15 mm, then contact >1 N and >25 mm advancement during the same 15-decision window. Counts include failures in denominator. Launch limiting uses 30 decisions for baseline and 39 for C. Motion report: use `--prepared model_4100 model_4200 model_4300 model_4400` to include preparation in the launch window.

| Metric | 4000 | 4300 |
|---|---:|---:|
| Stand | 634/640 | 631/640 |
| Short plus stop | 614/640 | 606/640 |
| Extended before stop | 623/640 | 614/640 |
| Extended plus stop | 614/640 | 608/640 |
| First scheduled landing | 0/640 | 0/640 |
| Second scheduled landing | 46/640 | 615/640 |
| Both | 0/640 | 0/640 |

At 4300 the median right load share at the end of preparation was 44.5% / 45.3% by seed versus 89% requested. Only 1/639 launch survivors reached 80%. The first left lift was short and low (median peak 4.9–5.0 mm). The second swing improved, but the policy can collect its landing reward even if the first fails. Switching sides at 4100/4200 did not solve the first swing. On 303 common motion survivors 4300 had lower walking target jerk but higher loaded hip error, power and launch landing force. Do not advance. First isolate the transfer and first swing, verify sign and timing of load changes, and gate later credit on the first landing before training longer sequences. Treat simulated forces as diagnostics, never as available actor inputs or measured hardware forces.
