# V3.5B: contact sensitivity, not an identified model

Frozen V3.4G 5920 physical targets, `../../logs/walk_v34g_018_pla.jsonl`. No PPO, feedback inference, deployment, or edits to the robot asset. Canonical USD SHA256 before and after: `3f3fc13e70d21e2b96d4d4fac0c1b20e79b6ee994532790a9fa10516a0cd99a7`.

## Reproduce

```bash
for s in 151 284; do
  .venv/bin/python scripts/identify_v35b.py --seed $s
  .venv/bin/python scripts/identify_v35b.py --seed $s --split
  for k in 231 235; do
    .venv/bin/python scripts/identify_v35b.py --seed $s --restart $k --cases base soft coupled all
    .venv/bin/python scripts/identify_v35b.py --seed $s --restart $k --split --cases pads mixed narrow combine
  done
done
.venv/bin/python scripts/report_v35b.py > outputs/v35b/report.txt
```

Only final matched outputs count. First experimental split run hit contact capacity; raised nconmax to 96, njmax to 384. Corrected per-foot torsion draw order and reran both split seeds. No overflow in final runs. One warm-up step flushes startup mass/material synchronization. The report checks matched initial bias, mount, offset, tether, IMU phase, per-foot torsion and body masses for all onset conditions. During stepping solver geometry/response fields and actual sliding friction on active floor contacts are checked. This does not guarantee a particular penetration depth or pressure distribution.

## Onset (8,320 runs)

Replay decisions 100–216, six physics ticks delay, 320 worlds per seed per case, five friction groups as in V3.5A. Output `outputs/v35b/onset.csv`: all valid per case, common across all 13 conditions, and matched to base. Count cumulative validity through 200, not closed-loop survival. First swing is 186–200 inclusive; normal forces and CAD gaps use the last physics tick before each decision. The reference CAD hull is unchanged even for pad variants; it is a common kinematic reference, not the modified contact surface.

- Base: current rigid mesh. Soft: alter ground and foot solver time constant/damping to .025 s/1 and impedance start/end/width to .65/.93/.002 m. Not a measured EVA material.
- Roll/pitch: scale only respective ankle error feedback to 60%. Play: ±.012 rad position error dead zone (not hysteresis). Coupled: .72/.62 pitch/roll gains, same dead zone and mirrored 12% cross-axis term. All: coupled plus soft. Motor demands are modified at the simulated servo error stage only; no changed robot commands. These are proxies, not the actual loaded linkage.
- Temporary USD overlay: replace each mesh collider with three boxes in foot coordinates, heel x −32.4…−6.4, middle −.4…59.6, toe 65.6…99.6 mm, bottom z −31.2 mm. Width 52 mm. Mixed: toe friction .4. Narrow: 34 mm width. Short: each region 55% length about its own center. Rock: heel and toe raised 1 mm. Combine: narrow, rock, mixed, softened heel/middle, coupled servo proxy. Dimensions are stress assumptions. Contact patches change solver manifold and footprint together.

5,739 valid through 200 across all cases; at 192 every one had simulated left force <1 N and right >5 N. None jointly achieved displacement RMS <1.5°, roll change within 3° of +.25°, yaw at 192/200 within 5°/8° of +12°/+25.71°, and peak relative left height <8 mm. These are diagnostic tolerances, not measured physical forces. Among 206 matched worlds, soft moved median roll change from +8.86° to +8.19° and yaw at 200 from +2.35° to +4.66°. Three pads changed validity through 200 from 350 to 613 of 640 but not transfer. Reject all as sufficient explanations. Do not train on a model only because it survives open-loop hold.

## Local restarts (10,240 runs)

Initialize at 231 or 235 with recorded orientation relative to the heading at 179, measured body gyro transformed to world, encoder posture minus simulated bias, measured joint velocity. Set lowest CAD point on floor. Root horizontal location kept at reset, world CoM velocity sampled uniformly in x [−.05,.4], y ±.3, z ±.2 m/s. Nominal pose treats IMU as aligned. Unmeasured stance preload, tether displacement, motor state, sensor ages, and exact impact phase are not restored. Do not use first reset observation. Apply recorded targets including queued history. Eight variants × 640 × two restarts.

9,276 remained valid to 241 with fresh-joint absolute RMS <1.5° from restart+2 through 239. 8,663 had right normal force >1 N at least once in the 16 physics ticks after decision 239 through decision 241. This is not a touchdown detector. None came within .4 rad/s of measured +2.154 rad/s pitch rate at 241. Even before the event, the base model gives median right-minus-left reference gap at 238 of 7.73 mm or .48 mm depending on restart vs physical FK ~18.63 mm. The event is not reproduced; no inference of actual contact timing or physical impulse from those simulations. Not an accelerometer model.

Next: check independent orientation/gyro and encoder chronology and map the lateral ground impulse and yaw moment required by the observed motion with uncertain inertia, joint zero and initial velocity. Compare each with feasible single/double-support bounds before any further contact tuning. Retain 5920 as reference only.
