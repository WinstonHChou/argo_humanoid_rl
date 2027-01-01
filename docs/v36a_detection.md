# V3.6A — can the deployed observations distinguish this launch?

Offline only. Frozen V3.4G 5920 JIT, deployed 43 channels, left-first, .18 m/s, six prep frames, 30 Hz. No intervention or PPO. Run from RL root:

```bash
for p in nominal combined; do
  .venv/bin/python scripts/capture_v36a.py "$p"
  .venv/bin/python scripts/capture_v36a.py "$p" --holdout
done
.venv/bin/python scripts/report_v36a.py >outputs/v36a/report.txt
```

## Data and labels

6,400 exploratory launches (nominal 3601/2; combined 3611/2) and 6,400 simulation holdouts (3631/2 and 3641/2), 1,600 per seed. Five effective friction settings, combined includes weak hip roll and simulated communication bursts. Files `outputs/v36a/{profile}_{seed}.npz`: pre-action actor observation at 160–216, post-action L/R gaps, normal forces, advances and cumulative failure at 180–216. Labels use existing scheduled landing rule: two consecutive supported samples ≥15 mm, swing <1 N, opposite >5 N, subsequent contact >1 N with >25 mm advance in the same window (186–200 left, 201–215 right). Invalid by end of decision 180 excluded. This is a launch screen only, not walking qualification. No negative hardware control with a successful walking launch exists.

## Decisions and sensitivity

Left-first only, relative to launch at step 180. Use raw observation `wz = obs[2]`, roll `atan2(-obs[4],-obs[5])` in degrees minus mean roll 170–179. No simulator truth, force, measured heading, native gyro or future input used in either rule. Time windows come from the existing clock. Compare magnitude of signed mean, not mean absolute rate.

- At 185, last prep observation, warn if |mean wz over 183–185| > .12 rad/s. Hardware .249. This is not a sufficient reason to cancel: 5/160 overlapping windows in the physical prewalk hold also exceeded it (0/580 in separate stand; endpoints from step 20). The warning is neither necessary nor sufficient for the later flag.
- At 189–191 independently flag |trailing six-sample mean wz| > .20 rad/s AND roll change < +1.5°. Hardware first flag 189: +.368 rad/s and −.503°, before that decision's action, **after** three swing commands. It remained flagged through 191. Not a foot-force estimate. Hovering at one phase or resetting a moving robot was not tested.
- Exploratory stricter 3-frame .20 warning and 3-frame .45 confirmation at 189 were sensitive to sample phase (35/101 and 54/101). Revised thresholds selected on the same walk plus exploratory sims; held fixed for validation sims. Shifting gyro lookup 0–20 ms earlier in 101 increments on the same hardware trace retained both revised flags at 185 and 189 for 101/101. Not independent walks; neither orientation nor physical motion was resimulated.

## Holdout results

| Profile | Eligible | Left successes | Pair successes | Warnings on left successes | Flags on left successes | Flags on missed left |
|---|---:|---:|---:|---:|---:|---:|
| Nominal |3197|3160|3103|1|0|0/37|
| Weak + bursts |3199|3139|3053|2|0|1/60|

Roll alone at 189 would flag 646/6299 successful first landings; yaw alone 1/6299. The combined rule flagged 0/6299, but detected only 1/97 scheduled misses. Only one held-out trial had <8 mm peak supported first lift (combined seed 3641 index 624); it was flagged at 189 without warning. Its yaw did not match the severity of the physical case. Other low-clearance exploratory examples were missed (3611 index 650; 3612 index 642). This distribution does not validate general unloading detection.

Additive stress: cross each successful trace with 559 overlapping stand and 139 overlapping prewalk hold snippets. Add signed rate and relative roll from the same 22-frame snippet, not assumed to be pure sensor noise. One flag in 4,396,702 synthetic combinations; the single real failed walk flagged with all 698 overlays. These are correlated perturbations, not failure probabilities. Results in `metrics.json`, `report.txt`, `transfer.png`.

## Decision

The observed excessive yaw with absent roll transfer is visible without changing sensors. Do not hard-gate the gait, command an abrupt stop, or interpret silence as safe. Next compare frozen-policy continuation and trained cancellation at the normal preparation boundary, and evaluate late response separately. Require enriched, independently labeled launch failures and normal-launch controls before using a learned recovery branch. Do not add push training or deploy this detector.
