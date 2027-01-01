# V4.1C — which support branch and what moves the feet?

Frozen `argo_sim2real_v41b_planted/2026-12-18_23-12-18_planted/model_200.pt` (SHA256 `4078316b51c34f1617deb9b60568244490aa179b0683c22ffc0e5c09918bba64`). Simulation only. No retraining, export or changes to hardware. See `v41b_planted.md` for load, return, 15 mm and strict 10 mm scoring. Normal load here comes from direct substep MJWarp contact forces. The previous sensor averages are delayed one physics tick; shifting by that tick gives maximum error below 0.001 N among survivors and a negligible effect on 3 s impulse share.

## Matched trials

7 levels × 320 worlds. Each of neutral 4121 and preloaded 4122 executed two complete fixed controller runs: native and `mirror(actor(mirror(x)))`, using the 43-channel physical observation and 10-channel physical action. The ankle mechanism, telemetry timing, IDs and clipped history remain physical. We also report selecting either learned branch in both directions by taking entire trials from those two runs, **not additional samples**. Right branch = native for negative s (support right), reflected for positive s (support left). Left branch is the converse. Choose from the first nonzero request before standing, hold through return including any reversal. All-zero control uses native for both composed selections. Randomized draws checked equal, not guaranteed deterministic contact trajectories. Separate 4123 pairs three friction settings from reset using the right branch. 15,680 simulation trajectories in total including controls.

|Neutral, excluding zero|Alive /1920|Quiet return|Control 15 mm|Strict 10 mm|Median absolute share error (pp)|Median peak drift mm|
|---|---:|---:|---:|---:|---:|---:|
|Native|1907|1763|1330|919|4.55|9.09|
|Reflected|1908|1755|1330|856|4.28|9.20|
|Right branch|1911|1883|1415|1233|5.17|7.65|
|Left branch|1904|1635|1245|542|3.73|11.20|

The asymmetry changes sides with the network in simulation. The right branch reduces motion but undershoots the largest command. Strict ±0.2: 580/640, ±0.4: 514/640, ±0.6: 139/640. Median supported shares L/R are 60.48/60.88%, 67.68/67.75%, 70.49/71.28%. Preload: right branch 731/1920 strict vs native 421. Right branch same-side 541/960 vs reversal 190/960; reversal quiet returns fell to 838 vs native 887. No in-motion graph switching supported. Preloaded files use first sensed frame for `start`, before preload, not the attitude at reversal.

## Foot mechanics

`.npy` [240 Hz step, world, foot, channel]: 0 Fz, 1:3 local force-weighted contact xy, 3 normal-weighted mean individual contact tangential speed, 4:6 planar velocity of the material point at the local pressure center (CoP approximated on z=0), 6:8 negative ω×arm planar velocity from origin to CoP, 8:10 foot-origin xy, 10:13 roll/pitch/yaw, 13:15 applied hip/ankle roll effort, 15:17 delayed roll errors. `.npz` includes 30 Hz frames analogous to V4.1 through index 20, with 3:5 reserved zeros, not measured gaps. No clearance claims.

For the foot with greatest excursion, integrate the two vector velocities to peak, projecting onto observed displacement direction. Keep motion at ≤1 N separate. Absolute closure error p99 <0.14 mm; this checks velocity integration, not CoP calibration. `point` is not the derivative of the moving pressure center. `rock` includes yaw as well as tipping. `path` integrates mean individual contact speeds over the full loaded trajectory; it is neither net floor travel nor a single contact's track. `edge` is the percentage of hold impulse with |local CoP y| >20 mm. Simulation slip includes solver compliance and creep.

On common neutral survivors, right vs left branch median peak 7.63 vs 11.20 mm, signed point contribution 4.83 vs 5.35 mm, rotation 2.40 vs 5.77 mm (medians not additive). Loaded path 15.98 vs 26.45 mm, hold speed 0.76 vs 1.64 mm/s, edge 13.1 vs 26.7%, hip/ankle peak 0.60/0.36 vs 0.85/0.50 N·m. Maximum foot yaw 7.95 vs 16.58°. With the right branch, median peak *relative* yaw change only 0.80°, final absolute yaw offset 0.54°: the feet turn together then largely return.

At μ=0.4/1.0/1.8 strict ±0.2 scores 563/576/572 of 640; ±0.4 scores 436/537/530; ±0.6 scores 58/143/137. Median error across requests 5.24/5.26/5.30 pp on matched survivors. Higher friction changes edge concentration and tipping more than net support or yaw. Not a measurement of hardwood or EVA friction.

Keep 200 right branch as a small-command diagnostic candidate, not qualified for hardware. Evaluate penalizing loaded common foot yaw and contact motion, not only origin displacement. No incentive to pursue 80/20 or single support before resolving this.

```bash
.venv/bin/python scripts/capture_v41c.py
.venv/bin/python scripts/capture_v41c.py --preload --seed 4122
.venv/bin/python scripts/capture_v41c.py --sweep --seed 4123
for folder in outputs/v41c/{4121/neutral,4122/pre,4123/sweep}; do .venv/bin/python scripts/report_v41c.py "$folder" > "$folder/report.txt"; done
MPLBACKEND=Agg .venv/bin/python scripts/plot_v41c.py
```
