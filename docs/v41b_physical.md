# B200 right-support identification after mounting changes

Inputs: `../../logs/v41b_200_{stand,right60}_1.jsonl`, `../../logs/IMG_8113.MP4`. Treat the user-reported tighter hip-roll/knee mounts as a separate hardware revision. No controlled pre/post measurement of play. Do not carry forward a fitted backlash value or infer one from a static angle error.

Both 540-frame streams replay from measured channels and the support profile, maximum JIT error 2.39e−7, exact observation and applied-target reconstruction. Stand intervals before frames 12 and 83 are 2.70228 s and 66.97 ms. The stall spans 135 IMU samples, not merely a large cycle_ms. Transfer has no such stall; no missing servo reads during 210–240 or 330–389. No powered changes. Investigate host stalls and independent command-age supervision before more testing.

Compare 120–179, 240–329 and 480–539. All angles relative to the first window except absolute roll/pitch. This differs slightly from measuring relative to the first logged sample. Gyro integration uses native timestamps and attitude-corrected Euler yaw rate; not an independent IMU. The video montage `outputs/v41b/physical/top.png` is cropped from frames 225, 360, 555 in order (not precisely log-synchronized); both feet change orientation. No force or individual footprint translation measured.

|Measure|Hold|Final 2 s|
|---|---:|---:|
|Torso yaw °|−9.39|−6.26|
|Gyro yaw °|−9.43|−6.37|
|FK left/right foot yaw °|−9.89 / −9.34|−6.42 / −6.24|
|World inter-ankle line heading °|−1.33|−0.78|
|Inter-ankle line relative to torso heading °|+8.06|+5.48|
|Torso-frame left minus right ankle X change mm|−21.98|−15.32|
|Hip pitch L−R target change °|+7.54|+0.94|
|Hip pitch L−R encoder change °|+7.38|+2.14|

The line heading is atan2(−ΔX,ΔY) for left minus right ankle positions from CAD and measured orientation. FK assumes rigid links and nominal joint zeros. Restoring only the two hip pitches to the initial means in an offline calculation changes final local X residual to −1.01 mm, **not** evidence of a particular force, causal direction, or a safe correction. Baseline stand also shows −0.65° L−R hip pitch change by the final window. An absolute heading offset is invisible to a stationary gyro/gravity actor. Train on observable posture and history rather than expecting a yaw reward alone to solve this.

## Simulation comparison

Seed 4151, 1,600 worlds per case. Native policy with recorded support input vs replay replacing generated targets with recorded applied targets from decision 60, retaining standard timed queue, calibrated actuator limits, randomized load and friction and recorded stale-read masks (existing partial-ankle approximation). The other two cases replay the same targets with foot torsion fixed at 1 or 14 mm. Verified active friction parameters at 179,260,420. Statistics are among surviving worlds, not probabilities for hardware. Replay does not reconstruct the initial physical pose or actual tether forces.

|Case|Survived|Median hold yaw °|Median final yaw °|Hold joint displacement RMS error °|
|---|---:|---:|---:|---:|
|Closed|1599|−6.31|+0.04|1.57|
|Recorded targets|1555|−7.38|−1.68|0.53|
|Replay, low torsion|1558|−7.51|−1.68|0.53|
|Replay, high torsion|1553|−7.18|−1.66|0.53|

Replay median final yaw spans −1.74 to −1.64° across μ=0.4–1.8, stratified not paired by μ. Only 11/1555 default replays end within 2° of measured final yaw. Final L−R hip pitch change is +0.78° median in replay vs +2.14° hardware. Further work: evaluate return-direction-dependent hip-pitch tracking and load/contact hysteresis against the stand control; protect initial inter-ankle geometry and recover neutral posture without fixed offsets. Hold stronger support pending heading retention, stability and timing review.

```bash
.venv/bin/python scripts/identify_v41b.py
MPLBACKEND=Agg .venv/bin/python scripts/review_v41b.py >outputs/v41b/physical/report.txt
```
