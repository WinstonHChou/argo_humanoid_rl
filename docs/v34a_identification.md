# V3.4A — recorded-target identification, not a new policy

## Question and method

How much of the hardware discrepancy remains if Newton receives the *actual applied targets*, not a policy conditioned on simulated feedback? `scripts/identify_v34.py` replays `q_applied_rad` from `walk_v33b_020_pla` and `walk_v32_020_pla{,_02}`. It overrides only target application in the diagnostic process. No hardware commands, policy inference, second clipping/projection, or extra motor filter. The simulated calibration bias is subtracted before the motor and added back on the quantized encoder, as in training. Simulated drops are disabled; stale physical joints are excluded from the joint score. Torso roll and pitch use gravity, not yaw-dependent Euler subtraction.

The replay includes the standing targets from step 100. It uses decision indices, not continuous timestamps. At 240 Hz each substep receives the most recent applied target whose queue time has elapsed. The sample at step k precedes target k. Held final values in the rectangular file beyond a log's length are padding, **not observations**. Only steps 181–206 are scored to exclude the V3.3B impulse and recovery; 170–179 are the reference pose. V3.2 is a cross-check on timing, not an identical gait. No IMU sample-age or serial-poll skew correction; the fitted delay is an effective parameter conditional on the existing motor model, not a transport latency measurement.

256 worlds per log and condition, friction 0.4–1.8. Contact dimensions and sliding friction checked against solver contacts. Fixed startup parameters within each sweep, reseeded resets, checked encoder biases and mounts. The same world indices are retained across hypotheses only if no reset or 35° tilt occurred through 206. Exact deterministic physical state resampling is not assumed. Metric: RMS across fresh frames per joint, then RMS across 10 joints, then median across eligible worlds. No frequency weighting. These are three physical traces; more simulations do not imply independent hardware replicates.

## Findings

Median joint displacement RMSE (degrees), nominal seed 151. Explicit queue excludes the DC motor response.

| Log | Common worlds | 0 | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3895 | 250 | 1.21 | 1.02 | 0.93 | 0.98 | 1.18 | 1.39 | 1.71 |
| V3.2 #1 | 232 | 1.56 | 1.35 | 1.19 | 1.13 | 1.18 | 1.23 | 1.41 |
| V3.2 #2 | 237 | 1.71 | 1.50 | 1.36 | 1.30 | 1.36 | 1.45 | 1.63 |

The same optima hold for absolute joint poses, a second nominal seed (284), and the combined C-Load hip-gain/torsion variant. The first ten frames favor 1–1.5 frames. No single joint-specific delay is justified. The left hip-roll optimum, for instance, hits opposite grid limits for V3.3B vs V3.2. Nominal V3.3B roll RMSE alone favors 2.5 frames, not the joint optimum. Do not fit all discrepancies as latency.

V3.3B roll changes (degrees from standing) at 1 frame:

| Step | Hardware | Nominal median [5%,95%] | C-Load median [5%,95%] |
|---|---:|---:|---:|
| 186 | +1.08 | +3.65 [2.46,4.82] | +3.25 [1.72,4.57] |
| 200 | −7.12 | −7.77 [−10.38,−5.88] | −7.82 [−10.16,−5.61] |
| 206 | −6.86 | −2.68 [−6.05,−1.00] | −3.05 [−6.52,−1.08] |

Nominal friction quartiles give +3.46° to +3.76° median at 186. The combined load variant narrows the discrepancy, but neither parameter is isolated. With the hardware targets the simulated right foot is usually already touching at 206. Physical contact time is unknown. A constant standing pitch offset cannot directly explain baseline-subtracted roll error when feedback is bypassed. Physical IMU alignment and actual CoM are still unmeasured.

### Standing load sensitivity

An external torso roll moment of −0.60 to +0.15 N·m at one frame delay was applied throughout stand and walk; pitch moment was zero. This deliberately extreme range probes sensitivity, **not** an identified CoM or a proposed training distribution. It changes the ongoing walking dynamics as well as the initial load. Among 242 common worlds, zero moment produced 67.1% median right standing load and 99.6% of left normal forces below 1 N at 186. At −0.60 N·m those became 48.7% and 42.1%, and the early roll changed from +3.72° to +1.51°. But the latter produced −15.69° at 200 and −13.32° at 206, far more negative than hardware. No fixed torque tested matches the full trajectory. Do not infer physical foot forces from torso roll.

## Next decision

Use 1–1.5 frames (8–12 physics steps) as the center of a *simulation* timing investigation, retaining longer delays as stress tests. No hardware delay change. Before choosing new training ranges, measure right/left standing loads on level matched supports, independently check IMU orientation vs torso, verify sole flatness and ankle backlash, and characterize synchronized loaded motion vs command timestamps. Model the contact and stance differences separately from the servo queue. Do not tune to a single fall or assume the physical servo stalled. No walking qualification from open-loop replay.

## Reproduce from repository root

```bash
.venv/bin/python scripts/identify_v34.py
.venv/bin/python scripts/identify_v34.py --seed 284 --out outputs/v34a/repeat.npz
.venv/bin/python scripts/identify_v34.py --load --out outputs/v34a/load.npz
.venv/bin/python scripts/identify_v34.py --preload --out outputs/v34a/balance.npz
.venv/bin/python scripts/report_v34.py outputs/v34a/{replay,repeat,load,balance}.npz > outputs/v34a/results.txt
```

The `.csv` and `.png` reports share each input file's stem. Only these four runs are used above; `pilot` and `preload` are exploratory runs.
