# Argo V3.4G — pre-deployment decision

**Select checkpoint 5920 for offline transfer preparation only. No robot authorization, no export yet.** The 41-input V3.3B runner is incompatible. Preserve it and all old artifacts.

- Task: `ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.4G-Cushion`
- Checkpoint: `logs/rsl_rl/argo_sim2real_v34g_cushion/2026-12-15_14-44-59_bilateral/model_5920.pt`
- SHA256: `0a1307856dc0459b18b812a08a438e614e067d4a9d5efb4cf26a40cf928bb6d8`
- Saved settings under that run's `params/` take precedence: final refinement used mid_swing −9, impact −5, lateral_error −4. Training randomized first leg; deployment candidate is deterministic left first.
- Lineage: V3.4C 4300 → D-Dynamic 4700 → E-Compact 5099 → F-Reserve 5498 → G-Cushion 5817 → G bilateral 5920. E-Margin from D 4899 was rejected, not an ancestor. F added bounded burst timing and more exposure to existing forward-offset tails. G measures normal force peaks across the eight physics substeps and rewards mid-swing clearance. No pushes.

## Runner requirements for a future separately authorized export

30 Hz decisions. Actor 43 raw float inputs; critic 46 training only. First 39 actor channels unchanged from V3.3B: FLU gyro, projected gravity, body command, ten relative positions, ten finite-difference velocities, ten previous effective actions. Joint order L then R: hip pitch, hip roll, knee pitch, ankle pitch, ankle roll. No force, simulated CoM or other privileged inputs. Empirical normalization must be embedded exactly once. Action scale 0.25, raw clipping ±4 before action history, existing slew/limits/parallel ankle projection, command_time_ms=0. No extra filter, latency or offsets.

Initialize age = −1. At each decision, use **the current ramped vx**. At vx ≤ 0 set age = −1 and channels 39:43 to zero. Do not clear previous actions on a normal stop. At vx > 0 increment age once, including positive ramp-down decisions. Channels 39:43 are `[sin, cos, progress, preparation]`:

- Ages 0–5: `[0, 0, (age+1)/36, +1]`.
- Ages ≥6: `theta = 2π ((age−6) mod 30)/30`; `[sin(theta), cos(theta), min(1,(age+1)/36), 0]`.
- Do not hold vx at zero during preparation. A positive first frame is age 0. Age 6 gives `[0,1,7/36,0]`. Training-only right-first uses −1 preparation and +15 phase ticks.

Nominal offline reference at 30 Hz, zero-based decision i from 0 to 719: `vx = 0.18 * max(0, min(i−179, end−i, 30)) / 30`, vy=wz=0. Short end=270, extended end=480. Stand is all zero. Do not substitute 0.20 for the 0.18 qualification command.

## Evidence and limits

Results `outputs/v34g/refine/`. `nominal5920.json` pools seeds 151, 284, 917, 1063 × five friction values ×64 per value, each profile 24 s. 151 was used for screening, not a held-out validation seed. Stand 1277/1280, short+stop 1279/1280, extended before and after stop 1279/1280. Extended pre/post is one cohort. Four of five total profile failures occurred under equivalent X >15 mm plus >1.1 N tether load. The short failure was in ramp-down. These are randomized simulation cases, not hardware probability estimates.

First landing 1269, second 1257, both 1246/1280. Each requires ≥15 mm supported clearance for two consecutive decisions then contact >1 N and >25 mm forward advancement inside its scheduled 15-decision window. First/second median peaks 25.1/23.0 mm. Steady median scheduled peaks 22.1/20.5 mm (unloaded with opposite >5 N, missed swings = zero), but both peaks ≥20 mm on only 46.5% of six-cycle samples. Median speed 0.157 m/s, width 148 mm, 2 steps/s, touchdown asymmetry .075, launch yaw median/p95 1.32/3.15°, median absolute drift 138 mm. No launch limiting in valid launches. See `launch5920.png`.

Additional 917 stress screens (not pooled): burst, weak hip, combined extended+stop 317/319/317 of 320 respectively; paired landing 305/300/304. Weak hip right steady clearance dropped to 19.0 mm. Independent seed 327, 60 s with burst stress, stand and six-frame cancellation each survived 320/320; trial-peak tilt p95 5.44° and 5.36°. `contract.log`: 29,440 simulated decisions, 193 starts, 192 ordinary stops, max reconstructed channel error 3.74e−7. This is not ONNX or Jetson parity.

`motion/vx0.18/417/motion.csv`: 314 common survivors. 5920 walking loaded hip error p95 6.38°, mechanical power 1.50 W, landing force p95 39.53 N. 6136 was softer (36.52 N) but first landing 1243/1280, pair 1232/1280 and extended+stop 1276/1280. V3.4B 4000 had lower launch force (22.92 vs 38.42 N), but failed the first-swing criterion in prior screens. Impact, lateral drift, directional variability, contact compliance, bus faults and physical load uncertainty remain risks.

## Next boundary

Existing exporter does not support this contract. Before any physical use: create a separate versioned ONNX/JIT and manifest with exact clock metadata and replay fixtures; compare against source and independent Jetson CPU inference including starts, cancellation and stops. Verify runner parity and safety separately. Keep overhead protection, independent tilt E-stop and the communications issue as hardware gates. No physical walking based solely on these results.
