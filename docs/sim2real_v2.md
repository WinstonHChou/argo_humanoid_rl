# Argo Sim2Real V2

Run from the RL checkout with the parent USD available. The hardware model is based on `argo_humanoid` revision `bcc5a93`. These tasks run simulation only; they never open the servo bus. Do not replace V1 on the robot automatically.

## Control contract

- 240 Hz Newton physics, 30 Hz policy. The actor sees the same 39 inputs as V1: FLU gyro (3), projected gravity (3), body velocity command (3), relative joint position (10), estimated velocity (10), previous effective action (10). The 42-dimensional critic gets privileged simulation state.
- Left then right, each hip pitch/roll, knee pitch, ankle pitch/roll. Check the exported JSON, not the servo array order. The actor outputs 10 raw values; **clip to ±4 before storing action history**, then apply `q0 + 0.25 * action`, slew limit by 0.35 rad from the last transmitted target, enforce joint limits and project both ankles. On reset the history is zero and the queue starts at `q0`.
- The simulator buffers the transmitted target for 2 or 3 steps per episode before the calibrated actuator dynamics. This is a robustness range, not a measured pure hardware delay. Do **not** duplicate it on the Jetson. Use the hardware runner's existing `time_ms=0` and safety controls.
- Both ankle projections run in Warp, including the 14-iteration radial search and asymmetric EEPROM limits. This constrains requested positions, not physically backdriven joint states. The solver still models joint-space actuators rather than a complete parallel linkage. Ankle encoder quantization uses the neutral Jacobian approximation.
- Uniform per-episode joint-zero and IMU roll/pitch errors span ±1.5° and ±2°. A shared mounting rotation affects gravity and gyro. Joint-zero bias affects sensing and actuation with opposite signs. Velocity is computed from quantized samples, with a nominal 1/30 s period and 0.001 packet dropout probability per channel. The model holds velocity and divides by elapsed steps after a dropout. It does not model exact within-poll timestamps, UART jitter or independent torsional slip.

## Reproduce

```bash
uv run pytest tests/test_ankle_projection.py tests/test_hardware_action.py
base=ArgoHumanoidRl-Locomotion-Argo-Sim2RealV2
uv run isaaclab train --rl_library rsl_rl --task "${base}-Stand" --num_envs 4096 --max_iterations 600 --run_name quiet_v2
# The scratch-trained general policy stood still. Use the V1 walking checkpoint instead.
V1_CKPT="$PWD/logs/rsl_rl/argo_locomotion_sim2real/2026-12-13_22-01-37_bench_30hz/model_799.pt"
uv run isaaclab train --rl_library rsl_rl --task "$base" --num_envs 4096 --max_iterations 400 \
  --run_name walking_ft_v2 --checkpoint "$V1_CKPT" --no-resume_optimizer_state \
  env.rewards.track_lin_vel_xy_exp.weight=3.5 agent.algorithm.entropy_coef=0.003 agent.algorithm.learning_rate=0.0003
```

Set `STAND` and `GENERAL` to the two new checkpoint paths. The default evaluation uses seed 151, 256 environments and 60 s. Use separate names for push tests. All policies use the same evaluation environment and observation model, including V1.

```bash
V1=outputs/exported/argo_sim2real_30hz.jit.pt
uv run python scripts/eval_sim2real_v2.py --name v1 --model "$V1"
uv run python scripts/eval_sim2real_v2.py --name stand --model "$STAND"
uv run python scripts/eval_sim2real_v2.py --name general --model "$GENERAL"
uv run python scripts/eval_sim2real_v2.py --name walk --model "$GENERAL" --vx 0.25
uv run python scripts/eval_sim2real_v2.py --name v1_push --model "$V1" --push
uv run python scripts/eval_sim2real_v2.py --name stand_push --model "$STAND" --push
uv run python scripts/eval_sim2real_v2.py --name general_push --model "$GENERAL" --push
uv run python scripts/report_sim2real_v2.py v1 stand general --export
```

`outputs/v2/` contains summary JSON, per-step NPZ files, the spectrum comparison and `qualification.json`. Each sample stores true body angular velocity XYZ, forward speed, tilt in degrees, failure, limiting and maximum absolute raw action. A termination, reset or tilt ≥35° counts as a failed trial even if the robot subsequently recovers. Speed, tilt and yaw summary statistics use surviving trials after the first two seconds. Late oscillation growth is a screening heuristic, not proof of stability. Push trials are reported separately from the nominal export gate.

The report exports passing candidates to `outputs/exported/` with V2-specific names, not to the hardware repo. A failed run does not delete older files; use `qualification.json` and verify the source checkpoint in the metadata. Stand accepts **zero commands only**. The all-zero test vector is for numerical parity, not a physical observation. For an upright robot the gravity slice is `[0,0,-1]`. Recheck ONNX Runtime on the Jetson, and retain external fall protection and the tilt E-stop for any hardware retest.
