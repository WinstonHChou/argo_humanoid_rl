#!/usr/bin/env python3
"""Verify DelayedDCMotorCfg no-load step response and loaded deep-crouch sag against hardware bench data."""

from __future__ import annotations

import argparse
import math

import numpy as np
import torch

import gymnasium as gym
import argo_humanoid_rl.tasks  # noqa: F401
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_rl.entrypoints.common import close_env
from isaaclab_tasks.utils import resolve_task_config


def prepare_step_cfg(cfg) -> None:
    cfg.scene.num_envs = 1
    cfg.decimation = 1  # Step at true 240 Hz (4.17 ms) to measure exact sub-step waveform
    cfg.sim.render_interval = 1
    cfg.events.actuator_gains = None
    cfg.events.add_base_mass = None
    cfg.events.com_bias_torque = None
    cfg.events.push_robot = None
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    cfg.scene.robot.spawn.rigid_props.disable_gravity = True
    cfg.scene.robot.init_state.pos = (0.0, 0.0, 0.80)
    # 9 physics steps = 37.5 ms pure dead time (bench: 38.0 ms direct, 37.1 ms ankles)
    cfg.actions.joint_pos.min_delay = 9
    cfg.actions.joint_pos.max_delay = 9


def run_step_test(cfg) -> None:
    """Measure no-load step response at true 240 Hz against hardware bench data."""
    env = gym.make("ArgoHumanoidRl-Locomotion-Argo-Sim2Real", cfg=cfg)
    try:
        uenv = env.unwrapped
        robot = uenv.scene["robot"]
        dt = uenv.sim.get_physics_dt()
        uenv.reset()

        joint_names = list(robot.joint_names)
        root_pose0 = robot.data.default_root_pose.torch.clone()
        root_vel0 = robot.data.default_root_vel.torch.clone()
        action_scale = uenv.cfg.actions.joint_pos.scale
        test_cases = [
            ("left_hip_pitch", math.radians(15.0)),
            ("left_knee_pitch", math.radians(15.0)),
            ("left_ankle_pitch", math.radians(10.0)),
            ("left_ankle_roll", math.radians(10.0)),
        ]

        print("\n=== Test 1: No-Load Step Response (240 Hz, fixed dead time = 9 steps = 37.5 ms) ===")
        print(f"{'Joint':<18} {'step(deg)':>9} {'t_dead(ms)':>10} {'tau(ms)':>9} {'10-90(r/s)':>11} {'peak_w(r/s)':>12} {'overshoot%':>11} {'ss_err(deg)':>12}")

        for jname, step_rad in test_cases:
            jidx = joint_names.index(jname)
            uenv.reset()
            zero_act = torch.zeros((1, len(joint_names)), device=uenv.device)
            for _ in range(int(0.25 / dt)):
                robot.write_root_link_pose_to_sim_index(root_pose=root_pose0)
                robot.write_root_com_velocity_to_sim_index(root_velocity=root_vel0)
                uenv.action_manager.process_action(zero_act)
                uenv.action_manager.apply_action()
                uenv.scene.write_data_to_sim()
                uenv.sim.step(render=False)
                uenv.scene.update(dt)

            q_start = float(robot.data.joint_pos.torch[0, jidx].item())
            step_act = torch.zeros((1, len(joint_names)), device=uenv.device)
            step_act[0, jidx] = step_rad / action_scale

            n_steps = int(0.60 / dt)
            qs = np.zeros(n_steps)
            qds = np.zeros(n_steps)
            for k in range(n_steps):
                robot.write_root_link_pose_to_sim_index(root_pose=root_pose0)
                robot.write_root_com_velocity_to_sim_index(root_velocity=root_vel0)
                uenv.action_manager.process_action(step_act)
                uenv.action_manager.apply_action()
                uenv.scene.write_data_to_sim()
                uenv.sim.step(render=False)
                uenv.scene.update(dt)
                qs[k] = float(robot.data.joint_pos.torch[0, jidx].item())
                qds[k] = float(robot.data.joint_vel.torch[0, jidx].item())

            t = (np.arange(n_steps) + 1) * dt
            rel = (qs - q_start) / step_rad
            t_dead = float(t[np.argmax(rel >= 0.05)]) * 1000.0 if np.any(rel >= 0.05) else float("nan")
            t_632 = float(t[np.argmax(rel >= 0.632)]) * 1000.0 if np.any(rel >= 0.632) else float("nan")
            tau_ms = t_632 - t_dead
            t_10 = float(t[np.argmax(rel >= 0.10)]) if np.any(rel >= 0.10) else float("nan")
            t_90 = float(t[np.argmax(rel >= 0.90)]) if np.any(rel >= 0.90) else float("nan")
            slew_10_90 = (0.8 * step_rad) / max(t_90 - t_10, 1e-6)
            peak_w = float(np.max(np.abs(qds)))
            overshoot = max(0.0, (float(np.max(qs)) - (q_start + step_rad)) / step_rad * 100.0)
            ss_err_deg = math.degrees(abs((q_start + step_rad) - float(np.mean(qs[-24:]))))

            print(
                f"{jname:<18} {math.degrees(step_rad):9.1f} {t_dead:10.1f} {tau_ms:9.1f} {slew_10_90:11.2f} "
                f"{peak_w:12.2f} {overshoot:11.2f} {ss_err_deg:12.3f}"
            )
    finally:
        close_env(env)


def prepare_crouch_cfg(cfg) -> None:
    cfg.scene.num_envs = 1
    cfg.events.actuator_gains = None
    cfg.events.add_base_mass = None
    cfg.events.com_bias_torque = None
    cfg.events.push_robot = None
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)


def run_crouch_sag_test(cfg) -> None:
    """Measure loaded crouch holding sag on ground at 30 Hz control rate."""
    env = gym.make("ArgoHumanoidRl-Locomotion-Argo-Sim2Real", cfg=cfg)
    try:
        uenv = env.unwrapped
        robot = uenv.scene["robot"]
        uenv.reset()

        q_cmd = robot.data.default_joint_pos.torch[0].clone()
        zero_act = torch.zeros((1, len(robot.joint_names)), device=uenv.device)

        max_qd_late = 0.0
        n_ctrl = 60  # 2.0 s at 30 Hz
        for k in range(n_ctrl):
            uenv.step(zero_act)
            if k >= 45:
                max_qd_late = max(max_qd_late, float(torch.max(torch.abs(robot.data.joint_vel.torch[0])).item()))

        q_meas = robot.data.joint_pos.torch[0]
        dq = q_cmd - q_meas
        z = float(robot.data.root_pos_w.torch[0, 2].item())
        grav = robot.data.projected_gravity_b.torch[0].cpu().numpy()
        tilt_deg = math.degrees(math.acos(np.clip(-grav[2], -1.0, 1.0)))

        print("\n=== Test 2: Loaded Standing Crouch Hold (HP=-11.5, KP=+22.9, AP=-11.5 deg @ 30 Hz) ===")
        print(f"Base z = {z:.4f} m | Torso tilt = {tilt_deg:.2f} deg | Late max |qd| = {max_qd_late:.4f} rad/s")
        print(f"{'Joint':<18} {'q_cmd(deg)':>11} {'q_meas(deg)':>12} {'sag dq(deg)':>12} {'sag dq(rad)':>12}")
        for i, jname in enumerate(robot.joint_names):
            print(
                f"{jname:<18} {math.degrees(q_cmd[i].item()):11.2f} "
                f"{math.degrees(q_meas[i].item()):12.2f} "
                f"{math.degrees(dq[i].item()):+12.3f} {dq[i].item():+12.5f}"
            )
    finally:
        close_env(env)


def main() -> None:
    import sys

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["step", "crouch"], default="step")
    add_launcher_args(parser)
    args = parser.parse_args()
    sys.argv = [sys.argv[0]]

    env_cfg, _ = resolve_task_config("ArgoHumanoidRl-Locomotion-Argo-Sim2Real", None)
    if args.mode == "step":
        prepare_step_cfg(env_cfg)
    else:
        prepare_crouch_cfg(env_cfg)

    with launch_simulation(env_cfg, args):
        if args.mode == "step":
            run_step_test(env_cfg)
        else:
            run_crouch_sag_test(env_cfg)


if __name__ == "__main__":
    main()
