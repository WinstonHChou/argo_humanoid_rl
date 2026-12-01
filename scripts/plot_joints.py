#!/usr/bin/env python3
"""Roll out a trained Argo RSL-RL policy and plot non-ankle motor joint kinematics & torques.

Plots joint angle (actual + desired target), angular velocity, and applied torque vs. time
for all 6 non-ankle joints (left/right hip roll, hip pitch, knee pitch), along with optional
base trajectory & foot contact diagnostics and an .npz telemetry dump for comparisons.
"""

from __future__ import annotations

import argparse
import contextlib
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import gymnasium as gym
import argo_humanoid_rl.tasks  # noqa: F401  (registers Argo gym tasks)
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_rl.entrypoints.common import close_env
from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)
from isaaclab_tasks.utils import resolve_task_config

HTD35H_TORQUE_LIMIT = 3.43  # N*m
HTD35H_VEL_LIMIT = 5.2  # rad/s

NON_ANKLE_ORDER = [
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee_pitch",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee_pitch",
]

PRETTY_NAMES = {
    "left_hip_roll": "Left Hip Roll",
    "left_hip_pitch": "Left Hip Pitch",
    "left_knee_pitch": "Left Knee Pitch",
    "right_hip_roll": "Right Hip Roll",
    "right_hip_pitch": "Right Hip Pitch",
    "right_knee_pitch": "Right Knee Pitch",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Roll out Argo policy and plot joint telemetry.")
    parser.add_argument("--task", type=str, default="ArgoHumanoidRl-Locomotion-Argo")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--duration_s", type=float, default=5.0, help="Rollout duration to plot (after warmup).")
    parser.add_argument("--warmup_s", type=float, default=1.0, help="Initial settle duration before recording.")
    parser.add_argument("--cmd_vx", type=float, default=None, help="Override constant forward velocity command (m/s).")
    parser.add_argument("--cmd_vy", type=float, default=None, help="Override constant lateral velocity command (m/s).")
    parser.add_argument("--cmd_wz", type=float, default=None, help="Override constant yaw rate command (rad/s).")
    parser.add_argument("--out_dir", type=str, default="outputs/plots")
    parser.add_argument("--prefix", type=str, default="baseline_walk")
    parser.add_argument("--title", type=str, default="Argo Baseline Walk (vx = 0.5 m/s)")
    parser.add_argument("--disable_pushes", action="store_true", help="Disable interval push disturbances during eval.")
    add_launcher_args(parser)
    return parser.parse_args()


def _to_np(buf) -> np.ndarray:
    t = buf.torch if hasattr(buf, "torch") else buf
    return t.detach().cpu().numpy()


def main() -> None:
    import sys

    args = parse_args()
    sys.argv = [sys.argv[0]]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    installed_version = check_rsl_rl_version()
    env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", play_mode=True)
    env_cfg.scene.num_envs = args.num_envs
    # Disable observation noise during deterministic telemetry rollout
    if hasattr(env_cfg.observations, "policy"):
        env_cfg.observations.policy.enable_corruption = False
    # Optionally lock velocity commands to a clean steady-state target
    if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "base_velocity"):
        if args.cmd_vx is not None or args.cmd_vy is not None or args.cmd_wz is not None:
            vx = 0.0 if args.cmd_vx is None else args.cmd_vx
            vy = 0.0 if args.cmd_vy is None else args.cmd_vy
            wz = 0.0 if args.cmd_wz is None else args.cmd_wz
            env_cfg.commands.base_velocity.ranges.lin_vel_x = (vx, vx)
            env_cfg.commands.base_velocity.ranges.lin_vel_y = (vy, vy)
            env_cfg.commands.base_velocity.ranges.ang_vel_z = (wz, wz)
            env_cfg.commands.base_velocity.rel_standing_envs = 0.0
            env_cfg.commands.base_velocity.resampling_time_range = (100.0, 100.0)
    if args.disable_pushes and hasattr(env_cfg, "events") and hasattr(env_cfg.events, "push_robot"):
        env_cfg.events.push_robot = None

    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
        env = gym.make(args.task, cfg=env_cfg)
        cleanup.callback(lambda: close_env(env))

        wrapped_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(wrapped_env, agent_cfg)
        runner.load(os.path.abspath(args.checkpoint))
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        unwrapped = env.unwrapped
        robot = unwrapped.scene["robot"]
        contact_sensor = unwrapped.scene.sensors["contact_forces"]
        joint_names = list(robot.data.joint_names)
        print("[INFO] Robot joints:", joint_names)

        dt = unwrapped.step_dt
        warmup_steps = int(round(args.warmup_s / dt))
        record_steps = int(round(args.duration_s / dt))

        # Locate foot sensor indices for contact logging
        foot_ids, foot_names = contact_sensor.find_bodies(["left_feet", "right_feet"], preserve_order=True)
        print("[INFO] Foot bodies:", foot_names, foot_ids)

        obs = wrapped_env.get_observations()
        survived_all = np.ones(args.num_envs, dtype=bool)

        for _ in range(warmup_steps):
            with torch.inference_mode():
                actions = policy(obs)
                obs, _, dones, _ = wrapped_env.step(actions)
                policy.reset(dones)

        # Record telemetry across all envs so we can pick a clean non-resetting env
        n_j = len(joint_names)
        times = np.arange(record_steps, dtype=np.float32) * dt
        q_log = np.zeros((record_steps, args.num_envs, n_j), dtype=np.float32)
        q_des_log = np.zeros((record_steps, args.num_envs, n_j), dtype=np.float32)
        qd_log = np.zeros((record_steps, args.num_envs, n_j), dtype=np.float32)
        tau_log = np.zeros((record_steps, args.num_envs, n_j), dtype=np.float32)
        tau_comp_log = np.zeros((record_steps, args.num_envs, n_j), dtype=np.float32)
        root_pos_log = np.zeros((record_steps, args.num_envs, 3), dtype=np.float32)
        root_vel_log = np.zeros((record_steps, args.num_envs, 3), dtype=np.float32)
        foot_fz_log = np.zeros((record_steps, args.num_envs, len(foot_ids)), dtype=np.float32)
        done_log = np.zeros((record_steps, args.num_envs), dtype=bool)

        for t in range(record_steps):
            with torch.inference_mode():
                actions = policy(obs)
                obs, _, dones, _ = wrapped_env.step(actions)
                policy.reset(dones)

            q_log[t] = _to_np(robot.data.joint_pos)
            q_des_log[t] = _to_np(robot.data.joint_pos_target)
            qd_log[t] = _to_np(robot.data.joint_vel)
            tau_log[t] = _to_np(robot.data.applied_torque)
            tau_comp_log[t] = _to_np(robot.data.computed_torque)
            root_pos_log[t] = _to_np(robot.data.root_pos_w)
            root_vel_log[t] = _to_np(robot.data.root_lin_vel_b)
            forces = _to_np(contact_sensor.data.net_normal_forces_w)
            foot_fz_log[t] = np.linalg.norm(forces[:, foot_ids, :], axis=-1)
            d_np = dones.detach().cpu().numpy().astype(bool)
            done_log[t] = d_np
            survived_all &= ~d_np

        # Check whether applied_torque is populated; fall back to PD estimate if zero
        if np.max(np.abs(tau_log)) > 1e-6:
            torque_used = tau_log
            torque_source = "applied_torque"
        elif np.max(np.abs(tau_comp_log)) > 1e-6:
            torque_used = tau_comp_log
            torque_source = "computed_torque"
        else:
            kp = _to_np(robot.data.joint_stiffness)
            kd = _to_np(robot.data.joint_damping)
            torque_used = np.clip(kp[None, :, :] * (q_des_log - q_log) - kd[None, :, :] * qd_log, -HTD35H_TORQUE_LIMIT, HTD35H_TORQUE_LIMIT)
            torque_source = "implicit_pd_estimate"
        print(f"[INFO] Torque source: {torque_source} (max |tau| = {np.max(np.abs(torque_used)):.3f} N*m)")

        # Pick first environment that did not reset during recording
        clean_envs = np.where(survived_all)[0]
        env_idx = int(clean_envs[0]) if len(clean_envs) > 0 else 0
        print(f"[INFO] Clean envs without reset: {len(clean_envs)}/{args.num_envs}; plotting env {env_idx}")

        # Save raw telemetry
        npz_path = out_dir / f"{args.prefix}_telemetry.npz"
        np.savez(
            npz_path,
            times=times,
            joint_names=np.array(joint_names),
            q=q_log[:, env_idx],
            q_des=q_des_log[:, env_idx],
            qd=qd_log[:, env_idx],
            tau=torque_used[:, env_idx],
            root_pos=root_pos_log[:, env_idx],
            root_vel_b=root_vel_log[:, env_idx],
            foot_fz=foot_fz_log[:, env_idx],
            survival_rate=float(np.mean(survived_all)),
            mean_vx=float(np.mean(root_vel_log[:, clean_envs if len(clean_envs) else [env_idx], 0])),
            torque_source=torque_source,
        )
        print(f"[INFO] Saved telemetry: {npz_path}")

        # Map the 6 non-ankle joints
        sel_indices = [joint_names.index(name) for name in NON_ANKLE_ORDER]
        sel_q = q_log[:, env_idx, :][:, sel_indices]
        sel_q_des = q_des_log[:, env_idx, :][:, sel_indices]
        sel_qd = qd_log[:, env_idx, :][:, sel_indices]
        sel_tau = torque_used[:, env_idx, :][:, sel_indices]

        # Print summary table for report
        print("\n=== Non-Ankle Motor Joint Telemetry Summary ===")
        print(f"{'Joint':<20} {'Angle Range (rad)':<22} {'Peak |Vel| (rad/s)':<20} {'Peak |Tau| (N*m)':<18} {'RMS Tau (N*m)':<14}")
        for i, jn in enumerate(NON_ANKLE_ORDER):
            q_min, q_max = sel_q[:, i].min(), sel_q[:, i].max()
            v_pk = np.max(np.abs(sel_qd[:, i]))
            t_pk = np.max(np.abs(sel_tau[:, i]))
            t_rms = np.sqrt(np.mean(sel_tau[:, i] ** 2))
            print(f"{jn:<20} [{q_min:+.3f}, {q_max:+.3f}]        {v_pk:6.3f} ({100*v_pk/HTD35H_VEL_LIMIT:4.1f}%)     {t_pk:6.3f} ({100*t_pk/HTD35H_TORQUE_LIMIT:4.1f}%)   {t_rms:6.3f}")

        # --- Figure 1: 3x2 grid (Left vs Right, rows = Angle / Velocity / Torque) ---
        plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
        fig, axes = plt.subplots(3, 2, figsize=(13, 9.5), sharex=True)
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]  # hip_roll, hip_pitch, knee_pitch
        joint_labels = ["Hip Roll", "Hip Pitch", "Knee Pitch"]

        for side_col, (side_title, offset) in enumerate([("Left Leg Motors", 0), ("Right Leg Motors", 3)]):
            # Row 0: Joint Angles (actual solid, desired dashed)
            ax = axes[0, side_col]
            for k in range(3):
                idx = offset + k
                ax.plot(times, sel_q[:, idx], color=colors[k], lw=1.8, label=f"{joint_labels[k]} (actual)")
                ax.plot(times, sel_q_des[:, idx], color=colors[k], lw=1.1, ls="--", alpha=0.75, label=f"{joint_labels[k]} (target)")
            ax.set_title(side_title, fontweight="bold")
            if side_col == 0:
                ax.set_ylabel("Joint Angle (rad)")
            ax.legend(loc="upper right", fontsize=7.5, ncol=2)

            # Row 1: Joint Velocity
            ax = axes[1, side_col]
            for k in range(3):
                idx = offset + k
                ax.plot(times, sel_qd[:, idx], color=colors[k], lw=1.6, label=joint_labels[k])
            ax.axhline(HTD35H_VEL_LIMIT, color="red", ls=":", lw=1.1, label="HTD-35H limit (±5.2)")
            ax.axhline(-HTD35H_VEL_LIMIT, color="red", ls=":", lw=1.1)
            if side_col == 0:
                ax.set_ylabel("Joint Velocity (rad/s)")
            ax.legend(loc="upper right", fontsize=8)

            # Row 2: Joint Torque
            ax = axes[2, side_col]
            for k in range(3):
                idx = offset + k
                ax.plot(times, sel_tau[:, idx], color=colors[k], lw=1.6, label=joint_labels[k])
            ax.axhline(HTD35H_TORQUE_LIMIT, color="red", ls=":", lw=1.1, label="HTD-35H stall (±3.43)")
            ax.axhline(-HTD35H_TORQUE_LIMIT, color="red", ls=":", lw=1.1)
            ax.set_xlabel("Time (s)")
            if side_col == 0:
                ax.set_ylabel("Joint Torque (N·m)")
            ax.legend(loc="upper right", fontsize=8)

        fig.suptitle(f"{args.title} — Non-Ankle Motor Joints (Angle, Speed, Torque)", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.965])
        joint_plot_path = out_dir / f"{args.prefix}_joints.png"
        fig.savefig(joint_plot_path, dpi=200)
        plt.close(fig)
        print(f"[INFO] Saved joint plot: {joint_plot_path}")

        # --- Figure 2: Base trajectory (CoM height, base velocity, foot ground contact force) ---
        fig2, axes2 = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
        axes2[0].plot(times, root_pos_log[:, env_idx, 2], color="#1f77b4", lw=1.8)
        axes2[0].set_ylabel("Base Height z (m)")
        axes2[0].set_title(f"{args.title} — Base Kinematics & Foot Contact", fontweight="bold")

        axes2[1].plot(times, root_vel_log[:, env_idx, 0], label="vx (forward)", lw=1.7)
        axes2[1].plot(times, root_vel_log[:, env_idx, 1], label="vy (lateral)", lw=1.4, alpha=0.8)
        axes2[1].plot(times, root_vel_log[:, env_idx, 2], label="vz (vertical)", lw=1.4, alpha=0.8)
        if args.cmd_vx is not None and abs(args.cmd_vx) > 1e-6:
            axes2[1].axhline(args.cmd_vx, color="#1f77b4", ls="--", lw=1.2, label=f"cmd vx ({args.cmd_vx:.2f} m/s)")
        if args.cmd_vy is not None and abs(args.cmd_vy) > 1e-6:
            axes2[1].axhline(args.cmd_vy, color="#ff7f0e", ls="--", lw=1.2, label=f"cmd vy ({args.cmd_vy:.2f} m/s)")
        axes2[1].set_ylabel("Base Linear Vel (m/s)")
        axes2[1].legend(loc="upper right", ncol=2, fontsize=8.5)

        axes2[2].plot(times, foot_fz_log[:, env_idx, 0], label="Left foot normal force", lw=1.5)
        axes2[2].plot(times, foot_fz_log[:, env_idx, 1], label="Right foot normal force", lw=1.5)
        axes2[2].set_ylabel("Ground Contact |F| (N)")
        axes2[2].set_xlabel("Time (s)")
        axes2[2].legend(loc="upper right", fontsize=8.5)

        fig2.tight_layout()
        base_plot_path = out_dir / f"{args.prefix}_base.png"
        fig2.savefig(base_plot_path, dpi=200)
        plt.close(fig2)
        print(f"[INFO] Saved base plot: {base_plot_path}")


if __name__ == "__main__":
    main()
