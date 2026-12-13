#!/usr/bin/env python3
"""Evaluate multiple PPO RL seeds across checkpoints to plot Best Speed vs. Iteration with error bars.

Also creates a unified 4-method comparison figure (Random Search, Hill Climber, Genetic Algorithm,
and PPO RL) with mean +/- 1 SD error bars across independent runs.
"""

from __future__ import annotations

import argparse
import contextlib
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import gymnasium as gym
import argo_humanoid_rl.tasks  # noqa: F401
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_rl.entrypoints.common import close_env
from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)
from isaaclab_tasks.utils import resolve_task_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate multi-seed PPO checkpoints for speed learning curves.")
    parser.add_argument("--task", type=str, default="ArgoHumanoidRl-Locomotion-Argo-DCMotor")
    parser.add_argument("--run_dirs", nargs="+", required=True, help="List of PPO run directories (one per seed).")
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--eval_s", type=float, default=4.0)
    parser.add_argument("--cmd_vx", type=float, default=0.40)
    parser.add_argument("--out_dir", type=str, default="outputs/plots")
    add_launcher_args(parser)
    return parser.parse_args()


def _to_torch(buf) -> torch.Tensor:
    return buf.torch if hasattr(buf, "torch") else buf


def list_checkpoints(run_dir: Path) -> list[tuple[int, Path]]:
    ckpts: list[tuple[int, Path]] = []
    for p in run_dir.glob("model_*.pt"):
        m = re.match(r"model_(\d+)\.pt$", p.name)
        if m:
            ckpts.append((int(m.group(1)), p))
    ckpts.sort(key=lambda x: x[0])
    return ckpts


def eval_checkpoint_speed(env, wrapped_env, runner, ckpt_path: Path, eval_steps: int, step_dt: float) -> tuple[float, float]:
    """Evaluate sustained forward speed (m/s) and survival fraction for one PPO checkpoint."""
    runner.load(str(ckpt_path.resolve()))
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    unwrapped = env.unwrapped
    robot = unwrapped.scene["robot"]
    device = unwrapped.device
    num_envs = unwrapped.num_envs

    obs = wrapped_env.get_observations()
    env.reset()
    obs = wrapped_env.get_observations()

    env_origins = _to_torch(unwrapped.scene.env_origins)
    init_x = _to_torch(robot.data.root_pos_w)[:, 0] - env_origins[:, 0]
    alive = torch.ones(num_envs, device=device, dtype=torch.bool)
    alive_steps = torch.zeros(num_envs, device=device, dtype=torch.float32)
    x_last_alive = torch.zeros(num_envs, device=device, dtype=torch.float32)

    with torch.inference_mode():
        for _ in range(eval_steps):
            actions = policy(obs)
            obs, _, _, _ = wrapped_env.step(actions)
            root_pos = _to_torch(robot.data.root_pos_w)
            proj_g = _to_torch(robot.data.projected_gravity_b)
            upright = (proj_g[:, 2] < -0.55) & (root_pos[:, 2] > 0.28)
            alive = alive & upright
            dx = (root_pos[:, 0] - env_origins[:, 0]) - init_x
            x_last_alive = torch.where(alive, dx, x_last_alive)
            alive_steps = alive_steps + alive.float()

    eval_s = eval_steps * step_dt
    surv_frac = alive_steps / float(eval_steps)
    eff_speed = torch.clamp(x_last_alive / eval_s, min=0.0)
    sustained_speed = torch.where(alive, eff_speed, (surv_frac**2) * eff_speed * 0.5)
    return float(sustained_speed.mean().item()), float(alive.float().mean().item())


def load_tb_reward(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    ea = EventAccumulator(str(run_dir))
    ea.Reload()
    events = ea.Scalars("Train/mean_reward")
    steps = np.array([e.step for e in events], dtype=np.int32)
    vals = np.array([e.value for e in events], dtype=np.float32)
    return steps, vals


def main() -> None:
    import sys

    args = parse_args()
    sys.argv = [sys.argv[0]]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dirs = [Path(p) for p in args.run_dirs]

    # Collect common checkpoint iteration grid across seeds (map 799->800, 699->700 cleanly)
    per_run_ckpts = [list_checkpoints(d) for d in run_dirs]
    # Keep standard multiples of 100 plus final checkpoint normalized to nearest 100 if off by 1
    def norm_iter(it: int) -> int:
        return it + 1 if (it + 1) % 100 == 0 else it

    iter_sets = [set(norm_iter(it) for it, _ in ckpts) for ckpts in per_run_ckpts]
    common_iters = sorted(set.intersection(*iter_sets))
    print(f"[eval_ppo_curve] {len(run_dirs)} runs, common checkpoint iterations: {common_iters}")

    installed_version = check_rsl_rl_version()
    env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", play_mode=True)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.episode_length_s = max(10.0, args.eval_s + 2.0)
    if hasattr(env_cfg.observations, "policy"):
        env_cfg.observations.policy.enable_corruption = False
    if hasattr(env_cfg.events, "push_robot"):
        env_cfg.events.push_robot = None
    if hasattr(env_cfg.events, "reset_base") and env_cfg.events.reset_base is not None:
        env_cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
    if hasattr(env_cfg.terminations, "base_contact"):
        env_cfg.terminations.base_contact = None
    if hasattr(env_cfg.terminations, "bad_orientation"):
        env_cfg.terminations.bad_orientation = None
    if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "base_velocity"):
        env_cfg.commands.base_velocity.ranges.lin_vel_x = (args.cmd_vx, args.cmd_vx)
        env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
        env_cfg.commands.base_velocity.resampling_time_range = (100.0, 100.0)

    n_runs = len(run_dirs)
    n_pts = len(common_iters)
    raw_speeds = np.zeros((n_runs, n_pts), dtype=np.float32)
    best_speeds = np.zeros((n_runs, n_pts), dtype=np.float32)
    survs = np.zeros((n_runs, n_pts), dtype=np.float32)

    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
        env = gym.make(args.task, cfg=env_cfg)
        cleanup.callback(lambda: close_env(env))
        wrapped_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(wrapped_env, agent_cfg)
        step_dt = float(env.unwrapped.step_dt)
        eval_steps = int(round(args.eval_s / step_dt))

        for r_idx, ckpts in enumerate(per_run_ckpts):
            ckpt_map = {norm_iter(it): p for it, p in ckpts}
            running_best = 0.0
            for c_idx, it in enumerate(common_iters):
                spd, surv = eval_checkpoint_speed(env, wrapped_env, runner, ckpt_map[it], eval_steps, step_dt)
                running_best = max(running_best, spd)
                raw_speeds[r_idx, c_idx] = spd
                best_speeds[r_idx, c_idx] = running_best
                survs[r_idx, c_idx] = surv
                print(
                    f"  seed {r_idx + 1} | iter {it:4d} | speed={spd:.3f} m/s (best={running_best:.3f}) | surv={surv*100:5.1f}%"
                )

    # Parse TensorBoard reward curves on a shared iteration grid
    tb_curves = [load_tb_reward(d) for d in run_dirs]
    max_tb_step = min(int(s[-1]) for s, _ in tb_curves)
    tb_grid = np.arange(0, max_tb_step + 1, 5, dtype=np.int32)
    tb_rew = np.stack([np.interp(tb_grid, s, v) for s, v in tb_curves], axis=0)

    iters_arr = np.array(common_iters, dtype=np.int32)
    np.savez(
        out_dir / "ppo_learning_curves.npz",
        iters=iters_arr,
        raw_speeds=raw_speeds,
        best_speeds=best_speeds,
        survs=survs,
        tb_grid=tb_grid,
        tb_rew=tb_rew,
    )

    # --- Figure 1: PPO Multi-Seed Learning Curve (Best Speed + Mean Reward with +/- 1 SD) ---
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=200)
    mean_b = best_speeds.mean(axis=0)
    std_b = best_speeds.std(axis=0, ddof=1) if n_runs > 1 else np.zeros_like(mean_b)

    ax = axes[0]
    for r in range(n_runs):
        ax.plot(iters_arr, best_speeds[r], color="#2563eb", alpha=0.30, lw=1.1)
    ax.plot(iters_arr, mean_b, color="#2563eb", lw=2.5, label=f"PPO Mean (final: {mean_b[-1]:.3f} ± {std_b[-1]:.3f} m/s)")
    ax.fill_between(iters_arr, np.maximum(0.0, mean_b - std_b), mean_b + std_b, color="#2563eb", alpha=0.18, label="±1 SD")
    ax.errorbar(iters_arr, mean_b, yerr=std_b, fmt="o", color="#2563eb", markersize=5.5, capsize=4, elinewidth=1.3)
    ax.axhline(args.cmd_vx, color="#dc2626", ls="--", lw=1.2, label=f"Target cmd vx ({args.cmd_vx:.2f} m/s)")
    ax.set_xlabel("PPO Training Iteration", fontsize=10.5)
    ax.set_ylabel(f"Best Sustained Forward Speed ({args.eval_s:.0f} s, m/s)", fontsize=10.5)
    ax.set_title(f"PPO (RL) Forward Speed Learning Curve ({n_runs} Seeds)", fontsize=11.5, fontweight="bold")
    ax.set_ylim(0, max(args.cmd_vx * 1.15, float(np.max(mean_b + std_b)) * 1.12))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.8)

    ax = axes[1]
    mean_r = tb_rew.mean(axis=0)
    std_r = tb_rew.std(axis=0, ddof=1) if n_runs > 1 else np.zeros_like(mean_r)
    for r in range(n_runs):
        ax.plot(tb_grid, tb_rew[r], color="#7c3aed", alpha=0.28, lw=1.0)
    ax.plot(tb_grid, mean_r, color="#7c3aed", lw=2.4, label=f"Mean Reward (final: {mean_r[-1]:.1f} ± {std_r[-1]:.1f})")
    ax.fill_between(tb_grid, mean_r - std_r, mean_r + std_r, color="#7c3aed", alpha=0.18, label="±1 SD")
    eb = np.linspace(0, len(tb_grid) - 1, 8, dtype=int)
    ax.errorbar(tb_grid[eb], mean_r[eb], yerr=std_r[eb], fmt="s", color="#7c3aed", markersize=4.5, capsize=3.5, elinewidth=1.1)
    ax.set_xlabel("PPO Training Iteration", fontsize=10.5)
    ax.set_ylabel("Mean Episode Reward", fontsize=10.5)
    ax.set_title(f"PPO (RL) Episode Reward Convergence ({n_runs} Seeds)", fontsize=11.5, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.8)

    fig.suptitle(
        "Closed-Loop Reinforcement Learning (PPO) — HTD-35H DC Motor Model",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "learning_curves_rl.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_dir / 'learning_curves_rl.png'}")

    # --- Figure 2: Unified 4-Method Comparison (RS, HC, GA, PPO RL) on Normalized Progress ---
    cpg_path = out_dir / "gait_opt_results.npz"
    if cpg_path.exists():
        cpg = np.load(cpg_path)
        cpg_iters = cpg["iters"]
        cpg_frac = (cpg_iters - 1) / float(cpg_iters[-1] - 1) * 100.0
        rl_frac = iters_arr / float(iters_arr[-1]) * 100.0

        fig2, axes2 = plt.subplots(1, 2, figsize=(14.0, 5.0), dpi=200, gridspec_kw={"width_ratios": [1.55, 1.0]})

        ax = axes2[0]
        series = [
            ("Random Search (CPG, 5 seeds)", cpg_frac, cpg["rs_hist_spd"], "#64748b", "o"),
            ("Hill Climber (CPG, 5 seeds)", cpg_frac, cpg["hc_hist_spd"], "#f97316", "s"),
            ("Genetic Algorithm (CPG, 5 seeds)", cpg_frac, cpg["ga_hist_spd"], "#10b981", "^"),
            (f"PPO RL Closed-Loop ({n_runs} seeds)", rl_frac, best_speeds, "#2563eb", "D"),
        ]
        for label, x_pct, arr, color, marker in series:
            m = arr.mean(axis=0)
            s = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(m)
            ax.plot(x_pct, m, color=color, lw=2.4, label=f"{label}: {m[-1]:.3f} ± {s[-1]:.3f} m/s")
            ax.fill_between(x_pct, np.maximum(0.0, m - s), m + s, color=color, alpha=0.14)
            idx = np.linspace(0, len(x_pct) - 1, min(9, len(x_pct)), dtype=int)
            ax.errorbar(x_pct[idx], m[idx], yerr=s[idx], fmt=marker, color=color, markersize=5, capsize=3.2, elinewidth=1.2)
        ax.set_xlabel("Optimization Progress (% of Budget: 120 CPG Iters / 700 PPO Iters)", fontsize=10)
        ax.set_ylabel("Best Sustained Forward Speed (m/s)", fontsize=10.5)
        ax.set_title("Learning Curves Across All 4 Optimization Methods (±1 SD)", fontsize=11.5, fontweight="bold")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 0.48)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=8.5, frameon=True)

        # Panel B: Final Best Speed Bar Chart with +/- 1 SD error bars
        ax = axes2[1]
        short_names = ["Random\nSearch", "Hill\nClimber", "Genetic\nAlgorithm", "PPO RL\n(Closed-Loop)"]
        means = [arr.mean(axis=0)[-1] for _, _, arr, _, _ in series]
        stds = [arr.std(axis=0, ddof=1)[-1] if arr.shape[0] > 1 else 0.0 for _, _, arr, _, _ in series]
        cols = [c for _, _, _, c, _ in series]
        bars = ax.bar(short_names, means, yerr=stds, capsize=6, color=cols, width=0.56, edgecolor="#0f172a", lw=0.8)
        for b, m, s in zip(bars, means, stds):
            ax.text(b.get_x() + b.get_width() / 2, m + s + 0.015, f"{m:.3f}\n±{s:.3f}", ha="center", fontsize=8.5, fontweight="bold")
        ax.set_ylabel("Final Best Forward Speed (m/s)", fontsize=10.5)
        ax.set_title("Final Performance & Consistency", fontsize=11.5, fontweight="bold")
        ax.set_ylim(0, 0.50)
        ax.grid(axis="y", alpha=0.3)

        fig2.suptitle(
            "Argo 10-DOF Biped: Open-Loop CPG Optimization vs. Closed-Loop PPO RL (HTD-35H)",
            fontsize=13,
            fontweight="bold",
            y=1.02,
        )
        fig2.tight_layout()
        fig2.savefig(out_dir / "learning_curves_all_methods.png", bbox_inches="tight")
        plt.close(fig2)
        print(f"Saved: {out_dir / 'learning_curves_all_methods.png'}")


if __name__ == "__main__":
    main()
