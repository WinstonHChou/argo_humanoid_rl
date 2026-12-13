#!/usr/bin/env python3
"""GPU-vectorized CPG gait parameter optimization for Argo (HTD-35H DC motor model).

Compares three derivative-free gait optimizers under identical per-iteration evaluation budgets:
  1. Random Search (RS)
  2. (1 + lambda) Hill Climber (HC)
  3. Genetic Algorithm (GA)

All three methods and all random seeds execute concurrently in a single vectorized Isaac Lab
simulation using ARGO_HUMANOID_DCMOTOR_CFG (3.43 N*m stall, 5.2 rad/s no-load).
Outputs:
  - outputs/plots/gait_opt_results.npz       (raw per-seed speed curves + best parameters)
  - outputs/plots/learning_curves_cpg.png    (mean +/- 1 SD error-bar curves for RS, HC, GA)
  - outputs/plots/learning_curves_split.png  (individual panels for RS, HC, GA with error bars)
"""

from __future__ import annotations

import argparse
import contextlib
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import gymnasium as gym
import argo_humanoid_rl.tasks  # noqa: F401
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_rl.entrypoints.common import close_env
from isaaclab_tasks.utils import resolve_task_config

# 13-parameter symmetric bipedal CPG (all angles in rad, freq in Hz):
#  0: freq               [0.8, 3.0]   stepping frequency (Hz)
#  1: hip_roll_amp       [-0.25, 0.25] lateral weight-shift sway amplitude
#  2: hip_roll_offset    [-0.08, 0.14] outward leg stance width bias (-L, +R)
#  3: ankle_roll_amp     [-0.25, 0.25] ankle counter-roll amplitude (same sign L/R)
#  4: hip_pitch_amp      [-0.45, 0.45] fore-aft hip swing amplitude (anti-phase L/R)
#  5: hip_pitch_phase    [-pi, pi]    hip pitch phase relative to lateral sway
#  6: hip_pitch_offset   [-0.25, 0.25] torso forward/back pitch trim
#  7: knee_amp           [-0.45, 0.45] knee flexion/extension amplitude (anti-phase L/R)
#  8: knee_phase         [-pi, pi]    knee phase relative to lateral sway
#  9: knee_offset        [-0.20, 0.25] crouch depth trim
# 10: ankle_pitch_amp    [-0.30, 0.30] ankle pitch oscillation (anti-phase L/R)
# 11: ankle_pitch_phase  [-pi, pi]    ankle pitch phase
# 12: ankle_pitch_offset [-0.20, 0.20] ankle pitch lean trim
PARAM_NAMES = [
    "freq",
    "hip_roll_amp",
    "hip_roll_offset",
    "ankle_roll_amp",
    "hip_pitch_amp",
    "hip_pitch_phase",
    "hip_pitch_offset",
    "knee_amp",
    "knee_phase",
    "knee_offset",
    "ankle_pitch_amp",
    "ankle_pitch_phase",
    "ankle_pitch_offset",
]

PARAM_LOW = np.array(
    [0.8, -0.25, -0.08, -0.25, -0.45, -np.pi, -0.25, -0.45, -np.pi, -0.20, -0.30, -np.pi, -0.20],
    dtype=np.float32,
)
PARAM_HIGH = np.array(
    [3.0, 0.25, 0.14, 0.25, 0.45, np.pi, 0.25, 0.45, np.pi, 0.25, 0.30, np.pi, 0.20],
    dtype=np.float32,
)
DIM = len(PARAM_NAMES)
PHASE_INDICES = [5, 8, 11]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimize Argo bipedal CPG gait with RS, HC, and GA.")
    parser.add_argument("--task", type=str, default="ArgoHumanoidRl-Locomotion-Argo-DCMotor")
    parser.add_argument("--num_seeds", type=int, default=5, help="Independent random seeds per optimizer.")
    parser.add_argument("--pop_size", type=int, default=32, help="Candidates evaluated per iteration per seed.")
    parser.add_argument("--num_iters", type=int, default=80, help="Optimization iterations.")
    parser.add_argument("--eval_s", type=float, default=4.0, help="Rollout horizon per candidate (seconds).")
    parser.add_argument("--out_dir", type=str, default="outputs/plots")
    add_launcher_args(parser)
    return parser.parse_args()


def _to_torch(buf) -> torch.Tensor:
    return buf.torch if hasattr(buf, "torch") else buf


def sample_uniform(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    u = rng.uniform(0.0, 1.0, size=shape).astype(np.float32)
    return PARAM_LOW + u * (PARAM_HIGH - PARAM_LOW)


def clip_and_wrap(params: np.ndarray) -> np.ndarray:
    out = params.copy()
    for idx in PHASE_INDICES:
        out[..., idx] = ((out[..., idx] + np.pi) % (2.0 * np.pi)) - np.pi
    return np.clip(out, PARAM_LOW, PARAM_HIGH)


def build_cpg_actions(
    params_t: torch.Tensor,
    t_s: float,
    joint_idx: dict[str, int],
    num_joints: int,
) -> torch.Tensor:
    """Compute target joint-angle deltas (rad around default crouch) for all envs at time t_s."""
    n = params_t.shape[0]
    actions = torch.zeros((n, num_joints), device=params_t.device, dtype=torch.float32)
    # Smooth 0.25 s amplitude ramp-in to avoid sudden t=0 impulse
    ramp = min(1.0, t_s / 0.25)

    freq = params_t[:, 0]
    omega_t = (2.0 * np.pi * t_s) * freq
    sin_l = torch.sin(omega_t)
    sin_r = -sin_l  # pi phase shift

    hip_roll_sway = ramp * params_t[:, 1] * sin_l
    hip_roll_off = ramp * params_t[:, 2]
    ankle_roll_sway = ramp * params_t[:, 3] * sin_l

    hip_pitch_l = ramp * (params_t[:, 6] + params_t[:, 4] * torch.sin(omega_t + params_t[:, 5]))
    hip_pitch_r = ramp * (params_t[:, 6] + params_t[:, 4] * torch.sin(omega_t + np.pi + params_t[:, 5]))

    knee_l = ramp * (params_t[:, 9] + params_t[:, 7] * torch.sin(omega_t + params_t[:, 8]))
    knee_r = ramp * (params_t[:, 9] + params_t[:, 7] * torch.sin(omega_t + np.pi + params_t[:, 8]))

    ankle_pitch_l = ramp * (params_t[:, 12] + params_t[:, 10] * torch.sin(omega_t + params_t[:, 11]))
    ankle_pitch_r = ramp * (params_t[:, 12] + params_t[:, 10] * torch.sin(omega_t + np.pi + params_t[:, 11]))

    actions[:, joint_idx["left_hip_roll"]] = hip_roll_sway - hip_roll_off
    actions[:, joint_idx["right_hip_roll"]] = hip_roll_sway + hip_roll_off
    actions[:, joint_idx["left_ankle_roll"]] = ankle_roll_sway
    actions[:, joint_idx["right_ankle_roll"]] = ankle_roll_sway
    actions[:, joint_idx["left_hip_pitch"]] = hip_pitch_l
    actions[:, joint_idx["right_hip_pitch"]] = hip_pitch_r
    actions[:, joint_idx["left_knee_pitch"]] = knee_l
    actions[:, joint_idx["right_knee_pitch"]] = knee_r
    actions[:, joint_idx["left_ankle_pitch"]] = ankle_pitch_l
    actions[:, joint_idx["right_ankle_pitch"]] = ankle_pitch_r
    return actions


def evaluate_batch(
    env,
    params_np: np.ndarray,
    joint_idx: dict[str, int],
    eval_steps: int,
    step_dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a full batch of candidate CPG vectors in parallel.

    Returns:
        fitness:   (N,) optimization score (m/s, discounted if the robot falls early)
        eff_speed: (N,) physical forward speed over full horizon = x_last_alive / eval_s (m/s)
        surv_frac: (N,) fraction of horizon spent upright in [0, 1]
    """
    unwrapped = env.unwrapped
    robot = unwrapped.scene["robot"]
    device = unwrapped.device
    num_envs = unwrapped.num_envs
    num_joints = len(robot.joint_names)

    params_t = torch.as_tensor(params_np, device=device, dtype=torch.float32)
    env.reset()

    env_origins = _to_torch(unwrapped.scene.env_origins)
    init_x = _to_torch(robot.data.root_pos_w)[:, 0] - env_origins[:, 0]
    alive = torch.ones(num_envs, device=device, dtype=torch.bool)
    alive_steps = torch.zeros(num_envs, device=device, dtype=torch.float32)
    x_last_alive = torch.zeros(num_envs, device=device, dtype=torch.float32)
    y_last_alive = torch.zeros(num_envs, device=device, dtype=torch.float32)

    with torch.inference_mode():
        for step in range(eval_steps):
            t_s = step * step_dt
            actions = build_cpg_actions(params_t, t_s, joint_idx, num_joints)
            env.step(actions)

            root_pos = _to_torch(robot.data.root_pos_w)
            proj_g = _to_torch(robot.data.projected_gravity_b)
            # Upright check: torso tilt < ~57 deg (cos(57 deg) ~= 0.54) and CoM above 0.28 m
            upright = (proj_g[:, 2] < -0.55) & (root_pos[:, 2] > 0.28)
            alive = alive & upright

            dx = (root_pos[:, 0] - env_origins[:, 0]) - init_x
            dy = root_pos[:, 1] - env_origins[:, 1]
            x_last_alive = torch.where(alive, dx, x_last_alive)
            y_last_alive = torch.where(alive, dy, y_last_alive)
            alive_steps = alive_steps + alive.float()

    eval_s = eval_steps * step_dt
    surv_frac = alive_steps / float(eval_steps)
    # True average forward speed over the full evaluation horizon (m/s)
    eff_speed = torch.clamp(x_last_alive / eval_s, min=0.0)
    # Sustained forward speed (m/s): full forward speed when upright for the entire horizon;
    # early falls are discounted by surv_frac^2 so lunge-and-fall never beats sustained walking.
    sustained_speed = torch.where(alive, eff_speed, (surv_frac**2) * eff_speed * 0.5)
    # Use sustained_speed directly as fitness so plotted best-speed curves are strictly monotonic.
    fitness = sustained_speed

    return (
        fitness.detach().cpu().numpy(),
        sustained_speed.detach().cpu().numpy(),
        surv_frac.detach().cpu().numpy(),
    )


def plot_cpg_curves(
    out_dir: Path,
    iters: np.ndarray,
    rs_speeds: np.ndarray,
    hc_speeds: np.ndarray,
    ga_speeds: np.ndarray,
    pop_size: int,
    eval_s: float,
) -> None:
    """Plot combined and split learning curves with mean +/- 1 SD error bars."""
    n_seeds = rs_speeds.shape[0]
    methods = [
        ("Random Search", rs_speeds, "#64748b", "o"),
        ("Hill Climber (1+λ)", hc_speeds, "#f97316", "s"),
        ("Genetic Algorithm", ga_speeds, "#10b981", "^"),
    ]
    global_ymax = max(
        float(np.max(arr.mean(axis=0) + arr.std(axis=0, ddof=1))) if n_seeds > 1 else float(np.max(arr))
        for _, arr, _, _ in methods
    )
    global_ymax = max(global_ymax, float(max(np.max(rs_speeds), np.max(hc_speeds), np.max(ga_speeds)))) * 1.08

    # --- Figure 1: Combined overlay with shaded +/- 1 SD and explicit error bars ---
    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=200)
    eb_idx = np.linspace(0, len(iters) - 1, 13, dtype=int)
    for label, arr, color, marker in methods:
        mean = arr.mean(axis=0)
        std = arr.std(axis=0, ddof=1) if n_seeds > 1 else np.zeros_like(mean)
        ax.plot(iters, mean, color=color, lw=2.4, label=f"{label} (final: {mean[-1]:.3f} ± {std[-1]:.3f} m/s)")
        ax.fill_between(iters, np.maximum(0.0, mean - std), mean + std, color=color, alpha=0.15)
        ax.errorbar(
            iters[eb_idx],
            mean[eb_idx],
            yerr=std[eb_idx],
            fmt=marker,
            color=color,
            markersize=5,
            capsize=3.5,
            elinewidth=1.2,
            alpha=0.92,
        )

    ax.set_xlabel("Optimization Iteration", fontsize=11)
    ax.set_ylabel(f"Best Sustained Forward Speed ({eval_s:.0f} s Trial, m/s)", fontsize=11)
    ax.set_title(
        f"Argo 10-DOF Biped CPG Gait Optimization (HTD-35H DC Motor Model)\n"
        f"Mean ± 1 SD across {n_seeds} independent seeds ({pop_size} evals/iter)",
        fontsize=12.5,
        fontweight="bold",
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", frameon=True, fontsize=9.5)
    ax.set_xlim(iters[0], iters[-1])
    ax.set_ylim(0.0, global_ymax)
    fig.tight_layout()
    fig.savefig(out_dir / "learning_curves_cpg.png")
    plt.close(fig)

    # --- Figure 2: 3-panel split view (RS | HC | GA) showing individual seeds + mean +/- SD ---
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=200, sharey=True)
    for ax, (label, arr, color, marker) in zip(axes, methods):
        for s in range(n_seeds):
            ax.plot(iters, arr[s], color=color, alpha=0.30, lw=1.0)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0, ddof=1) if n_seeds > 1 else np.zeros_like(mean)
        ax.plot(iters, mean, color=color, lw=2.4, label="Mean")
        ax.fill_between(iters, np.maximum(0.0, mean - std), mean + std, color=color, alpha=0.18, label="±1 SD")
        ax.errorbar(
            iters[eb_idx],
            mean[eb_idx],
            yerr=std[eb_idx],
            fmt=marker,
            color=color,
            markersize=4.5,
            capsize=3,
            elinewidth=1.1,
        )
        ax.set_title(f"{label}\nFinal: {mean[-1]:.3f} ± {std[-1]:.3f} m/s", fontsize=11, fontweight="bold")
        ax.set_xlabel("Iteration", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(iters[0], iters[-1])
        ax.set_ylim(0.0, global_ymax)
        ax.legend(loc="upper left", fontsize=8.5)
    axes[0].set_ylabel(f"Best Sustained Forward Speed (m/s)", fontsize=10.5)
    fig.suptitle(
        f"CPG Gait Optimization Learning Curves ({n_seeds} Independent Runs per Method)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "learning_curves_split.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    import sys

    args = parse_args()
    sys.argv = [sys.argv[0]]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_seeds = args.num_seeds
    pop_size = args.pop_size
    num_iters = args.num_iters
    # Pack RS + HC + GA for all seeds into a single batched simulation step
    block = n_seeds * pop_size
    total_envs = 3 * block

    env_cfg, _ = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", play_mode=True)
    env_cfg.scene.num_envs = total_envs
    env_cfg.episode_length_s = max(10.0, args.eval_s + 2.0)
    if hasattr(env_cfg.sim, "physics") and hasattr(env_cfg.sim.physics, "solver_cfg"):
        env_cfg.sim.physics.solver_cfg.njmax = 160
        env_cfg.sim.physics.solver_cfg.nconmax = 32
    # Direct radian delta around default crouch pose
    env_cfg.actions.joint_pos.scale = 1.0
    # Deterministic flat-ground evaluation (no DR, no pushes, fixed spawn)
    if hasattr(env_cfg.events, "physics_material"):
        env_cfg.events.physics_material = None
    if hasattr(env_cfg.events, "add_base_mass"):
        env_cfg.events.add_base_mass = None
    if hasattr(env_cfg.events, "push_robot"):
        env_cfg.events.push_robot = None
    if hasattr(env_cfg.events, "reset_base") and env_cfg.events.reset_base is not None:
        env_cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
        env_cfg.events.reset_base.params["velocity_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
    if hasattr(env_cfg.events, "reset_robot_joints") and env_cfg.events.reset_robot_joints is not None:
        env_cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
        env_cfg.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
    # Disable early auto-reset so we track alive/fall ourselves cleanly
    if hasattr(env_cfg.terminations, "base_contact"):
        env_cfg.terminations.base_contact = None
    if hasattr(env_cfg.terminations, "bad_orientation"):
        env_cfg.terminations.bad_orientation = None

    param_span = PARAM_HIGH - PARAM_LOW

    # Separate RNGs per (method, seed) for strict statistical independence
    rng_rs = [np.random.default_rng(1000 + s) for s in range(n_seeds)]
    rng_hc = [np.random.default_rng(2000 + s) for s in range(n_seeds)]
    rng_ga = [np.random.default_rng(3000 + s) for s in range(n_seeds)]

    # Best trackers per seed
    rs_best_fit = np.full(n_seeds, -1.0, dtype=np.float32)
    rs_best_spd = np.zeros(n_seeds, dtype=np.float32)
    rs_best_surv = np.zeros(n_seeds, dtype=np.float32)
    rs_best_params = np.zeros((n_seeds, DIM), dtype=np.float32)

    # Hill Climber state (parent per seed)
    hc_parent = np.stack([sample_uniform(rng_hc[s], (DIM,)) for s in range(n_seeds)], axis=0)
    hc_best_fit = np.full(n_seeds, -1.0, dtype=np.float32)
    hc_best_spd = np.zeros(n_seeds, dtype=np.float32)
    hc_best_surv = np.zeros(n_seeds, dtype=np.float32)
    hc_best_params = hc_parent.copy()
    hc_sigma = np.full(n_seeds, 0.12, dtype=np.float32)  # adaptive step size (fraction of range)

    # Genetic Algorithm state (population per seed)
    ga_pop = np.stack([sample_uniform(rng_ga[s], (pop_size, DIM)) for s in range(n_seeds)], axis=0)
    ga_best_fit = np.full(n_seeds, -1.0, dtype=np.float32)
    ga_best_spd = np.zeros(n_seeds, dtype=np.float32)
    ga_best_surv = np.zeros(n_seeds, dtype=np.float32)
    ga_best_params = np.zeros((n_seeds, DIM), dtype=np.float32)

    # Learning curve histories: (n_seeds, num_iters)
    rs_hist_spd = np.zeros((n_seeds, num_iters), dtype=np.float32)
    hc_hist_spd = np.zeros((n_seeds, num_iters), dtype=np.float32)
    ga_hist_spd = np.zeros((n_seeds, num_iters), dtype=np.float32)
    rs_hist_fit = np.zeros((n_seeds, num_iters), dtype=np.float32)
    hc_hist_fit = np.zeros((n_seeds, num_iters), dtype=np.float32)
    ga_hist_fit = np.zeros((n_seeds, num_iters), dtype=np.float32)

    t0 = time.time()
    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        env = gym.make(args.task, cfg=env_cfg)
        cleanup.callback(lambda: close_env(env))

        unwrapped = env.unwrapped
        robot = unwrapped.scene["robot"]
        joint_idx = {name: i for i, name in enumerate(robot.joint_names)}
        step_dt = float(unwrapped.step_dt)
        eval_steps = int(round(args.eval_s / step_dt))
        print(
            f"[optimize_gait] total_envs={total_envs} (3 methods x {n_seeds} seeds x {pop_size} pop), "
            f"iters={num_iters}, eval_s={args.eval_s:.1f}s ({eval_steps} steps @ {1.0/step_dt:.0f} Hz)"
        )

        for it in range(num_iters):
            # 1) Build candidate batch for Random Search: (n_seeds, pop_size, DIM)
            rs_cand = np.stack([sample_uniform(rng_rs[s], (pop_size, DIM)) for s in range(n_seeds)], axis=0)

            # 2) Build candidate batch for Hill Climber: parent + (pop_size - 1) mutated neighbors
            hc_cand = np.zeros((n_seeds, pop_size, DIM), dtype=np.float32)
            for s in range(n_seeds):
                hc_cand[s, 0] = hc_parent[s]
                # Multi-scale perturbations: half at sigma, half at 0.35*sigma for fine local polish
                n_mut = pop_size - 1
                n_coarse = n_mut // 2
                n_fine = n_mut - n_coarse
                noise_c = rng_hc[s].normal(0.0, hc_sigma[s], size=(n_coarse, DIM)).astype(np.float32)
                noise_f = rng_hc[s].normal(0.0, 0.35 * hc_sigma[s], size=(n_fine, DIM)).astype(np.float32)
                # Sparse mutation mask on half the children (mutate 2-5 dims) for cleaner climbing
                mask_c = (rng_hc[s].uniform(0.0, 1.0, size=(n_coarse, DIM)) < 0.45).astype(np.float32)
                mask_c[mask_c.sum(axis=1) == 0, 0] = 1.0
                mut_c = hc_parent[s] + noise_c * mask_c * param_span
                mut_f = hc_parent[s] + noise_f * param_span
                hc_cand[s, 1 : 1 + n_coarse] = clip_and_wrap(mut_c)
                hc_cand[s, 1 + n_coarse :] = clip_and_wrap(mut_f)

            # 3) Candidate batch for GA is current ga_pop
            ga_cand = ga_pop

            all_cand = np.concatenate(
                [rs_cand.reshape(block, DIM), hc_cand.reshape(block, DIM), ga_cand.reshape(block, DIM)],
                axis=0,
            )

            fit_all, spd_all, surv_all = evaluate_batch(env, all_cand, joint_idx, eval_steps, step_dt)

            rs_fit = fit_all[:block].reshape(n_seeds, pop_size)
            rs_spd = spd_all[:block].reshape(n_seeds, pop_size)
            rs_surv = surv_all[:block].reshape(n_seeds, pop_size)

            hc_fit = fit_all[block : 2 * block].reshape(n_seeds, pop_size)
            hc_spd = spd_all[block : 2 * block].reshape(n_seeds, pop_size)
            hc_surv = surv_all[block : 2 * block].reshape(n_seeds, pop_size)

            ga_fit = fit_all[2 * block :].reshape(n_seeds, pop_size)
            ga_spd = spd_all[2 * block :].reshape(n_seeds, pop_size)
            ga_surv = surv_all[2 * block :].reshape(n_seeds, pop_size)

            # --- Update Random Search ---
            for s in range(n_seeds):
                j = int(np.argmax(rs_fit[s]))
                if rs_fit[s, j] > rs_best_fit[s]:
                    rs_best_fit[s] = rs_fit[s, j]
                    rs_best_spd[s] = rs_spd[s, j]
                    rs_best_surv[s] = rs_surv[s, j]
                    rs_best_params[s] = rs_cand[s, j]
                rs_hist_spd[s, it] = rs_best_spd[s]
                rs_hist_fit[s, it] = rs_best_fit[s]

            # --- Update Hill Climber ---
            for s in range(n_seeds):
                j = int(np.argmax(hc_fit[s]))
                if hc_fit[s, j] > hc_best_fit[s]:
                    hc_best_fit[s] = hc_fit[s, j]
                    hc_best_spd[s] = hc_spd[s, j]
                    hc_best_surv[s] = hc_surv[s, j]
                    hc_best_params[s] = hc_cand[s, j]
                    hc_parent[s] = hc_cand[s, j]
                    hc_sigma[s] = min(0.25, hc_sigma[s] * 1.12)
                else:
                    # Shrink step size slightly when stuck; bounce back if too tiny
                    hc_sigma[s] = max(0.025, hc_sigma[s] * 0.92)
                hc_hist_spd[s, it] = hc_best_spd[s]
                hc_hist_fit[s, it] = hc_best_fit[s]

            # --- Update Genetic Algorithm & Produce Next Generation ---
            next_ga_pop = np.zeros_like(ga_pop)
            n_elite = max(2, pop_size // 8)
            for s in range(n_seeds):
                order = np.argsort(-ga_fit[s])
                top_j = int(order[0])
                if ga_fit[s, top_j] > ga_best_fit[s]:
                    ga_best_fit[s] = ga_fit[s, top_j]
                    ga_best_spd[s] = ga_spd[s, top_j]
                    ga_best_surv[s] = ga_surv[s, top_j]
                    ga_best_params[s] = ga_cand[s, top_j]
                ga_hist_spd[s, it] = ga_best_spd[s]
                ga_hist_fit[s, it] = ga_best_fit[s]

                # Elitism
                next_ga_pop[s, :n_elite] = ga_cand[s, order[:n_elite]]
                # Tournament selection + BLX-alpha crossover + Gaussian mutation
                for k in range(n_elite, pop_size):
                    t1 = rng_ga[s].integers(0, pop_size, size=3)
                    p1 = ga_cand[s, t1[int(np.argmax(ga_fit[s, t1]))]]
                    t2 = rng_ga[s].integers(0, pop_size, size=3)
                    p2 = ga_cand[s, t2[int(np.argmax(ga_fit[s, t2]))]]
                    alpha = rng_ga[s].uniform(-0.15, 1.15, size=DIM).astype(np.float32)
                    child = alpha * p1 + (1.0 - alpha) * p2
                    # Mutate with prob 0.35 per gene
                    mut_mask = (rng_ga[s].uniform(0.0, 1.0, size=DIM) < 0.35).astype(np.float32)
                    sigma_ga = 0.12 * (0.4 + 0.6 * (1.0 - it / max(1, num_iters - 1)))
                    child = child + mut_mask * rng_ga[s].normal(0.0, sigma_ga, size=DIM).astype(np.float32) * param_span
                    next_ga_pop[s, k] = clip_and_wrap(child)
            ga_pop = next_ga_pop

            if (it + 1) % 10 == 0 or it == 0:
                elapsed = time.time() - t0
                print(
                    f"[iter {it + 1:3d}/{num_iters}] ({elapsed:5.1f}s) | "
                    f"RS: {rs_best_spd.mean():.3f}±{rs_best_spd.std():.3f} m/s (surv {rs_best_surv.mean()*100:4.0f}%) | "
                    f"HC: {hc_best_spd.mean():.3f}±{hc_best_spd.std():.3f} m/s (surv {hc_best_surv.mean()*100:4.0f}%) | "
                    f"GA: {ga_best_spd.mean():.3f}±{ga_best_spd.std():.3f} m/s (surv {ga_best_surv.mean()*100:4.0f}%)"
                )

    iters = np.arange(1, num_iters + 1, dtype=np.int32)
    np.savez(
        out_dir / "gait_opt_results.npz",
        iters=iters,
        param_names=np.array(PARAM_NAMES),
        pop_size=pop_size,
        eval_s=args.eval_s,
        rs_hist_spd=rs_hist_spd,
        hc_hist_spd=hc_hist_spd,
        ga_hist_spd=ga_hist_spd,
        rs_hist_fit=rs_hist_fit,
        hc_hist_fit=hc_hist_fit,
        ga_hist_fit=ga_hist_fit,
        rs_best_params=rs_best_params,
        hc_best_params=hc_best_params,
        ga_best_params=ga_best_params,
        rs_best_surv=rs_best_surv,
        hc_best_surv=hc_best_surv,
        ga_best_surv=ga_best_surv,
    )
    plot_cpg_curves(out_dir, iters, rs_hist_spd, hc_hist_spd, ga_hist_spd, pop_size, args.eval_s)

    print("\n=== Final CPG Optimization Summary ===")
    for name, spd, surv, fit in [
        ("Random Search", rs_best_spd, rs_best_surv, rs_best_fit),
        ("Hill Climber", hc_best_spd, hc_best_surv, hc_best_fit),
        ("Genetic Algorithm", ga_best_spd, ga_best_surv, ga_best_fit),
    ]:
        print(
            f"  {name:18s}: speed = {spd.mean():.3f} ± {spd.std(ddof=1):.3f} m/s "
            f"(max {spd.max():.3f}), survival = {surv.mean()*100:.1f}%, fitness = {fit.mean():.3f}"
        )
    print(f"Saved: {out_dir / 'gait_opt_results.npz'}")
    print(f"Saved: {out_dir / 'learning_curves_cpg.png'}")
    print(f"Saved: {out_dir / 'learning_curves_split.png'}")


if __name__ == "__main__":
    main()
