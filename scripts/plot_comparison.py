#!/usr/bin/env python3
"""Generate the cross-experiment comparison figure across all Argo RL experiments."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HTD35H_TORQUE_LIMIT = 3.43  # N*m
HTD35H_VEL_LIMIT = 5.2  # rad/s
NON_ANKLE = [
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee_pitch",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee_pitch",
]


def load_stats(path: Path) -> dict:
    d = np.load(path, allow_pickle=True)
    jn = list(d["joint_names"])
    idx = [jn.index(n) for n in NON_ANKLE]
    tau = d["tau"][:, idx]
    qd = d["qd"][:, idx]
    # Per-joint RMS averaged across the 6 non-ankle motors (matches report tables)
    mean_rms_tau = float(np.mean(np.sqrt(np.mean(tau**2, axis=0))))
    peak_qd = float(np.max(np.abs(qd)))
    peak_p = float(np.max(np.maximum(0.0, tau * qd)))
    vel_b = d["root_vel_b"]
    mean_vx = float(np.mean(vel_b[:, 0]))
    mean_vy = float(np.mean(vel_b[:, 1]))
    mean_speed = float(np.hypot(mean_vx, mean_vy))
    peak_z = float(np.max(d["root_pos"][:, 2]))
    return {
        "times": d["times"],
        "z": d["root_pos"][:, 2],
        "mean_rms_tau": mean_rms_tau,
        "peak_qd": peak_qd,
        "peak_p": peak_p,
        "mean_vx": mean_vx,
        "mean_vy": mean_vy,
        "mean_speed": mean_speed,
        "peak_z": peak_z,
        "survival_rate": float(d["survival_rate"]),
    }


def main() -> None:
    out_dir = Path("outputs/plots")

    entries = [
        ("baseline_walk", "Baseline Walk\n(Implicit, vx)", "#1f77b4"),
        ("high_stride_walk", "High-Stride\n(Implicit, vx)", "#2ca02c"),
        ("vertical_jump", "Vertical Jump\n(Implicit)", "#ff7f0e"),
        ("wind_walk", "Wind Walk\n(Implicit, ±4N)", "#9467bd"),
        ("dcmotor_walk", "HTD-35H Walk\n(DCMotor, vx)", "#17becf"),
        ("sidewalk_dcmotor", "HTD-35H Side-Walk\n(DCMotor, vy)", "#e377c2"),
    ]
    available = [(k, lbl, col, load_stats(out_dir / f"{k}_telemetry.npz")) for (k, lbl, col) in entries if (out_dir / f"{k}_telemetry.npz").exists()]

    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.8))

    labels = [lbl for (_, lbl, _, _) in available]
    colors = [col for (_, _, col, _) in available]
    x = np.arange(len(available))

    # Panel 1: Mean RMS Motor Torque (6 non-ankle joints)
    ax = axes[0, 0]
    rms_vals = [s["mean_rms_tau"] for (_, _, _, s) in available]
    bars = ax.bar(x, rms_vals, color=colors, width=0.58)
    ax.axhline(HTD35H_TORQUE_LIMIT, color="crimson", ls=":", lw=1.2, label="HTD-35H stall (3.43 N·m)")
    for b, v in zip(bars, rms_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Mean RMS Torque (N·m)")
    ax.set_ylim(0, 3.85)
    ax.set_title("Non-Ankle Motor Effort (RMS Torque)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel 2: Peak Joint Velocity vs HTD-35H 5.2 rad/s No-Load Limit
    ax = axes[0, 1]
    qd_vals = [s["peak_qd"] for (_, _, _, s) in available]
    bars = ax.bar(x, qd_vals, color=colors, width=0.58)
    ax.axhline(HTD35H_VEL_LIMIT, color="crimson", ls="--", lw=1.4, label="HTD-35H no-load limit (5.2 rad/s)")
    for b, v in zip(bars, qd_vals):
        if v < HTD35H_VEL_LIMIT:
            ax.text(b.get_x() + b.get_width() / 2, v - 0.5, f"{v:.1f}", ha="center", va="top", color="white", fontweight="bold", fontsize=9)
        else:
            ax.text(b.get_x() + b.get_width() / 2, v + 0.45, f"{v:.1f}", ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Peak |Joint Velocity| (rad/s)")
    ax.set_ylim(0, max(qd_vals) * 1.15)
    ax.set_title("Peak Non-Ankle Speed vs. HTD-35H Limit", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel 3: Achieved Planar Walking Speed & Peak Height (locomotion modes)
    ax = axes[1, 0]
    walk_items = [(k, lbl, col, s) for (k, lbl, col, s) in available if k != "vertical_jump"]
    wx = np.arange(len(walk_items))
    w_labels = [lbl for (_, lbl, _, _) in walk_items]
    w_colors = [col for (_, _, col, _) in walk_items]
    w_speeds = [s["mean_speed"] for (_, _, _, s) in walk_items]
    bars = ax.bar(wx, w_speeds, color=w_colors, width=0.55)
    for b, (k, _, _, s), v in zip(bars, walk_items, w_speeds):
        tag = f"{v:.2f} m/s\n({'vy' if k == 'sidewalk_dcmotor' else 'vx'})"
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, tag, ha="center", va="bottom", fontweight="bold", fontsize=8.5)
    ax.set_xticks(wx)
    ax.set_xticklabels(w_labels, fontsize=8.5)
    ax.set_ylabel("Achieved Horizontal Speed (m/s)")
    ax.set_ylim(0, max(w_speeds) * 1.25)
    ax.set_title("Achieved Walking Speed (Forward vs. Side-Walk)", fontweight="bold")

    # Panel 4: Vertical Base Trajectory Comparison (Jump vs Walks) + Wind Survival Inset
    ax = axes[1, 1]
    traj_keys = ["baseline_walk", "high_stride_walk", "vertical_jump", "dcmotor_walk", "sidewalk_dcmotor"]
    for k, lbl, col, s in available:
        if k in traj_keys:
            short = lbl.replace("\n", " ")
            lw = 1.9 if k in ("vertical_jump", "sidewalk_dcmotor") else 1.4
            ax.plot(s["times"], s["z"], color=col, lw=lw, label=f"{short} (pk {s['peak_z']:.3f}m)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Base Height z (m)")
    ax.set_title("Vertical Base Trajectory Comparison", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)

    # Note wind robustness cleanly at bottom of figure
    wind_note = ""
    if (out_dir / "baseline_in_wind_telemetry.npz").exists() and (out_dir / "wind_walk_telemetry.npz").exists():
        b_surv = 100.0 * float(np.load(out_dir / "baseline_in_wind_telemetry.npz")["survival_rate"])
        w_surv = 100.0 * float(np.load(out_dir / "wind_walk_telemetry.npz")["survival_rate"])
        wind_note = f"  |  Wind Robustness (±4 N gusts, 64 envs): Baseline {b_surv:.1f}% vs. Wind-Trained {w_surv:.1f}%"

    fig.suptitle(f"Argo 10-DOF Biped RL — Cross-Experiment Comparison{wind_note}", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out_path = out_dir / "experiment_comparison.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[INFO] Saved comparison plot: {out_path}")


if __name__ == "__main__":
    main()
