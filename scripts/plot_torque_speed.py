#!/usr/bin/env python3
"""Plot motor torque-speed operating envelopes against the HTD-35H linear DC motor limit."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TAU_STALL = 3.43  # N*m
W_NOLOAD = 5.2  # rad/s (0.20 s / 60 deg)

NON_ANKLE = [
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee_pitch",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee_pitch",
]

PANELS = [
    ("baseline_walk", "1. Baseline Walk (Implicit, vx=0.50 m/s)", "#1f77b4"),
    ("high_stride_walk", "2. High-Stride Walk (Implicit, vx=0.75 m/s)", "#2ca02c"),
    ("vertical_jump", "3. Vertical Jump (Implicit, in-place)", "#ff7f0e"),
    ("wind_walk", "4. Wind Walk (Implicit, ±4 N gusts)", "#9467bd"),
    ("dcmotor_walk", "5. HTD-35H Forward Walk (DCMotor, vx=0.40 m/s)", "#17becf"),
    ("sidewalk_dcmotor", "6. HTD-35H Side-Walk (DCMotor, vy=0.65 m/s)", "#e377c2"),
]


def is_inside_htd35h(qd: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Check whether (qd, tau) lies inside the 4-quadrant DC motor envelope (with tiny numeric tolerance)."""
    eps = 0.05
    # 4-quadrant DC motor envelope:
    #   tau <= min(TAU_STALL, TAU_STALL * (1 - qd / W_NOLOAD))
    #   tau >= max(-TAU_STALL, TAU_STALL * (-1 - qd / W_NOLOAD))
    tau_top = np.minimum(TAU_STALL, TAU_STALL * (1.0 - qd / W_NOLOAD)) + eps
    tau_bot = np.maximum(-TAU_STALL, TAU_STALL * (-1.0 - qd / W_NOLOAD)) - eps
    vel_ok = np.abs(qd) <= (W_NOLOAD + 0.05)
    return (tau <= tau_top) & (tau >= tau_bot) & vel_ok


def draw_envelope(ax: plt.Axes) -> None:
    """Draw the 4-quadrant HTD-35H DC motor torque-speed envelope and naive box clamp."""
    # Naive ImplicitActuator flat torque clamp (no velocity rolloff)
    ax.axhline(TAU_STALL, color="gray", ls=":", lw=1.0, alpha=0.7, label="Implicit box clamp (±3.43 N·m)")
    ax.axhline(-TAU_STALL, color="gray", ls=":", lw=1.0, alpha=0.7)
    ax.axvline(W_NOLOAD, color="crimson", ls="--", lw=1.0, alpha=0.6)
    ax.axvline(-W_NOLOAD, color="crimson", ls="--", lw=1.0, alpha=0.6)

    # 4-quadrant DC motor feasible polygon vertices:
    # Q1: (0, +T) -> (+W, 0)
    # Q4 (braking): (+W, 0) -> (+W, -T) -> (0, -T)
    # Q3: (0, -T) -> (-W, 0)
    # Q2 (braking): (-W, 0) -> (-W, +T) -> (0, +T)
    poly_w = [-W_NOLOAD, 0.0, W_NOLOAD, W_NOLOAD, 0.0, -W_NOLOAD, -W_NOLOAD]
    poly_t = [TAU_STALL, TAU_STALL, 0.0, -TAU_STALL, -TAU_STALL, 0.0, TAU_STALL]
    ax.fill(poly_w, poly_t, color="#2ecc71", alpha=0.14, label="HTD-35H feasible region (4.5 W max)")
    ax.plot(poly_w, poly_t, color="#27ae60", lw=2.0)


def main() -> None:
    out_dir = Path("outputs/plots")
    available = [(k, title, col) for (k, title, col) in PANELS if (out_dir / f"{k}_telemetry.npz").exists()]

    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.3})
    ncols = 3 if len(available) >= 5 else 2
    nrows = (len(available) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.8 * ncols, 4.7 * nrows))
    axes = np.atleast_1d(axes).ravel()

    print(f"{'Experiment':<20} {'In Envelope':>12} {'Speed <=5.2':>12} {'Peak |qd|':>10} {'Peak Mech P (W)':>16}")
    for ax, (key, title, col) in zip(axes, available):
        d = np.load(out_dir / f"{key}_telemetry.npz", allow_pickle=True)
        jnames = list(d["joint_names"])
        idx = [jnames.index(n) for n in NON_ANKLE]
        qd = d["qd"][:, idx].ravel()
        tau = d["tau"][:, idx].ravel()

        inside = is_inside_htd35h(qd, tau)
        pct_in = 100.0 * np.mean(inside)
        pct_vel = 100.0 * np.mean(np.abs(qd) <= W_NOLOAD + 0.05)
        pk_qd = float(np.max(np.abs(qd)))
        # Positive mechanical power (motoring quadrant: tau * qd > 0)
        mech_p = np.maximum(0.0, tau * qd)
        pk_p = float(np.max(mech_p))
        print(f"{key:<20} {pct_in:11.1f}% {pct_vel:11.1f}% {pk_qd:10.2f} {pk_p:16.2f}")

        draw_envelope(ax)
        ax.scatter(qd[inside], tau[inside], s=10, alpha=0.45, color=col, label=f"Feasible ({pct_in:.1f}%)")
        if np.any(~inside):
            ax.scatter(qd[~inside], tau[~inside], s=14, alpha=0.75, color="#e74c3c", marker="x", label=f"Exceeds HTD-35H ({100 - pct_in:.1f}%)")

        lim_x = max(6.5, min(28.0, pk_qd * 1.1))
        ax.set_xlim(-lim_x, lim_x)
        ax.set_ylim(-4.0, 4.0)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Joint Velocity (rad/s)")
        ax.set_ylabel("Joint Torque (N·m)")
        ax.legend(loc="upper right", fontsize=8)
        ax.text(
            0.02,
            0.04,
            f"Peak |ω| = {pk_qd:.2f} rad/s\nPeak motoring P = {pk_p:.1f} W (limit 4.5 W)",
            transform=ax.transAxes,
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="#cccccc"),
        )

    for ax in axes[len(available) :]:
        ax.axis("off")

    fig.suptitle(
        "HTD-35H Motor Operating Envelope — ImplicitActuator vs. Restrained DCMotorCfg (6 Non-Ankle Joints)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = out_dir / "htd35h_torque_speed_envelope.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[INFO] Saved torque-speed envelope plot: {out_path}")


if __name__ == "__main__":
    main()
