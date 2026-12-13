#!/usr/bin/env python3
"""Generate damage-scenario comparison figure (Healthy vs. Unadapted Damaged vs. Damage-Adapted)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NON_ANKLE_ORDER = [
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee_pitch",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee_pitch",
]
SHORT_LABELS = ["L Hip\nRoll", "L Hip\nPitch", "L Knee\n(DEAD)", "R Hip\nRoll", "R Hip\nPitch", "R Knee\nPitch"]


def load_metrics(path: Path) -> dict:
    d = np.load(path, allow_pickle=True)
    jnames = [str(x) for x in d["joint_names"]]
    idx = [jnames.index(n) for n in NON_ANKLE_ORDER]
    tau = d["tau"][:, idx]
    rms_tau = np.sqrt(np.mean(tau**2, axis=0))
    return {
        "survival": float(d["survival_rate"]) * 100.0,
        "mean_vx": float(d["mean_vx"]),
        "rms_tau": rms_tau,
        "mean_rms": float(np.mean(rms_tau)),
        "peak_z": float(np.max(d["root_pos"][:, 2])),
    }


def main() -> None:
    out_dir = Path("outputs/plots")
    healthy = load_metrics(out_dir / "dcmotor_walk_telemetry.npz")
    unadapted = load_metrics(out_dir / "healthy_in_damaged_telemetry.npz")
    adapted = load_metrics(out_dir / "damaged_adapted_telemetry.npz")

    print("=== Damage Scenario Comparison (Dead Left Knee Servo: 0.0 N*m) ===")
    for name, m in [
        ("Healthy HTD-35H Walk", healthy),
        ("Healthy Policy + Dead L Knee", unadapted),
        ("Damage-Adapted Limp Gait", adapted),
    ]:
        print(
            f"  {name:30s} | surv={m['survival']:5.1f}% | vx={m['mean_vx']:+.3f} m/s | "
            f"L_knee_rms={m['rms_tau'][2]:.4f} N*m | R_knee_rms={m['rms_tau'][5]:.3f} N*m"
        )

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.7), dpi=200)
    labels = ["Healthy\nBaseline", "Healthy Policy\n(Dead L Knee)", "Retrained\nLimp Gait"]
    colors = ["#2563eb", "#ef4444", "#10b981"]

    # Panel 1: 4 s Survival Rate
    ax = axes[0]
    vals = [healthy["survival"], unadapted["survival"], adapted["survival"]]
    bars = ax.bar(labels, vals, color=colors, width=0.55, edgecolor="#1e293b", lw=0.8)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=10)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Survival Rate (%)", fontsize=10.5)
    ax.set_title("Survival Under Motor Failure", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    # Panel 2: Sustained Forward Speed (zeroed if 0% survived full 4 s trial)
    ax = axes[1]
    spds = [
        healthy["mean_vx"] * (healthy["survival"] / 100.0),
        max(0.0, unadapted["mean_vx"]) * (unadapted["survival"] / 100.0),
        max(0.0, adapted["mean_vx"]) * (adapted["survival"] / 100.0),
    ]
    bars = ax.bar(labels, spds, color=colors, width=0.55, edgecolor="#1e293b", lw=0.8)
    for b, v, m in zip(bars, spds, [healthy, unadapted, adapted]):
        txt = f"{v:.3f} m/s" if m["survival"] > 0 else "0.000 m/s\n(fell)"
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, txt, ha="center", fontweight="bold", fontsize=9.5)
    ax.set_ylim(0, max(spds) * 1.28 + 0.05)
    ax.set_ylabel("Sustained Forward Speed vx (m/s)", fontsize=10.5)
    ax.set_title("Sustained Forward Speed Recovery", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    # Panel 3: Per-Joint RMS Torque (Healthy vs. Retrained Limp)
    ax = axes[2]
    x = np.arange(len(NON_ANKLE_ORDER))
    w = 0.36
    ax.bar(x - w / 2, healthy["rms_tau"], width=w, color="#2563eb", label="Healthy Baseline", edgecolor="#1e293b", lw=0.6)
    ax.bar(x + w / 2, adapted["rms_tau"], width=w, color="#10b981", label="Adapted Limp Gait", edgecolor="#1e293b", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT_LABELS, fontsize=8.5)
    ax.set_ylabel("RMS Motor Torque (N·m)", fontsize=10.5)
    ax.set_ylim(0, max(adapted["rms_tau"]) * 1.18)
    ax.set_title("Contralateral Torque Compensation", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper left")
    # Highlight dead knee
    ax.annotate(
        "0.00 N·m\n(disabled)",
        xy=(2 + w / 2, 0.03),
        xytext=(2.0, max(adapted["rms_tau"]) * 0.55),
        ha="center",
        fontsize=8,
        fontweight="bold",
        color="#dc2626",
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.2},
    )

    fig.suptitle(
        "Damage Scenario: Dead Left Knee Servo (0 N·m) — Zero-Shot Failure vs. Compensatory Adaptation",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = out_dir / "damage_comparison.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
