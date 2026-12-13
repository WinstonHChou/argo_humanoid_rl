#!/usr/bin/env python3
"""Generate Multi-Objective Optimization (Energy Efficiency & Impact Minimization) Pareto plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARGO_MASS_KG = 1.95
G = 9.81
ARGO_WEIGHT_N = ARGO_MASS_KG * G  # 19.13 N


def compute_objectives(path: Path) -> dict:
    d = np.load(path, allow_pickle=True)
    tau = d["tau"]  # (T, 10)
    qd = d["qd"]    # (T, 10)
    foot_fz = d["foot_fz"]  # (T, 2)
    vx = float(d["mean_vx"])
    surv = float(d["survival_rate"]) * 100.0

    # Instantaneous total absolute mechanical power (W) across all 10 joints
    mech_power_t = np.sum(np.abs(tau * qd), axis=1)
    mean_power = float(np.mean(mech_power_t))
    # Dimensionless Cost of Transport: CoT = P_mech / (m * g * v)
    cot = mean_power / max(1e-3, ARGO_WEIGHT_N * abs(vx))

    # Impact metrics: peak & 95th-percentile single-foot vertical ground reaction force
    per_step_max_f = np.max(foot_fz, axis=1)
    peak_impact = float(np.max(per_step_max_f))
    p95_impact = float(np.percentile(per_step_max_f, 95))
    rms_tau = float(np.sqrt(np.mean(tau**2)))

    return {
        "vx": vx,
        "survival": surv,
        "mean_power": mean_power,
        "cot": cot,
        "peak_impact_n": peak_impact,
        "peak_impact_bw": peak_impact / ARGO_WEIGHT_N,
        "p95_impact_n": p95_impact,
        "p95_impact_bw": p95_impact / ARGO_WEIGHT_N,
        "rms_tau": rms_tau,
    }


def main() -> None:
    out_dir = Path("outputs/plots")
    configs = [
        ("Speed-Focused\n(HTD-35H Default)", "dcmotor_walk_telemetry.npz", "#ef4444", "o"),
        ("Balanced\n(Eco-Balanced)", "eco_balanced_telemetry.npz", "#f59e0b", "s"),
        ("Eco / Soft-Landing\n(Eco-Max)", "eco_max_telemetry.npz", "#10b981", "^"),
    ]
    # Also include Baseline (Implicit) as an unrestrained reference if present
    ref_configs = [
        ("High-Stride (Implicit Ref)", "high_stride_walk_telemetry.npz", "#94a3b8", "D"),
    ]

    results = []
    print("=== Multi-Objective Optimization Results (HTD-35H DC Motor Model) ===")
    print(f"{'Policy':<28} {'Surv':>6} {'vx(m/s)':>8} {'Power(W)':>9} {'CoT':>7} {'PeakF(N)':>9} {'Peak(BW)':>9} {'P95(N)':>8}")
    for label, fname, color, marker in configs + ref_configs:
        p = out_dir / fname
        if not p.exists():
            continue
        m = compute_objectives(p)
        m["label"] = label
        m["color"] = color
        m["marker"] = marker
        m["is_ref"] = (label, fname, color, marker) in ref_configs
        results.append(m)
        flat_label = label.replace("\n", " ")
        print(
            f"{flat_label:<28} {m['survival']:5.1f}% {m['vx']:8.3f} {m['mean_power']:9.2f} "
            f"{m['cot']:7.2f} {m['peak_impact_n']:9.1f} {m['peak_impact_bw']:8.2f}x {m['p95_impact_n']:8.1f}"
        )

    main_res = [r for r in results if not r["is_ref"]]
    ref_res = [r for r in results if r["is_ref"]]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=200)

    # Panel 1: Energy Efficiency (Cost of Transport vs. Peak Impact Force) — Core Pareto Front
    ax = axes[0]
    xs = [r["cot"] for r in main_res]
    ys = [r["peak_impact_bw"] for r in main_res]
    order = np.argsort(xs)
    ax.plot([xs[i] for i in order], [ys[i] for i in order], "--", color="#475569", lw=1.6, alpha=0.7)
    offsets = {
        "Speed-Focused": (10, -4),
        "Balanced": (12, 16),
        "Eco / Soft-Landing": (14, -14),
    }
    for r in main_res:
        short = r["label"].splitlines()[0]
        ax.scatter(r["cot"], r["peak_impact_bw"], s=140, color=r["color"], marker=r["marker"], edgecolor="#0f172a", zorder=5)
        ax.annotate(
            f"{short}\n(vx={r['vx']:.2f} m/s, {r['peak_impact_bw']:.2f}× BW)",
            xy=(r["cot"], r["peak_impact_bw"]),
            xytext=offsets.get(short, (8, 6)),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            color="#0f172a",
            arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.8},
        )
    for r in ref_res:
        ax.scatter(r["cot"], r["peak_impact_bw"], s=95, color=r["color"], marker=r["marker"], edgecolor="#334155", alpha=0.85, zorder=4)
        ax.annotate(
            f"High-Stride (Implicit Ref)\n(vx={r['vx']:.2f} m/s, {r['peak_impact_bw']:.2f}× BW)",
            xy=(r["cot"], r["peak_impact_bw"]),
            xytext=(-135, -18),
            textcoords="offset points",
            fontsize=7.8,
            color="#475569",
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.8},
        )
    ax.set_xlabel("Cost of Transport, CoT = P / (m·g·v)  (lower = better)", fontsize=9.5)
    ax.set_ylabel("Peak Foot Impact Force (× Body Weight)", fontsize=9.5)
    ax.set_ylim(0.75, 4.35)
    ax.set_xlim(0.30, 0.77)
    ax.set_title("Energy Efficiency vs. Landing Impact", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)

    # Panel 2: Mean Mechanical Power & Cost of Transport Bar Comparison
    ax = axes[1]
    names = [r["label"] for r in main_res]
    x = np.arange(len(names))
    w = 0.36
    powers = [r["mean_power"] for r in main_res]
    cots = [r["cot"] for r in main_res]
    b1 = ax.bar(x - w / 2, powers, width=w, color="#3b82f6", label="Mean Mech. Power (W)", edgecolor="#1e293b", lw=0.7)
    ax2 = ax.twinx()
    b2 = ax2.bar(x + w / 2, cots, width=w, color="#10b981", label="Cost of Transport (CoT)", edgecolor="#1e293b", lw=0.7)
    for b, v in zip(b1, powers):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.10, f"{v:.2f} W", ha="center", fontsize=8.5, fontweight="bold", color="#1d4ed8")
    for b, v in zip(b2, cots):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=8.5, fontweight="bold", color="#047857")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylabel("Mean Mechanical Power (W)", color="#1d4ed8", fontsize=9.5)
    ax2.set_ylabel("Cost of Transport (dimensionless)", color="#047857", fontsize=9.5)
    ax.set_ylim(0, max(powers) * 1.32)
    ax2.set_ylim(0, max(cots) * 1.32)
    ax.set_title("Energy Efficiency Gain Across Weights", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    handles = [b1, b2]
    ax.legend(handles, ["Mean Mech. Power (W)", "Cost of Transport (CoT)"], loc="upper right", fontsize=8)

    # Panel 3: Peak & 95th-Percentile Ground Impact Force (N)
    ax = axes[2]
    peaks = [r["peak_impact_n"] for r in main_res]
    p95s = [r["p95_impact_n"] for r in main_res]
    b1 = ax.bar(x - w / 2, peaks, width=w, color="#ef4444", label="Peak Impact Force (N)", edgecolor="#1e293b", lw=0.7)
    b2 = ax.bar(x + w / 2, p95s, width=w, color="#f97316", label="95th-Pct Impact Force (N)", edgecolor="#1e293b", lw=0.7)
    ax.axhline(ARGO_WEIGHT_N, color="#0f172a", ls="--", lw=1.2, label=f"1.0× Body Weight ({ARGO_WEIGHT_N:.1f} N)")
    for b, v in zip(b1, peaks):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", fontsize=8.5, fontweight="bold")
    for b, v in zip(b2, p95s):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylabel("Foot Ground Reaction Force (N)", fontsize=9.5)
    ax.set_ylim(0, max(peaks) * 1.25)
    ax.set_title("Foot-Strike Impact Reduction", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    fig.suptitle(
        "Multi-Objective Optimization: Maximizing Energy Efficiency & Minimizing Ground Impact (HTD-35H)",
        fontsize=12.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = out_dir / "multi_objective_pareto.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
