"""Summarize the matched trials from diagnose_v2_gait.py. No hardware contact inference."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("outputs/v2/gait")
SPEEDS = (0.10, 0.20, 0.25)
MUS = (0.4, 0.7, 1.0, 1.4, 1.8)
HZ = 30


def load(speed, mu):
    return np.load(OUT / f"vx{speed:.2f}_mu{mu:.1f}.npz")


def intervals(mask):
    edges = np.flatnonzero(np.diff(mask.astype(int), prepend=0, append=0))
    return edges.reshape(-1, 2)


def measure(d):
    # Last eight seconds, omitting incomplete swings at the measurement boundaries.
    steady = d[120:]
    force = steady[:, 6:8]
    contact = force > 1
    single = contact.sum(1) == 1
    h = steady[:, 4:6] * 1000
    swings = []
    for side in [0, 1]:
        for a, b in intervals(single & ~contact[:, side]):
            if a == 0 or b == len(h) or b - a < 2:
                continue
            swings.append((a, side, b - a, h[a:b, side].max()))
    swings.sort()
    sides = [s[1] for s in swings]
    peak = [s[3] for s in swings]
    duration = [s[2] / HZ for s in swings]
    first = [a for side in [0, 1] for a, b in intervals((d[60:, 6 + side] <= 1) & (d[60:, 7 - side] > 1)) if b - a >= 2]
    knee = np.rad2deg(steady[:, [12, 17]])
    return dict(
        vx=steady[:, 0].mean(),
        single_pct=single.mean() * 100,
        double_pct=contact.all(1).mean() * 100,
        first_unload_s=min(first) / HZ if first else np.nan,
        swings=len(swings),
        both_feet=int(len(set(sides)) == 2),
        alternating_pct=100 * np.mean(np.diff(sides) != 0) if len(sides) > 1 else np.nan,
        swing_s=np.median(duration) if duration else np.nan,
        clearance_mm=np.median(peak) if peak else np.nan,
        peak_clearance_mm=h.max(),
        loaded_z_mm=np.median(h[contact]),
        slip_mm_s=1000 * steady[:, 8:10].sum() / (2 * len(steady) / HZ),
        knee_peak_deg=knee.max(0).mean(),
        knee_span_deg=np.ptp(knee, axis=0).mean(),
        tilt_deg=steady[:, 2].mean(),
        yaw_rms=np.mean(steady[:, 1] ** 2) ** 0.5,
        distance_m=np.linalg.norm(d[-1, 30:32] - d[120, 30:32]),
    )


def write_csv(name, rows):
    with (OUT / f"{name}.csv").open("w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize():
    trials = []
    summary = []
    initial = load(0.1, 0.4)["initial"]
    for speed in SPEEDS:
        for mu in MUS:
            run = load(speed, mu)
            np.testing.assert_allclose(initial, run["initial"], atol=1e-6)
            batch = []
            for i, d in enumerate(run["data"].transpose(1, 0, 2)):
                ok = not d[:, 3].any()
                metrics = (
                    measure(d)
                    if ok
                    else {k: np.nan for k in trials[0] if k not in ("command", "mu", "trial", "survived")}
                )
                trials.append(dict(command=speed, mu=mu, trial=i, survived=int(ok), **metrics))
                if ok:
                    batch.append(metrics)
            row = dict(command=speed, mu=mu, survivors=len(batch), contacts_checked=run["contact_checks"].sum())
            for k in batch[0]:
                values = [b[k] for b in batch]
                row[k] = np.nanmedian(values)
                if k in ("vx", "clearance_mm", "slip_mm_s"):
                    row[k + "_p10"], row[k + "_p90"] = np.nanpercentile(values, [10, 90])
            row["both_feet"] = sum(b["both_feet"] for b in batch)
            row["no_unload"] = sum(b["swings"] == 0 for b in batch)
            row["over_10mm"] = sum(b["peak_clearance_mm"] >= 10 for b in batch)
            summary.append(row)
            print(
                speed,
                mu,
                *[
                    round(float(row[k]), 3)
                    for k in [
                        "vx",
                        "single_pct",
                        "swings",
                        "both_feet",
                        "alternating_pct",
                        "swing_s",
                        "clearance_mm",
                        "slip_mm_s",
                        "knee_peak_deg",
                        "first_unload_s",
                        "over_10mm",
                    ]
                ],
            )
    write_csv("trials", trials)
    write_csv("summary", summary)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for ax, (key, title) in zip(
        axes.flat,
        [
            ("vx", "Forward speed (m/s)"),
            ("clearance_mm", "Peak clearance per swing (mm)"),
            ("slip_mm_s", "Loaded sole motion per foot (mm/s)"),
            ("single_pct", "Single support (% of time)"),
            ("swing_s", "Contiguous single support (s)"),
            ("knee_peak_deg", "Peak knee flexion (°)"),
        ],
        strict=True,
    ):
        for speed, color in zip(SPEEDS, ["#00798c", "#c55720", "#5547a6"], strict=True):
            rows = [r for r in summary if r["command"] == speed]
            vals = [r[key] for r in rows]
            ax.plot(MUS, vals, "o-", label=f"{speed:.2f} m/s", color=color)
            if key + "_p10" in rows[0]:
                ax.fill_between(
                    MUS, [r[key + "_p10"] for r in rows], [r[key + "_p90"] for r in rows], color=color, alpha=0.12
                )
        ax.set(title=title, xlabel="Effective contact friction μ", xticks=MUS)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.2)
    axes[0, 0].legend()
    fig.suptitle(
        "Argo V2 General • 64 matched trials per condition • medians, shaded 10th–90th percentiles where shown"
    )
    fig.savefig(OUT / "friction_sweep.png", dpi=170)
    plt.close(fig)


def compare():
    fig, axes = plt.subplots(5, 2, figsize=(14, 12), layout="constrained", sharex="col")
    comparison = []
    for j, speed in enumerate(SPEEDS[:2]):
        hw = [
            json.loads(line)
            for line in Path(f"../../logs/walk_v2_{int(100 * speed):03}.jsonl").read_text().splitlines()
        ]
        t = np.array([r["t_s"] for r in hw])
        q = np.rad2deg([r["joint_pos_rad"] for r in hw])
        tilt = np.array([r["tilt_deg"] for r in hw])
        w = np.array([r["base_ang_vel"][2] for r in hw])
        data = load(speed, 1.0)["data"]
        n = len(hw)
        ts = np.arange(n) / HZ
        # Hardware samples are pre-action, simulator rows are post-action.
        d = data[: n - 1]
        selected = np.argsort(data[120:, :, 0].mean(0))[32]
        axes[0, j].set_title(f"{speed:.2f} m/s command • μ = 1.0 in simulation")
        for row, (v, y, label) in enumerate(
            [
                (d[:, :, 2], tilt, "Tilt (°)"),
                (d[:, :, 1], w, "Yaw rate (rad/s)"),
                (np.rad2deg(d[:, :, 12]), q[:, 2], "Left knee (°)"),
                (np.rad2deg(d[:, :, 17]), q[:, 7], "Right knee (°)"),
            ]
        ):
            ax = axes[row, j]
            low, mid, high = np.percentile(v, [10, 50, 90], axis=1)
            ax.fill_between(ts[1:], low, high, color="#00798c", alpha=0.17)
            ax.plot(ts[1:], mid, color="#00798c", label="Sim median")
            ax.plot(t, y, color="#c55720", label="Hardware")
            ax.set_ylabel(label)
        for side in range(2):
            axes[4, j].plot(ts[1:], d[:, selected, 4 + side] * 1000, label=["Left (sim)", "Right (sim)"][side])
        axes[4, j].set(ylabel="Sole gap (mm)", xlabel="Time (s)")
        axes[4, j].legend(loc="upper left", ncol=2)
        axes[0, j].legend(loc="upper left")
        for ax in axes[:, j]:
            ax.axvspan(2, 3.5 if j == 0 else 3, alpha=0.09, color="grey")
            ax.grid(alpha=0.2)
            ax.set_xlim(1.75, t[-1])
        end = np.flatnonzero(tilt > 5)[0]
        start = 105 if j == 0 else 85
        for mu in MUS:
            sim = load(speed, mu)["data"][start - 1 : end - 1]
            for label, values in [("hardware", q[start:end, None, :]), ("sim", np.rad2deg(sim[:, :, 10:20]))]:
                if label == "hardware" and mu != 1:
                    continue
                comparison.append(
                    dict(
                        command=speed,
                        source=label,
                        mu=mu if label == "sim" else "",
                        start_s=t[start],
                        end_exclusive_s=t[end],
                        l_knee_peak_deg=np.median(values[:, :, 2].max(0)),
                        r_knee_peak_deg=np.median(values[:, :, 7].max(0)),
                        hip_roll_span_deg=np.median(np.ptp(values[:, :, [1, 6]], axis=0).mean(1)),
                        max_tilt_deg=np.median(sim[:, :, 2].max(0)) if label == "sim" else tilt[start:end].max(),
                    )
                )
    write_csv("initiation", comparison)
    fig.suptitle(
        "Ramp replay • hardware vs simulation (10th–90th percentiles) • sole gap from one median-speed simulated trial"
    )
    fig.savefig(OUT / "hardware_vs_sim.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    summarize()
    compare()
