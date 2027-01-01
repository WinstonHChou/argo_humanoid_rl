"""Compare V3 to V2 on the same measured ramps; no export from a partial sweep."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from report_v2_gait import MUS, measure


def evaluate(directory):
    results = []
    for path in sorted(directory.glob("vx*_mu*.npz")):
        with np.load(path) as run:
            command = run["command"]
            speed = float(command[-1])
            ticks = np.cumsum(command > 0) - 1
            period = int(run.get("period", 40))
            half = period // 2
            starts = np.flatnonzero((ticks % period == 0) & (np.arange(len(ticks)) >= 120))
            starts = starts[starts + period <= len(ticks)]
            mu = float(path.stem.split("mu")[-1])
            batch = run["data"]
        survive = ~batch[:, :, 3].astype(bool).any(0)
        trial = []
        for d in batch.transpose(1, 0, 2)[survive]:
            metrics = measure(d)
            # Complete clock cycles only. Count a missed scheduled swing as zero,
            # not a missing observation. Check that the opposite foot is loaded.
            cycles = d[starts[:, None] + np.arange(period)]
            if d.shape[1] >= 51:
                steady = d[120:]
                # Integrate lateral speed within each stride, removing net drift.
                y = (cycles[:, :, 50] - cycles[:, :, 50].mean(1, keepdims=True)).cumsum(1) / 30
                usage = np.abs(steady[:, 40:50]) / np.array([2.66, 2.66, 2.66, 1.89, 1.89] * 2)
                metrics.update(
                    width_mm=np.median(steady[:, 35]) * 1000,
                    sway_mm=np.median(np.ptp(y, axis=1)) * 1000,
                    hip_roll_span_deg=np.rad2deg(np.ptp(steady[:, [11, 16]], axis=0)).mean(),
                    velocity_p95_pct=np.percentile(usage.max(1), 95) * 100,
                )
            peaks = np.stack(
                [
                    np.where(
                        cycles[:, s * half : (s + 1) * half, 7 - s] > 5,
                        cycles[:, s * half : (s + 1) * half, 4 + s].clip(min=0) * 1000,
                        0,
                    ).max(1)
                    for s in (0, 1)
                ],
                axis=1,
            )
            metrics.update(
                left_mm=np.median(peaks[:, 0]),
                right_mm=np.median(peaks[:, 1]),
                paired_20mm_pct=100 * (peaks.min(1) >= 20).mean(),
                cadence=metrics["swings"] / 8,
                abs_yaw_drift=abs(d[120:, 1].mean()),
                limited_pct=d[120:, 33].mean() * 100,
                initiation=int(
                    np.isfinite(metrics["first_unload_s"]) and metrics["first_unload_s"] < 2 and metrics["both_feet"]
                ),
            )
            trial.append(metrics)
        row = dict(speed=speed, mu=mu, survival=survive.mean(), survivors=int(survive.sum()))
        if trial:
            for k in trial[0]:
                values = np.asarray([m[k] for m in trial])
                valid = values[np.isfinite(values)]
                row[k] = float(np.median(valid)) if len(valid) else np.nan
            for k in ["limited_pct", "both_feet", "initiation", "paired_20mm_pct"]:
                row[k] = float(np.mean([m[k] for m in trial]))
        results.append(row)
    if not results:
        raise ValueError(f"No telemetry in {directory}")
    with (directory / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(max(results, key=len)))
        w.writeheader()
        w.writerows(results)
    print(
        "cmd mu survivors vx clearance_mm cadence knee_deg alternating_pct yaw_RMS abs_mean_yaw initiation "
        "limited_pct tilt_deg left_mm right_mm paired_20mm_pct width_mm sway_mm hip_roll_span_deg velocity_p95_pct"
    )
    for r in results:
        print(
            *(
                round(float(r.get(k, np.nan)), 3)
                for k in [
                    "speed",
                    "mu",
                    "survivors",
                    "vx",
                    "clearance_mm",
                    "cadence",
                    "knee_peak_deg",
                    "alternating_pct",
                    "yaw_rms",
                    "abs_yaw_drift",
                    "initiation",
                    "limited_pct",
                    "tilt_deg",
                    "left_mm",
                    "right_mm",
                    "paired_20mm_pct",
                    "width_mm",
                    "sway_mm",
                    "hip_roll_span_deg",
                    "velocity_p95_pct",
                ]
            )
        )
    speeds = sorted({row["speed"] for row in results})
    if len(results) != len(speeds) * len(MUS):
        return
    with Path("outputs/v2/gait/summary.csv").open() as f:
        base = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    for r in base:
        r["cadence"] = r["swings"] / 8
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for ax, (metric, title) in zip(
        axes.flat,
        [
            ("vx", "Forward speed (m/s)"),
            ("clearance_mm", "Sole clearance per swing (mm)"),
            ("cadence", "Single-support events per second"),
            ("knee_peak_deg", "Peak knee bend (°)"),
            ("alternating_pct", "Alternation (%)"),
            ("yaw_rms", "Yaw RMS (rad/s)"),
        ],
        strict=True,
    ):
        for speed, color in zip(speeds, ["#00798c", "#c55720", "#5547a6", "#477e23"], strict=False):
            for records, key, style in [(base, "command", "--"), (results, "speed", "o-")]:
                series = sorted([r for r in records if r[key] == speed], key=lambda r: r["mu"])
                ax.plot(
                    [r["mu"] for r in series],
                    [r.get(metric, np.nan) for r in series],
                    style,
                    color=color,
                    label=f"{speed:.2f} m/s" if key == "speed" else None,
                )
        ax.set(title=title, xlabel="Effective friction μ", xticks=MUS)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.2)
    axes[0, 0].legend()
    version = "V3.2" if period == 30 else "V3.1" if 0.15 in speeds else "V3"
    fig.suptitle(f"Simulated gait • {version} PLA + EVA mass (solid) vs V2 original mass (dashed) • survivor medians")
    fig.savefig(directory / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    evaluate(p.parse_args().directory)
