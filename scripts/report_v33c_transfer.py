"""Aggregate V3.3C stress comparisons without counting missed swings as successful steps."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def summarize(path):
    with np.load(path) as f:
        a = dict(f)
    f = a["force"]
    ok = ~a["fail"][-1].astype(bool)
    launch = ~a["fail"][29].astype(bool)
    supported = (f[:, :, ::-1] > 5) & (f < 1)
    h = np.where(supported, np.maximum(a["height"], 0) * 1000, 0)
    peak = h[:30].max((0, 2))
    yaw = np.rad2deg(abs(np.unwrap(a["yaw"][:30], axis=0))).max(0)
    with path.with_suffix(".csv").open() as f:
        rows = list(csv.DictReader(f))
    label = path.parent.name[20:] + " " + path.stem.split("_")[1]
    row = dict(
        run=label,
        scenario=path.parent.parent.name,
        profile=path.stem.split("_")[-1],
        n=len(ok),
        survive=int(ok.sum()),
        yaw_deg=np.median(yaw[launch]),
        yaw95_deg=np.percentile(yaw[launch], 95),
        first_mm=np.median(peak[launch]),
        x1_mm=1000 * np.median(a["pos"][29, launch, 0]),
        lift15=int((launch & (peak >= 15)).sum()),
        step1=sum(int(x["step"]) for x in rows),
        step1p5=sum(int(x["step_by_1p5s"]) for x in rows),
        launch_limited_pct=a["limited"][:30, launch].mean() * 100,
        bursts=int(a["bursts"].sum()) if "bursts" in a else 0,
    )
    if "projection" in a:
        proj = a["projection"][:30, launch]
        other = a["correction"][:30, launch] - proj
        row.update(
            projection_pct=(abs(proj).max(2) > 1e-5).mean() * 100, other_pct=(abs(other).max(2) > 1e-5).mean() * 100
        )
    if len(h) == 270:
        # Per-cycle peaks: misses contribute zero rather than disappearing.
        clear = h[30:, ok].reshape(8, 30, -1, 2).max(1)
        x = a["pos"][:, ok, 0]
        row.update(
            vx=np.median((x[-1] - x[29]) / 8),
            side=np.median(abs(a["pos"][-1, ok, 1])),
            width=np.median(a["width"][30:, ok]) * 1000,
            left_mm=np.median(clear[:, :, 0]),
            right_mm=np.median(clear[:, :, 1]),
            both20_pct=(clear.min(2) >= 20).mean() * 100,
            steady_limited_pct=a["limited"][30:, ok].mean() * 100,
        )
    return row


def report(files, out):
    rows = [summarize(p) for p in files]
    keys = list(dict.fromkeys(k for row in rows for k in row))
    print(*keys)
    for row in rows:
        print(*(round(float(x), 3) if isinstance(x, np.floating) else x for x in (row.get(k, "-") for k in keys)))
    with out.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    full = [r for r in rows if "vx" in r]
    if not full:
        return
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    labels = [r["run"].split()[-1] for r in full]
    for ax, (k, title, goal) in zip(
        axes.flat,
        [
            ("vx", "Forward speed (m/s)", 0.18),
            ("yaw_deg", "Launch peak yaw (°)", 5.0),
            ("first_mm", "First cycle max lift (mm)", 15.0),
            ("left_mm", "Left clearance (mm)", 22.0),
            ("right_mm", "Right clearance (mm)", 22.0),
            ("launch_limited_pct", "Target limiting at launch (%)", 1.0),
        ],
        strict=True,
    ):
        ax.bar(labels, [r[k] for r in full], color=["#52728c"] + ["#138473"] * (len(full) - 1))
        ax.axhline(goal, color="#ae5421", ls="--")
        ax.set(title=title, xlabel="Checkpoint")
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("0.20 m/s command • 320 simulations per checkpoint • dashed lines: targets")
    fig.savefig(out.with_suffix(".png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("outputs/v33c/transfer"))
    a = p.parse_args()
    report(a.files, a.out)
