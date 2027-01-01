"""Compare V3.4B runs by profile. Count missing first swings as zero clearance."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def report(root):
    rows = []
    base = None
    for path in sorted(root.glob("*/*.json")):
        row = json.loads(path.read_text())
        stem = path.with_suffix("")
        with np.load(f"{stem}_screen.npz") as f:
            if base is None:
                base = f["static"]
            np.testing.assert_allclose(base, f["static"], rtol=0, atol=0)
            fail = f["fail"]
            row["hold"] = int((~fail[179, 1]).sum())
            row["before_stop"] = int((~fail[269, 1]).sum())
            offset = f["static"].reshape(3, -1, 19)[1, :, 15]
            row["high_x_n"] = int((offset >= 0.015).sum())
            row["high_x_failed"] = int((fail[-1, 1] & (offset >= 0.015)).sum())
        with np.load(f"{stem}_launch.npz") as f:
            force = f["force"]
            valid = ~f["fail"][29].astype(bool)
            support = (force[:, :, ::-1] > 5) & (force < 1)
            row["unload_L"] = int((support[:15, :, 0].any(0) & valid).sum())
            row["unload_R"] = int((support[15:30, :, 1].any(0) & valid).sum())
            row["yaw95"] = float(np.percentile(np.rad2deg(abs(f["yaw"][:30, valid])).max(0), 95))
            row["dx1_mm"] = float(1000 * np.median(f["pos"][29, valid, 0]))
        with open(f"{stem}_launch.csv") as f:
            row["landed45"] = sum(int(x["step_by_1p5s"]) for x in csv.DictReader(f))
        with open(f"{stem}_long.steps.csv") as f:
            steps = list(csv.DictReader(f))
            row["scored"] = len(steps)
            for key in ("left_lift", "right_lift", "left", "right", "side", "width_mm", "cadence", "alternation"):
                row["steady_" + key] = float(np.median([float(x[key]) for x in steps]))
        rows.append(row)
    stage = 2 if root.parent.name == 'walk' else 1
    with (root / f"stage{stage}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for ax, (keys, label, goal) in zip(
        axes.flat,
        [
            (["stand", "short", "long_stop"], "Survivors of 320", 317),
            (["left", "right"], "First swing clearance (mm)", 15),
            (["asym"], "Touchdown asymmetry", 0.15),
            (["limited"], "First-cycle limiting (%)", 1),
            (["vx"], "Forward speed (m/s)", 0.14),
            (["yaw", "yaw95"], "First-cycle yaw (degrees)", 5),
        ],
        strict=True,
    ):
        for key in keys:
            ax.plot([x["checkpoint"].split("_")[-1] for x in rows], [x[key] for x in rows], "o-", label=key)
        ax.axhline(goal, ls="--", color="gray")
        ax.set_title(label)
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle(f"V3.4B Stage {stage} • 0.20 m/s • same initial parameters per profile")
    fig.savefig(root / f"stage{stage}.png", dpi=150)
    plt.close(fig)
    for row in rows:
        print(" ".join(f"{k}={round(v, 3) if isinstance(v, float) else v}" for k, v in row.items()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
