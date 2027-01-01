"""Deployment gates with swing-specific landings, no credit from later steps."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def landing(h, f, advance, *, clearance_mm=15, advance_m=0.025):
    """[time, trial] for one foot and one scheduled window, resetting on contact."""
    qualified = np.zeros(h.shape[1], bool)
    landed = qualified.copy()
    for t in range(1, len(h)):
        qualified |= (h[t] >= clearance_mm) & (h[t - 1] >= clearance_mm)
        contact = f[t] > 1
        landed |= qualified & contact & (advance[t] > advance_m)
        qualified &= ~contact
    return landed


def score(path):
    row = json.loads(path.read_text())
    prep = row.pop("prep_ticks", 9 if row["obs_dim"] == 43 else 0)
    row["prep_ticks"] = prep
    first = row.pop("right_first", 0)
    row["right_first"] = first
    stem = path.with_suffix("")
    a = dict(np.load(f"{stem}_launch.npz"))
    screen = dict(np.load(f"{stem}_screen.npz"))
    force = a["force"]
    height = np.where((force < 1) & (force[:, :, ::-1] > 5), a["height"] * 1000, 0).clip(0)
    valid = ~a["fail"].astype(bool)
    end = prep + 30
    ok = valid[end - 1]
    row["through_ramp_down"] = int(valid[89].sum())
    row["post_stop_losses"] = row["through_ramp_down"] - row["short"]
    row["yaw95"] = np.percentile(np.rad2deg(abs(a["yaw"][:end, ok])).max(0), 95)
    row["limited_launch_pct"] = 100 * a["limited"][:end, ok].mean()
    row["first_dx"] = 1000 * np.median(a["advance"][prep + 14, ok, first])
    row["dx1"] = 1000 * np.median(a["pos"][29, ok, 0])
    row["prep_foot_motion_mm"] = 1000 * np.median(abs(a["advance"][:prep, ok]).max((0, 2))) if prep else 0.0
    # Stance is opposite the first scheduled swing. No prep interval for V3.4B.
    share = force[:prep, ok, 1 - first] / force[:prep, ok].sum(2).clip(1.0)
    row["prep_start_share"] = np.median(share[0]) if prep else np.nan
    row["prep_end_share"] = np.median(share[-1]) if prep else np.nan
    row["prep_80pct"] = int((share[-1] >= 0.8).sum()) if prep else np.nan
    passed = []
    for side in (0, 1):
        start = prep + (side ^ first) * 15
        sl = slice(start, start + 15)
        passed.append(landing(height[sl, :, side], force[sl, :, side], a["advance"][sl, :, side]) & valid[sl.stop - 1])
    row["L_landed"] = int(passed[0].sum())
    row["R_landed"] = int(passed[1].sum())
    row["pair_landed"] = int((passed[0] & passed[1]).sum())
    with open(f"{stem}_long.steps.csv") as f:
        rows = list(csv.DictReader(f))
        for k in ("side", "left_lift", "right_lift", "alternation", "width_mm"):
            row[k + "_steady"] = np.median([float(r[k]) for r in rows])
    row["n"] = len(ok)
    return row, screen["static"]


def report(root):
    rows = []
    base = None
    for path in sorted(root.glob("*/*.json")):
        row, static = score(path)
        if base is None:
            base = static
        np.testing.assert_array_equal(base, static)
        rows.append(row)
    print(*rows[0])
    for r in rows:
        print(*(round(float(x), 3) if isinstance(x, (np.floating, float)) else x for x in r.values()))
    with (root / "launch.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for ax, (keys, label, goal) in zip(
        axes.flat,
        [
            (["stand", "short", "long_stop"], "24 s survival / 320", 317),
            (["left", "right"], "Scheduled clearance (mm)", 15),
            (["L_landed", "R_landed", "pair_landed"], "On-time forward touchdown / 320", 304),
            (["limited_launch_pct"], "Launch limiting (%)", 1),
            (["vx"], "Forward speed (m/s)", 0.15),
            (["yaw", "yaw95"], "Launch heading (deg)", 5),
        ],
        strict=True,
    ):
        for key in keys:
            ax.plot([x["checkpoint"].split("_")[-1] for x in rows], [x[key] for x in rows], "o-", label=key)
        ax.axhline(goal, ls="--", color="gray")
        ax.set_title(label)
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle("Scheduled landings • 320 trials per checkpoint")
    fig.savefig(root / "launch.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
