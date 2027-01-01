"""Support from integrated normal forces, not torso angle. Hold and return scored separately."""

import argparse
from pathlib import Path

import numpy as np


def load(f):
    summed = f.sum(0)
    return summed[:, 0] / summed.sum(1).clip(1e-6)


def metrics(x, goal, *, hold_start=-180):
    # Default: last 90 decisions are ramp back and neutral.
    hold = x[hold_start : hold_start + 90]
    end = x[-30:]
    live = x[-1, :, 14] == 0
    share = load(hold[:, :, 1:3])
    center = load(end[:, :, 1:3])
    force = hold[:, :, 1:3]
    gap = hold[:, :, 3:5]
    swing = (goal > 0).astype(int)
    idx = np.arange(len(goal))
    air = (force[:, idx, swing] < 1) & (force[:, idx, 1 - swing] > 8) & (gap[:, idx, swing] >= 0.01)

    def omega(a):
        return np.linalg.norm(a[:, :, 10:13], axis=2).mean(0)

    err = abs(share - (1 + goal) / 2)
    drift = x[:, :, 5:7].max((0, 2)) * 1000
    quiet = (
        live
        & (abs(center - 0.5) <= 0.1)
        & (omega(end) < 0.15)
        & ((end[:, :, 1:3].min(2) > 1).mean(0) >= 0.9)
        & (-end[:, :, 9].max(0) > np.cos(np.deg2rad(6)))
    )
    total = force.sum(2)
    within = abs(force[:, :, 0] / total.clip(1e-6) - (1 + goal) / 2) <= 0.1
    stable = ((total > 8) & within).mean(0) >= 0.9
    good = quiet & stable & (omega(hold) < 0.15) & (drift < 15)
    return dict(
        live=live,
        left=100 * share,
        error=100 * err,
        drift=drift,
        quiet=quiet,
        good=good,
        air=(air.mean(0) >= 0.9) & live,
        roll=np.degrees(np.arctan2(-hold[:, :, 8], -hold[:, :, 9])).mean(0),
        limited=100 * x[:, :, 13].mean(0),
        center=100 * center,
    )


def report(path):
    with np.load(path) as file:
        g = file["goal"]
        m = metrics(file["frames"], g)
    print(path, "survive/return/controlled", *[m[k].sum() for k in ("live", "quiet", "good")], "of", len(g))
    print("s n alive return controlled air10 | targetL% actualL% p05 p95 medErr_pp drift_mm roll_deg limit% returnL%")
    for s in np.unique(g):
        mask = g == s
        valid = mask & m["live"]
        print(f"{s:+.1f}", mask.sum(), *[m[k][mask].sum() for k in ("live", "quiet", "good", "air")], end=" | ")
        if not valid.any():
            print("none")
            continue
        print(
            " ".join(
                f"{v:.2f}"
                for v in [
                    50 * (1 + s),
                    *np.percentile(m["left"][valid], [50, 5, 95]),
                    *[np.median(m[k][valid]) for k in ("error", "drift", "roll", "limited", "center")],
                ]
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    for path in p.parse_args().paths:
        report(path)
