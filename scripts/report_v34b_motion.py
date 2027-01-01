"""Actuator demand and contact diagnostics on the common surviving worlds."""

import argparse
import csv
from pathlib import Path

import numpy as np


def rms(x):
    return float(np.sqrt(np.mean(x**2)))


def summarize(data, keep, start, stop):
    a = data["frames"][:, keep]
    s = data["samples"][:, keep]
    sl = slice(start + 4, stop + 4)
    sub = slice(sl.start * 8, sl.stop * 8)

    def diff(q, k):
        return np.diff(q[sl.start - k : sl.stop], n=k, axis=0) * 30**k

    v, acc, jerk = (diff(a[:, :, :10], k) for k in (1, 2, 3))
    force = s[:, :, 0:2]
    height = s[:, :, 2:4]
    proj = np.rad2deg(a[sl, :, 13])
    hits = proj > np.rad2deg(1e-5)
    # Contact after at least 33 ms clear. Pre-contact vertical velocity of lowest sole vertex.
    step, world, side = np.where(force[sub] > 1)
    step += sub.start
    landed = np.logical_and.reduce([force[step - j, world, side] < 1 for j in range(1, 9)])
    step, world, side = (x[landed] for x in (step, world, side))
    speed = (height[step - 3, world, side] - height[step - 1, world, side]) * 120
    load = np.maximum.reduce([force[np.minimum(step + j, len(force) - 1), world, side] for j in range(4)])
    hip_force = force[sub].reshape(stop - start, 8, -1, 2).mean(1)
    err = np.rad2deg(a[sl, :, 14:16][hip_force > 10])
    return dict(
        speed_rms=rms(v),
        acc_rms=rms(acc),
        jerk_rms=rms(jerk),
        torso_acc_rms=rms(diff(a[:, :, 10:13], 1)),
        loaded_hip_err95=np.percentile(err, 95),
        project_pct=100 * hits.mean(),
        proj_hit95=np.percentile(proj[hits], 95) if hits.any() else 0.0,
        landing_speed95=np.percentile(speed, 95),
        landing_force95=np.percentile(load, 95),
        foot_peak95=np.percentile(force[sub].max((0, 2)), 95),
        power=s[sub, :, 4].mean(),
        landings=len(speed),
    )


def main(root, prepared=()):
    data = {p.stem: dict(np.load(p)) for p in sorted(root.glob("model_*.npz"))}
    common = np.logical_and.reduce([d["frames"][-1, :, 18] == 0 for d in data.values()])
    print("common survivors", common.sum())
    rows = []
    for period, i, j in [("launch", 0, 30), ("walk", 60, 270)]:
        for name, d in data.items():
            np.testing.assert_array_equal(d["static"], next(iter(data.values()))["static"])
            a = d["frames"]
            prep = int(d.get("prep_ticks", 9 if name in prepared else 0))
            row = dict(
                period=period,
                name=name,
                survived=int((a[-1, :, 18] == 0).sum()),
                vx=np.median((a[-1, common, 16] - a[33, common, 16]) / 8),
                side=np.median(abs(a[-1, common, 17])),
                **summarize(d, common, i, j + (prep if period == "launch" else 0)),
            )
            rows.append(row)
    with (root / "motion.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(*rows[0])
    for row in rows:
        print(*(round(float(v), 3) if not isinstance(v, str) else v for v in row.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--prepared", nargs="*", default=[], help="Model stems with a 9-frame preparatory phase")
    args = p.parse_args()
    main(args.root, args.prepared)
