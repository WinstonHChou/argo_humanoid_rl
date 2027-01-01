"""Pool 6-frame-clock pre-deployment screens, preserving failures and missed swings."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from report_v34c_launch import landing


def evaluate(files):
    entries = [json.loads(p.read_text()) for p in files]
    assert len({(p.parent.name, p.stem) for p in files}) == 1
    assert len({r["seed"] for r in entries}) == len(entries)
    assert all(
        r["obs_dim"] == 43 and r["prep_ticks"] == 6 and r["command"] == 0.18 and not r["right_first"] for r in entries
    )

    def merged(name):
        batches = []
        for p in files:
            with np.load(p.with_name(p.stem + "_" + name + ".npz")) as f:
                batches.append(dict(f))
        return {
            k: np.concatenate([b[k] for b in batches], axis=1)
            for k in ("force", "height", "advance", "fail", "yaw", "limited", "pos")
        }

    short = merged("launch")
    long = merged("long")
    n = short["yaw"].shape[1]

    def lift(a):
        f = a["force"]
        return np.where((f < 1) & (f[:, :, ::-1] > 5), a["height"] * 1000, 0).clip(0)

    h = lift(short)
    events = []
    for i in range(2):
        sl = slice(6 + 15 * i, 21 + 15 * i)
        events.append(
            landing(h[sl, :, i], short["force"][sl, :, i], short["advance"][sl, :, i])
            & ~short["fail"][sl.stop - 1].astype(bool)
        )
    ok = ~short["fail"][35].astype(bool)
    yaw = np.rad2deg(abs(short["yaw"][:36, ok])).max(0)
    walk = ~long["fail"][-1].astype(bool)
    pos = long["pos"][:, walk]
    steady = lift(long)[:, walk]
    # Six whole cycles starting at tick 60; missed windows count as zero.
    swings = steady[66:246].reshape(6, 2, 15, -1, 2)
    left = swings[:, 0, :, :, 0].max(1)
    right = swings[:, 1, :, :, 1].max(1)
    rows = []
    for p in files:
        with open(p.with_name(p.stem + "_long.steps.csv")) as f:
            rows.extend(csv.DictReader(f))
    metrics = {k: sum(e[k] for e in entries) for k in ("stand", "short", "walk", "long_stop")}
    metrics.update(
        n=n,
        first=int(events[0].sum()),
        second=int(events[1].sum()),
        pair=int((events[0] & events[1]).sum()),
        first_mm=np.median(h[6:21, ok, 0].max(0)),
        second_mm=np.median(h[21:36, ok, 1].max(0)),
        left_mm=np.median(left),
        right_mm=np.median(right),
        bilateral20=((left >= 20) & (right >= 20)).mean(),
        vx=np.median((pos[-1, :, 0] - pos[29, :, 0]) / 8),
        drift_mm=np.median(abs(pos[-1, :, 1])) * 1000,
        yaw=np.median(yaw),
        yaw95=np.percentile(yaw, 95),
        limiting_pct=100 * short["limited"][:36, ok].mean(),
        asym=np.median([float(r["asym"]) for r in rows]),
        scored=len(rows),
    )
    return {k: round(float(v), 5) if isinstance(v, np.floating) else v for k, v in metrics.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path)
    args = p.parse_args()
    print(json.dumps(evaluate(args.paths), indent=2))
