"""Read-only qualification summary. No export path or automatic promotion."""

import argparse
import json

import numpy as np
from report_v36a import labels
from report_v36d import OUT, metrics
from report_v36e import ROOT


def qualification(path):
    with np.load(path) as z:
        a, b, d = z["frames"], z["samples"], z["delay"]
    result = {}
    for i, profile in enumerate(("stand", "cancel", "short", "long", "right")):
        j = np.arange(320) + 320 * i
        valid = a[-1, j, 6] == 0
        sel = j[valid]
        tail = a[-30:, j]
        quiet = (
            valid
            & (tail[:, :, 7].max(0) < 6)
            & (tail[:, :, 11].mean(0) < 0.05)
            & (tail[:, :, 12].mean(0) < 0.15)
            & ((tail[:, :, 2:4] > 1).all(2).mean(0) >= 0.9)
        )
        row = dict(n=len(j), survival=valid.mean(), quiet=quiet.mean(), extended=int((d[j] > 0).sum()))
        if i >= 2:
            idx = 6 + d[j] + np.arange(30)[:, None]
            v = a[idx, j, :7].copy()
            v[:, :, 4:6] -= a[idx[0] - 1, j, 4:6]
            if i == 4:
                v = v[:, :, [1, 0, 3, 2, 5, 4, 6]]
            _, first, pair, _ = labels(np.pad(v, ((6, 0), (0, 0), (0, 0))))
            row.update(
                first=first.mean(),
                pair=pair.mean(),
                yaw95=np.percentile(abs(a[:45, sel, 8]).max(0), 95),
                limiting=a[:45, sel, 10].mean(),
                target95=np.percentile(np.rad2deg(a[:45, sel, 9].max(0)), 95),
            )
        if i >= 3:
            idx = 66 + d[sel] + np.arange(180)[:, None]
            v = a[idx, sel, :4]
            f = v[:, :, 2:4]
            gap = np.where((f < 1) & (f[:, :, ::-1] > 5), 1000 * v[:, :, :2], 0).clip(0)
            gap = gap.reshape(6, 30, len(sel), 2).max(1)
            row.update(
                power=b[480:, sel, 1].mean(),
                peak_force95=np.percentile(b[:, sel, 0].max(0), 95),
                speed=np.median((a[239, sel, 4:6] - a[59, sel, 4:6]).mean(1) / 6),
                clearance_mm=np.median(gap, axis=(0, 1)).tolist(),
                bilateral20=(gap.min(2) >= 20).mean(),
            )
        result[profile] = row
    return result


def assess(run, name):
    result = {}
    for group, seed in [("nominal", 3711), ("combined", 3712)]:
        result[group] = qualification(ROOT / "qualification" / run / group / str(seed) / f"{name}.npz")
    for start, profile in [(0, "normal"), (186, "reconstructed")]:
        results = []
        times = []
        rates = []
        for seed in [3701, 3702]:
            with np.load(OUT / run / str(seed) / name / f"{start}_270.npz") as z:
                sl = slice(None) if start else slice(0, None, 5)
                a = z["frames"][:, sl]
                d = z["delay"][sl]
                results.append(a)
                times.append(d)
                rates.append((a[-1, :, 6] == 0).mean())
        row = metrics(np.concatenate(results, 1), np.concatenate(times), start)
        row["survival_by_seed"] = rates
        result[profile] = row
    blockers = []
    r = result["reconstructed"]
    nom = result["nominal"]
    if r["alive"] / r["n"] < 0.95:
        blockers.append("reconstructed survival below 95%")
    if r["yaw95"] >= 10:
        blockers.append("reconstructed p95 launch yaw at least 10 degrees")
    if result["normal"]["pair"] / result["normal"]["n"] < 0.95:
        blockers.append("normal screening pairs below 95%")
    for p in ("short", "long", "right"):
        if nom[p]["survival"] < 0.99 or nom[p]["pair"] < 0.95:
            blockers.append(f"{p}: survival below 99% or pairs below 95%")
    result["numerical_blockers"] = blockers
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    args = p.parse_args()
    results = {name: assess(args.run, name) for name in ("source", "timer", "6079")}
    for key, r in results.items():
        print(key, r["numerical_blockers"])
        for group in ("nominal", "combined"):
            print(group, r[group]["long"])
    (ROOT / "qualification" / args.run / "summary.json").write_text(
        json.dumps(results, indent=2, default=float, allow_nan=False)
    )
