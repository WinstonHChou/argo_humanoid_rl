"""Frozen trajectory comparisons. Score recovery independently from the first scheduled landing."""

import argparse
import csv

import numpy as np
from eval_v36c import GROUPS, OUT
from report_v36a import labels
from report_v36b import outcomes


def score(a, start):
    offset = max(180, start) - 180
    alive, quiet, yaw = outcomes(a)
    b = np.pad(a[:, :, :7], ((offset, 0), (0, 0), (0, 0)))
    _, first, pair, height = labels(b)
    ok = a[20 - offset, :, 6] == 0
    distance = a[89 - offset, :, 4:6].mean(1)
    peak = abs(yaw[: 36 - offset]).max(0)
    # Count failure, stalling and uncontrolled yaw as unsuccessful even if the robot later rests.
    controlled = quiet & (distance > 0.15) & (peak < 10) & (abs(yaw[-1]) < 10)
    return dict(
        n=len(ok),
        alive=alive.sum(),
        quiet=quiet.sum(),
        controlled=controlled.sum(),
        first=first.sum(),
        pair=pair.sum(),
        low=((height < 8) & ok).sum(),
        pivot=((abs(yaw[20 - offset]) > 15) & ok).sum(),
        yaw50=np.median(peak[ok]),
        yaw95=np.percentile(peak[ok], 95),
        travel=np.median(distance[alive]),
        target95=np.rad2deg(np.percentile(a[: 36 - offset, ok, 11].max(0), 95)),
        limited=a[: 36 - offset, ok, 12].any(0).sum(),
    )


def report(run, names, seeds, starts):
    from report_v36b import likeness

    rows = []
    assert names[0] == "source"
    for start in starts:
        similar = None
        baseline = None
        for name in names:
            frames = []
            settings = []
            for seed in seeds:
                with np.load(OUT / run / str(seed) / name / f"{start}_270.npz") as data:
                    assert data["seed"] == seed and data["start"] == start
                    a = data["frames"]
                    imu = data["imu"]
                    frames.append(np.concatenate((a, np.pad(imu, ((0, len(a) - len(imu)), (0, 0), (0, 0)))), axis=2))
                    settings.append(data["static"])
            a = np.concatenate(frames, axis=1)
            static = np.concatenate(settings)
            if baseline is None:
                baseline = static
            np.testing.assert_array_equal(baseline, static)
            for j, label in enumerate(GROUPS if not start else [f"implant{start}"]):
                sel = slice(None) if start else slice(j, None, len(GROUPS))
                x = a[:, sel]
                values, counts = np.unique(static[sel, -1], return_counts=True)
                assert len(values) == 5 and np.ptp(counts) == 0
                row = dict(model=name, profile=label, **score(x, start))
                rows.append(row)
                if start in (0, 186) and label in ("handoff", "implant186"):
                    if name == "source":
                        similar = likeness(x, max(start, 180))
                    if similar.any():
                        rows.append(dict(model=name, profile=label + "_source_like", **score(x[:, similar], start)))
                if len(rows) == 1:
                    print(*row.keys())
                print(*[round(float(v), 3) if isinstance(v, np.floating) else v for v in row.values()])
    dest = OUT / run / ("summary_" + "_".join(map(str, seeds)) + ".csv")
    with dest.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("--models", nargs="+", default=["source", "5960", "6000", "6040", "6079"])
    p.add_argument("--seeds", type=int, nargs="+", default=[3671])
    p.add_argument("--starts", type=int, nargs="+", default=[0, 186])
    args = p.parse_args()
    report(args.run, args.models, args.seeds, args.starts)
