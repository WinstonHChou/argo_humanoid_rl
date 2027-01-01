"""Support screening: distinguish actual rotation from step suppression or loss of balance."""

import argparse
import csv
from pathlib import Path

import numpy as np
from report_v37a import mechanics, windows


def read_batch(path):
    with np.load(path / "screen.npz") as f:
        a = f["frames"]
        draw = np.column_stack((f["draw"], f["static"][:, 20:]))
    valid, dy, early, late = windows(a)
    # Observations are pre-action; ground labels for action k are stored at k+1.
    force = a[27:87, :, 46:48]
    gap = a[27:87, :, 44:46]
    supported = np.where((force < 1) & (force[:, :, ::-1] > 5), gap * 1000, 0).clip(0)
    peaks = np.stack([supported[i * 15 : (i + 1) * 15, :, i % 2].max(0) for i in range(4)])
    row = dict(
        valid=valid,
        alive=a[-1, :, 48] == 0,
        dy=dy,
        early=early,
        late=late,
        all_lifts=(peaks >= 15).all(0) & (a[86, :, 48] == 0),
        knee=np.rad2deg(a[85, :, 11] + 0.4),
    )
    if (path / "physics.npy").is_file():
        b = np.load(path / "physics.npy", mmap_mode="r")
        row.update(mechanics(b, a[19, :, 43]))
        right = b[112:160]
        fz = right[:, :, 25]
        angle = np.diff(np.unwrap(b[112:161, :, 11], axis=0), axis=0)
        row["right_twist"] = np.rad2deg(np.abs(angle) * (fz > 5)).sum(0)
        row["right_slip"] = (right[:, :, 31] * fz).sum(0) * 1000 / fz.sum(0).clip(0.001)
    return draw, row


def summary(g):
    v = g["valid"]
    total = g["dy"]
    severe = v & (total < -20)
    count = len(v)
    row = dict(
        n=count,
        valid=v.sum(),
        survive=g["alive"].sum(),
        neg20=severe.sum(),
        pos20=sum(v & (total > 20)),
        neg10=sum(v & (total < -10)),
        first_burst=sum(v & (g["early"] < -10)),
        all_lifts=g["all_lifts"].sum(),
        yaw95=np.percentile(abs(total[v]), 95),
        yaw99=np.percentile(abs(total[v]), 99),
        knee95=np.percentile(g["knee"][v], 95),
    )
    if "slip" in g:
        row.update(
            corner25=sum(v & (g["corner_ms"] >= 25)),
            left_twist95=np.percentile(abs(g["loaded_yaw"][v]), 95),
            left_slip95=np.percentile(g["slip"][v], 95),
            right_twist95=np.percentile(g["right_twist"][v], 95),
            right_slip95=np.percentile(g["right_slip"][v], 95),
            ankle95=np.percentile(g["ankle_torque"][v], 95),
            error95=np.percentile(g["ankle_error"][v], 95),
            vy05=np.percentile(g["vy232"][v], 5),
        )
    return row


def report(root, models, seeds, cases, worlds):
    rows = []
    for case in cases:
        base = []
        for name in models:
            groups = []
            for i, seed in enumerate(seeds):
                path = root / name / f"{worlds}_{seed}_{case}"
                # Prefer isolated same-startup-seed recaptures. Always verify the actual solver draws.
                matched = root.parent / "matched" / root.name / name / path.name
                static, g = read_batch(matched if matched.is_dir() else path)
                if name == "source":
                    base.append(static)
                np.testing.assert_array_equal(base[i], static)
                groups.append(g)
                if worlds == 1024 and seed == 151:
                    print(name, "world419", {k: round(float(v[419]), 2) for k, v in g.items()})
                rows.append(dict(case=case, model=name, seed=seed, **summary(g)))
            common = set.intersection(*(set(g) for g in groups))
            merged = {key: np.concatenate([g[key] for g in groups]) for key in common}
            row = dict(case=case, model=name, seed="pool", **summary(merged))
            rows.append(row)
            if name == "source":
                print(*row.keys())
            print(*(round(float(v), 3) if isinstance(v, np.floating) else v for v in row.values()))
    with (root / ("screen_" + "_".join(map(str, seeds)) + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--models", nargs="+", default=["source", "6079"])
    p.add_argument("--seeds", type=int, nargs="+", default=[3741, 3742])
    p.add_argument("--cases", nargs="+", default=["base", "tail"])
    p.add_argument("--worlds", type=int, default=4096)
    args = p.parse_args()
    assert args.models[0] == "source"
    report(Path("outputs/v37b") / args.run.name, args.models, args.seeds, args.cases, args.worlds)
