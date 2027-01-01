"""Side-step screen: separate actual supported steps from yaw reversal and post-command drift."""

import argparse
import csv
from pathlib import Path

import numpy as np
from report_v40a import analyze


def metrics(a, b, speed):
    out = analyze(a, speed)
    if speed == 0 or not out["alive"]:
        return out
    good = a[-1, :, 11] == 0
    direction = np.sign(speed)
    lead = int(speed < 0)
    heading = a[:, good, 9] * direction
    stop = heading[125]
    end = heading[-1]
    change = abs(heading[126:] - stop).max(0)
    y = a[:, good, 6 + lead] * direction
    first = (y[20] - y[5]) * 1000
    load = b[: 126 * 8, good, 0]
    watts = b[36 * 8 : 96 * 8, good, 1]
    out.update(
        first_step=np.median(first),
        walk_yaw95=np.percentile(abs(heading[:126]).max(0), 95),
        stop_yaw=np.median(stop),
        final_yaw=np.median(end),
        turn50=np.median(change),
        turn95=np.percentile(change, 95),
        reverse=((stop * end < 0) & (abs(end - stop) > 10)).sum(),
        force95=np.percentile(load.max(0), 95),
        watts=watts.mean(),
        tilt95=np.percentile(a[:, good, 10].max(0), 95),
    )
    return out


def report(root):
    rows = []
    for folder in sorted(root.glob("*/*")):
        if not folder.is_dir():
            continue
        ref = None
        for path in sorted(folder.glob("*.npz")):
            with np.load(path) as data:
                s = data["static"]
                a = data["frames"]
                b = data["samples"]
                speeds = data["speeds"]
            if ref is None:
                ref = s
            np.testing.assert_array_equal(ref, s)
            assert a.shape == (240, 960, 15) and b.shape == (1920, 960, 2)
            for speed, x, y in zip(speeds, np.split(a, 3, axis=1), np.split(b, 3, axis=1), strict=True):
                rows.append(
                    dict(case=folder.parent.name, seed=folder.name, k=path.stem, vy=speed, **metrics(x, y, speed))
                )
    keys = list(dict.fromkeys(key for row in rows for key in row))
    assert keys
    with (root / "report.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    columns = [
        "case",
        "seed",
        "k",
        "vy",
        "alive",
        "quiet",
        "first_pair",
        "middle_pairs",
        "all_pairs",
        "controlled",
        "first_step",
        "travel_mm",
        "fore_aft_mm",
        "yaw95",
        "turn50",
        "turn95",
        "reverse",
        "lead_gap",
        "trail_gap",
        "limited_pct",
        "force95",
        "watts",
    ]
    print(*columns)
    for row in rows:
        print(
            *(
                round(float(row[k]), 3) if isinstance(row[k], (np.floating, float)) else row[k]
                for k in columns
                if k in row
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    report(Path("outputs/v40b") / p.parse_args().run.name)
