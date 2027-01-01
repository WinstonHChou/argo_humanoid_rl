"""Count supported landings, not sliding or survival alone. All-start counts; continuous metrics on survivors."""

import argparse
import csv
from pathlib import Path

import numpy as np
from report_v34c_launch import landing


def analyze(a, speed):
    n = a.shape[1]
    alive = a[-1, :, 11] == 0
    f = a[:, :, 2:4]
    tail = a[-30:]
    quiet = (
        alive
        & (tail[:, :, 10].max(0) < 6)
        & (tail[:, :, 13].mean(0) < 0.05)
        & (tail[:, :, 14].mean(0) < 0.15)
        & ((tail[:, :, 2:4] > 1).all(2).mean(0) >= 0.9)
    )
    result = dict(n=n, alive=alive.sum(), quiet=quiet.sum())
    if not alive.any() or speed == 0:
        return result
    direction = np.sign(speed)
    lead = int(speed < 0)
    y = a[:, :, 6:8] * direction
    middle = y.mean(2)
    x = a[:, :, 4:6].mean(2)
    lifts = []
    steps = []
    passes = []
    supported_steps = []
    widths = []
    for j in range(8):
        foot = lead ^ (j % 2)
        start = 6 + j * 15
        sl = slice(start, start + 15)
        swing = f[sl, :, foot]
        stance = f[sl, :, 1 - foot]
        h = np.where((swing < 1) & (stance > 5), a[sl, :, foot] * 1000, 0).clip(0)
        travel = y[sl, :, foot] - y[start - 1, :, foot]
        lifts.append(h.max(0))
        steps.append(travel[-1] * 1000)
        widths.append(a[start + 14, :, 8] * 1000)
        valid = a[start + 14, :, 11] == 0
        passes.append(landing(h, swing, travel) & valid)
        # Separately report lower, shorter supported steps in ramp windows, never as a strict pass.
        supported_steps.append(landing(h, swing, travel, clearance_mm=10, advance_m=0.010) & valid)
    pairs = np.array(passes).reshape(4, 2, n).all(1)
    compact = np.array(supported_steps).reshape(4, 2, n).all(1)
    crossed = (a[:, :, 8] <= 0) & (a[:, :, 11] == 0)
    yaw = abs(a[:, :, 9]).max(0)
    drift = abs(x[125])
    dy = middle[125]
    controlled = (
        quiet
        & (dy >= abs(speed) * (97 / 30) * 0.75)
        & (drift < 0.05)
        & (yaw < 10)
        & (~crossed.any(0))
        & pairs[1:3].all(0)
    )
    result.update(
        first_pair=pairs[0].sum(),
        middle_pairs=pairs[1:3].sum(),
        last_pair=pairs[3].sum(),
        all_pairs=pairs.all(0).sum(),
        controlled=controlled.sum(),
        cross=crossed.any(0).sum(),
        both_advance=((y[125].min(1) > 0.05) & alive).sum(),
        travel_mm=np.median(dy[alive]) * 1000,
        steady_mps=np.median((middle[95] - middle[35])[alive]) / 2,
        fore_aft_mm=np.median(drift[alive]) * 1000,
        yaw95=np.percentile(yaw[alive], 95),
        limited_pct=100 * a[:126, alive, 12].mean(),
        stop_shift_mm=1000 * np.median(abs(middle[-1, alive] - dy[alive])),
        yaw50=np.median(yaw[alive]),
        compact_first=compact[0].sum(),
        compact_middle=compact[1:3].sum(),
        compact_last=compact[3].sum(),
        compact_all=compact.all(0).sum(),
    )
    for i, label in enumerate(("lead", "trail")):
        for key, values in [("gap", lifts), ("step", steps), ("width", widths)]:
            result[label + "_" + key] = np.median(np.array(values)[2 + i : 6 : 2, alive])
    return result


def report(root):
    rows = []
    ref = None
    for path in sorted(root.glob("*.npz"), key=lambda p: int(p.stem)):
        with np.load(path) as z:
            if ref is None:
                ref = z["static"]
            np.testing.assert_array_equal(ref, z["static"])
            speeds = z["speeds"]
            frames = z["frames"]
            assert len(frames) == 240
        for speed, a in zip(speeds, np.split(frames, len(speeds), axis=1), strict=True):
            row = dict(k=path.stem, vy=speed, **analyze(a, speed))
            rows.append(row)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    print(*keys)
    for row in rows:
        print(*(round(float(v), 4) if isinstance(v, (float, np.floating)) else v for v in row.values()))
    with (root / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
