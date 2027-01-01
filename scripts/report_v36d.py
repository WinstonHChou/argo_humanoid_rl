"""Distinguish wall-clock and scheduled first-pair outcomes in delayed starts."""

import argparse
import csv

import numpy as np
from eval_v36c import GROUPS
from eval_v36d import OUT
from report_v36a import labels
from report_v36b import likeness, outcomes


def metrics(a, delay, start):
    n = len(delay)
    j = np.arange(n)
    k = max(180, start)
    base = 186 - k
    alive, quiet, yaw = outcomes(a)

    def land(extra):
        idx = base + extra[None, :] + np.arange(30)[:, None]
        b = a[idx, j, :7].copy()
        # No forward credit for displacement before committing to swing.
        b[:, :, 4:6] -= np.where((idx[0] > 0)[:, None], a[idx[0] - 1, j, 4:6], 0.0)
        return labels(np.pad(b, ((6, 0), (0, 0), (0, 0))))[1:]

    first, pair, height = land(delay)
    absolute = land(np.zeros_like(delay))[1]
    # Equal absolute horizon for all conditions, through the latest second landing.
    valid = a[224 - k, :, 6] == 0
    peak = np.abs(yaw[: 225 - k]).max(0)
    distance = a[269 - k, :, 4:6].mean(1)
    controlled = quiet & (distance > 0.15) & (peak < 10) & (np.abs(yaw[-1]) < 10)
    delta = np.rad2deg(a[: 225 - k, :, 11].max(0))
    return dict(
        n=n,
        delayed=(delay > 0).sum(),
        extra=np.mean(delay),
        alive=alive.sum(),
        quiet=quiet.sum(),
        controlled=controlled.sum(),
        first=first.sum(),
        pair=pair.sum(),
        controlled_pair=(controlled & pair).sum(),
        absolute_pair=absolute.sum(),
        low=((height < 8) & valid).sum(),
        yaw50=np.median(peak[valid]),
        yaw95=np.percentile(peak[valid], 95),
        target95=np.percentile(delta[valid], 95),
        travel=np.median(distance[alive]),
    )


def report(run, names, seeds, starts):
    assert names[0] == "source"
    rows = []
    for start in starts:
        for name in names:
            data = []
            settings = []
            delays = []
            imu = []
            for seed in seeds:
                with np.load(OUT / run / str(seed) / name / f"{start}_270.npz") as z:
                    data.append(z["frames"])
                    settings.append(z["static"])
                    delays.append(z["delay"])
                    imu.append(z["imu"])
            a = np.concatenate(data, 1)
            s = np.vstack(settings)
            d = np.concatenate(delays)
            if name == "source":
                reference = s
                similar = likeness(np.concatenate([a[:40], np.concatenate(imu, 1)], 2), max(start, 180))
            if run.endswith("_grounded"):
                # The grounded velocity fit can differ by floating-point reduction order.
                np.testing.assert_array_equal(s[:, :-4], reference[:, :-4])
                np.testing.assert_array_equal(s[:, -1], reference[:, -1])
                np.testing.assert_allclose(s[:, -4:-1], reference[:, -4:-1], atol=2e-7, rtol=0)
            else:
                np.testing.assert_array_equal(s, reference)
            mask = np.arange(len(d))
            groups = (
                {"implant": mask >= 0, "similar": similar}
                if start
                else {g: mask % 5 == i for i, g in enumerate(GROUPS)}
            )
            for group, sel in groups.items():
                if not sel.any():
                    continue
                row = dict(model=name, group=group, **metrics(a[:, sel], d[sel], start))
                rows.append(row)
                if len(rows) == 1:
                    print(*row.keys())
                print(*(round(float(v), 3) if isinstance(v, np.floating) else v for v in row.values()))
    with (OUT / run / ("scores_" + "_".join(map(str, seeds)) + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("--models", nargs="+", default=["source", "timer", "6039", "fixed6039"])
    p.add_argument("--seeds", type=int, nargs="+", default=[3681])
    p.add_argument("--starts", type=int, nargs="+", default=[0, 186])
    args = p.parse_args()
    report(args.run, args.models, args.seeds, args.starts)
