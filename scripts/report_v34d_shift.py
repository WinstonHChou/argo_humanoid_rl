"""Score sustained, not instantaneous, load transfer at the end of preparation."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def score(samples, frames, group):
    a = samples[:, :, group]
    b = frames[:, group]
    stance = 2 - group
    force = a[:, :, :, :2].mean(1)
    total = force.sum(2)
    share = force[:, :, stance] / total.clip(1)
    held = (share[7:10] >= 0.8).all(0)
    contact = (force[1:10].min((0, 2)) > 0.6) & (total[1:10].min(0) > 13) & (total[1:10].max(0) < 26)
    lift = a[1:10, :, :, 2:4].max((0, 1, 3)) * 1000
    travel = a[1:10, :, :, 4:].max((0, 1, 3)) * 1000
    tilt = b[180:219, :, 0].max(0)
    limited = b[180:189, :, 2]
    live = b[-1, :, 1] == 0
    valid = b[188, :, 1] == 0
    stable = (lift < 2) & (travel < 4) & contact & (tilt < 5) & live
    ok = held & stable & ~limited.any(0)
    return dict(
        side="right_stance" if stance else "left_stance",
        survive=live.sum(),
        initial=np.median(share[0, valid]),
        end=np.median(share[9, valid]),
        held=(held & valid).sum(),
        contact=(contact & valid).sum(),
        stable=stable.sum(),
        passed=ok.sum(),
        lift95=np.percentile(lift[valid], 95),
        travel95=np.percentile(travel[valid], 95),
        tilt95=np.percentile(tilt[live], 95),
        limit_pct=100 * limited[:, valid].mean(),
        hip95=np.rad2deg(np.percentile(b[180:189, valid, 3], 95)),
        recovered=(live & (share[39] > 0.3) & (share[39] < 0.7)).sum(),
    ), np.median(share[:18, valid], 1)


def main(root):
    rows = []
    static = None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for p in sorted(root.glob("model_*.npz")):
        with np.load(p) as d:
            if static is None:
                static = d["static"]
            np.testing.assert_array_equal(static, d["static"])
            a = d["samples"]
            b = d["frames"]
            for group, ax in enumerate(axes, 1):
                metrics, curve = score(a, b, group)
                rows.append(dict(model=p.stem, stand=(b[-1, 0, :, 1] == 0).sum(), **metrics))
                ax.plot(np.arange(18), 100 * curve, label=p.stem)
                ax.set_title(metrics["side"].replace("_", " "))
    for ax in axes:
        ax.axhline(80, color="gray", ls="--")
        ax.axvspan(7, 9, alpha=0.12)
        ax.set(xlabel="Control decisions (cancel after 9)", ylabel="Median stance load (%)", ylim=(0, 105))
        ax.legend(fontsize=8)
    fig.savefig(root / "shift.png", dpi=150)
    plt.close(fig)
    print(*rows[0])
    for row in rows:
        print(*(round(float(v), 3) if isinstance(v, np.floating) else v for v in row.values()))
    with (root / "shift.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
