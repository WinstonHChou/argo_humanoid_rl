"""Score both scheduled and actual footfalls in the clock-only experiment."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def landings(a, h):
    # Two consecutive samples of supported clearance followed by forward touchdown.
    raised = np.zeros_like(h[0], dtype=bool)
    landed = np.zeros_like(raised)
    events = []
    for t in range(45):
        if t:
            raised |= (h[t] >= 15) & (h[t - 1] >= 15)
        contact = a[t, :, 5:7] > 1
        landed |= raised & contact & (a[t, :, 7:9] > 0.025)
        raised &= ~contact
        events.append(landed.copy())
    return np.stack(events)


def score(label, model, a, hold):
    mode, side = label.split("_")
    first = int(side == "R")
    second = 1 - first
    # Lead-in starts four ticks before the scheduled swing. Include any
    # movement in the prefix, but never borrow the next scheduled swing.
    offset = {"normal": 0, "hold": 4, "lead": 4, "slow": 6}[mode]
    mid = 15 + offset
    end = mid + 15
    force = a[:, :, 5:7]
    h = np.where((force < 1) & (force[:, :, ::-1] > 5), a[:, :, 3:5] * 1000, 0.0).clip(0)
    valid = a[:, :, 10] == 0
    ok = valid[end - 1]
    complete = valid[-1]
    events = landings(a, h)
    one = h[:mid, :, first].max(0)
    two = h[mid:end, :, second].max(0)
    pair = (one >= 15) & (two >= 15) & ok
    yaw = np.rad2deg(abs(a[:30, :, 0])).max(0)
    plateau_end = len(a) - 150
    return dict(
        model=model,
        clock=label,
        hold=int((~hold).sum()),
        survive=int(complete.sum()),
        first_mm=np.median(one[ok]),
        second_mm=np.median(two[ok]),
        both15=int(pair.sum()),
        scheduled_landed=int((events[mid - 1, :, first] & valid[mid - 1]).sum()),
        any_landed30=int((events[29].any(1) & valid[29]).sum()),
        any_landed45=int((events[-1].any(1) & valid[44]).sum()),
        paired_landed45=int((events[-1].all(1) & valid[44]).sum()),
        yaw=np.median(yaw[valid[29]]),
        yaw95=np.percentile(yaw[valid[29]], 95),
        limited_pct=100 * a[:30, valid[29], 9].mean(),
        dx1_mm=np.median(a[29, valid[29], 1]) * 1000,
        vx=np.median((a[plateau_end - 1, complete, 1] - a[29, complete, 1]) * 30 / (plateau_end - 30)),
        side_mm=1000 * np.median(abs(a[plateau_end - 1, complete, 2])),
        peak_tilt95=np.percentile(a[:45, valid[44], 11].max(0), 95),
    )


def report(root):
    base = None
    rows = []
    for path in sorted(root.glob("*.npz")):
        with np.load(path) as f:
            if base is None:
                base = f["static"]
            np.testing.assert_array_equal(base, f["static"])
            for i, source in enumerate(f["sources"]):
                rows.append(score(path.stem, Path(source).stem, f["a"][:, i], f["hold"][i]))
    rows.sort(key=lambda r: (r["model"], r["clock"]))
    print(*rows[0])
    for r in rows:
        print(*(round(float(x), 3) if isinstance(x, np.floating) else x for x in r.values()))
    with (root / "metrics.csv").open("w", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for j, model in enumerate(sorted({r["model"] for r in rows})):
        subset = [r for r in rows if r["model"] == model]
        ix = np.arange(len(subset))
        names = [r["clock"] for r in subset]
        for k, key in enumerate(["first_mm", "second_mm"]):
            axes[0, j].bar(
                ix + (k - 0.5) * 0.36, [r[key] for r in subset], 0.36, label=["First swing", "Second swing"][k]
            )
        axes[0, j].axhline(15, ls="--", color="black")
        axes[0, j].set(title=model, ylabel="Median supported clearance (mm)")
        axes[0, j].legend()
        for key, title in [
            ("scheduled_landed", "Scheduled first step"),
            ("any_landed45", "Any step by 1.5 s"),
            ("survive", "Survived to end"),
        ]:
            axes[1, j].plot(ix, [r[key] for r in subset], "o-", label=title)
        axes[1, j].set(ylabel="Trials out of 320", ylim=(-5, 330))
        axes[1, j].legend()
        for ax in axes[:, j]:
            ax.set_xticks(ix, names, rotation=30)
            ax.grid(axis="y", alpha=0.25)
    fig.savefig(root / "comparison.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
