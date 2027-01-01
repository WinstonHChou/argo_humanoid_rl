"""Check alternating *lead* at contact, not just alternating support. Use --long recordings."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def contacts(batch, side):
    """As in the V3.3A visual review: omit the first 2 s and reject shallow chatter."""
    c = batch["force"][:, :, side] > 1
    h = batch["height"][:, :, side]
    peak = np.maximum.reduce([h[60 - j : len(h) - j] for j in range(1, 10)])
    t, i = np.where(c[60:] & ~c[59:-1] & ~c[58:-2] & (peak > 0.008))
    t += 60
    lead = (1 - 2 * side) * batch["torso_lead"][t, i] * 1000
    return t, i, lead, peak[t - 60, i] * 1000


def analyze(path):
    with np.load(path) as data:
        a = dict(data)
    assert len(a["yaw"]) == 270
    ok = ~a["fail"].astype(bool).any(0)
    records = []
    for side in (0, 1):
        t, i, lead, peak = contacts(a, side)
        records.extend(zip(i, t, np.full_like(t, side), lead, peak, strict=True))
    records.sort()
    rows = []
    for i in np.flatnonzero(ok):
        events = [ev for ev in records if ev[0] == i]
        pairs = [
            (prev[3], cur[3])
            for prev, cur in zip(events, events[1:], strict=False)
            if prev[2] != cur[2] and 6 <= cur[1] - prev[1] <= 24
        ]
        if not pairs:
            continue
        left, right = [[e for e in events if e[2] == side] for side in (0, 1)]
        lengths = np.array(pairs)
        asym = abs(lengths[:, 0] - lengths[:, 1]) / np.maximum(abs(lengths).sum(1), 1.0)
        rows.append(
            dict(
                trial=i,
                mu=(0.4, 0.7, 1.0, 1.4, 1.8)[i // 64],
                left=np.median([e[3] for e in left]),
                right=np.median([e[3] for e in right]),
                left_lift=np.median([e[4] for e in left]),
                right_lift=np.median([e[4] for e in right]),
                asym=np.median(asym),
                alternation=len(pairs) / (len(events) - 1),
                pairs=len(pairs),
                cadence=len(events) / 7,
                reciprocal_pct=100 * (lengths.min(1) >= 60).mean(),
                yaw_peak=np.rad2deg(abs(a["yaw"][:30, i]).max()),
                vx=(a["pos"][-1, i, 0] - a["pos"][29, i, 0]) / 8,
                side=abs(a["pos"][-1, i, 1]),
                width_mm=1000 * np.median(a["width"][60:, i]),
                limited_pct=a["limited"][:, i].mean() * 100,
            )
        )
    if not rows:
        raise ValueError(f"No supported pairs in {path}")
    with path.with_suffix(".steps.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(
        path.stem,
        "survived",
        ok.sum(),
        "scored",
        len(rows),
        "of",
        len(ok),
        "AI<0.15",
        sum(row["asym"] < 0.15 for row in rows),
    )
    print(
        "pooled touchdown medians",
        *[round(float(np.median([e[3] for e in records if e[2] == side and ok[e[0]]])), 1) for side in (0, 1)],
    )
    keys = list(rows[0])[2:]
    print("mu", *keys)
    for mu in [None, 0.4, 0.7, 1.0, 1.4, 1.8]:
        subset = [row for row in rows if mu is None or row["mu"] == mu]
        if subset:
            print(mu or "all", *(round(float(np.median([row[k] for row in subset])), 3) for k in keys))
    return a, rows


def plot(paths):
    fig, axes = plt.subplots(
        2, len(paths), figsize=(6 * len(paths), 7), layout="constrained", squeeze=False, sharey="row"
    )
    for col, path in enumerate(paths):
        data, rows = analyze(path)
        idx = [row["trial"] for row in rows]
        lead = 1000 * data["torso_lead"][60:150, idx]
        x = np.arange(1, 91) / 30
        lo, mid, hi = np.percentile(lead, [10, 50, 90], axis=1)
        ax = axes[0, col]
        ax.fill_between(x, lo, hi, alpha=0.2, color="#126987")
        ax.plot(x, mid, color="#126987")
        ax.axhline(0, color="#555", lw=0.8)
        ax.set(
            title=f"{path.stem} • + left ahead / − right ahead",
            xlabel="Seconds after first 2 s",
            ylabel="Ankle lead (mm)",
        )
        ax = axes[1, col]
        for j, key in enumerate(["left", "right"]):
            vals = [row[key] for row in rows]
            ax.hist(vals, bins=np.arange(-40, 201, 5), color=["#177e80", "#c85627"][j], alpha=0.68, label=key)
        ax.axvline(100, color="grey", ls="--")
        ax.set(xlabel="Lead at touchdown (mm)", ylabel="Trials")
        ax.legend()
    fig.suptitle("Reciprocal stepping at 0.20 m/s • medians by trial, all friction settings")
    fig.savefig(paths[-1].parent / "footfalls.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("long_runs", type=Path, nargs="+")
    plot(p.parse_args().long_runs)
