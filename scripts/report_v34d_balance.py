"""Report local, stance-positive balance traces and frozen first-swing probes."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from report_v34c_launch import landing


def metrics(a, b, n, side):
    stop = 3 + n
    t = 8 * stop
    ok = b[stop - 1, :, 1] == 0

    def med(x):
        return float(np.median(x[ok]))

    f = a[:, :, 6:8].reshape(len(b), 8, len(ok), 2).mean(1)
    share = f[:, :, 1 - side] / f.sum(2).clip(1)
    cy, vy, height, fy, xi, cop = a[:, :, :6].transpose(2, 0, 1)
    margin = xi - fy + 0.026
    accel = np.gradient(vy, 1 / 240, axis=0)
    held = (share[stop - 3 : stop] >= 0.8).all(0) & ok
    toward = vy[t - 1] > 0
    valid = b[-1, :, 1] == 0
    row = dict(
        stance=("R", "L")[side],
        ticks=n,
        live=ok.sum(),
        finish=valid.sum(),
        share=med(share[stop - 1]),
        held=held.sum(),
        toward=(toward & ok).sum(),
        both=(held & toward).sum(),
        width_mm=med(fy[0]) * 2000,
        peak_v=med(vy[24:t].max(0)) * 1000,
        peak_ms=med(vy[24:t].argmax(0)) / 0.24,
        start_mm=med(cy[23]) * 1000,
        dy_mm=med(cy[t - 1] - cy[23]) * 1000,
        vy_mm_s=med(vy[t - 1]) * 1000,
        ay=med(accel[t - 8 : t].mean(0)),
        height=med(height[t - 1]),
        cop_mm=med(cop[t - 8 : t].mean(0)) * 1000,
        xi_mm=med(xi[t - 1]) * 1000,
        margin_mm=med(margin[t - 1]) * 1000,
        best_mm=med(margin[24:t].max(0)) * 1000,
        peak_H=med(np.linalg.norm(a[24:t, :, 9:12], axis=2).max(0)),
        after_low=((share[stop : stop + 6].min(0) < 0.2) & valid).sum(),
        hip95=np.rad2deg(np.percentile(b[3:stop, ok, 3], 95)),
        reflection95=np.rad2deg(np.percentile(b[3:stop, ok, 4], 95)),
        limit_pct=100 * b[3:stop, ok, 2].mean(),
    )
    if b.shape[2] > 5:
        events = []
        for i in range(2):
            s = side ^ i
            sl = slice(stop + i * 15, stop + i * 15 + 15)
            live = b[sl.stop - 1, :, 1] == 0
            h = np.where((f[sl, :, s] < 1) & (f[sl, :, 1 - s] > 5), 1000 * b[sl, :, 5 + s], 0).clip(0)
            events.append(landing(h, f[sl, :, s], b[sl, :, 7 + s]) & live)
            row[f"lift{i + 1}"] = np.median(h[:, live].max(0))
            row[f"step{i + 1}"] = events[-1].sum()
        row["pair"] = (events[0] & events[1]).sum()
        row["swing_limit"] = 100 * b[stop:, valid, 2].mean()
        row["swing_hip95"] = np.rad2deg(np.percentile(b[stop:, valid, 3], 95))
    return row


def plot(root, a, b):
    fig, ax = plt.subplots(3, 2, figsize=(11, 8), sharex=True, layout="constrained")
    x = (np.arange(len(a)) - 24) / 0.24
    for s in range(2):
        ok = b[-1, s, :, 1] == 0
        v = a[:, s][:, ok]
        f = v[:, :, 6:8]
        share = f[:, :, 1 - s] / f.sum(2).clip(1)
        ax[0, s].plot(x, np.median(share, 1) * 100)
        ax[0, s].axhline(80, ls=":", color="grey")
        ax[0, s].set_title(["Right stance", "Left stance"][s])
        ax[0, s].set_ylabel("Stance load (%)")
        for j, name in [(0, "CoM"), (4, "XCoM"), (5, "CoP")]:
            ax[1, s].plot(x, np.median(v[:, :, j], 1) * 1000, label=name)
        ax[1, s].plot(x, np.median(v[:, :, 3], 1) * 1000 - 26, ls=":", color="k", label="Nominal inner edge")
        ax[1, s].legend(ncol=2, fontsize=8)
        ax[1, s].set_ylabel("Toward stance (mm)")
        ax[2, s].plot(x, np.median(v[:, :, 1], 1) * 1000)
        ax[2, s].axhline(0, color="grey", ls=":")
        ax[2, s].set(ylabel="CoM velocity (mm/s)", xlabel="Time from command (ms)")
        for axis in ax[:, s]:
            axis.axvspan(0, 300, color="green", alpha=0.08)
            axis.axvline(300, ls="--", color="grey")
            axis.grid(alpha=0.15)
    fig.suptitle("4600 • median at 240 Hz • positive toward stance • cancel at 300 ms")
    fig.savefig(root / "balance.png", dpi=150)
    plt.close(fig)


def report(root):
    baseline = np.load(root / "base.npz")["static"]
    rows = [[], []]
    for p in sorted(root.glob("*.npz")):
        with np.load(p) as d:
            np.testing.assert_array_equal(baseline, d["static"])
            n = int(d["duration"])
            a = d["samples"]
            b = d["frames"]
        a = a.reshape(len(a), 2, -1, a.shape[-1])
        b = b.reshape(len(b), 2, -1, b.shape[-1])
        if p.stem == "base":
            plot(root, a, b)
            ok = b[-1, :, :, 1] == 0
            corr = np.corrcoef((np.diff(a[:, :, :, 0][:, ok], axis=0) * 240).ravel(), a[1:, :, :, 1][:, ok].ravel())[
                0, 1
            ]
            print("CoM derivative check", corr)
            assert corr > 0.99
        for side in range(2):
            row = metrics(a[:, side], b[:, side], n, side)
            rows[int("pair" in row)].append(dict(mode=p.stem, **row))
    for group, name in zip(rows, ["balance", "probe"], strict=True):
        if not group:
            continue
        with (root / f"{name}.csv").open("w", newline="") as out:
            w = csv.DictWriter(out, fieldnames=list(group[0]))
            w.writeheader()
            w.writerows(group)
        print(*group[0])
        for r in group:
            print(*(round(float(v), 4) if isinstance(v, (float, np.floating)) else v for v in r.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
