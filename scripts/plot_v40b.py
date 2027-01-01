"""Matched cohort medians and 10–90% ranges, by direction. Keep heading signed in world coordinates."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(root):
    with np.load(root / "339.npz") as a, np.load(root / "498.npz") as b:
        np.testing.assert_array_equal(a["static"], b["static"])
        frames = [a["frames"], b["frames"]]
    fig, axes = plt.subplots(3, 2, figsize=(12, 8), layout="constrained", sharex=True, sharey="row")
    time = (np.arange(240) + 1) / 30
    goal = 1000 * 0.04 * np.cumsum(np.minimum(np.arange(1, 241), 126 - np.arange(240)).clip(0, 30)) / 900
    for j, sign in enumerate((1, -1)):
        area = slice(320 * (j + 1), 320 * (j + 2))
        common = np.logical_and.reduce([f[-1, area, 11] == 0 for f in frames])
        ax = axes[:, j]
        ax[0].set_title(("Left" if j == 0 else "Right") + f" • {common.sum()} common survivors")
        ax[0].plot(time, goal * sign, "k--", label="Requested")
        for f, label, color in zip(frames, ["A339", "B498"], ["#c56b33", "#007e83"], strict=True):
            v = f[:, area][:, common]
            for p, y in zip(ax, (v[:, :, 6:8].mean(2) * 1000, v[:, :, 4:6].mean(2) * 1000, v[:, :, 9]), strict=True):
                lo, mid, hi = np.percentile(y, [10, 50, 90], axis=1)
                p.fill_between(time, lo, hi, color=color, alpha=0.13)
                p.plot(time, mid, label=label, color=color, lw=2)
        for p in ax:
            p.axvspan(4.2, 8, color="grey", alpha=0.1)
            p.axvline(4.2, ls=":", color="grey")
            p.set_xlim(0, 8)
            p.grid(alpha=0.22)
        ax[2].set_xlabel("Seconds since lateral command")
    for p, title in zip(axes[:, 0], ["Lateral travel (mm)", "Fore/aft drift (mm)", "Heading change (°)"], strict=True):
        p.set_ylabel(title)
    axes[0, 0].legend()
    fig.suptitle("Argo • 0.04 m/s • median and 10–90% • shaded stop from 4.2 s")
    fig.savefig(root / "comparison.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    plot(parser.parse_args().root)
