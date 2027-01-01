"""Native 60/40 transfer comparison for each simulated reversal condition."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(folder):
    fig, axes = plt.subplots(3, 3, figsize=(12, 8), sharex=True, sharey="row", layout="constrained")
    for k, color in [(319, "#586678"), (418, "#087e73")]:
        with np.load(folder / f"{k}_aligned.npz") as f:
            m = dict(f)
        a = np.load(folder / f"{k}_posture.npy")
        a = a[30:] - a[:30].mean(0)
        force = np.load(folder / f"{k}.npy", mmap_mode="r")[:, :, :, 0].reshape(len(a), 8, -1, 2).mean(1)
        t = np.arange(len(a)) / 30
        for j, r in enumerate(np.unique(m["play"])):
            use = m["live"] & (m["goal"] < 0) & (m["play"] == r)
            axes[0, j].set_title(f"{r:g}° simulated pitch play")
            for axis, signal in zip(
                axes[:, j],
                [force[:, :, 1] / force.sum(2).clip(0.01) * 100, np.degrees(a[:, :, 3]), a[:, :, 0] * 1000],
                strict=True,
            ):
                lo, med, hi = np.percentile(signal[:, use], [5, 50, 95], axis=1)
                axis.plot(t, med, label="B319" if k == 319 else "C418", color=color)
                axis.fill_between(t, lo, hi, alpha=0.13, color=color)
    for row, label in zip(axes, ["Right load (%)", "Torso yaw change (°)", "L−R ankle X change (mm)"], strict=True):
        row[0].set_ylabel(label)
        for axis in row:
            axis.axvspan(2, 5, color="grey", alpha=0.1)
            axis.axvline(7, color="grey", ls=":")
            axis.grid(alpha=0.2)
    for axis in axes[-1]:
        axis.set_xlabel("Seconds from ramp start")
    axes[0, 0].legend()
    fig.suptitle(f"{folder.name} • simulation • survivor median and 5–95% range")
    fig.savefig(folder / "comparison.png", dpi=140)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
