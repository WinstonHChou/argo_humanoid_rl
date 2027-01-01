"""Plot the native right60 response from matched stationary identification trials."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(folder, models):
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(11, 10), layout="constrained")
    for k, color in zip(models, ["#747478", "#09796d", "#b45332"], strict=False):
        with np.load(folder / f"{k}_aligned.npz") as m:
            use = (m["goal"] == -0.2) & m["live"]
        a = np.load(folder / f"{k}_posture.npy")[:, use]
        snap = a[30:] - a[:30].mean(0)
        yaw = np.degrees(np.unwrap(a[:, :, 3], axis=0))
        yaw = yaw[30:] - yaw[:30].mean(0)
        force = np.load(folder / f"{k}.npy", mmap_mode="r")[:, :, :, 0][:, use].reshape(len(yaw), 8, -1, 2).mean(1)
        share = force[:, :, 1] / force.sum(2).clip(0.001) * 100
        time = np.arange(len(yaw)) / 30
        for ax, signal in zip(
            axes, [share, yaw, snap[:, :, 0] * 1000, np.degrees(snap[:, :, 4] - snap[:, :, 9])], strict=True
        ):
            lo, mid, hi = np.percentile(signal, [5, 50, 95], axis=1)
            ax.fill_between(time, lo, hi, color=color, alpha=0.12)
            ax.plot(time, mid, color=color, label="B200" if k == 200 else f"A{k}")
    for ax, ylabel in zip(
        axes, ["Right load (%)", "Torso yaw Δ (°)", "L−R ankle X Δ (mm)", "L−R hip pitch Δ (°)"], strict=True
    ):
        ax.axvspan(2, 5, color="grey", alpha=0.09)
        ax.axvline(7, color="gray", ls=":")
        ax.grid(alpha=0.2)
        ax.set_ylabel(ylabel)
    axes[0].axhline(60, color="k", ls=":", lw=0.8)
    axes[0].legend(ncol=3)
    axes[-1].set_xlabel("Seconds from support ramp onset")
    fig.suptitle(f"Right 60/40 • {folder.name} • simulation survivor median and 5–95% range")
    fig.savefig(folder / "comparison.png", dpi=150)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("models", nargs="+", type=int)
    args = p.parse_args()
    plot(args.folder, args.models)
