"""V4.1D stationary support screen, plotting checkpoint-level counts and survivor medians."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(folder):
    paths = sorted(folder.glob("*_metrics.npz"))
    labels = ["B200" if p.name.startswith("200_") else "D" + p.name.split("_")[0] for p in paths]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for ax, key, title in zip(
        axes.flat,
        ["tight", "yaw", "drift", "error"],
        [
            "Strict pass rate (%)",
            "Peak foot yaw (°)",
            "Peak foot displacement (mm)",
            "Absolute load error (percentage points)",
        ],
        strict=True,
    ):
        for s, color in [(0.2, "#177670"), (0.4, "#b55428")]:
            values = []
            for p in paths:
                with np.load(p) as a:
                    mask = abs(a["goal"]) == s
                    values.append(100 * a[key][mask].mean() if key == "tight" else np.median(a[key][mask & a["live"]]))
            ax.plot(labels, values, marker="o", color=color, label="60/40" if s == 0.2 else "70/30")
            if key == "tight":
                ax.axhline(95 if s == 0.2 else 90, color=color, ls=":", alpha=0.7)
        ax.set_title(title)
        ax.grid(alpha=0.18)
        ax.set_ylim(bottom=0)
    axes[0, 0].set_ylim(0, 102)
    axes[0, 0].legend(loc="lower left")
    axes[0, 1].axhline(3, color="gray", ls=":")
    axes[1, 0].axhline(5, color="gray", ls=":")
    fig.suptitle(
        f"V4.1D • {folder.parent.name} {folder.name} • pass rates on all trials; medians on survivors"
    )
    fig.savefig(folder / "comparison.png", dpi=145)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    plot(p.parse_args().folder)
