"""Plot actual sole trajectories and ankle width from matched V3.1/V3.2 trials."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(baseline, candidate, speed):
    name = f"vx{speed:.2f}_mu1.0.npz"
    batches = [np.load(root / name)["data"] for root in (baseline, candidate)]
    common = np.flatnonzero(~np.logical_or(*(batch[:, :, 3].any(0) for batch in batches)))
    if not len(common):
        raise ValueError("No common surviving trial")
    widths = np.stack([np.median(batch[120:, common, 35], axis=0) for batch in batches])
    trial = common[np.abs(widths - np.median(widths, axis=1, keepdims=True)).sum(0).argmin()]
    fig, axes = plt.subplots(3, 2, figsize=(12, 8), layout="constrained", sharey="row")
    for col, (label, batch) in enumerate(zip(["V3.1", "V3.2"], batches, strict=True)):
        d = batch[120:, trial]
        t = np.arange(len(d)) / 30
        feet = d[:, 36:40].reshape(-1, 2, 2)
        # Rotate both feet by the same overall direction of travel.
        direction = d[-1, 30:32] - d[0, 30:32]
        x, y = direction / np.linalg.norm(direction)
        aligned = (feet - d[0, 30:32]) @ np.array([[x, -y], [y, x]])
        for i, (side, color) in enumerate([("Left", "#087e8b"), ("Right", "#d35c2b")]):
            axes[0, col].plot(*aligned[:, i].T, color=color, label=side)
            axes[1, col].plot(t, 1000 * d[:, 4 + i], color=color)
        axes[0, col].set(title=f"{label} • {d[:, 0].mean():.3f} m/s", xlabel="Forward (m)", aspect="equal")
        axes[0, col].legend(ncol=2, fontsize=8)
        axes[1, col].axhspan(20, 25, color="#087e8b", alpha=0.12)
        axes[2, col].plot(t, d[:, 35] * 1000, color="#444d83")
        axes[2, col].axhline(152.8, ls="--", color="#777777", label="Neutral")
        axes[2, col].set_xlabel("Steady walking time (s)")
        axes[2, col].legend()
        for ax in axes[:, col]:
            ax.grid(alpha=0.2)
    for ax, label in zip(axes[:, 0], ["Lateral (m)", "Sole clearance (mm)", "Ankle spacing (mm)"], strict=True):
        ax.set_ylabel(label)
    fig.suptitle(f"Command {speed:.2f} m/s • μ = 1 • shared trial {trial} nearest median widths")
    fig.savefig(candidate / f"trajectories_{speed:.2f}.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    for speed in (0.2, 0.25):
        plot(args.baseline, args.candidate, speed)
