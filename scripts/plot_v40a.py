"""Representative side trajectories chosen by median signed travel, not best gait."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(path, magnitude=0.06):
    with np.load(path) as f:
        a = f["frames"]
        speed = f["speeds"]
    fig, axes = plt.subplots(4, 2, figsize=(12, 9), layout="constrained", sharex=True, sharey="row")
    for j, s in enumerate((magnitude, -magnitude)):
        b = np.split(a, len(speed), axis=1)[np.flatnonzero(np.isclose(speed, s))[0]]
        valid = np.flatnonzero(b[-1, :, 11] == 0)
        y = b[125, valid, 6:8].mean(1)
        idx = valid[np.argmin(abs(y - np.median(y)))]
        x = b[:, idx]
        t = (np.arange(len(x)) + 1) / 30
        ax = axes[:, j]
        ax[0].set_title(("Left" if s > 0 else "Right") + f" • {s:+.2f} m/s • trial {idx}")
        for i, label in enumerate(("Left foot", "Right foot")):
            ax[0].plot(t, 1000 * x[:, 6 + i], label=label)
            ax[1].plot(t, 1000 * x[:, 4 + i])
            ax[2].plot(t, 1000 * x[:, i])
        ramp = s * np.minimum(np.arange(1, 241), 126 - np.arange(240)).clip(0, 30) / 30
        ax[0].plot(t, 1000 * np.cumsum(ramp) / 30, "k--", label="Requested")
        ax[2].axhline(15, color="k", ls=":")
        ax[3].plot(t, x[:, 9], color="#8246aa")
        ax[3].set_xlabel("Seconds since lateral command")
        for p in ax:
            p.grid(alpha=0.22)
            p.axvspan(4.2, 8, color="#DDDDDD", alpha=0.5)
            p.set_xlim(0, 6)
    for p, label in zip(
        axes[:, 0], ("Lateral travel (mm)", "Fore/aft travel (mm)", "Sole height (mm)", "Heading (deg)"), strict=True
    ):
        p.set_ylabel(label)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Argo V4.0A • checkpoint {path.stem} • median travel among survivors • shaded: stop")
    fig.savefig(path.with_suffix(".png"), dpi=150)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--speed", type=float, choices=(0.04, 0.06, 0.075), default=0.06)
    args = p.parse_args()
    plot(args.path, args.speed)
