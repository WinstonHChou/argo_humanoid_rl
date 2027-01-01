"""Plot measured launch trajectories, not target profiles. Use nominal left-first recordings."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(paths, out):
    data = []
    for p in paths:
        with np.load(p) as f:
            data.append({k: f[k][:60] for k in ("height", "force", "advance", "yaw", "fail")})
    a = {k: np.concatenate([d[k] for d in data], axis=1) for k in data[0]}
    keep = a["fail"][-1] == 0
    t = np.arange(1, 61) / 30
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(10, 9), layout="constrained")
    for side, col in enumerate(("#146c94", "#bc5017")):
        for ax, k, scale in zip(axes[:3], ("height", "force", "advance"), (1000, 1, 1000), strict=True):
            lo, mid, hi = np.percentile(a[k][:, keep, side] * scale, [5, 50, 95], 1)
            ax.fill_between(t, lo, hi, color=col, alpha=0.13)
            ax.plot(t, mid, color=col, label=("Left", "Right")[side])
    axes[0].legend(loc="upper right", ncol=2)
    axes[0].axhline(15, ls=":", color="gray")
    lo, mid, hi = np.percentile(np.rad2deg(a["yaw"][:, keep]), [5, 50, 95], 1)
    axes[3].fill_between(t, lo, hi, alpha=0.18, color="#316444")
    axes[3].plot(t, mid, color="#316444")
    for ax, label in zip(
        axes, ("Sole gap (mm)", "Normal force (N)", "Foot advance (mm)", "Torso yaw (deg)"), strict=True
    ):
        ax.set_ylabel(label)
        ax.grid(alpha=0.15)
        ax.axvspan(0, 0.2, color="grey", alpha=0.10)
        ax.set_xlim(0, 2)
        for x in (0.2, 0.7, 1.2, 1.7):
            ax.axvline(x, color="grey", ls="--", alpha=0.55)
    axes[-1].set_xlabel("Seconds since first positive command (0.18 m/s ramp)")
    fig.suptitle(
        f"Argo V3.4G • {paths[0].stem} • simulation only\n"
        f"Median and 5–95% band, {keep.sum()}/{len(keep)} surviving first 2 s • shaded prep, dashed swing boundaries"
    )
    fig.savefig(out, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    plot(args.paths, args.out)
