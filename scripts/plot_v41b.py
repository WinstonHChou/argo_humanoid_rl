"""Compare V4.1B checkpoints on nonzero support commands and neutral controls."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from report_v41b import analyze


def plot(folder, models):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for k in models:
        g, _, _, m = analyze(folder / f"{k}.npz")
        levels = np.unique(g)
        for ax, field, title in zip(
            axes.flat,
            ["left", "drift", "quiet", "tight"],
            [
                "Left share of vertical impulse (%)",
                "Peak foot-origin displacement (mm)",
                "Centered quiet return (%)",
                "Controlled with <10 mm drift (%)",
            ],
            strict=True,
        ):

            def point(s, field=field, g=g, m=m):
                mask = g == s
                if field in ("quiet", "tight"):
                    return 100 * m[field][mask].mean()
                return np.median(m[field][mask & m["live"]])

            ax.plot(levels, [point(s) for s in levels], marker="o", label="V4.1 parent" if k == 160 else f"V4.1B {k}")
            ax.set(title=title, xticks=levels, xlabel="Support request (+ left)")
            ax.grid(alpha=0.2)
    axes[0, 0].plot(levels, 50 * (1 + levels), "k--", lw=1, label="Target")
    axes[0, 0].legend()
    axes[0, 1].axhline(10, ls="--", color="black", lw=1)
    for ax in axes[1]:
        ax.set_ylim(-2, 102)
    fig.suptitle(f"{folder.parent.name} • {folder.name} • top: medians among survivors; bottom: all trials")
    fig.savefig(folder / "comparison.png", dpi=145)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("models", type=int, nargs="+")
    a = p.parse_args()
    plot(a.folder, a.models)
