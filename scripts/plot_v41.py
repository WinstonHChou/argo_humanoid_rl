"""Plot load response and hardware-visible motion using survivors, not assumed load from tilt."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from report_v41 import metrics


def plot(path):
    with np.load(path) as data:
        x = data["frames"]
        goal = data["goal"]
    m = metrics(x, goal)
    g = np.unique(goal)
    alive = m["live"]
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    a, b, c, d = axs.flat
    a.plot(g, 50 * (1 + g), "--", color="gray", label="Commanded")
    for ax, key, title in [
        (a, "left", "Left normal impulse share (%)"),
        (b, "drift", "Peak horizontal foot-origin displacement (mm)"),
    ]:
        lo, mid, hi = np.array(
            [
                np.percentile(m[key][alive & (goal == s)], [5, 50, 95]) if (alive & (goal == s)).any() else [np.nan] * 3
                for s in g
            ]
        ).T
        ax.fill_between(g, lo, hi, color="#167d87", alpha=0.18)
        ax.plot(g, mid, "o-", color="#167d87", label="Simulated")
        ax.set(xlabel="Signed support command (+ left)", title=title, xticks=g)
    a.legend()
    b.axhline(15, color="gray", ls="--")
    t = (np.arange(len(x)) + 1) / 30
    load = 100 * x[:, :, 1] / x[:, :, 1:3].sum(2).clip(1e-6)
    roll = np.rad2deg(np.arctan2(-x[:, :, 19], -x[:, :, 20]))
    roll -= roll[0:1].copy()
    for ax, trace, title in [(c, load, "Left normal force share (%)"), (d, roll, "Change in sensed roll (°)")]:
        for s, color in zip(
            [-0.8, -0.4, 0, 0.4, 0.8], ["#77428b", "#be84c4", "#777777", "#27a5a1", "#005c62"], strict=True
        ):
            use = alive & (goal == s)
            if not use.any():
                continue
            ax.plot(t, np.median(trace[:, use], 1), color=color, label=f"{s:+.1f}")
        ax.axvspan(2, 5, alpha=0.08, color="black")
        ax.set(xlabel="Seconds from ramp onset", title=title)
    c.legend(ncol=3)
    for ax in axs.flat:
        ax.grid(alpha=0.18)
    fig.suptitle(
        f"V4.1 • {path.stem} • {path.parent.name} • survivors {alive.sum()}/{len(goal)} • medians, bands 5–95%"
    )
    fig.savefig(path.with_suffix(".png"), dpi=150)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    plot(p.parse_args().path)
