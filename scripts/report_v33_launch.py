"""Compare launch and straight-line behavior of V3.2 and V3.3A at 0.20 m/s."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def compare(paths):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for path, label, color in zip(paths, ["V3.2", "V3.3A"], ["#b45b24", "#007b82"], strict=True):
        a = dict(np.load(path.with_suffix(".npz")))
        b = dict(np.load(path.with_name(path.name.replace("_launch", "_long")).with_suffix(".npz")))
        if label == "V3.2":
            initial = a["initial"]
        for data in [a, b]:
            np.testing.assert_allclose(data["initial"], initial, atol=1e-6)
        launch = ~a["fail"][:30].astype(bool).any(0)
        survive = ~a["fail"][-1].astype(bool)
        long = ~b["fail"][-1].astype(bool)
        yaw = abs(np.rad2deg(np.unwrap(a["yaw"][:30], axis=0)))
        force = a["force"][:30]
        lift = np.where((force[:, :, ::-1] > 5) & (force < 1), 1000 * a["height"][:30], 0.0)
        peak = yaw.max(0)
        h = lift.max((0, 2))
        print(
            label,
            "survive short/long",
            survive.sum(),
            long.sum(),
            "peak yaw p50/p95",
            np.percentile(peak[launch], [50, 95]),
            "max supported lift median",
            np.median(h[launch]),
            "lift15 count",
            ((h >= 15) & launch).sum(),
        )
        speed = (b["pos"][-1, :, 0] - b["pos"][29, :, 0]) / 8
        print(
            "median original-heading speed, |side|, |final heading|, width, limiting %",
            np.median(speed[long]),
            np.median(abs(b["pos"][-1, long, 1])),
            np.median(abs(np.rad2deg(b["yaw"][-1, long]))),
            np.median(b["width"][30:, long]) * 1000,
            b["limited"][30:, long].mean() * 100,
        )
        t = np.arange(1, 31) / 30
        for ax, values, title in zip(
            axes[0],
            [yaw, lift.max(2), (force > 1).all(2) * 100],
            [
                "Absolute heading change (°)",
                "Swing clearance with other foot loaded (mm)",
                "Trials in double support (%)",
            ],
            strict=True,
        ):
            values = values[:, launch]
            if ax == axes[0, 2]:
                mid = values.mean(1)
            else:
                lo, mid, hi = np.percentile(values, [10, 50, 90], axis=1)
                ax.fill_between(t, lo, hi, color=color, alpha=0.12)
            ax.plot(t, mid, label=label, color=color)
            ax.set(title=title, xlabel="Time from launch (s)")
        for ax, col, title in zip(
            axes[1, :2], [0, 1], ["Forward from initial heading (m)", "Lateral from initial heading (m)"], strict=True
        ):
            lo, mid, hi = np.percentile(b["pos"][:, long, col], [10, 50, 90], axis=1)
            t = np.arange(1, 271) / 30
            ax.fill_between(t, lo, hi, color=color, alpha=0.12)
            ax.plot(t, mid, label=label, color=color)
            ax.set(title=title, xlabel="Time from launch (s)")
        axes[1, 2].plot(
            [0.4, 0.7, 1.0, 1.4, 1.8],
            [np.median(v[ok]) for v, ok in zip(peak.reshape(5, 64), launch.reshape(5, 64), strict=True)],
            "o-",
            color=color,
            label=label,
        )
    axes[1, 2].set(title="Peak absolute yaw during first second (°)", xlabel="Effective friction μ")
    axes[0, 0].axhline(5, ls=":", color="grey")
    axes[0, 1].axhline(15, ls=":", color="grey")
    for ax in axes.flat:
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle("Argo • 0.20 m/s ramp after 6 s standing • 320 trials per profile • survivor medians and 10–90% bands")
    fig.savefig(paths[1].parent / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("launches", type=Path, nargs=2)
    compare(p.parse_args().launches)
