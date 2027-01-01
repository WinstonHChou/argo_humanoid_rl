"""Plot the fixed-direction comparison and matched friction test."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("outputs/v41c")


def main():
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    a, b, c, d = axes.flat
    for mode, label, color in [
        ("native", "Native", "#887194"),
        ("left", "Left branch both sides", "#be5f36"),
        ("right", "Right branch both sides", "#067d79"),
    ]:
        with np.load(ROOT / "4121/neutral" / f"{mode}_metrics.npz") as z:
            g = z["goal"]
            levels = np.unique(g)
            a.plot(levels, [z["tight"][g == s].mean() * 100 for s in levels], marker="o", label=label, color=color)
            b.plot(levels, [np.median(z["left"][(g == s) & z["live"]]) for s in levels], marker="o", color=color)
            if mode == "right":
                for k, title in [
                    ("yaw", "Max absolute foot yaw"),
                    ("relative_yaw", "Relative yaw change"),
                    ("final_yaw", "Final yaw offset"),
                ]:
                    c.plot(levels, [np.median(z[k][(g == s) & z["live"]]) for s in levels], marker="o", label=title)
    b.plot(levels, 50 * (1 + levels), "k--", label="Requested")
    for mode, label in [("mu04", "0.4"), ("mu10", "1.0"), ("mu18", "1.8")]:
        with np.load(ROOT / "4123/sweep" / f"{mode}_metrics.npz") as z:
            g = np.abs(z["goal"])
            steps = np.unique(g)[1:]
            d.plot(steps, [100 * z["tight"][g == s].mean() for s in steps], marker="o", label=f"μ = {label}")
    for ax, title in zip(
        axes.flat,
        [
            "Strict transfer passes (%)",
            "Left normal impulse share (%)",
            "Right branch both sides • foot yaw (°)",
            "Right branch both sides • strict passes (%)",
        ],
        strict=True,
    ):
        ax.set(
            title=title,
            xlabel="Support request (+ left)" if ax is not d else "Request magnitude",
            xticks=levels if ax is not d else steps,
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    for ax in (a, d):
        ax.set_ylim(0, 102)
    fig.suptitle("Argo V4.1C • neutral start • pass rates on all trials, medians on survivors")
    fig.savefig(ROOT / "comparison.png", dpi=150)


if __name__ == "__main__":
    main()
