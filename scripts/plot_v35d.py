"""Plot observed and simulated changes in whole-body angular momentum."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter1d

root = Path("outputs/v35d")
data = np.load(root / "momentum.npz")
fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
for name, label, color in [
    ("simulation", "Recorded targets in simulation", "#156396"),
    ("sensitivity", "Hardware reconstruction", "#b63721"),
]:
    y = data[name]
    t = 176 + np.arange(len(y)) / 8
    h = uniform_filter1d(y[:, :, :3], 7, axis=0)
    h = 1000 * (h - h[80])
    yaw = np.rad2deg(np.cumsum((y[1:, :, 9] + y[:-1, :, 9]) / 480, axis=0))
    yaw -= yaw[23].copy()
    for ax, values in zip(axes, [h[:, :, 0], h[:, :, 2], np.vstack((yaw[0], yaw))], strict=True):
        a, b, c = np.percentile(values, [5, 50, 95], axis=1)
        ax.fill_between(t, a, c, color=color, alpha=0.16)
        ax.plot(t, b, label=label, color=color, lw=2)
for ax, title in zip(
    axes, ["Roll impulse from 186 (mN·m·s)", "Yaw impulse from 186 (mN·m·s)", "Heading from 179 (deg)"], strict=True
):
    ax.set_title(title, loc="left")
    ax.axhline(0, color="gray", lw=0.7)
    ax.axvspan(186, 191, color="gold", alpha=0.1)
    ax.set_xlim(179, 200)
    ax.set_xticks([179, 182, 186, 189, 191, 193, 196, 200])
    ax.grid(alpha=0.15)
axes[0].legend(loc="lower left", fontsize=9)
axes[-1].set_xlabel("Decision • shaded window: 186–191")
fig.suptitle("First swing • 5–95% across simulations or reconstruction assumptions, not repeated physical trials")
fig.savefig(root / "first_swing.png", dpi=160)
