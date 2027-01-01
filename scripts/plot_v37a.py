"""Visualize the partial spin analogue against both recordings."""

import matplotlib.pyplot as plt
import numpy as np
from report_v37a import ROOT, R, physical


def plot():
    fig, axes = plt.subplots(4, 1, figsize=(11, 11), sharex=True, layout="constrained")
    for case, color in [("v34g", "#bf511e"), ("adaptive5920", "#9b267b")]:
        rows = physical("walk_" + case + "_018_pla")
        q = np.array([r["base_quat_wxyz"] for r in rows])
        yaw = R.from_quat(np.roll(q, -1, axis=1)).as_euler("xyz", degrees=True)[:, 2]
        yaw = np.unwrap(yaw, period=360)
        axes[0].plot(yaw - yaw[224], label="Hardware " + case, color=color, lw=2)
        axes[3].plot(np.rad2deg([r["joint_pos_rad"][2] for r in rows]), color=color, lw=2)
    for case, label, color in [("base", "419 recapture", "#116ab3"), ("repeat", "419 repeat", "#11864c")]:
        path = ROOT / f"1024_151_{case}"
        a = np.load(path / "screen.npz")["frames"][:, 419]
        b = np.load(path / "physics.npy", mmap_mode="r")[:, 419]
        yaw = np.rad2deg(np.unwrap(a[:, 43]))
        ticks = np.arange(160, 259)
        t = 210 + np.arange(len(b)) / 8
        axes[0].plot(ticks, yaw - yaw[64], label=label, color=color, lw=2)
        axes[1].plot(t, b[:, 14], color=color, lw=1.4)
        axes[2].plot(t, np.where(b[:, 14] > 5, 1000 * b[:, 18], np.nan), color=color, lw=1.8)
        axes[3].plot(ticks, np.rad2deg(a[:, 11] + 0.4), color=color, lw=2)
    for ax, ylabel in zip(
        axes, ["Yaw vs 224 (deg)", "Sim left load (N)", "Sim left CoP X (mm)", "Left knee (deg)"], strict=True
    ):
        ax.set_xlim(216, 247)
        ax.axvspan(232, 237, alpha=0.1, color="#0078bf")
        ax.axvline(241, ls="--", color="k", lw=1)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)
    axes[0].legend(ncol=2)
    axes[0].set_title("A late-spin analogue, not a match to the first burst • shaded: 232–237")
    axes[2].axhline(65.49, color="gray", ls=":")
    axes[3].set_xlabel("Decision at 30 Hz • dashed: first reduced command")
    fig.savefig(ROOT / "spin.png", dpi=145)


if __name__ == "__main__":
    plot()
