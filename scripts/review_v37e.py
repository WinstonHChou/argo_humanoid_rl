"""Offline replay and comparison. Walk 2 is right-censored after decision 268."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from audit_v35c import sole, surfaces
from report_v36a import physical
from scipy.spatial.transform import Rotation as R


def channels(age):
    if age < 0:
        return (0, 0, 0, 0)
    if age < 6:
        return (0, 0, (age + 1) / 36, 1)
    theta = 2 * np.pi * ((age - 6) % 30) / 30
    return (np.sin(theta), np.cos(theta), min(1, (age + 1) / 36), 0)


ROOT = Path("outputs/v37e/physical")
WALK = "walk_v37e_6199_018_pla"


def summarize(name, cap, model, surface, axes):
    rows = physical(name)
    x = np.array([r["obs"] for r in rows])
    raw = np.array([r["raw_action"] for r in rows])
    n = len(rows)
    with torch.no_grad():
        out = model(torch.tensor(x, dtype=torch.float32)).numpy()
    np.testing.assert_allclose(out, raw, atol=1e-5, rtol=0)
    np.testing.assert_allclose(x[1:, 29:39], raw[:-1].clip(-4, 4), atol=1e-6, rtol=0)
    age = -1
    clock = []
    for i, r in enumerate(rows):
        assert i == r["step"]
        vx = r["cmd"][0]
        age = age + 1 if vx > 0 else -1
        clock.append(channels(age))
        if name.startswith("walk"):
            assert abs(vx - 0.006 * max(0, min(i - 179, 270 - i, 30))) < 1e-6
    np.testing.assert_allclose(x[:, 39:], clock, atol=1e-6, rtol=0)
    print(name, "replay n err", n, abs(out - raw).max(), "clock", abs(x[:, 39:] - clock).max())
    rows = rows[:cap]
    x = x[:cap]
    n = len(rows)

    def col(k):
        return np.asarray([r[k] for r in rows])

    pose = R.from_quat(np.roll(col("base_quat_wxyz"), -1, axis=1))
    e = pose.as_euler("xyz", degrees=True)
    e[:, 2] = np.unwrap(e[:, 2], period=360) - e[0, 2]
    print(
        "scored through",
        n - 1,
        "start tilt/roll/pitch,max tilt",
        rows[0]["tilt_deg"],
        e[0, :2].round(2),
        max(col("tilt_deg")),
        "drops/overruns",
        (~col("servo_fresh")).sum(),
        col("overrun").sum(),
        "clamp steps",
        [i for i, r in enumerate(rows) if r["clamped"]],
    )
    if n <= 186 or name.startswith("stand"):
        return
    e[:, 2] -= e[179, 2]
    q = col("joint_pos_rad")
    gap = np.array([sole(a, b, surface) for a, b in zip(q, pose.as_matrix(), strict=True)])
    angles = [e[:, 2]]
    for j in (0, 5):
        foot = (
            pose
            * R.from_euler("YXY", np.stack((q[:, j], q[:, j + 1], q[:, j + 2] + q[:, j + 3]), 1))
            * R.from_euler("X", q[:, j + 4 : j + 5])
        )
        angles.append(np.unwrap(foot.as_euler("xyz", degrees=True)[:, 2], period=360))
    print(
        "hold last 10 mean R/P",
        e[170:180, :2].mean(0).round(2),
        "full-window peak relative sole mm",
        [
            (k, round(float((gap[k : k + 15] * s).max()), 2))
            for k, s in [(186, 1), (201, -1), (216, 1), (231, -1), (246, 1)]
            if k + 15 <= n
        ],
    )
    print("k R P Yrel179 tilt gapL-R wx wy wz left/right knee deg")
    for k in (179, 185, 192, 200, 210, 215, 220, 224, 229, 230, 231, 235, 240, 245, 250, 255, 260, 263, 266, 268):
        if k < n:
            print(k, np.r_[e[k], rows[k]["tilt_deg"], gap[k], x[k, :3], np.rad2deg(q[k, [2, 7]])].round(2))
    for i, j in ((186, 215), (224, 230), (230, 245), (224, 245), (245, 268), (250, 268), (260, 268)):
        if j < n:
            print("yaw change torso/L/R", i, j, np.round([a[j] - a[i] for a in angles], 2))
    for ax, y in zip(axes, [e[:, 0], e[:, 1], e[:, 2], gap, x[:, 2], col("tilt_deg")], strict=True):
        ax.plot(
            np.arange(170, n),
            y[170:],
            label={WALK: "1 EVA", WALK + "_tilt_3": "2 EVA (through 268)", WALK + "_without_eva_tilt_3": "3 bare PLA"}[
                name
            ],
        )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    model = torch.jit.load("outputs/exported/argo_sim2real_v37e_6199_30hz.jit.pt", map_location="cpu").eval()
    surface = surfaces()
    fig, axes = plt.subplots(6, 1, sharex=True, figsize=(12, 11), layout="constrained")
    for name, cap in [
        ("stand_v37e_6199_pla", None),
        (WALK, None),
        (WALK + "_tilt_3", 269),
        (WALK + "_without_eva_tilt_3", None),
        (WALK + "_tilt_4", None),
    ]:
        summarize(name, cap, model, surface, axes)
    for ax, label in zip(
        axes, ["Roll (°)", "Pitch (°)", "Yaw vs 179 (°)", "FK L−R (mm)", "Body gz (rad/s)", "Tilt (°)"], strict=True
    ):
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
        ax.set_xlim(170, 270)
        for k in (180, 186, 201, 216, 231, 241, 246, 261):
            ax.axvline(k, color="grey", lw=0.8, ls="--")
        ax.axvspan(241, 268, alpha=0.08, color="purple")
    axes[0].legend(ncol=3)
    axes[-1].set_xlabel("Decision at 30 Hz • shading: ramp-down through last unassisted sample")
    fig.suptitle("Argo 6199 • physical walks • relative foot height is geometric, not measured clearance")
    fig.savefig(ROOT / "comparison.png", dpi=150)
