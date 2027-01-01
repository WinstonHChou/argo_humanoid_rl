"""Compare physical G and adaptive runs. FK is not a force or contact measurement."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from adaptive5920 import AdaptiveClock
from audit_v35c import sole, surfaces, usd
from report_v35d import momentum
from report_v36a import physical, signals
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

OUT = Path("outputs/v36e/physical")


def analyze(name, axes, model, surface):
    rows = physical("walk_" + name + "_018_pla")
    x = np.array([r["obs"] for r in rows])
    clock = AdaptiveClock()

    def col(key):
        return np.array([r[key] for r in rows])

    with torch.inference_mode():
        y = model(torch.tensor(x, dtype=torch.float32)).numpy()
    err = np.abs(y - col("raw_action")).max()
    assert err < 1e-5
    if name == "adaptive5920":
        for row, obs in zip(rows, x, strict=True):
            np.testing.assert_allclose(clock.step(obs[6], obs[:3]), obs[39:], atol=1e-6, rtol=0)
            assert row["delay"] == clock.delay and row["age"] == clock.age
    warn, flag, _, _ = signals(x[160:217, None])
    print(name, "replay", err, "warn", warn, "flag", flag.ravel())
    q = col("joint_pos_rad")
    pose = R.from_quat(np.roll(col("base_quat_wxyz"), -1, axis=1))
    e = pose.as_euler("xyz", degrees=True)
    e[:, 2] = np.unwrap(e[:, 2], period=360) - e[179, 2]
    gap = np.array([sole(a, r, surface) for a, r in zip(q, pose.as_matrix(), strict=True)])
    feet = []
    for j in (0, 5):
        foot = (
            pose
            * R.from_euler("YXY", np.stack((q[:, j], q[:, j + 1], q[:, j + 2] + q[:, j + 3]), 1))
            * R.from_euler("X", q[:, j + 4 : j + 5])
        )
        feet.append(np.unwrap(foot.as_euler("xyz", degrees=True)[:, 2], period=360))
    # Align to the actual IMU measurement times, interpolate only fresh joint samples.
    stamp = col("imu_ts_ns")
    time = (stamp - stamp[179]) * 1e-9
    end = time + col("imu_age_ms") * 0.001
    timing = np.array([[r["obs_timing_ms"][k] for k in ("servo_read_ms", "fk_ms")] for r in rows]) * 0.001
    read = end[:, None] - timing[:, 1:] - timing[:, :1] * (9.5 - np.array([9, 8, 7, 5.5, 5.5, 4, 3, 2, 0.5, 0.5])) / 10
    native = np.array([v for r in rows for v in r["imu_gyro_samples"]])
    tg = (native[:, 0] - stamp[179]) * 1e-9
    t = np.unique(np.r_[time[174:250], np.arange(time[174], time[249], 1 / 240)])
    rotor = Slerp(time, pose)(t).as_matrix()
    gyro = CubicSpline(tg, native[:, 2:])(t)
    fresh = col("joint_fresh")
    grid = np.arange(time[171], time[251], 1 / 240)
    joint = []
    for j, good in enumerate(fresh.T):
        joint.append(CubicSpline(read[good, j], q[good, j])(grid))
    spline = CubicSpline(grid, gaussian_filter1d(np.stack(joint, 1), 0.014 * 240, axis=0))
    h = momentum(usd(), spline(t), spline(t, 1), rotor, gyro)
    print(
        "peak signed relative swing heights mm",
        [round((gap[i : i + 15] * s).max(), 2) for i, s in [(186, 1), (201, -1), (216, 1), (231, -1)]],
    )
    print("i j delta torso, feet L/R; gyro decomposition bulk/internal/tilt/total (deg)")
    for i, j in [(186, 215), (224, 230), (235, 245), (224, 245), (224, 240)]:
        w = (t >= time[i]) & (t <= time[j])
        area = np.rad2deg(np.trapezoid(h[w, 6:], t[w], axis=0))
        print(i, j, np.round([v[j] - v[i] for v in [e[:, 2], *feet]], 2), area.round(2))
    print("step, roll pitch yaw, pitch rate, accel norm, measured knee L, applied knee L")
    for k in (192, 224, 230, 235, 239, 240, 241, 245, 247):
        print(
            k,
            np.round(
                np.r_[
                    e[k],
                    x[k, 1],
                    np.linalg.norm(rows[k]["base_lin_acc"]),
                    np.rad2deg([q[k, 2], rows[k]["q_applied_rad"][2]]),
                ],
                2,
            ),
        )
    for ax, v in zip(
        axes,
        [e[:, 2], x[:, 2], gap, e[:, 1], np.rad2deg(q[:, 2]), np.linalg.norm(col("base_lin_acc"), axis=1)],
        strict=True,
    ):
        ax.plot(v, label=name)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(6, 1, figsize=(12, 11), sharex=True, layout="constrained")
    model = torch.jit.load("outputs/exported/argo_sim2real_v34g_30hz.jit.pt", map_location="cpu").eval()
    surface = surfaces()
    for name in ("v34g", "adaptive5920"):
        analyze(name, axes, model, surface)
    for ax, label in zip(
        axes,
        ["Yaw vs 179 (deg)", "Body yaw (rad/s)", "FK L−R (mm)", "Pitch (deg)", "Left knee (deg)", "Accel norm (m/s²)"],
        strict=True,
    ):
        ax.set_ylabel(label)
        ax.set_xlim(179, 258)
        ax.grid(alpha=0.25)
        ax.axvspan(224, 230, alpha=0.09, color="red")
        ax.axvspan(235, 245, alpha=0.09, color="red")
        ax.axvline(241, color="k", ls="--")
    axes[0].legend()
    axes[0].set_title("Physical 5920 launches — shaded: yaw intervals, dashed: first reduced command")
    axes[-1].set_xlabel("Decision at 30 Hz")
    fig.savefig(OUT / "comparison.png", dpi=150)
