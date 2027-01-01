"""Post-mount identification, B200 native right support. Signed FLU angles, no hardware writes."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from audit_v35c import read
from report_v36a import physical
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation as R
from support_v41b import CONTRACT, support_command

ROOT = Path("outputs/v41b/physical")
BASE = np.array([-0.2, 0, 0.4, -0.2, 0] * 2)
NAMES = ["Lhp", "Lhr", "Lk", "Lap", "Lar", "Rhp", "Rhr", "Rk", "Rap", "Rar"]
# Compare aligned samples 120:540 of both the simulation and hardware.
INIT = slice(0, 60)
HOLD = slice(120, 210)
END = slice(360, 420)


def angles(g):
    return np.rad2deg(np.stack([np.arctan2(-g[..., 1], -g[..., 2]), np.arcsin(g[..., 0].clip(-1, 1))], -1))


def headings(q, base):
    frames = [base]
    for j in (0, 5):
        frames.append(
            base
            * R.from_euler("YXY", np.column_stack([q[:, j], q[:, j + 1], q[:, j + 2] + q[:, j + 3]]))
            * R.from_euler("X", q[:, j + 4 : j + 5])
        )
    return np.column_stack([np.unwrap(r.as_euler("ZYX")[:, 0]) for r in frames])


def stance(q):
    """Ankle center L minus R in torso axes, mm; CAD joint positions, batched angles in radians."""
    frames = {"torso": (np.zeros((len(q), 3)), R.identity())}
    for j, joint in enumerate(read("straight_reference")["joints"]):
        pos, rot = frames[joint["parent"]]
        frames[joint["child"]] = (
            pos + rot.apply(joint["point_parent_m"]),
            rot * R.from_rotvec(q[:, j, None] * np.array(joint["axis_child"])),
        )
    return (frames["left_feet"][0] - frames["right_feet"][0]) * 1000


def geometry(q, target, base):
    local = stance(q)
    world = base.apply(local)
    line = np.rad2deg(np.arctan2(-world[:, 0], world[:, 1]))
    yaw = base.as_euler("ZYX", degrees=True)[:, 0]
    line -= line[120:180].mean()
    yaw -= yaw[120:180].mean()
    print("stance: local dx mm, horizontal spacing mm, world line deg, leveled line relative to torso deg")
    for t in [slice(120, 180), slice(240, 330), slice(480, 540)]:
        print(
            t,
            np.round(
                np.column_stack([local[:, 0], np.linalg.norm(world[:, :2], axis=1), line, line - yaw])[t].mean(0), 3
            ),
        )
    for name, z in [("measured", q), ("applied", target)]:
        diff = np.degrees(z[:, 0] - z[:, 5])
        print(name, "hip pitch L-R relative to pre", np.round([delta(diff[120:]), delta(diff[120:], END)], 3))
    # Kinematic counterfactual only; not a command for the robot.
    corrected = q.copy()
    corrected[480:, [0, 5]] = q[120:180, [0, 5]].mean(0)
    print("final local dx change if only hip pitch restored mm", round(delta(stance(corrected)[120:, 0], END), 3))
    return line, local[:, 0]


def replay(mode, actor):
    rows = physical("v41b_200_" + mode + "_1")

    def col(k):
        return np.array([r[k] for r in rows])

    assert len(rows) == 540 and np.array_equal(col("step"), np.arange(540))
    assert all(
        r["contract"] == CONTRACT
        and r["profile"] == mode
        and not any(
            r[k] for k in ("reflection_embedded", "external_reflection", "gait_clock", "any_limited", "intervention")
        )
        for r in rows
    )
    x = col("obs")
    a = col("raw_action")
    q = col("joint_pos_rad")
    target = col("q_applied_rad")
    time = col("t_s")
    g = col("projected_gravity")
    commands = np.zeros((540, 3))
    commands[:, 1] = [support_command(i, mode) for i in range(540)]
    reconstructed = np.column_stack(
        [
            col("base_ang_vel"),
            g,
            commands,
            q - BASE,
            col("joint_vel_rad_s"),
            np.vstack([np.zeros(10), a[:-1].clip(-4, 4)]),
            np.zeros((540, 4)),
        ]
    )
    np.testing.assert_allclose(x, reconstructed, rtol=0, atol=1e-6)
    np.testing.assert_allclose(target, BASE + 0.25 * a.clip(-4, 4), atol=1e-7, rtol=0)
    with torch.no_grad():
        pred = actor(torch.tensor(reconstructed, dtype=torch.float32)).numpy()
    np.testing.assert_allclose(a, pred, atol=1e-5, rtol=0)
    t = col("imu_ts_ns") / 1e9
    base = R.from_quat(np.roll(col("base_quat_wxyz"), -1, axis=1))
    line, offset = geometry(q, target, base)
    y = np.rad2deg(headings(q, base))
    y -= y[120:180].mean(0)
    native = np.array([s for r in rows for s in r["imu_gyro_samples"]])
    tn = native[:, 0] / 1e9
    rp = angles(g)
    roll, pitch = np.deg2rad(np.column_stack([np.interp(tn, t, col) for col in rp.T])).T
    wz = (native[:, 3] * np.sin(roll) + native[:, 4] * np.cos(roll)) / np.cos(pitch)
    gyro_y = np.interp(t, tn, np.degrees(cumulative_trapezoid(wz, tn, initial=0)))
    gyro_y -= gyro_y[120:180].mean()
    print(
        mode,
        "JIT",
        abs(a - pred).max(),
        "obs",
        abs(x - reconstructed).max(),
        "max dt",
        np.diff(time).max(),
        "gaps before",
        np.where(np.diff(time) > 0.05)[0] + 1,
        "overruns",
        np.where(col("overrun"))[0],
        "drop frames",
        np.where(~col("servo_fresh").all(1))[0],
    )
    print("left/right target delta and encoder delta during hold and final 2s (deg)")
    for j, name in enumerate(NAMES):
        print(
            name,
            np.round(
                np.rad2deg(
                    [
                        z[phase, j].mean() - z[120:180, j].mean()
                        for phase in [slice(240, 330), slice(480, 540)]
                        for z in [target, q]
                    ]
                ),
                3,
            ),
        )
    print("phase: mean roll pitch, relative yaw torso/L/R gyro-integral")
    for lo, hi in [(120, 180), (210, 211), (240, 330), (336, 337), (390, 391), (480, 540), (539, 540)]:
        print(lo, hi, np.round(np.c_[rp, y, gyro_y][lo:hi].mean(0), 3))
    print(
        "yaw differential max, negative peak step",
        abs(y[120:, 1] - y[120:, 2]).max(),
        y[:, 0].argmin(),
        "tip",
        np.round(y[:, 0].min(), 3),
    )
    if mode == "right60":
        fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout="constrained")
        for trace, label in zip(y.T, ["Torso", "Left foot (FK)", "Right foot (FK)"], strict=True):
            axes[0].plot(trace, label=label)
        axes[0].plot(line, label="Line joining ankles", color="black", alpha=0.65)
        axes[1].plot(offset - offset[120:180].mean(), label="Left minus right ankle X in torso frame")
        for z, label in [(target, "Applied"), (q, "Measured")]:
            diff = np.degrees(z[:, 0] - z[:, 5])
            axes[2].plot(diff - diff[120:180].mean(), label=label)
        for ax, label in zip(
            axes, ["Heading change (°)", "Fore–aft change (mm)", "L−R hip pitch change (°)"], strict=True
        ):
            ax.set(xlim=(120, 539), ylabel=label)
            ax.grid(alpha=0.25)
            ax.legend(ncol=2, fontsize=9)
            ax.axvspan(240, 330, color="grey", alpha=0.12)
            for k in [180, 240, 330, 390]:
                ax.axvline(k, ls=":", color="grey")
        axes[-1].set_xlabel("Decision at 30 Hz")
        fig.suptitle("Physical B200 • changes from 120–179 • shaded: right-support hold")
        fig.savefig(ROOT / "heading.png", dpi=150)
    return rp[120:], y[120:], np.degrees(q[120:]), np.degrees(target[120:]), gyro_y[120:]


def delta(a, phase=HOLD):
    return a[phase].mean(0) - a[INIT].mean(0)


def pct(a):
    return np.round(np.percentile(a, [5, 50, 95]), 3)


def main():
    torch.set_num_threads(1)
    actor = torch.jit.load(
        "outputs/exported/argo_v41b_200_experimental/argo_v41b_200_right_support_30hz.jit.pt", map_location="cpu"
    ).eval()
    replay("stand", actor)
    rp, y, q, target, gyro = replay("right60", actor)
    h = np.column_stack([rp, y, q[:, 2], target[:, 2], q[:, 6], target[:, 6]])
    fig, axes = plt.subplots(5, 1, figsize=(11, 11), sharex=True, layout="constrained")
    times = np.arange(120, 540)
    for ax, idx in zip(axes, [0, 2, 5, 6, 7], strict=True):
        ax.plot(times, h[:, idx] - h[INIT, idx].mean(), color="#ac2445", lw=2, label="Hardware", zorder=5)
    axes[1].plot(times, gyro, ls="--", color="k", label="Integrated gyro", zorder=6)
    ref = None
    for case in ["closed", "replay", "low_torsion", "high_torsion"]:
        path = ROOT / (case + ".npz")
        if not path.exists():
            continue
        with np.load(path) as a:
            v = ~a["bad"]
            static = a["static"]
            x = a["frames"][:, v]
        if ref is None:
            ref = static
        np.testing.assert_array_equal(static, ref)
        u = angles(x[:, :, 3:6])
        simyaw = np.degrees(np.unwrap(x[:, :, 16:19], axis=0))
        joints = np.degrees(x[:, :, 6:16])
        cmd = np.degrees(x[:, :, 22:32])
        for name, z in [("measured", joints), ("applied", cmd)]:
            diff = z[:, :, 0] - z[:, :, 5]
            print(case, name, "hip pitch L-R hold and end delta", pct(delta(diff)), pct(delta(diff, END)))
        yaw = simyaw - simyaw[INIT].mean(0)
        vals = np.concatenate((u, yaw, joints[:, :, 2:3], cmd[:, :, 2:3], joints[:, :, 6:7], cmd[:, :, 6:7]), axis=2)
        print(
            "\n", case, v.sum(), "of", len(v), "init attitude", pct(u[INIT, :, 0].mean(0)), pct(u[INIT, :, 1].mean(0))
        )
        for idx, label in enumerate(
            [
                "roll",
                "pitch",
                "torso yaw",
                "L foot yaw",
                "R foot yaw",
                "L knee",
                "L knee target",
                "R hip roll",
                "R hip roll target",
            ]
        ):
            print(
                label,
                "hardware",
                np.round([delta(h)[idx], delta(h, END)[idx]], 3),
                "sim hold/end",
                pct(delta(vals)[:, idx]),
                pct(delta(vals, END)[:, idx]),
            )
        print(
            "peak yaw",
            pct(yaw[:, :, 0].min(0)),
            "# hold within 2deg",
            sum(abs(delta(yaw)[:, 0] - delta(y)[0]) < 2),
            "# residual within 2deg",
            sum(abs(delta(yaw, END)[:, 0] - delta(y, END)[0]) < 2),
        )
        print("q delta norm RMS hold", pct(np.sqrt(np.mean((delta(joints) - delta(q)) ** 2, 1))))
        if case == "closed":
            for i, name in enumerate(NAMES):
                print(name, "delta target,encoder", pct(delta(cmd)[:, i]), pct(delta(joints)[:, i]))
        if case == "replay":
            for mu in np.unique(static[:, -3]):
                mask = static[v, -3] == mu
                if mask.any():
                    print(
                        "mu",
                        mu,
                        "n",
                        mask.sum(),
                        "torso hold",
                        pct(delta(yaw)[mask, 0]),
                        "residual",
                        pct(delta(yaw, END)[mask, 0]),
                    )
        if case in ("closed", "replay"):
            color, label = ("#14796c", "Policy") if case == "closed" else ("#d29517", "Recorded targets")
            for ax, idx in zip(axes, [0, 2, 5, 6, 7], strict=True):
                lo, mid, hi = np.percentile(vals[:, :, idx] - vals[INIT, :, idx].mean(0), [5, 50, 95], axis=1)
                ax.fill_between(times, lo, hi, color=color, alpha=0.17)
                ax.plot(times, mid, color=color, label=label)
    for ax, label in zip(
        axes, ["Roll (°)", "Torso yaw (°)", "L knee (°)", "L knee target (°)", "R hip roll (°)"], strict=True
    ):
        ax.axvspan(240, 330, color="grey", alpha=0.09)
        ax.set_ylabel(label)
        ax.grid(alpha=0.22)
        ax.set_xlim(120, 539)
        for i in (180, 240, 330, 390):
            ax.axvline(i, color="gray", ls=":")
    axes[1].legend(ncol=4, fontsize=8)
    axes[-1].set_xlabel("30 Hz decision")
    fig.suptitle("B200 right support • relative to decisions 120–179 • sim median and 5–95% of survivors")
    fig.savefig(ROOT / "comparison.png", dpi=150)


if __name__ == "__main__":
    main()
