"""Matched stationary physical windows and kinematic attribution, no robot I/O."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from review_v41b import BASE, R, angles, cumulative_trapezoid, headings, physical, stance, support_command

ROOT = Path("outputs/v42b/physical")
PRE = slice(120, 180)
HOLD = slice(240, 330)
END = slice(480, 540)


def analyze(tag, mode, actors, ax):
    rows = physical(f"{tag}_{mode}_1")

    def col(k):
        return np.array([r[k] for r in rows])

    assert len(rows) == 540 and np.array_equal(col("step"), np.arange(540))
    assert not col("any_limited").any() and not col("intervention")[1:].any()
    assert all(r["contract"] == f"argo.{tag.replace('_', '.')}.support.right.v1" and r["profile"] == mode for r in rows)
    q = col("joint_pos_rad")
    t = col("q_applied_rad")
    g = col("projected_gravity")
    a = col("raw_action")
    cmd = np.zeros((540, 3))
    cmd[:, 1] = [support_command(i, mode) for i in range(540)]
    x = np.column_stack(
        [
            col("base_ang_vel"),
            g,
            cmd,
            q - BASE,
            col("joint_vel_rad_s"),
            np.vstack([np.zeros(10), a[:-1].clip(-4, 4)]),
            np.zeros((540, 4)),
        ]
    )
    np.testing.assert_allclose(x, col("obs"), rtol=0, atol=1e-6)
    np.testing.assert_allclose(t, BASE + 0.25 * a, rtol=0, atol=1e-7)
    preds = {k: act(torch.tensor(x, dtype=torch.float32)).numpy() for k, act in actors.items()}
    err = abs(preds[tag] - a).max()
    assert err < 1e-5
    print(tag, mode, "JIT", err, "drops", col("servo_read_drops_cum")[-1], "flags", np.where(col("intervention"))[0])
    if "send_mono_ns" in rows[0]:
        print(
            "max gaps decision/send, age ms",
            *[np.diff(col(k)).max() / 1e6 for k in ("decision_mono_ns", "send_mono_ns")],
            col("command_age_ms").max(),
            "watchdog events",
            sum(bool(r["watchdog_events"]) for r in rows),
        )
    base = R.from_quat(np.roll(col("base_quat_wxyz"), -1, axis=1))
    y = np.degrees(headings(q, base))
    y -= y[PRE].mean(0)
    rp = angles(g)
    native = np.array([s for r in rows for s in r["imu_gyro_samples"]])
    tn = native[:, 0] / 1e9
    tm = col("imu_ts_ns") / 1e9
    roll, pitch = np.deg2rad([np.interp(tn, tm, v) for v in rp.T])
    wz = (native[:, 3] * np.sin(roll) + native[:, 4] * np.cos(roll)) / np.cos(pitch)
    gyro = np.interp(tm, tn, np.degrees(cumulative_trapezoid(wz, tn, initial=0)))
    gyro -= gyro[PRE].mean()
    p = stance(q)
    world = base.apply(p)
    line = np.degrees(np.arctan2(-world[:, 0], world[:, 1]))
    line -= line[PRE].mean()

    def splits(z):
        return np.degrees(np.column_stack([z[:, 5] - z[:, 0], z[:, 7] - z[:, 2]]))

    h = splits(q)
    target = splits(t)
    change = splits(0.25 * (preds["v42b_319"] - preds["v41b_200"]))
    print("peak yaw after ramp", y[180:, 0][abs(y[180:, 0]).argmax()], "tilt", col("tilt_deg")[180:].max())
    print(
        "roll pitch yaw T/L/R gyro hip knee R-L actual, applied, same-input 319 minus B200, "
        "X L-R mm, horizontal spacing, line deg"
    )
    z = np.column_stack([rp, y, gyro, h, target, change, p[:, 0], np.linalg.norm(world[:, :2], axis=1), line])
    for phase in [PRE, HOLD, END]:
        print(phase.start, z[phase].mean(0).round(3))
    for phase in [HOLD, END]:
        # Symmetric two-group decomposition: hip pitch vs all other angles (mostly knees).
        u = q[PRE].mean(0)
        v = q[phase].mean(0)
        mix = np.arange(10) % 5 == 0
        b, e, hip, other = stance(np.stack([u, v, np.where(mix, v, u), np.where(mix, u, v)]))[:, 0]
        print(
            phase.start,
            "dX, hip, remaining mm",
            np.round([e - b, (hip - b + e - other) / 2, (other - b + e - hip) / 2], 3),
            "delta actual/target R-L",
            np.round(z[phase, 6:10].mean(0) - z[PRE, 6:10].mean(0), 3),
        )
    for axis, sig in zip(ax, [rp[:, 0], y[:, 0], h[:, 0], h[:, 1], p[:, 0] - p[PRE, 0].mean()], strict=True):
        axis.plot(np.arange(540) / 30, sig, label=tag)


@torch.inference_mode()
def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    actors = {
        k: torch.jit.load(
            str(next(Path("outputs/exported").glob(f"argo_{k}_experimental/*.jit.pt"))), map_location="cpu"
        ).eval()
        for k in ("v41b_200", "v42b_319")
    }
    fig, axes = plt.subplots(5, 2, figsize=(12, 10), sharex=True, sharey="row", layout="constrained")
    for j, mode in enumerate(["stand", "right60"]):
        for tag in actors:
            analyze(tag, mode, actors, axes[:, j])
        axes[0, j].set_title(mode)
        axes[-1, j].set_xlabel("Decision / 30 (s)")
        for axis in axes[:, j]:
            if j:
                axis.axvspan(8, 11, color="grey", alpha=0.12)
            axis.grid(alpha=0.2)
    for axis, label in zip(
        axes[:, 0], ["Roll °", "Δ torso yaw °", "Hip pitch R−L °", "Knee R−L °", "Δ ankle X L−R mm"], strict=True
    ):
        axis.set_ylabel(label)
    axes[0, 0].legend()
    fig.savefig(ROOT / "comparison.png", dpi=140)


if __name__ == "__main__":
    main()
