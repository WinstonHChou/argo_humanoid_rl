"""V4.0B left hardware: physical replay, CAD geometry and matched open/closed-loop distributions."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from audit_v35c import read, sole, surfaces
from report_v36a import physical
from scipy.spatial.transform import Rotation as R
from side_clock import SideClock

ROOT = Path("outputs/v40b/physical")
DEFAULT = np.array([-0.2, 0, 0.4, -0.2, 0] * 2)


def attitude(g):
    return np.rad2deg(np.stack((np.arctan2(-g[..., 1], -g[..., 2]), np.arcsin(g[..., 0].clip(-1, 1))), axis=-1))


def spacing(q):
    frames = {"torso": (np.zeros(3), np.eye(3))}
    for angle, j in zip(q, read("straight_reference")["joints"], strict=True):
        p, r = frames[j["parent"]]
        frames[j["child"]] = (
            p + r @ j["point_parent_m"],
            r @ R.from_rotvec(angle * np.array(j["axis_child"])).as_matrix(),
        )
    return np.linalg.norm(frames["left_feet"][0] - frames["right_feet"][0]) * 1000


def recorded(model, mode):
    rows = physical(mode + "_v40b_498_left_001")
    clock = SideClock("left")
    x = np.array([r["obs"] for r in rows])
    a = np.array([r["raw_action"] for r in rows])
    cl = []
    for i, row in enumerate(rows):
        assert i == row["step"] and row["direction"] == "left"
        vy = 0.04 * max(0, min(i - 179, 306 - i, 30)) / 30 if mode == "walk" else 0
        np.testing.assert_allclose(x[i, 6:9], [0, vy, 0], atol=1e-7)
        cl.append(clock.step(vy))
    np.testing.assert_allclose(x[:, 39:], cl, atol=1e-6, rtol=0)
    np.testing.assert_allclose(x[1:, 29:39], a[:-1].clip(-4, 4), atol=1e-6, rtol=0)
    with torch.no_grad():
        y = model(torch.tensor(x, dtype=torch.float32)).numpy()
    np.testing.assert_allclose(y, a, atol=1e-5, rtol=0)
    print(mode, len(x), "jit max", abs(y - a).max(), "clock max", abs(x[:, 39:] - cl).max())
    return rows


def pct(x):
    return np.round(np.percentile(x, [5, 50, 95]), 2)


def main():
    torch.set_num_threads(1)
    model = torch.jit.load(
        "outputs/exported/argo_v40b_498_experimental/argo_v40b_498_left_30hz.jit.pt", map_location="cpu"
    ).eval()
    recorded(model, "stand")
    rows = recorded(model, "walk")[160:]
    time = np.arange(160, 221)

    def col(key):
        return np.array([r[key] for r in rows])

    q = col("joint_pos_rad")
    target = col("q_applied_rad")
    rp = attitude(col("projected_gravity"))
    pose = R.from_quat(np.roll(col("base_quat_wxyz"), -1, axis=1))
    surface = surfaces()
    gap = np.array([sole(j, r, surface) for j, r in zip(q, pose.as_matrix(), strict=True)])
    width = np.array([spacing(j) for j in q])
    print("k roll pitch signed sole L-R mm ankle distance mm R hip L hip R knee deg")
    for k in [179, 185, 188, 191, 193, 195, 198, 200, 203, 206, 210, 213, 216, 220]:
        t = k - 160
        print(k, np.round(np.r_[rp[t], gap[t], width[t], np.rad2deg(q[t, [6, 1, 7]])], 2))
    print("signed swing peaks mm", gap[26:41].max(), -gap[41:56].min())
    print("phase peak |target[k-lag] - encoder[k]| deg at lag=0,1,2,3")
    for j, lo, hi in [(6, 26, 36), (1, 41, 51)]:
        print(j, [round(float(np.rad2deg(abs(target[lo - i : hi - i, j] - q[lo:hi, j])).max()), 2) for i in range(4)])
    fig, axes = plt.subplots(5, 1, sharex=True, figsize=(11, 10), layout="constrained")
    truth = [rp[:, 0], gap, width, np.rad2deg(q[:, 6]), np.rad2deg(q[:, 1])]
    for name in ("nominal", "weak"):
        for delay in [0, 6, 9, 12]:
            with np.load(ROOT / f"{name}_{delay}.npz") as data:
                a = data["frames"]
            valid = a[:, :, 33] == 0
            v = valid[40]
            att = attitude(a[:, :, 3:6])
            r = att[:, :, 0]
            obs = a[:, :, 9:19] + DEFAULT
            h = (a[:, :, 29] - a[:, :, 30]) * 1000
            w = a[:, :, 34] * 1000
            rms = np.sqrt(np.mean(np.rad2deg((obs[21:41] - obs[19]) - (q[21:41, None, :] - q[19])) ** 2, axis=(0, 2)))
            delta = r[33] - r[19]
            hip = np.rad2deg(obs[33, :, 6] - obs[19, :, 6])
            fit = (rms < 1.5) & v
            matched = (abs(att[10:20].mean(0) - rp[10:20].mean(0)) <= 1).all(1) & v
            print(
                name,
                delay,
                "valid200/220",
                v.sum(),
                valid[-1].sum(),
                "rms",
                pct(rms[v]),
                "roll193",
                pct(r[33, v]),
                "droll179:193",
                pct(delta[v]),
                "R hip delta",
                pct(hip[v]),
                "L gap193",
                pct(h[33, v]),
                "L unloaded193",
                ((a[33, :, 31] < 1) & v).sum(),
                "matches roll+gap",
                ((abs(r[33] - rp[33, 0]) < 3) & (h[33] < 8) & v).sum(),
            )
            print(
                "posture matches",
                matched.sum(),
                "roll193/gap193",
                (pct(r[33, matched]), pct(h[33, matched])) if matched.any() else None,
                "joint fit",
                fit.sum(),
                "roll193/gap193",
                (pct(r[33, fit]), pct(h[33, fit])) if fit.any() else None,
            )
            if not delay:
                print(
                    "closed peak errors deg R/L",
                    *[
                        pct(np.rad2deg(abs(a[i : i + 10, v, 35 + j] - obs[i : i + 10, v, j])).max(0))
                        for i, j in [(26, 6), (41, 1)]
                    ],
                )
                print(
                    "closed spacing210/216",
                    *[pct(w[k, valid[k]]) for k in (50, 56)],
                    "R hip193",
                    pct(np.rad2deg(obs[33, v, 6])),
                )
            knee_hip = abs(np.rad2deg(obs[33, :, [6, 7]].T - q[33, [6, 7]]))
            same = v & (knee_hip[:, 0] <= 0.5) & (knee_hip[:, 1] <= 1.0)
            print(
                "hip+knee match 193",
                same.sum(),
                (pct(r[33, same]), pct(h[33, same]), pct(delta[same])) if same.any() else None,
            )
            print(
                "hold mean roll/pitch hardware",
                rp[10:20].mean(0).round(2),
                "sim median",
                np.median(att[10:20, v].mean(0), axis=0).round(2),
            )
            if name == "nominal" and delay in (0, 6):
                for ax, trace in zip(axes, [r, h, w, np.rad2deg(obs[:, :, 6]), np.rad2deg(obs[:, :, 1])], strict=True):
                    ok = valid.sum(1) >= 100
                    lo, mid, hi = np.nanpercentile(np.where(valid, trace, np.nan), [5, 50, 95], axis=1)
                    color = "#108485" if not delay else "#be8313"
                    ax.fill_between(time, lo, hi, where=ok, color=color, alpha=0.14)
                    ax.plot(
                        time,
                        np.where(ok, mid, np.nan),
                        color=color,
                        label="498 closed loop" if not delay else "Recorded targets, 25 ms",
                    )
    for ax, trace, label in zip(
        axes,
        truth,
        ["Roll (°)", "Sole L−R (mm)", "Ankle distance (mm)", "R hip roll (°)", "L hip roll (°)"],
        strict=True,
    ):
        ax.plot(time, trace, color="#a32647", lw=2, label="Hardware")
        ax.set_xlim(170, 220)
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
        for i in [180, 186, 201, 216]:
            ax.axvline(i, ls=":", color="gray")
    for ax, j in zip(axes[3:], [6, 1], strict=True):
        ax.plot(time, np.rad2deg(target[:, j]), "k--", label="Requested (applied)", lw=1)
        ax.legend(fontsize=8, ncol=2)
    axes[0].legend(ncol=3)
    axes[-1].set_xlabel("Decision • 30 Hz")
    fig.suptitle("Argo left 498 • simulations: median and 5–95% among still-valid worlds • hardware sole gap from CAD")
    fig.savefig(ROOT / "comparison.png", dpi=150)


if __name__ == "__main__":
    main()
