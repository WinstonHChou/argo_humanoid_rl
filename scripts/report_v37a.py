"""Identify late spins separately from early pivots. Report associations, not contact labels for hardware."""

from pathlib import Path

import numpy as np
from audit_v35c import surfaces
from report_v36a import physical
from scipy.spatial.transform import Rotation as R

ROOT = Path("outputs/v37a")


def windows(a):
    y = np.rad2deg(np.unwrap(a[:, :, 43], axis=0))
    valid = a[85, :, 48] == 0
    return valid, y[85] - y[64], y[70] - y[64], y[85] - y[75]


def mechanics(b, heading):
    # Capture starts at k=210. Left stance interval [232,237), pre-action endpoints.
    x = b[176:216]
    z = x[:, :, 14]
    f = z.sum(0).clip(0.001)
    corner = (z > 5) & (x[:, :, 18] > 0.060) & (x[:, :, 19] < -0.021)
    dyaw = np.diff(np.unwrap(b[176:217, :, 10], axis=0), axis=0)
    v = b[176, :, 3:6]
    lat = -np.sin(heading) * v[:, 0] + np.cos(heading) * v[:, 1]
    return dict(
        vy232=lat * 1000,
        load=z.mean(0),
        cop_x=(x[:, :, 18] * z).sum(0) * 1000 / f,
        cop_y=(x[:, :, 19] * z).sum(0) * 1000 / f,
        corner_ms=corner.sum(0) / 0.24,
        loaded_yaw=np.rad2deg((dyaw * (z > 5)).sum(0)),
        slip=(x[:, :, 20] * z).sum(0) * 1000 / f,
        left_impulse=x[:, :, 17].sum(0) / 0.24,
        spin_friction=x[:, :, 21].sum(0) / 0.24,
        right_impulse=x[:, :, 28].sum(0) / 0.24,
        delta_H=(b[216, :, 8] - b[176, :, 8]) * 1000,
        ankle_torque=abs(x[:, :, 34:36]).max((0, 2)),
        ankle_error=np.rad2deg(abs(x[:, :, 38:40])).max((0, 2)),
    )


def cohort(seeds, case, n=4096, detail=False):
    groups = []
    counts = []
    for seed in seeds:
        path = ROOT / f"{n}_{seed}_{case}"
        with np.load(path / "screen.npz") as f:
            a = f["frames"]
            s = f["static"]
            pull = f["pull"]
            ok, total, first, second = windows(a)
            if "draw" in f and case != "base":
                with np.load(ROOT / f"{n}_{seed}_base/screen.npz") as ref:
                    np.testing.assert_array_equal(f["draw"], ref["draw"])
        spin = ok & (total < -20)
        counts.append(int(spin.sum()))
        row = dict(
            ok=ok,
            total=total,
            first=first,
            second=second,
            offset=s[:, 16] * 1000,
            pull=np.linalg.norm(pull[64, :, :2], axis=1),
            knee=np.rad2deg(a[85, :, 11] + 0.4),
            bad180=a[20, :, 48].astype(bool),
            end=a[-1, :, 48] == 0,
        )
        if detail:
            row.update(mechanics(np.load(path / "physics.npy", mmap_mode="r"), a[19, :, 43]))
        groups.append(row)
    g = {k: np.concatenate([r[k] for r in groups]) for k in groups[0]}
    v = g["ok"]
    m = v & (g["total"] < -20)
    print(
        case,
        len(v),
        "failed before180",
        g["bad180"].sum(),
        "valid245",
        v.sum(),
        "negative20 by seed",
        counts,
        "sum",
        m.sum(),
        "positive20",
        sum(v & (g["total"] > 20)),
        "two bursts",
        sum(m & (g["first"] < -10) & (g["second"] < -15)),
        "survive258 among spins",
        g["end"][m].sum(),
        "p95 horizontal N",
        np.percentile(g["pull"][v], 95).round(3),
    )
    if m.any():
        print(
            " Y offset <-10mm", sum(g["offset"][m] < -10), "of", m.sum(), "vs", sum(g["offset"][v] < -10), "of", v.sum()
        )
    return g


def reference():
    historical = np.load("outputs/v34g/physical/nominal.npy", mmap_mode="r")
    print("archived 419", *[round(float(x[419]), 3) for x in windows(historical)[1:]])
    for case in ["base", "off", "repeat"]:
        g = cohort([151], case, 1024, True)
        print("419 vs valid median", case)
        for k in ["total", "first", "second", "knee", *list(g)[9:]]:
            print(k, round(float(g[k][419]), 3), round(float(np.median(g[k][g["ok"]])), 3))
        b = np.load(ROOT / f"1024_151_{case}/physics.npy", mmap_mode="r")[:, 419]
        print("moment balance r", np.corrcoef(np.diff(b[:, 8]) * 240, b[:-1, 17] + b[:-1, 28])[0, 1])


def hardware():
    # Kinematics of the lower sole only. IMU + measured joints do not identify load or pressure.
    surface = surfaces()["left"]
    rng = np.random.default_rng(3730)
    for name in ("v34g", "adaptive5920"):
        rows = physical("walk_" + name + "_018_pla")
        q = np.array([r["joint_pos_rad"][:5] for r in rows])
        rot = R.from_quat(np.roll([r["base_quat_wxyz"] for r in rows], -1, axis=1))

        def angles(q, rot):
            foot = (
                rot
                * R.from_euler("YXY", np.stack((q[:, 0], q[:, 1], q[:, 2] + q[:, 3]), 1))
                * R.from_euler("X", q[:, 4:5])
            )
            return foot

        foot = angles(q, rot)
        e = foot.as_euler("xyz", degrees=True)
        print(name, "step roll pitch lowestXY(mm)")
        for k in range(232, 241):
            v = surface[(surface @ foot[k].as_matrix()[2]).argmin()]
            print(k, *e[k, :2].round(2), *(1000 * v[:2]).round(2))
        k = 236
        n = 2048
        bias = np.deg2rad(rng.uniform(-1.5, 1.5, (n, 5)))
        mount = R.from_euler("xyz", rng.uniform(-1, 1, (n, 3)), degrees=True)
        skew = rng.uniform(-0.5, 0.5, (n, 5))
        qs = q[k] + bias + np.abs(skew) * (q[k + np.sign(skew).astype(int), np.arange(5)] - q[k])
        r = angles(qs, rot[k] * mount).as_matrix()[:, 2]
        points = np.vstack([surface[(batch @ surface.T).argmin(1)] for batch in np.array_split(r, 32)])
        print("236 corner sensitivity", sum((points[:, 0] > 0.060) & (points[:, 1] < -0.021)), "/", n)


if __name__ == "__main__":
    reference()
    hardware()
    for case in ["base", "off", "rear"]:
        cohort(range(3721, 3725), case)
    groups = [cohort([3731, 3732], case, detail=True) for case in ["base", "center", "tail", "aft"]]
    for i in (0, 2, 3):
        g = groups[i]
        v = g["ok"]
        m = v & (g["total"] < -20)
        control = v & (abs(g["total"]) < 5)
        print("detail group", i, "spin vs |yaw|<5 counts", m.sum(), control.sum())
        for k in ["first", "second", "knee", *list(g)[9:]]:
            print(k, *(np.median(g[k][s]).round(3) for s in (m, control)))
        for sel in (m, control):
            print("corner >=25ms", sum(g["corner_ms"][sel] >= 25), "low vy <60", sum(g["vy232"][sel] < 60))
