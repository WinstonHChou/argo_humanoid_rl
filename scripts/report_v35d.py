"""Centroidal angular impulse reconstruction from synchronized body gyro and joint motion."""

import json
from pathlib import Path

import numpy as np
from audit_v35c import usd
from identify_v35c import model
from scipy.integrate import trapezoid
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

ROOT = Path("outputs/v35d")
AXES = np.eye(3)[[1, 0, 1, 1, 0] * 2]
NAMES = [f"{side}_{part}" for side in ("left", "right") for part in ("hip", "thigh", "shank", "ankle", "feet")]


def mv(r, x):
    return (r @ x[..., None])[..., 0]


def momentum(bodies, q, dq, rot, gyro, linkage=False):
    """World H at instantaneous system COM. Base translation cancels. No internal rotors."""
    n = len(q)
    zero = np.zeros((n, 3))
    omega = mv(rot, gyro)
    states = {"torso": (zero, zero, rot, omega)}
    for j, name in enumerate(NAMES):
        parent = "torso" if j % 5 == 0 else NAMES[j - 1]
        p, v, r, w = states[parent]
        d = r @ (bodies[name][3] - bodies[parent][3])
        axis = r @ AXES[j]
        turn = R.from_rotvec(q[:, j, None] * AXES[j]).as_matrix()
        states[name] = (p + d, v + np.cross(w, d), r @ turn, w + dq[:, j, None] * axis)
    if linkage:
        from linkage_v35d import articulate

        bodies = articulate(bodies, states, q, dq)
    mass = 0.0
    first = zero.copy()
    linear = zero.copy()
    angular = zero.copy()
    locked = np.zeros((n, 3, 3))
    eye = np.eye(3)

    def parallel(d):
        return (d * d).sum(1)[:, None, None] * eye - d[:, :, None] * d[:, None, :]

    for key, (p, v, r, w) in states.items():
        m, c, i, _ = bodies[key]
        d = r @ c
        x = p + d
        u = v + np.cross(w, d)
        tensor = r @ i @ r.transpose(0, 2, 1)
        angular += mv(tensor, w) + m * np.cross(x, u)
        locked += tensor + m * parallel(x)
        mass += m
        first += m * x
        linear += m * u
    com = first / mass
    h = angular - np.cross(com, linear)
    locked -= mass * parallel(com)
    relative = h - mv(locked, omega)
    # yaw velocity for ZYX attitude; roll/pitch contributions are retained separately.
    heading = rot[:, :, 0]
    hdot = np.cross(omega, heading)
    yawdot = np.cross(heading, hdot)[:, 2] / (heading[:, :2] ** 2).sum(1)
    bulk = h[:, 2] / locked[:, 2, 2]
    internal = -relative[:, 2] / locked[:, 2, 2]
    return np.column_stack((h, relative, bulk, internal, yawdot - bulk - internal, yawdot))


def yaw_align(rot, ref):
    angle = -np.arctan2(ref[..., 1, 0], ref[..., 0, 0])
    return R.from_rotvec(angle[..., None] * np.array([0.0, 0.0, 1.0])).as_matrix() @ rot


def hardware():
    rows = [json.loads(s) for s in Path("../../logs/walk_v34g_018_pla.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["record_type"] == "step"]

    def col(key):
        return np.array([r[key] for r in rows])

    end = col("imu_ts_ns") * 1e-9 + col("imu_age_ms") * 0.001
    t0 = end[179]
    end -= t0
    native = np.array([v for row in rows for v in row["imu_gyro_samples"]])
    tg = native[:, 0] * 1e-9 - t0
    assert np.all(np.diff(tg) > 0) and col("joint_fresh")[172:202].all()
    pose = R.from_quat(np.roll(col("base_quat_wxyz"), -1, axis=1))
    att = Slerp(col("imu_ts_ns") * 1e-9 - t0, pose)
    # Approximate read midpoint for each servo; both ankle axes use pair mean time.
    timing = np.array([[r["obs_timing_ms"][k] for k in ("servo_read_ms", "fk_ms")] for r in rows]) * 0.001
    read = end[:, None] - timing[:, 1:] - timing[:, :1] * (9.5 - np.array([9, 8, 7, 5.5, 5.5, 4, 3, 2, 0.5, 0.5])) / 10
    q = col("joint_pos_rad")
    fresh = col("joint_fresh")
    time = np.arange(-24, 185) / 240

    def reconstruct(bodies, skew=0.0, width=0.014, bias=0.0, mount=None, offset=0.0, linkage=False):
        rot = att(time + offset).as_matrix()
        gyro = CubicSpline(tg, native[:, 2:])(time + offset)
        if mount is not None:
            rot = rot @ mount
            gyro = gyro @ mount
        rot = yaw_align(rot, rot[24])
        qfit = []
        for j in range(10):
            good = fresh[:, j]
            qfit.append(CubicSpline(read[good, j], q[good, j])(time + skew))
        pos = gaussian_filter1d(np.array(qfit).T, width * 240, axis=0) - bias
        return momentum(bodies, pos, np.gradient(pos, 1 / 240, axis=0), rot, gyro, linkage), rot

    print(
        "end times 179 186 192 200",
        end[[179, 186, 192, 200]],
        "native sample interval ms",
        np.percentile(np.diff(tg) * 1000, [5, 50, 95]),
    )
    return reconstruct


def summarize(x):
    # t=0 is decision 179. 25 ms centered bins suppress endpoint sample jitter.
    def at(k):
        j = 24 + (k - 179) * 8
        return x[j - 3 : j + 4].mean(0)

    def impulse(a, b):
        return (at(b) - at(a))[..., :3] * 1e3

    area = np.rad2deg(trapezoid(x[24:193, ..., 6:10], dx=1 / 240, axis=0))
    return np.concatenate([area, impulse(186, 191), impulse(191, 200), at(191)[..., 0:6] * 1000], axis=-1)


def sampled(x, rot, bodies):
    # Reconstruct from sparse observations of known simulation states. Approximate servo
    # quantization and phase, not a reproduction of proprietary IMU filtering.
    t = np.arange(len(x)) / 240
    q = []
    for i, slot in enumerate([9, 8, 7, 5.5, 5.5, 4, 3, 2, 0.5, 0.5]):
        ts = t[::8] - (9.5 - slot) * 0.00176 - 0.00075
        raw = CubicSpline(t, x[:, :, i])(ts)
        step = np.deg2rad(0.24)
        q.append(CubicSpline(ts, np.round(raw / step) * step)(t))
    pos = gaussian_filter1d(np.stack(q, axis=-1), 0.014 * 240, axis=0)
    vel = np.gradient(pos, 1 / 240, axis=0)
    ts = np.arange(0.003, t[-1], 0.02)
    gyro = CubicSpline(ts, CubicSpline(t, x[:, :, 29:32])(ts))(t)

    def flatten(a):
        return a.reshape(-1, *a.shape[2:])

    return momentum(bodies, flatten(pos), flatten(vel), flatten(rot), flatten(gyro)).reshape(len(t), -1, 10)


def simulate(bodies):
    output = []
    torques = []
    residuals = []
    counts = []
    estimates = []
    for seed in (151, 284):
        path = ROOT / str(seed)
        a = np.load(path / "fixed.npz")["frames"]
        valid = a[40, :, 17] == 0
        x = np.load(path / "physics.npy")[(176 - 160) * 8 : (176 - 160) * 8 + 209, valid].astype(float)
        n = x.shape[1]
        counts.append(n)
        rot = x[:, :, 20:29].reshape(len(x), n, 3, 3)
        align = yaw_align(np.eye(3), rot[24])
        rot = align @ rot

        def flat(y):
            return y.reshape(-1, *y.shape[2:])

        y = momentum(bodies, flat(x[:, :, :10]), flat(x[:, :, 10:20]), flat(rot), flat(x[:, :, 29:32])).reshape(
            len(x), n, 10
        )
        truth = mv(align, x[:, :, 32:35])
        err = np.max(abs(y[:, :, :3] - truth))
        print(seed, "max H error", err)
        assert err < 2e-6
        torque = mv(align, x[:, :, 38:41])
        ground = np.zeros_like(y)
        ground[1:, :, :3] = np.cumsum(torque[:-1], axis=0) / 240
        g = summarize(ground)[:, 4:10]
        torques.append(g)
        residuals.append(summarize(y)[:, 4:10] - g)
        output.append(y)
        estimates.append(sampled(x, rot, bodies))
    print(
        "valid",
        counts,
        "ground median mNms",
        np.median(np.vstack(torques), 0),
        "net-ground median",
        np.median(np.vstack(residuals), 0),
    )
    y = np.concatenate(output, axis=1)
    estimate = np.concatenate(estimates, axis=1)
    print(
        "sparse simulation abs error p50/95",
        np.percentile(abs(summarize(estimate) - summarize(y))[:, 4:7], [50, 95], axis=0),
    )
    print("sparse median impulse", np.median(summarize(estimate)[:, 4:7], axis=0))
    return y


def main():
    np.set_printoptions(precision=3, suppress=True)
    b = usd()
    sim = simulate(b)
    reconstruct = hardware()
    hw, rot = reconstruct(b)
    print("yaw 179..200 bulk/internal/tilt/total deg; impulse xyz 186..191,191..200 mNms; H and relative at 191 mNms")
    print("simulation p5/50/95", np.percentile(summarize(sim), [5, 50, 95], axis=0))
    print("hardware", summarize(hw))
    moving, _ = reconstruct(b, linkage=True)
    print("linkage correction", summarize(moving) - summarize(hw))
    print("attitude yaw at 200", np.rad2deg(np.arctan2(rot[192, 1, 0], rot[192, 0, 0])))
    rng = np.random.default_rng(35)
    variants = [b, model("together"), model("equal")]
    draws = []
    for i in range(240):
        draw, _ = reconstruct(
            variants[i % 3],
            rng.uniform(-0.016, 0.016),
            rng.uniform(0.009, 0.025),
            np.deg2rad(rng.uniform(-1.5, 1.5, 10)),
            R.from_euler("xy", rng.uniform(-1, 1, 2), degrees=True).as_matrix(),
            rng.uniform(-0.01, 0.01),
        )
        draws.append(draw)
    sens = np.stack(draws, axis=1)
    print("sensitivity p5/50/95", np.percentile(summarize(sens), [5, 50, 95], axis=0))
    for k in [189, 190, 191, 192]:
        j = (k - 176) * 8
        for mode, x in [("hw", sens), ("sim", sim)]:
            change = (x[j - 8 : j + 9, :, :3].mean(0) - x[72:89, :, :3].mean(0)) * 1000
            print(
                "67 ms bins",
                k,
                mode,
                "roll/yaw p5/50/95",
                np.percentile(change[:, [0, 2]], [5, 50, 95], axis=0).T.flatten(),
            )
    np.savez_compressed(ROOT / "momentum.npz", hardware=hw, simulation=sim, sensitivity=sens)


if __name__ == "__main__":
    main()
