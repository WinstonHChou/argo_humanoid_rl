"""Compare open-loop target replays with the physical log. Forces are simulation-only."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial.transform import Rotation


def orient(g, yaw):
    return np.rad2deg(
        np.stack(
            (np.arctan2(-g[..., 1], -g[..., 2]), np.arcsin(g[..., 0].clip(-1, 1)), np.unwrap(yaw, axis=0) - yaw[19]), -1
        )
    )


def differential(q, rp):
    """Left minus right lowest CAD box point. Unknown pelvis translation cancels."""

    def axis(a, j):
        c, s = np.cos(a), np.sin(a)
        o = np.ones_like(a)
        z = np.zeros_like(a)
        entries = (o, z, z, z, c, -s, z, s, c) if j == "x" else (c, z, s, z, o, z, -s, z, c)
        return np.stack(entries, -1).reshape(*a.shape, 3, 3)

    body = axis(rp[..., 1], "y") @ axis(rp[..., 0], "x")
    heights = []
    for j, side in [(0, 1), (5, -1)]:
        r = body @ axis(q[..., j], "y") @ axis(q[..., j + 1], "x")
        ankle = side * 0.0764 * body[..., 2, 1] - 0.196 * r[..., 2, 2]
        r = r @ axis(q[..., j + 2], "y")
        ankle -= 0.1968 * r[..., 2, 2]
        r = r @ axis(q[..., j + 3], "y") @ axis(q[..., j + 4], "x")
        heights.append(
            ankle
            + np.minimum(-0.0324 * r[..., 2, 0], 0.0996 * r[..., 2, 0])
            - 0.026 * abs(r[..., 2, 1])
            - 0.0312 * r[..., 2, 2]
        )
    return (heights[0] - heights[1]) * 1000


def perturbed_fk(q, rp):
    rng = np.random.default_rng(5920)
    n = 2048
    bias = np.deg2rad(rng.uniform(-1.5, 1.5, (1, n, 10)))
    mount = np.deg2rad(rng.uniform(-1, 1, (1, n, 2)))
    skew = rng.uniform(-0.5, 0.5, (1, n, 1))
    # Half-frame relative timing sensitivity, persistent calibration draw per trace.
    interp = q[:, None] + abs(skew) * (
        np.where(skew > 0, np.roll(q, -1, axis=0)[:, None], np.roll(q, 1, axis=0)[:, None]) - q[:, None]
    )
    return differential(interp + bias, rp[:, None] + mount)


def packet_sensitivity(p):
    model = torch.jit.load("outputs/exported/argo_sim2real_v34g_30hz.jit.pt", map_location="cpu").eval()
    x = p["obs"].copy()
    i = np.flatnonzero(~p["joint_fresh"][:, 8])
    i = i[i >= 180]
    hold = x[i].copy()
    hold[:, 17:19] = x[i - 1, 17:19]
    smooth = x[i].copy()
    smooth[:, 17:19] = (x[i - 1, 17:19] + x[i + 1, 17:19]) / 2
    smooth[:, 27:29] = (x[i + 1, 17:19] - x[i - 1, 17:19]) / (p["t_s"][i + 1] - p["t_s"][i - 1])[:, None]

    def predict(a):
        return model(torch.tensor(a, dtype=torch.float32)).detach().numpy()

    def delta(a):
        return np.rad2deg(0.25 * abs(predict(a) - predict(x[i]))).max(1)

    print(
        "ankle timeout steps",
        i,
        "max target change deg: pair-held",
        delta(hold).round(3),
        "interpolated q,dq",
        delta(smooth).round(3),
    )
    print("max hybrid vs held angle deg", np.rad2deg(abs(hold[:, 17:19] - x[i, 17:19])).max())


def report(root):
    p = dict(np.load(root / "physical.npz"))
    q = p["joint_pos_rad"][160:]
    hw = orient(
        p["projected_gravity"][160:],
        Rotation.from_quat(np.roll(p["base_quat_wxyz"][160:], -1, axis=1)).as_euler("xyz")[:, 2],
    )
    fresh = p["joint_fresh"][160:]
    cases = {}
    baseline = None
    for name in ["d4", "d6", "d8", "d10", "d12", "d14", "clean", "low", "high"]:
        with np.load(root / f"{name}.npz") as data:
            if baseline is None:
                baseline = data["static"]
            np.testing.assert_array_equal(baseline, data["static"])
            a = data["frames"]
            b = data["samples"]
            mu = data["mu"]
        cases[name] = (a, b, orient(a[:, :, 13:16], a[:, :, 16]))
    common = np.logical_and.reduce([a[40, :, 17] == 0 for a, b, r in cases.values()])
    print("common through 200", common.sum())
    assert common.any()
    for name, (a, b, r) in cases.items():
        err = np.rad2deg(a[:, common, :10] - q[:, None])
        err -= err[10:20].mean(0)
        score = np.sqrt(np.mean(err[21:41] ** 2, axis=(0, 2)))
        print(
            name,
            "RMSE",
            np.percentile(score, [5, 50, 95]).round(3),
            "r192 y192 y200",
            np.median(np.stack([r[32, common, 0], r[32, common, 2], r[40, common, 2]]), 1).round(2),
            "L gap192 mm",
            round(np.median(b[255, common, 2]) * 1000, 2),
            "L unloaded",
            int((b[255, common, 0] < 1).sum()),
        )
    a, b, r = cases["d6"]
    ok = a[40, :, 17] == 0
    for k in [179, 185, 188, 189, 192, 195, 200]:
        j = k - 160
        print(k, "hardware", hw[j].round(2), "sim", np.percentile(r[j, ok], [5, 50, 95], axis=0).round(2).tolist())
    for val in sorted(set(mu)):
        sel = ok & (mu == val)
        print(
            "mu",
            val,
            "n",
            sel.sum(),
            "roll192 yaw200",
            np.median(r[32, sel, 0]).round(2),
            np.median(r[40, sel, 2]).round(2),
        )
    print("192 mean absolute joint residual (degrees)", np.rad2deg(abs(a[32, ok, :10] - q[32])).mean(1).mean().round(3))
    print(
        "192 max roll, minimum roll",
        r[32, ok, 0].max(),
        r[32, ok, 0].min(),
        "192 roll change vs prehold",
        np.percentile(r[32, ok, 0] - r[10:20, ok, 0].mean(0), [5, 50, 95]),
        "hw",
        hw[32, 0] - hw[10:20, 0].mean(),
    )
    distance = np.linalg.norm(r[10:20, :, :2].mean(0) - hw[10:20, :2].mean(0), axis=1)
    ids = np.argsort(np.where(ok, distance, np.inf))[:10]
    print(
        "closest 10 by prelaunch tilt: hold, 192, gap mm",
        np.median(r[10:20, ids].mean(0), 0),
        np.median(r[32, ids], 0),
        1000 * np.median(b[255, ids, 2]),
    )
    print("240 valid", int((a[80, :, 17] == 0).sum()), "of", len(mu))
    assert (a[42, ok, 18] == 2).all() and (cases["clean"][0][42, :, 18] == 0).all()
    fk = differential(q, np.deg2rad(hw[:, :2]))
    uncert = perturbed_fk(q, np.deg2rad(hw[:, :2]))
    for k, sign in [(186, 1), (201, -1), (216, 1), (231, -1)]:
        sl = slice(k - 160, k - 145)
        print(
            "FK peak",
            k,
            round(max(fk[sl] * sign), 2),
            "envelope",
            np.percentile((uncert[sl] * sign).max(0), [5, 50, 95]).round(2),
            "fresh peak",
            max((fk[sl] * sign)[fresh[sl].all(1)]),
        )
    print("FK at 238..242", fk[78:83].round(2))
    print(
        "right minus left at 240",
        np.percentile(-uncert[80], [5, 50, 95]),
        "max first left over draws",
        uncert[26:41].max(),
    )
    print("accel norm 239..241", np.linalg.norm(p["base_lin_acc"][239:242], axis=1))
    packet_sensitivity(p)
    fig, ax = plt.subplots(4, 1, figsize=(11, 10), layout="constrained")
    x = np.arange(170, 201)
    for j, label in [(0, "Roll (deg)"), (2, "Relative yaw (deg)")]:
        g = ax[int(j == 2)]
        lo, mid, hi = np.percentile(r[10:41, ok, j], [5, 50, 95], axis=1)
        g.fill_between(x, lo, hi, alpha=0.2)
        g.plot(x, mid, label="Recorded targets in simulation (5–95%)")
        g.plot(x, hw[10:41, j], color="firebrick", label="Physical")
        g.set_ylabel(label)
        g.axvline(186, ls=":", color="gray")
        g.axvline(192, ls="--", color="gray")
        g.grid(alpha=0.2)
    ax[0].legend()
    x = np.arange(170, 251)
    lo, hi = np.percentile(uncert[10:91], [5, 95], axis=1)
    ax[2].fill_between(x, lo, hi, alpha=0.2)
    ax[2].plot(x, fk[10:91], label="Reconstructed sole difference; not measured clearance")
    ax[2].axhline(0, ls=":", color="black")
    ax[2].set_ylabel("Left − right (mm)")
    ax[2].legend()
    ax[3].plot(x, np.linalg.norm(p["base_lin_acc"][170:251], axis=1), label="Acceleration norm (m/s²)")
    ax[3].plot(x, hw[10:91, 1], label="Pitch (deg)")
    ax[3].legend()
    ax[3].set_xlabel("Decision (ramp-down starts at 241)")
    for g in ax[2:]:
        g.axvline(240, c="firebrick", ls="--")
        g.grid(alpha=0.2)
        for t in [186, 201, 216, 231, 246]:
            g.axvline(t, ls=":", c="gray")
    fig.suptitle("V3.5A • first swing vs 6-tick open loop; later traces from hardware only")
    fig.savefig(root / "comparison.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
