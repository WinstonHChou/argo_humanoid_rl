"""First-cycle momentum accounting, not a zero-friction counterfactual."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("outputs/v32/momentum")


def report():
    r = np.load(OUT / "replay.npz")
    sel = (r["time"] >= 0) & (r["time"] <= 1)
    t = r["time"][sel]
    dt = 1 / 240
    assert len(t) == 241 and not r["failed"][:210].any()
    h = r["h"][sel].astype(float)
    H = h.sum(2)
    iz = r["izz"][sel].astype(float)
    inertia = iz.sum(2)
    w = r["omega"][sel, :, 0]
    y = np.unwrap(r["heading"][sel].astype(float), axis=0)
    y = np.rad2deg(y - y[0])
    mu = r["mu"]
    load = r["wrench"][sel]
    tau = load[:, :, 0]
    assert np.allclose(tau, load[:, :, 1] + load[:, :, 2], atol=1e-5)
    # Project on world vertical. Hrel includes all motion relative to rigid yaw
    # at torso omega_z, including roll/pitch coupling. This is not a causal split.
    rel = h - iz * w[:, :, None]

    def integral(x):
        return np.rad2deg(np.cumsum(x[:-1], axis=0) * dt)

    bulk = integral(H / inertia)
    internal = integral(-rel.sum(2) / inertia)
    components = integral(-rel / inertia[:, :, None])
    np.testing.assert_allclose(bulk + internal, integral(w), atol=1e-4)
    diff = np.diff(H, axis=0) / dt
    error = diff - tau[:-1]
    print(
        "MJWarp H max error",
        r["check"],
        "torque correlation",
        np.corrcoef(diff.ravel(), tau[:-1].ravel())[0, 1],
        "RMS residual Nm",
        np.mean(error**2) ** 0.5,
        "RMS torque",
        np.mean(tau[:-1] ** 2) ** 0.5,
        "median abs integrated residual Nms",
        np.median(abs(error.mean(0))),
    )
    lead = r["lead"][sel] * 1000
    width = r["width"][sel] * 1000
    vals = {
        "yaw": y[-1, :, 0],
        "left_yaw": y[-1, :, 1],
        "right_yaw": y[-1, :, 2],
        "bulk_deg": bulk[-1],
        "relative_deg": internal[-1],
        "torso_rel": components[-1, :, 0],
        "left_rel": components[-1, :, 1:6].sum(1),
        "right_rel": components[-1, :, 6:].sum(1),
        "projection_diff": y[-1, :, 0] - bulk[-1] - internal[-1],
        "peak_H": H.max(0),
        "end_H": H[-1],
        "lead0_mm": lead[0],
        "lead1_mm": lead[-1],
        "width0_mm": width[0],
        "width1_mm": width[-1],
        "double_pct": 100 * (load[:-1, :, 4:] > 1).all(2).mean(0),
    }
    rows = []
    for x in [*np.unique(mu), None]:
        idx = (mu == x) if x is not None else np.ones(len(mu), bool)
        rows.append(
            dict(
                mu="all" if x is None else round(float(x), 1),
                n=idx.sum(),
                **{k: np.median(v[idx]) for k, v in vals.items()},
            )
        )
    with open(OUT / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(" ".join(rows[0]))
    for row in rows:
        print(*(round(float(v), 5) if isinstance(v, np.floating) else v for v in row.values()))
    print("relative positive", (internal[-1] > 0).sum(), "bulk positive", (bulk[-1] > 0).sum())
    # Average torques in 50 ms bins, separately by environment before taking medians.
    fore = r["fore_moment"][sel]
    local = load[:, :, 3]
    side = tau - local - fore

    def binned(v):
        return v[:-1].reshape(20, 12, -1).mean(1)

    idx = mu == 1
    fig, axes = plt.subplots(3, 2, figsize=(13, 11), layout="constrained")
    colors = ["#184c74", "#b0490b", "#078173", "#6b4a98"]

    def series(ax, title, units, lines, times=t):
        for (label, data), color in zip(lines, colors, strict=False):
            ax.plot(times, np.median(data[:, idx], axis=1), label=label, color=color, lw=2)
        ax.set(title=title, ylabel=units, xlabel="Time since walk command (s)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    series(
        axes[0, 0],
        "Heading relative to launch",
        "degrees",
        [("Torso", y[:, :, 0]), ("Left foot", y[:, :, 1]), ("Right foot", y[:, :, 2])],
    )
    series(
        axes[0, 1],
        "Ankle positions in the heading frame",
        "mm",
        [("Left minus right, forward", lead), ("Width", width)],
    )
    series(
        axes[1, 0],
        "Centroidal yaw momentum",
        "mN m s",
        [
            ("Total", H * 1000),
            ("Torso", h[:, :, 0] * 1000),
            ("Left leg", h[:, :, 1:6].sum(2) * 1000),
            ("Right leg", h[:, :, 6:].sum(2) * 1000),
        ],
    )
    series(
        axes[1, 1],
        "Ground moments about CoM • 50 ms bins",
        "N m",
        [
            ("Net", binned(tau)),
            ("Fore-aft force", binned(fore)),
            ("Lateral force", binned(side)),
            ("Local about ankles", binned(local)),
        ],
        np.arange(0.025, 1, 0.05),
    )
    series(
        axes[2, 0],
        "Integrated yaw-rate components • accounting only",
        "degrees",
        [("Torso heading", y[1:, :, 0]), ("H_z / I_zz", bulk), ("Relative motion", internal)],
        t[1:],
    )
    ax = axes[2, 1]
    for k, label, c in [
        ("yaw", "Torso heading", colors[0]),
        ("bulk_deg", "H_z / I_zz", colors[1]),
        ("relative_deg", "Relative motion", colors[2]),
    ]:
        ax.plot(np.unique(mu), [row[k] for row in rows[:-1]], "o-", color=c, label=label)
    ax.set(xlabel="Friction coefficient", ylabel="degrees", title="End of first cycle • 64 trials per setting")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.suptitle("Argo V3.2  |  First second of the 0.20 m/s ramp  |  Time traces: medians at μ = 1.0")
    fig.savefig(OUT / "momentum.png", dpi=160)


if __name__ == "__main__":
    report()
