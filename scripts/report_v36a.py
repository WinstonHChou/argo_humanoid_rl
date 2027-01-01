"""Offline-only G left-first transfer signals. Never change the clock or issue commands."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from report_v34c_launch import landing

ROOT = Path("outputs/v36a")


def signals(x):
    """Pre-action observations, starting 20 frames before first positive command."""
    assert x.ndim == 3 and x.shape[0] >= 32
    r = np.rad2deg(np.arctan2(-x[:, :, 4], -x[:, :, 5]))
    r -= r[10:20].mean(0)
    w = x[:, :, 2]
    rate = (w[:-2] + w[1:-1] + w[2:]) / 3
    rate = np.concatenate([np.zeros_like(w[:2]), rate])
    # Average angular velocity, not absolute heading. No future samples or contact information.
    warning = abs(rate[25]) > 0.12
    six = np.zeros_like(rate)
    six[5:] = (rate[5:] + rate[2:-3]) / 2
    suspect = (abs(six[29:32]) > 0.20) & (r[29:32] < 1.5)
    return warning, suspect, six, r


def labels(b):
    gap = b[:, :, :2]
    force = b[:, :, 2:4]
    advance = b[:, :, 4:6]
    valid = b[:, :, 6] == 0
    height = np.where((force < 1) & (force[:, :, ::-1] > 5), 1000 * gap, 0).clip(0)
    left = landing(height[6:21, :, 0], force[6:21, :, 0], advance[6:21, :, 0]) & valid[20]
    right = landing(height[21:36, :, 1], force[21:36, :, 1], advance[21:36, :, 1]) & valid[35]
    return valid[0], left, left & right, height[6:21, :, 0].max(0)


def physical(file):
    return [
        row
        for row in map(json.loads, Path("../../logs", file + ".jsonl").read_text().splitlines())
        if row["record_type"] == "step"
    ]


def phases(rows, x):
    # Sensitivity only: resample the same gyro trace at earlier host read times, not new trials.
    samples = np.array([s for row in rows for s in row["imu_gyro_samples"]])
    t = samples[:, 0] * 1e-9
    end = np.array([row["imu_ts_ns"] * 1e-9 + row["imu_age_ms"] * 0.001 for row in rows[160:217]])
    shift = np.linspace(0, 0.020, 101)
    i = np.searchsorted(t, end[:, None] - shift, side="right") - 1
    y = x.repeat(len(shift), axis=1)
    y[:, :, :3] = samples[i, 2:]
    warn, sus, w, _ = signals(y)
    print(
        "gyro age sweep 0–20 ms: warning, confirm at 189, by 190, by 191 /101",
        warn.sum(),
        sus[0].sum(),
        sus[:2].any(0).sum(),
        sus.any(0).sum(),
        "3-sample warning rate range",
        *np.percentile(y[23:26, :, 2].mean(0), [0, 100]),
        "6-sample confirmation rate range",
        *np.percentile(w[29], [0, 100]),
    )


def residual_screen(w, r, early, rows):
    """Cross every launch with 22-frame standing snippets, preserving gyro/roll correlation.

    Deliberately additive, includes physical sway; this is not identified sensor noise.
    """
    z = np.array([row["obs"] for row in rows[20:]])
    yaw = z[:, 2]
    roll = np.rad2deg(np.arctan2(-z[:, 4], -z[:, 5]))
    yy = np.lib.stride_tricks.sliding_window_view(yaw, 22)
    rr = np.lib.stride_tricks.sliding_window_view(roll, 22)
    warning = abs(early[None, :] + yy[:, 13:16].mean(1)[:, None]) > 0.12
    hit = np.zeros_like(warning)
    for j in range(19, 22):
        yaw_mean = w[j + 10][None, :] + yy[:, j - 5 : j + 1].mean(1)[:, None]
        delta = r[j + 10][None, :] + (rr[:, j] - rr[:, :10].mean(1))[:, None]
        hit |= (abs(yaw_mean) > 0.20) & (delta < 1.5)
    return [int(warning.size), int(warning.sum()), int(hit.sum()), int(hit.any(0).sum())]


def figure(x, reference):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), layout="constrained", sharex=True)
    t = np.arange(179, 194)
    for ax, values, actual, name in zip(
        axes,
        reference,
        signals(x)[2:],
        ["6-frame mean yaw rate (rad/s)", "Roll change from hold (degrees)"],
        strict=True,
    ):
        band = np.percentile(values[19:34], [0.5, 50, 99.5], axis=1)
        ax.fill_between(t, band[0], band[2], alpha=0.22)
        ax.plot(t, band[1], label="Successful first landing: 0.5–99.5% band")
        ax.plot(t, actual[19:34, 0], ".-", color="firebrick", label="Physical G walk")
        ax.set_ylabel(name)
        ax.grid(alpha=0.2)
        ax.axvspan(180, 185.5, color="gold", alpha=0.12)
        ax.axvline(185, color="gray", ls=":")
        ax.axvline(189, color="gray", ls=":")
    axes[0].hlines(0.20, 189, 191, colors="black", linestyles="--", label="Confirmation threshold")
    axes[1].hlines(1.5, 189, 191, colors="black", linestyles="--")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[1].set_xticks(t)
    axes[1].set_xlabel("Pre-action decision • preparation 180–185, first swing starts 186")
    fig.suptitle("V3.6A • observation-only screening, no control intervention")
    fig.savefig(ROOT / "transfer.png", dpi=150)
    plt.close(fig)


def main():
    walk = physical("walk_v34g_018_pla")
    stand = physical("stand_v34g_pla")
    x = np.array([r["obs"] for r in walk[160:217]])[:, None, :]
    warning, confirm, rate, roll = signals(x)
    print("physical 3-frame rate 185", x[23:26, 0, 2].mean(), "warn,confirm", warning, confirm[:, 0])
    print("185..191 rate,roll", np.column_stack((rate[25:32], roll[25:32])).round(3))
    phases(walk, x)
    for name, rows in [("stand", stand), ("hold", walk[:180])]:
        z = np.array([row["obs"][2] for row in rows])
        s = np.abs(np.convolve(z, np.ones(3) / 3, "valid"))[18:]
        print(
            name,
            "quiet windows",
            len(s),
            "peak",
            s.max(),
            "warnings",
            sum(s > 0.12),
            "six-frame >.20",
            sum(abs(np.convolve(z, np.ones(6) / 6, "valid"))[15:] > 0.20),
        )
    for name, rows in [("stand", stand), ("hold", walk[:180])]:
        print(
            "physical plus", name, "total/warn/flag/unique", residual_screen(rate, roll, x[23:26, :, 2].mean(0), rows)
        )
    refs = []
    stats = {}
    for profile, seeds in [("nominal", [3631, 3632]), ("combined", [3641, 3642])]:
        xs = []
        bs = []
        for seed in seeds:
            with np.load(ROOT / f"{profile}_{seed}.npz") as d:
                assert d["seed"] == seed and d["profile"] == profile
                xs.append(d["obs"])
                bs.append(d["labels"])
        a = np.concatenate(xs, axis=1)
        b = np.concatenate(bs, axis=1)
        valid, left, pair, height = labels(b)
        np.testing.assert_allclose(a[:, :, 39:43], np.broadcast_to(x[:, :, 39:43], a[:, :, 39:43].shape), atol=1e-6)
        warn, sus, w, r = signals(a)
        confirmed = sus.any(0)
        refs.append((w[:, left], r[:, left]))
        groups = {"valid": valid, "left": left, "pair": pair, "miss": valid & ~left, "low": valid & (height < 8)}
        print(profile, "n,warning,confirmation,both,roll-only189,yaw-only189")
        stats[profile] = {}
        for name, rows in [("stand", stand), ("hold", walk[:180])]:
            screen = residual_screen(w[:, left], r[:, left], a[23:26, left, 2].mean(0), rows)
            print("successful plus", name, "total/warn/flag/unique", screen)
            stats[profile]["residual_" + name] = dict(zip(["total", "warn", "flag", "unique"], screen, strict=True))
        for key, mask in groups.items():
            values = [
                int((mask & test).sum())
                for test in [valid, warn, confirmed, warn & confirmed, r[29] < 1.5, abs(w[29]) > 0.20]
            ]
            print(key, values)
            stats[profile][key] = values
        print(
            "success 3-frame |w185| p99/max, 6-frame |w189| p99/max, roll189 p1/median",
            np.percentile(abs(a[23:26, left, 2].mean(0)), [99, 100]),
            np.percentile(abs(w[29, left]), [99, 100]),
            np.percentile(r[29, left], [1, 50]),
        )
    reference = [np.concatenate(values, axis=1) for values in zip(*refs, strict=True)]
    figure(x, reference)
    (ROOT / "metrics.json").write_text(
        json.dumps(
            {"columns": ["n", "warning", "confirmed", "both", "roll_only_189", "yaw_only_189"], "groups": stats},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
