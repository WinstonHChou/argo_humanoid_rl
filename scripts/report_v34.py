"""Compare measured and open-loop predicted launch trajectories. No policy fitting."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

JOINTS = ["Lhp", "Lhr", "Lk", "Lap", "Lar", "Rhp", "Rhr", "Rk", "Rap", "Rar"]


def angles(g):
    return np.rad2deg(np.stack((np.arctan2(-g[..., 1], -g[..., 2]), np.arcsin(g[..., 0].clip(-1, 1))), -1))


def relative(x, start=20):
    return x - x[:, start - 10 : start].mean(1, keepdims=True)


def errors(sim, hw, mask):
    # sim [delays, time, worlds, joints], hardware [time, joints]
    delta = np.where(mask[None, :, None, :], sim - hw[None, :, None, :], np.nan)
    return np.sqrt(np.nanmean(delta**2, axis=1))


def preload_report(f, out):
    # Only V3.3B. Match valid worlds through the frame before the impulse.
    a = f["sim"][:, :, 0]
    k = 180 - int(f["first"])
    ok = (a[:, k + 26, :, -1] == 0).all(0)
    b = a[:, :, ok]
    force = b[:, k - 10 : k, :, 16:18].mean(1)
    share = 100 * force[:, :, 1] / force.sum(2)
    r = relative(angles(b[:, :, :, 10:13]), k)[..., 0]
    h = relative(angles(f["gravity"][None, int(f["first"]) :, 0]), k)[0, :, 0]
    times = [k + 6, k + 20, k + 26]
    print("preload n", ok.sum(), "hardware", h[times].round(2))
    print("Nm right_pct roll186 roll200 roll206 left_unloaded186_pct")
    table = np.column_stack(
        (f["roll_torque"], np.median(share, 1), np.median(r[:, times], 2), 100 * (b[:, k + 6, :, 16] < 1).mean(1))
    )
    print(table.round(2))
    np.savetxt(
        out.with_suffix(".csv"),
        table,
        delimiter=",",
        header="Nm,right_pct,roll186,roll200,roll206,left_unloaded186_pct",
        comments="",
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, t in zip(axes, times, strict=True):
        lo, mid, hi = np.percentile(r[:, t], [5, 50, 95], 1)
        ax.plot(table[:, 1], mid, "o-", label="Sim median")
        ax.fill_between(table[:, 1], lo, hi, alpha=0.15)
        ax.axhline(h[t], color="darkorange", ls="--", label="Physical roll change")
        ax.set(
            title=f"Frame {t + int(f['first'])}", xlabel="Simulated standing right load (%)", ylabel="Roll change (deg)"
        )
        ax.legend()
    fig.savefig(out.with_suffix(".png"), dpi=145)
    plt.close(fig)


def describe(path, out):
    f = np.load(path)
    if "roll_torque" in f and np.isfinite(f["roll_torque"]).all():
        return preload_report(f, out)
    a = f["sim"]
    first = int(f["first"])
    start = 180 - first
    stop = 207 - first
    delays = f["delay"] / 8
    rows = []
    print(path, "contact dim", f.get("condim"), "seed", f["seed"])
    fig, ax = plt.subplots(3, 2, figsize=(12, 10), layout="constrained")
    for trial, name in enumerate(f["names"]):
        # Same worlds across delay hypotheses; no reset trajectories in comparisons.
        valid = (a[:, stop - 1, trial, :, -1] == 0).all(0)
        b = a[:, :, trial][:, :, valid]
        h = np.rad2deg(f["q"][first:, trial])
        s = np.rad2deg(b[:, :, :, :10])
        mask = f["fresh"][first:, trial].copy()
        mask[: start + 1] = False
        mask[stop:] = False
        assert stop + first <= f["lengths"][trial] and valid.any()
        dh = relative(h[None], start)[0]
        ds = relative(s, start)
        e = errors(ds, dh, mask)
        absolute = errors(s, h, mask)
        roll = relative(angles(b[:, :, :, 10:13]), start)
        rh = relative(angles(f["gravity"][None, first:, trial]), start)[0]
        attitude = errors(
            roll,
            rh,
            np.broadcast_to(((np.arange(len(h)) > start) & (np.arange(len(h)) < stop))[:, None], rh.shape),
        )

        def rms(v):
            return np.median(np.sqrt(np.mean(v**2, axis=-1)), axis=1)

        score = rms(e)
        best = score.argmin()
        winner = np.sqrt(np.mean(e**2, 2)).argmin(0)
        print(name, "common n", valid.sum(), "median RMSE deg vs queue steps", delays)
        print(
            "relative",
            score.round(2),
            "absolute",
            rms(absolute).round(2),
            "wins",
            np.bincount(winner, minlength=len(delays)),
        )
        print("roll/pitch", np.median(attitude, 1).round(2).T)
        per = np.median(e, 1)
        print("joint opt", delays[per.argmin(0)], "joint min", per.min(0).round(2))
        early = mask.copy()
        early[start + 11 :] = False
        early_score = rms(errors(ds, dh, early))
        print("early", early_score.round(2))
        print(
            "support right fraction 5/50/95",
            np.percentile(
                b[best, start - 10 : start, :, 17].mean(0) / b[best, start - 10 : start, :, 16:18].sum(-1).mean(0),
                [5, 50, 95],
            ).round(3),
        )
        for i, d in enumerate(delays):
            rows.append(
                dict(
                    trial=name,
                    n=int(valid.sum()),
                    delay=d,
                    delta_deg=score[i],
                    raw_deg=rms(absolute)[i],
                    early_deg=early_score[i],
                    roll_deg=np.median(attitude[i, :, 0]),
                    pitch_deg=np.median(attitude[i, :, 1]),
                    **dict(zip(JOINTS, per[i], strict=True)),
                )
            )
        ax[trial, 0].plot(delays, score, "o-", label="Joint displacement")
        ax[trial, 0].plot(delays, early_score, "s--", label="First 10 frames")
        ax[trial, 0].plot(delays, rms(absolute), ".:", label="Absolute joint pose")
        ax[trial, 0].set(xlabel="Explicit queue (30 Hz frames)", ylabel="Median RMSE (deg)", title=str(name))
        ax[trial, 0].legend()
        frames = np.arange(180, 207)
        sl = slice(start, stop)
        ax[trial, 1].plot(frames, rh[sl, 0], color="black", lw=2, label="Hardware")
        for j in sorted({best, 4, 6}):
            lo, mid, hi = np.percentile(roll[j, sl, :, 0], [5, 50, 95], 1)
            line = ax[trial, 1].plot(frames, mid, label=f"{delays[j]:g} frames")[0]
            if j == best:
                ax[trial, 1].fill_between(frames, lo, hi, color=line.get_color(), alpha=0.16)
        ax[trial, 1].set(title="Roll change from standing", ylabel="Degrees", xlabel="Frame")
        ax[trial, 1].legend()
        if trial == 0:
            print("roll change hardware / simulated p5 median p95")
            for t in [186, 200, 205, 206]:
                k = t - first
                print(t, round(rh[k, 0], 2), np.percentile(roll[best, k, :, 0], [5, 50, 95]).round(2))
            for k in [186, 205, 206]:
                j = k - first
                print("q delta hw minus sim median", k, (dh[j] - np.median(ds[best, j], 0)).round(2))
            print("friction | roll change 186 | left force 186 | right force 200 | right contact at 206")
            for ids in np.array_split(np.arange(valid.sum()), 4):
                group = b[best][:, ids]
                print(
                    round(f["mu"][valid][ids].mean(), 2),
                    np.median(roll[best, 186 - first, ids, 0]).round(2),
                    np.median(group[186 - first, :, 16]).round(2),
                    np.median(group[200 - first, :, 17]).round(2),
                    np.mean(group[206 - first, :, 17] > 1).round(2),
                )
    fig.savefig(out.with_suffix(".png"), dpi=140)
    plt.close(fig)
    with out.with_suffix(".csv").open("w", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replays", nargs="+", type=Path)
    for path in p.parse_args().replays:
        describe(path, path)
