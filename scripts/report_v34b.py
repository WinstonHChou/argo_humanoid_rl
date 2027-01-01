"""V3.4B pre-impact residuals and closed-loop screening, not transfer qualification."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from report_v34 import angles


def summarize(path, hw, ax):
    f = np.load(path)
    a = f["data"]
    profile = path.stem.split("_")[0]
    b = a[:, 0]
    pre = b[20, :, 18] == 0
    ok = b[46, :, 18] == 0
    surv = f["survived"][0]
    roll = angles(b[:, :, 10:13])[:, :, 0]
    roll -= roll[10:20].mean(0)
    force = b[10:20, :, 16:18].mean(0)
    share = 100 * force[:, 1] / force.sum(1).clip(0.01)
    h = np.where((b[:, :, 16:18] < 1) & (b[:, :, 16:18][:, :, ::-1] > 5), b[:, :, 19:21] * 1000, 0).clip(0)
    print(
        profile,
        "hold,207,270",
        pre.sum(),
        ok.sum(),
        surv.sum(),
        "right share",
        np.percentile(share[pre], [5, 50, 95]).round(1),
        "burst frames",
        int((b[:, :, 28] > 0).sum()),
    )
    row = dict(
        profile=profile,
        n=len(pre),
        stand=pre.sum(),
        pre_impact=ok.sum(),
        survive=surv.sum(),
        right_share=np.median(share[pre]),
        roll186=np.median(roll[26, ok]),
        roll200=np.median(roll[40, ok]),
        roll206=np.median(roll[46, ok]),
        left_mm=np.median(h[20:35, surv, 0].max(0)),
        right_mm=np.median(h[35:50, surv, 1].max(0)),
        yaw=np.median(np.rad2deg(abs(b[20:51, surv, 24])).max(0)),
        dx_mm=1000 * np.median(b[50, surv, 25]),
    )
    offsets = f["static"][: len(pre), 15]
    for key, subset in [("forward15", offsets >= 0.015), ("below10", offsets < 0.010)]:
        row[key + "_n"] = subset.sum()
        row[key + "_fails"] = (subset & ~surv).sum()
    right = a[:, 1]
    hit = right[55, :, 18] == 0
    row["recovery_n"] = hit.sum()
    row["peak_rhr_rad_s"] = np.median((-np.diff(right[49:56, hit, 6], axis=0) * 30).max(0))
    row["rhr212_deg"] = np.rad2deg(np.median(right[52, hit, 6]))
    row["rhr215_deg"] = np.rad2deg(np.median(right[55, hit, 6]))
    for j in range(3):
        y = a[:, j + 1]
        good = y[46, :, 18] == 0
        y = y[:, good]
        sl = slice(21, 47)
        q = y[:, :, :10]
        q = q - q[10:20].mean(0)
        z = hw["q"][160:207, j]
        z = z - z[10:20].mean(0)
        err = np.where(hw["fresh"][181:207, j, None, :], np.rad2deg(q[sl] - z[sl, None]), np.nan)
        row[f"q{j}_n"] = good.sum()
        row[f"q{j}"] = np.median(np.sqrt(np.nanmean(err**2, axis=(0, 2))))
        if j == 0:
            sim = angles(y[:, :, 21:24])
            sim -= sim[10:20].mean(0)
            real = angles(hw["gravity"][160:207, j])
            real -= real[10:20].mean(0)
            row["roll_err"], row["pitch_err"] = np.median(np.sqrt(((sim[sl] - real[sl, None]) ** 2).mean(0)), 0)
            row["replay186"], row["replay200"], row["replay206"] = np.median(sim[[26, 40, 46], :, 0], 1)
            for i in range(2):
                ax[i].plot(np.arange(180, 207), np.median(sim[20:47, :, i], 1), label=profile)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("outputs/v34b/screen"))
    args = p.parse_args()
    hw = dict(np.load("outputs/v34a/replay.npz"))
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    rows = [summarize(path, hw, ax) for path in args.files]
    real = angles(hw["gravity"][160:207, 0])
    real -= real[10:20].mean(0)
    for i, name in enumerate(["Roll", "Pitch"]):
        ax[i].plot(np.arange(180, 207), real[20:, i], color="black", lw=2, label="hardware")
        ax[i].legend()
        ax[i].set(title=f"{name} change from standing", xlabel="Frame", ylabel="Degrees")
    fig.suptitle("V3.3B physical target replay • median simulated IMU vs hardware")
    fig.savefig(args.out.with_suffix(".png"), dpi=145)
    with args.out.with_suffix(".csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(*rows[0])
    for row in rows:
        print(*(round(float(v), 2) if k != "profile" else v for k, v in row.items()))


if __name__ == "__main__":
    main()
