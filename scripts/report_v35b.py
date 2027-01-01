"""Report matched V3.5B replay sensitivity. Does not infer hardware contact from FK."""

import csv
from pathlib import Path

import numpy as np
from identify_v35b import COMMON, SPLIT, load_log
from report_v35 import orient

ROOT = Path("outputs/v35b")


def metrics(a, b, p):
    rp = orient(a[:, :, 13:16], a[:, :, 16])
    r = rp[:, :, 0]
    yaw = rp[:, :, 2]
    e = np.rad2deg(a[:41, :, :10] - p["joint_pos_rad"][160:201, None])
    e -= e[10:20].mean(0)
    rms = np.sqrt((e[21:] ** 2).mean((0, 2)))
    delta = r[32] - r[10:20].mean(0)
    swing = b[26 * 8 - 1 : 41 * 8 - 1 : 8]
    diff = 1000 * (swing[:, :, 2] - swing[:, :, 3]).max(0)
    gap = 1000 * b[255, :, 2]
    right = b[255, :, 1]
    left = b[255, :, 0]
    joint = (rms < 1.5) & (abs(delta - 0.25) < 3) & (abs(yaw[32] - 12) < 5) & (abs(yaw[40] - 25.71) < 8) & (diff < 8)
    return np.column_stack((rms, r[32], delta, yaw[32], yaw[40], gap, diff, (left < 1) & (right > 5), joint))


def onset(p):
    cases = COMMON + SPLIT
    vals = {k: [] for k in cases}
    valid = {k: [] for k in cases}
    for s in (151, 284):
        ref = None
        for k in cases:
            with np.load(ROOT / str(s) / f"{k}.npz") as z:
                if ref is None:
                    ref = z["static"]
                np.testing.assert_array_equal(ref, z["static"])
                a = z["frames"]
                b = z["samples"]
                assert len(b) == 8 * len(a)
                vals[k].append(metrics(a, b, p))
                valid[k].append(a[40, :, 17] == 0)
    valid = {k: np.concatenate(v) for k, v in valid.items()}
    common = np.logical_and.reduce(list(valid.values()))
    print("all paired", common.sum())
    with (ROOT / "onset.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "case",
                "cohort",
                "n",
                "rms",
                "roll192",
                "deltaRoll",
                "yaw192",
                "yaw200",
                "gap192",
                "maxRelative",
                "supportN",
                "jointPassN",
            ]
        )
        for k in cases:
            a = np.vstack(vals[k])
            ok = valid[k]
            for cohort, sel in [("valid", ok), ("paired", common), ("base_pair", valid["base"] & ok)]:
                x = a[sel]
                row = [
                    k,
                    cohort,
                    len(x),
                    *np.median(x[:, :7], 0).round(2).tolist(),
                    *x[:, 7:].sum(0).astype(int).tolist(),
                ]
                writer.writerow(row)
                if cohort == "valid":
                    print(*row)


def late(p):
    for start in (231, 235):
        for mode in ("base", "soft", "coupled", "all", "pads", "mixed", "narrow", "combine"):
            frames = []
            samples = []
            for seed in (151, 284):
                with np.load(ROOT / str(seed) / f"restart{start}" / f"{mode}.npz") as z:
                    assert z["first"] == start and z["seed"] == seed
                    frames.append(z["frames"])
                    samples.append(z["samples"])
            a = np.concatenate(frames, axis=1)
            b = np.concatenate(samples, axis=1)
            j = 240 - start
            if len(a):
                # Ignore the reset observation; allow timed sampling histories to fill.
                err = np.rad2deg(a[2:j, :, :10] - p["joint_pos_rad"][start + 2 : 240, None])
                fresh = p["joint_fresh"][start + 2 : 240]
                rms = np.sqrt((err.transpose(0, 2, 1)[fresh] ** 2).mean(0))
                ok = (a[j + 1, :, 17] == 0) & (rms < 1.5)
                if not ok.any():
                    print(start, mode, "no valid fits")
                    continue
                wy = a[j + 1, ok, 11]
                force = b[8 * (j - 1) : 8 * (j + 1), ok, 1].max(0)
                print(
                    start,
                    mode,
                    "R-L gap 238 mm",
                    round(1000 * np.median(b[8 * (j - 2) - 1, ok, 3] - b[8 * (j - 2) - 1, ok, 2]), 2),
                    "n",
                    ok.sum(),
                    "R>1N 239–241",
                    sum(force > 1),
                    "gyro Y 241 p05/50/95/max",
                    np.percentile(wy, [5, 50, 95, 100]).round(2),
                    "near +2.15",
                    sum(abs(wy - 2.154) < 0.4),
                )


if __name__ == "__main__":
    raw = load_log(Path("../../logs/walk_v34g_018_pla.jsonl"))
    onset(raw)
    late(raw)
