"""Matched-start recovery screens; a reconstructed pose is not a physical counterfactual."""

import csv
from pathlib import Path

import numpy as np
from report_v36a import physical

ROOT = Path("outputs/v36b")


def load(root, start, stop):
    data = []
    settings = []
    for seed in [3621, 3622]:
        with np.load(root / str(seed) / f"{start}_{stop}.npz") as f:
            assert f["seed"] == seed and f["start"] == start and f["stop"] == stop
            data.append(f["frames"])
            settings.append(f["static"])
    return np.concatenate(data, axis=1), np.concatenate(settings)


def outcomes(a):
    alive = a[-1, :, 6] == 0
    tail = a[-30:]
    # Stability, not a guarantee of a safe stop. Mean limits for the last second, peak tilt.
    quiet = (
        alive
        & (tail[:, :, 8].max(0) < 6)
        & (tail[:, :, 9].mean(0) < 0.05)
        & (tail[:, :, 10].mean(0) < 0.15)
        & ((tail[:, :, 2:4] > 1).all(2).mean(0) >= 0.9)
    )
    heading = np.rad2deg(np.unwrap(a[:, :, 7], axis=0))
    return alive, quiet, heading


def likeness(a, k):
    # Only observed *after* the reconstructed start. Not available to a deployed detector.
    r = np.rad2deg(np.arctan2(-a[:, :, 17], -a[:, :, 18]))
    yaw = np.rad2deg(a[:, :, 7])
    gap = a[: 200 - k, :, 0] * 1000
    return (
        (a[200 - k, :, 6] == 0)
        & (abs(yaw[200 - k] - 25.71) < 8)
        & (gap.max(0) < 8)
        & (abs(r[192 - k] + 2.19) < 3)
        & (abs(yaw[192 - k] - 12.03) < 5)
    )


def analyze(root, start, stop):
    a, s = load(root, start, 270)
    b, t = load(root, start, stop)
    np.testing.assert_array_equal(s, t)
    k = max(start, 180)
    j = stop - k
    if start:
        np.testing.assert_array_equal(a[0, :, 13:], b[0, :, 13:])
        np.testing.assert_array_equal(a[0, :, 7], b[0, :, 7])
    outcomes_a, outcomes_b = outcomes(a), outcomes(b)
    ok, quiet, yaw = outcomes_a
    other, settled, heading = outcomes_b
    valid = (a[j, :, 6] == 0) & (b[j, :, 6] == 0)
    eligible = valid if not start else np.ones(len(ok), bool)
    masks = {"all": eligible}
    if start:
        masks["low_yaw"] = (a[200 - k, :, 6] == 0) & (a[: 200 - k, :, 0].max(0) < 0.008) & (yaw[200 - k] > 15)
        masks["similar"] = likeness(a, k)
    rows = []
    for name, mask in masks.items():
        both = ok & other & mask
        if not mask.any():
            continue
        row = dict(
            prior=root.name,
            start=start,
            stop=stop,
            subset=name,
            n=mask.sum(),
            continue_alive=(mask & ok).sum(),
            stop_alive=(mask & other).sum(),
            continue_quiet=(mask & quiet).sum(),
            stop_quiet=(mask & settled).sum(),
            saved=(mask & ~ok & other).sum(),
            lost=(mask & ok & ~other).sum(),
            common=both.sum(),
        )
        for label, x, y in [("go", a, yaw), ("cancel", b, heading)]:
            if both.any():
                row[label + "_yaw200"] = np.median(y[200 - k, both])
                row[label + "_tilt95"] = np.percentile(x[j : j + 30, both, 8].max(0), 95)
                row[label + "_target95"] = np.rad2deg(np.percentile(x[j : j + 6, both, 11].max(0), 95))
                row[label + "_sat"] = x[j : j + 6, both, 12].any(0).sum()
                row[label + "_yawend"] = np.median(abs(y[-1, both]))
                row[label + "_yaw10quiet"] = (mask & (quiet if label == "go" else settled) & (abs(y[-1]) < 10)).sum()
        print(
            root.name,
            start,
            stop,
            name,
            "n",
            row["n"],
            "alive",
            row["continue_alive"],
            row["stop_alive"],
            "quiet",
            row["continue_quiet"],
            row["stop_quiet"],
            "saved/lost",
            row["saved"],
            row["lost"],
            "yaw200/tilt95/target95",
            np.round(
                [
                    row.get(action + "_" + m, np.nan)
                    for m in ["yaw200", "tilt95", "target95"]
                    for action in ["go", "cancel"]
                ],
                2,
            ),
        )
        rows.append(row)
    return rows


def detector(root, start):
    a, s = load(root, start, 270)
    b, t = load(root, start, -1)
    np.testing.assert_array_equal(s, t)
    hit = np.concatenate([np.load(root / str(seed) / f"{start}_-1.npz")["hits"] for seed in (3621, 3622)])
    raw = physical("walk_v34g_018_pla")
    k = max(180, start)
    hist = np.array([r["obs"][:6] for r in raw[170:k]])
    # For ordinary launches the simulated hold isn't stored. Recheck the complete decision rule on implanted starts.
    if start:
        hist = np.concatenate([np.broadcast_to(hist[:, None, :], (len(hist), len(hit), 6)), b[:, :, 13:19]])
        r = np.rad2deg(np.arctan2(-hist[:, :, 4], -hist[:, :, 5]))
        expected = np.zeros_like(hit)
        for j in [19, 20, 21]:
            flag = (abs(hist[j - 5 : j + 1, :, 2].mean(0)) > 0.20) & (r[j] - r[:10].mean(0) < 1.5)
            expected[flag & (expected == 0)] = j + 170
        np.testing.assert_array_equal(hit, expected)
    alive, quiet, yaw = outcomes(a)
    alt, restored, heading = outcomes(b)
    print(
        "detector",
        root.name,
        start,
        "hits",
        np.unique(hit, return_counts=True),
        "alive",
        alive.sum(),
        alt.sum(),
        "quiet",
        quiet.sum(),
        restored.sum(),
    )
    if start:
        print("pre-branch absolute yaw difference 189 p95 deg", np.percentile(abs(yaw[3] - heading[3]), 95))
        for name, mask in [("flagged", hit > 0), ("not flagged", hit == 0), ("similar", likeness(a, k))]:
            common = mask & alive & alt
            if not mask.any():
                continue
            print(
                name,
                "n/hits",
                mask.sum(),
                (mask & (hit > 0)).sum(),
                "alive",
                alive[mask].sum(),
                alt[mask].sum(),
                "quiet",
                quiet[mask].sum(),
                restored[mask].sum(),
                "quiet yaw<10",
                (quiet[mask] & (abs(yaw[-1, mask]) < 10)).sum(),
                (restored[mask] & (abs(heading[-1, mask]) < 10)).sum(),
                "yaw200",
                np.median(yaw[200 - k, common]),
                np.median(heading[200 - k, common]),
                "seed counts",
                [
                    (int(alive[i : i + 640][mask[i : i + 640]].sum()), int(alt[i : i + 640][mask[i : i + 640]].sum()))
                    for i in (0, 640)
                ],
            )


def main():
    rows = []
    detector(ROOT, 0)
    for root in [ROOT, ROOT / "grounded"]:
        detector(root, 186)
    raw = physical("walk_v34g_018_pla")
    for stop in [186, 189]:
        rows += analyze(ROOT, 0, stop)
    for root in [ROOT, ROOT / "grounded"]:
        for start in [186, 189, 192]:
            a, s = load(root, start, 270)
            np.testing.assert_allclose(
                a[0, :, 13:], np.broadcast_to(raw[start]["obs"][:6], a[0, :, 13:].shape), atol=1e-6
            )
            print("velocity p5/50/95", np.percentile(s[:, -4:-1], [5, 50, 95], axis=0).round(3).tolist())
            rows += analyze(root, start, start)
    with (ROOT / "comparison.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
