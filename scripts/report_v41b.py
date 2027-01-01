"""Compare stationary partial support probes without allowing standing trials to inflate transfer scores."""

import argparse
from pathlib import Path

import numpy as np
from report_v41 import metrics


def analyze(path):
    with np.load(path) as a:
        goal, pre, x, static = (a[k] for k in ["goal", "pre", "frames", "static"])
    assert np.isfinite(x).all()
    np.testing.assert_allclose(x[-180:-90, :, 0], np.broadcast_to(goal, (90, len(goal))), atol=1e-6)
    assert not x[-30:, :, 0].any()
    m = metrics(x, goal)
    m["tight"] = m["good"] & (m["drift"] < 10)
    onset = 90 if pre.any() else 0
    m["initial"] = np.degrees(np.arctan2(-x[onset, :, 19], -x[onset, :, 20]))
    m["started"] = x[onset, :, 14] == 0
    m["share"] = 50 + np.sign(goal) * (m["left"] - 50)
    return goal, pre, static, m


def report(folder):
    ref = None
    for path in sorted(folder.glob("*.npz")):
        g, pre, static, m = analyze(path)
        draws = np.column_stack([g, pre, static])
        moving = g != 0
        if ref is None:
            ref = draws
        np.testing.assert_array_equal(draws, ref)
        print(
            folder, path.stem, "n live return ctrl15 ctrl10 | median peak drift mm, median abs error pp, median L share"
        )

        def line(name, mask, m=m):
            ok = mask & m["live"]
            vals = [np.median(m[key][ok]) if ok.any() else np.nan for key in ["drift", "error", "left"]]
            print(
                name,
                mask.sum(),
                *[m[key][mask].sum() for key in ["live", "quiet", "good", "tight"]],
                "|",
                *np.round(vals, 2),
            )

        line("moving", moving)
        for s in np.unique(g):
            line(f"{s:+.1f}", g == s)
        for p in np.unique(pre):
            use = (pre == p) & m["started"]
            print("start", p, "roll 5/50/95", np.percentile(m["initial"][use], [5, 50, 95]).round(2))
        if pre.any():
            for key, mask in [("reverse", g * pre < 0), ("same", g * pre > 0), ("tilted", abs(m["initial"]) >= 4)]:
                line(key, mask & moving)
        for mu in np.unique(static[:, -1]):
            sel = (static[:, -1] == mu) & moving
            print("mu", mu, "tight", m["tight"][sel].sum(), "/", sel.sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path)
    for folder in p.parse_args().folders:
        report(folder)
