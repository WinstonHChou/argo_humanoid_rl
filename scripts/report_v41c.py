"""Matched V4.1C branch and rigid-foot velocity analysis. All positions/paths output in mm."""

import argparse
from pathlib import Path

import numpy as np
from report_v41 import metrics


def branch(goal, pre, mode):
    first = np.where(pre != 0, pre, goal)
    if mode == "native":
        return np.zeros(len(goal), bool)
    if mode == "reflected":
        return np.ones(len(goal), bool)
    if mode == "right":
        return first > 0
    if mode == "left":
        return first < 0
    raise ValueError(mode)


def mechanics(a, *, hold_start=-180):
    # Decompose motion along the observed peak excursion of whichever foot moved further.
    n = a.shape[1]
    rows = np.arange(n)
    pos = a[:, :, :, 8:10]
    delta = (pos - pos[0]) * 1000
    dist = np.linalg.norm(delta, axis=-1)
    foot = dist.max(0).argmax(1)
    tick = dist[:, rows, foot].argmax(0)
    peak = dist[tick, rows, foot]
    unit = delta[tick, rows, foot] / peak.clip(0.001)[:, None]
    b = a[:, rows, foot]
    force = b[:, :, 0]
    loaded = force > 1
    active = (np.arange(len(a))[:, None] < tick) & loaded

    def proj(v, mask):
        return (np.einsum("tni,ni->tn", v, unit) * mask).sum(0) * (1000 / 240)

    point = proj(b[:, :, 4:6], active)
    rock = proj(b[:, :, 6:8], active)
    other = proj(b[:, :, 4:6] + b[:, :, 6:8], (~loaded) & (np.arange(len(a))[:, None] < tick))
    hold = a[hold_start * 8 : (hold_start + 90) * 8]
    f = hold[:, :, :, 0]
    weight = f.sum((0, 2)).clip(0.001)

    def avg(col):
        return (f * hold[:, :, :, col]).sum((0, 2)) / weight

    def excursion(i):
        return np.degrees(abs(np.angle(np.exp(1j * (a[:, :, :, i] - a[0, :, :, i])))).max((0, 2)))

    yaw = np.degrees(np.unwrap(a[:, :, :, 12], axis=0) - a[:1, :, :, 12])
    return dict(
        relative_yaw=abs(yaw[:, :, 0] - yaw[:, :, 1]).max(0),
        final_yaw=abs(yaw[-1]).max(1),
        peak=peak,
        point=point,
        rock=rock,
        other=other,
        closure=abs(peak - point - rock - other),
        path=(b[:, :, 3] * loaded).sum(0) * 1000 / 240,
        speed=avg(3) * 1000,
        edge=(f * (abs(hold[:, :, :, 2]) > 0.02)).sum((0, 2)) / weight * 100,
        roll=excursion(10),
        pitch=excursion(11),
        yaw=excursion(12),
        hip=abs(a[:, :, :, 13]).max((0, 2)),
        ankle=abs(a[:, :, :, 14]).max((0, 2)),
        hiperr=np.degrees(abs(a[:, :, :, 15]).max((0, 2))),
        ankleerr=np.degrees(abs(a[:, :, :, 16]).max((0, 2))),
    )


def collect(folder, mode, *, hold_start=-180):
    with np.load(folder / f"{mode}.npz") as z:
        g, pre, mu, x, static = (z[k] for k in ("goal", "pre", "mu", "frames", "static"))
    a = np.load(folder / f"{mode}.npy", mmap_mode="r")
    assert a.shape == (8 * len(x), len(g), 2, 17)
    live = x[-1, :, 14] == 0
    original = metrics(x, g, hold_start=hold_start)
    force = a[:, :, :, 0].copy()
    shifted = force[7:-9].reshape(len(x) - 2, 8, len(g), 2).mean(1)
    residual = abs(shifted[:, live] - x[1:-1, live, 1:3]).max()
    assert residual < 1e-3
    x[:, :, 1:3] = force.reshape(len(x), 8, len(g), 2).mean(1)
    m = metrics(x, g, hold_start=hold_start)
    m.pop("air")
    m["body"] = m.pop("roll")
    m["tight"] = m["good"] & (m["drift"] < 10)
    print(
        mode,
        "sensor lag check N",
        residual,
        "hold share change pp p99",
        np.percentile(abs(original["left"][live] - m["left"][live]), 99),
    )
    chunks = [mechanics(a[:, i : i + 160].copy(), hold_start=hold_start) for i in range(0, len(g), 160)]
    for k in chunks[0]:
        m[k] = np.concatenate([chunk[k] for chunk in chunks])
    m["start"] = np.degrees(np.arctan2(-x[0, :, 19], -x[0, :, 20]))
    m["residual"] = x[-1, :, 5:7].max(1) * 1000
    print("closure mm p50/95/99", np.percentile(m["closure"][live], [50, 95, 99]))
    return g, pre, mu, static, m


def report(folder):
    g, p, mu, st, n = collect(folder, "native")
    g2, p2, mu2, st2, r = collect(folder, "reflected")
    for a, b in [(g, g2), (p, p2), (mu, mu2), (st, st2)]:
        np.testing.assert_array_equal(a, b)
    both = n["live"] & r["live"]
    print("paired survivors", both.sum())
    for mode in ["native", "reflected", "right", "left"]:
        flip = branch(g, p, mode)
        m = {k: np.where(flip, r[k], n[k]) for k in n}
        np.savez(folder / f"{mode}_metrics.npz", goal=g, pre=p, mu=mu, **m)
        print(mode, "n live quiet good tight | median error drift final left% onsetRoll holdRoll")

        def line(label, mask, m=m):
            ok = mask & m["live"]
            print(
                label,
                mask.sum(),
                *[m[k][mask].sum() for k in ["live", "quiet", "good", "tight"]],
                "|",
                *[
                    round(float(np.median(m[k][ok])), 2)
                    for k in ["error", "drift", "residual", "left", "start", "body"]
                ],
            )

        line("all", g != 0)
        for s in np.unique(g):
            line(f"{s:+.1f}", g == s)
        if p.any():
            line("reverse", p * g < 0)
            line("same", p * g > 0)
        fields = [
            "peak",
            "point",
            "rock",
            "other",
            "path",
            "speed",
            "edge",
            "roll",
            "pitch",
            "yaw",
            "relative_yaw",
            "final_yaw",
            "hip",
            "ankle",
            "hiperr",
            "ankleerr",
        ]
        print("paired", *fields)
        for label, mask in [
            ("stand", g == 0),
            ("moving", g != 0),
            ("R", g < 0),
            ("L", g > 0),
            *[(f"mu{v:.1f}", (g != 0) & (mu == v)) for v in np.unique(mu)],
        ]:
            if label == "stand" and p.any():
                continue
            print(label, *[round(float(np.median(m[k][mask & both])), 3) for k in fields])


def sweep(folder):
    ref = None
    runs = {}
    for mode in ("mu04", "mu10", "mu18"):
        g, pre, mu, static, m = collect(folder, mode)
        assert not pre.any() and np.allclose(mu, int(mode[2:]) / 10)
        draws = np.column_stack([g, pre, static])
        if ref is None:
            ref = draws
        np.testing.assert_array_equal(ref, draws)
        runs[mode] = m
        np.savez(folder / f"{mode}_metrics.npz", goal=g, pre=pre, mu=mu, **m)
    common = np.logical_and.reduce([m["live"] for m in runs.values()])
    for mag in (0.2, 0.4, 0.6, None):
        mask = (g != 0) if mag is None else (abs(g) == mag)
        fields = ["error", "peak", "point", "rock", "path", "speed", "edge", "yaw", "hip", "ankle"]
        print(mag, "all", mask.sum(), "paired", sum(common & mask), "alive quiet tight |", *fields)
        for mode, m in runs.items():
            print(
                mode,
                *[sum(m[k][mask]) for k in ["live", "quiet", "tight"]],
                "|",
                *[round(float(np.median(m[k][common & mask])), 3) for k in fields],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    if folder.name == "sweep":
        sweep(folder)
    else:
        report(folder)
