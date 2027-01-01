"""Time-aligned launch success and absolute-time survival, heading and stop outcomes."""

import argparse
from pathlib import Path

import numpy as np
from report_v36a import labels
from report_v36b import likeness, outcomes

ROOT = Path("outputs/v36e")


def load(seeds, mode, group="broad"):
    items = []
    for seed in seeds:
        with np.load(ROOT / group / str(seed) / mode / "186_270.npz") as f:
            items.append(tuple(f[k] for k in ("frames", "obs", "delay", "static")))
    return tuple(np.concatenate(v, axis=int(i < 2)) for i, v in enumerate(zip(*items, strict=True)))


def measure(a, d):
    alive, quiet, yaw = outcomes(a)
    n = len(d)
    j = np.arange(n)
    b = a[d[None, :] + np.arange(30)[:, None], j, :7].copy()
    b[:, :, 4:6] -= np.where((d > 0)[:, None], a[d - 1, j, 4:6], 0.0)
    _, first, pair, _ = labels(np.pad(b, ((6, 0), (0, 0), (0, 0))))
    distance = a[83, :, 4:6].mean(1)
    peak = np.abs(yaw[:54]).max(0)
    control = quiet & (distance > 0.15) & (peak < 10) & (abs(yaw[-1]) < 10)
    return alive, quiet, first, pair, control, peak, distance


def report(a, d):
    alive, quiet, first, pair, control, peak, distance = measure(a, d)
    valid = a[53, :, 6] == 0
    return [
        len(d),
        alive.sum(),
        quiet.sum(),
        first.sum(),
        pair.sum(),
        control.sum(),
        (pair & control).sum(),
        *np.percentile(peak[valid], [50, 95]).round(2),
        np.median(distance[alive]).round(3),
        np.percentile(np.rad2deg(a[:54, valid, 11].max(0)), 95).round(2),
    ]


def falls(a, d):
    alive, _, _, pair, *_ = measure(a, d)
    bad = ~alive
    j = np.arange(len(d))
    k = a[:, :, 6].argmax(0)
    g = a[np.maximum(k - 2, 0), j, 16:19]
    pitch = np.rad2deg(np.arcsin(g[:, 0].clip(-1, 1)))
    roll = np.rad2deg(np.arctan2(-g[:, 1], -g[:, 2]))
    sag = np.abs(pitch) > abs(roll)
    print("failure by stage: before pair window closes / later plateau / ramp-down / stopped")
    for m in [k < d + 30, (k >= d + 30) & (k < 55), (k >= 55) & (k < 84), k >= 84]:
        r = bad & m
        print(
            "n, with pair, forward, backward, lateral:",
            r.sum(),
            (r & pair).sum(),
            (r & sag & (pitch > 0)).sum(),
            (r & sag & (pitch <= 0)).sum(),
            (r & ~sag).sum(),
        )
    for tick in [9, 19, 29, 39]:
        for m in [bad & (k > tick), alive]:
            b = a[tick, m]
            print(
                tick + 186,
                len(b),
                "med |roll| |pitch| pitchRateAbs speed",
                np.round(
                    [
                        np.median(abs(v))
                        for v in (
                            np.rad2deg(np.arctan2(-b[:, 17], -b[:, 18])),
                            np.rad2deg(np.arcsin(b[:, 16])),
                            b[:, 14],
                            b[:, 9],
                        )
                    ],
                    3,
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[3691, 3692])
    p.add_argument("--group", default="broad")
    p.add_argument("--models", nargs="+", default=["d9", "d6", "d12", "d15", "d18", "d21", "s9", "s15"])
    args = p.parse_args()
    print("name n alive quiet first pair controlled both yaw50 yaw95 travel delta95")
    similar = None
    for i, mode in enumerate(args.models):
        a, obs, d, s = load(args.seeds, mode, args.group)
        if not i:
            ref = s
            similar = likeness(a, 186) if mode == "d0" else None
        np.testing.assert_allclose(s, ref, atol=2e-7, rtol=0)
        print(mode, *report(a, d))
        if similar is not None and similar.any():
            print("similar", *report(a[:, similar], d[similar]))
        if mode == "d9":
            falls(a, d)
