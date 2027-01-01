"""Score native stand and right60 in matched nominal, moderate and high play groups."""

import argparse
from pathlib import Path

import numpy as np
from report_v41c import collect
from report_v42a import posture


def report(folder, models):
    ref = None
    for k in models:
        goal, pre, mu, static, m = collect(folder, str(k), hold_start=60)
        with np.load(folder / f"{k}.npz") as z:
            x = z["frames"]
            play = np.round(np.degrees(z["play"]), 2)
            assert not z["flip"].any() and not pre.any()
        checks = np.column_stack((goal, mu, static, play))
        if ref is None:
            ref = checks
        np.testing.assert_array_equal(checks, ref)
        np.testing.assert_allclose(x[60:150, :, 0], np.broadcast_to(goal, (90, len(goal))), atol=1e-6)
        assert not x[210:, :, 0].any()
        m.update(posture(np.load(folder / f"{k}_posture.npy")))
        m.update(
            support=100 - m["left"],
            goal=goal,
            play=play,
            tilt=np.degrees(np.arccos((-x[:, :, 9]).clip(-1, 1))).max(0),
            limit=x[:, :, 13].any(0),
        )
        m["aligned"] = (
            m["tight"]
            & (m["yaw_end"] < 2)
            & (m["dx_end"] < 5)
            & (m["split_end"] < 0.75)
            & (m["yaw_base"] < 5)
            & (m["tilt"] < 6)
            & ~m["limit"]
        )
        np.savez(folder / f"{k}_aligned.npz", **m)
        print(
            k,
            "mode play n live quiet strict aligned limit | support err yaw yawEnd dxEnd splitEnd "
            "drift hip ankle tilt95 yawEnd95",
        )
        for label, group in [("stand", goal == 0), ("right", goal < 0)]:
            for r in np.unique(play):
                mask = group & (play == r)
                ok = mask & m["live"]
                print(
                    k,
                    label,
                    r,
                    mask.sum(),
                    *[m[key][mask].sum() for key in ["live", "quiet", "tight", "aligned", "limit"]],
                    "|",
                    *[
                        round(float(np.median(m[key][ok])), 2)
                        for key in [
                            "support",
                            "error",
                            "yaw_base",
                            "yaw_end",
                            "dx_end",
                            "split_end",
                            "drift",
                            "hip",
                            "ankle",
                        ]
                    ],
                    *[round(float(np.percentile(m[key][ok], 95)), 2) for key in ["tilt", "yaw_end"]],
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("models", nargs="+", type=int)
    args = p.parse_args()
    report(args.folder, args.models)
