"""Align stationary support, stagger, heading and encoder return to the pre-transfer stance."""

import argparse
from pathlib import Path

import numpy as np
from report_v41d import report


def posture(a):
    # 30 pre-action samples immediately before the ramp, then full profile.
    initial = a[:30].mean(0)
    delta = a[30:] - initial
    yaw = np.unwrap(a[:, :, 3], axis=0)
    yaw = np.degrees(yaw[30:] - yaw[:30].mean(0))
    pitch = np.degrees(delta[:, :, 4] - delta[:, :, 9])
    dx = delta[:, :, 0] * 1000
    return dict(
        dx=abs(dx).max(0),
        width=abs(delta[:, :, 1]).max(0) * 1000,
        dx_end=abs(dx[-30:].mean(0)),
        yaw_end=abs(yaw[-30:].mean(0)),
        yaw_base=abs(yaw).max(0),
        split=abs(pitch[60:150].mean(0)),
        split_end=abs(pitch[-30:].mean(0)),
        knee=np.degrees(abs(delta[60:150, :, [6, 11]].mean(0))).max(1),
    )


def summary(folder, models):
    ref = None
    for k in models:
        with np.load(folder / f"{k}_metrics.npz") as file:
            m = dict(file)
        with np.load(folder / f"{k}.npz") as file:
            static = file["static"]
        if ref is None:
            ref = static
        np.testing.assert_array_equal(static, ref)
        m.update(posture(np.load(folder / f"{k}_posture.npy")))
        g = m["goal"]
        moving = g != 0
        print(
            k,
            "N alive return strict failed-at-start | support err_pp peak_dx_mm peak_dy_mm split_deg "
            "footyaw_deg torso_deg drift_mm path_mm hip_Nm ankle_Nm final_dx final_split final_yaw p95_final_yaw",
        )
        for label, mask in [
            ("stand", ~moving),
            ("60", abs(g) == 0.2),
            ("70", abs(g) == 0.4),
            ("right60", g == -0.2),
            ("left60", g == 0.2),
        ]:
            valid = m["live"] & mask
            fields = [
                "support",
                "error",
                "dx",
                "width",
                "split",
                "yaw",
                "yaw_base",
                "drift",
                "path",
                "hip",
                "ankle",
                "dx_end",
                "split_end",
                "yaw_end",
            ]
            print(
                label,
                mask.sum(),
                *[m[key][mask].sum() for key in ("live", "quiet", "tight", "early")],
                "|",
                *[round(float(np.median(m[key][valid])), 3) for key in fields],
                round(float(np.percentile(m["yaw_end"][valid], 95)), 3),
            )
        np.savez(folder / f"{k}_aligned.npz", **m)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("models", type=int, nargs="+")
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    if not args.cached:
        report(args.folder, args.models)
    summary(args.folder, args.models)
