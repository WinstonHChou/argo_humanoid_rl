"""V4.1D screen, explicitly aligned to the hold even when settling time varies."""

import argparse
from pathlib import Path

import numpy as np
from report_v41c import collect


def report(folder, models):
    reference = None
    for k in models:
        g, pre, mu, static, m = collect(folder, str(k), hold_start=60)
        with np.load(folder / f"{k}.npz") as data:
            x = data["frames"]
            flip = data["flip"]
        checks = np.column_stack((g, mu, static, flip))
        if reference is None:
            reference = checks
        np.testing.assert_array_equal(checks, reference)
        assert (flip[g > 0]).all() and not flip[g < 0].any() and not pre.any()
        np.testing.assert_allclose(x[60:150, :, 0], np.broadcast_to(g, (90, len(g))), atol=1e-6)
        assert not x[210:, :, 0].any()
        m["support"] = np.where(g < 0, 100 - m["left"], m["left"])
        m["early"] = x[0, :, 14] > 0
        m["loading"] = x[149, :, 14] > 0
        m["tilt"] = np.degrees(np.arccos((-x[:, :, 9]).clip(-1, 1))).max(0)
        m["limit_any"] = x[:, :, 13].any(0)
        np.savez(folder / f"{k}_metrics.npz", **m, goal=g, mu=mu, flip=flip)
        print(
            "model",
            k,
            "n live return good tight initial_fail byHold_fail anyLimit | support% err_pp drift_mm "
            "yaw_deg yaw95 path_mm speed_mm_s edge% hip_Nm ankle_Nm residual_mm tilt95",
        )
        for label, mask in [
            ("all", g != 0),
            ("standR", (g == 0) & ~flip),
            ("standL", (g == 0) & flip),
            ("60", abs(g) == 0.2),
            ("70", abs(g) == 0.4),
            *[(str(s), g == s) for s in np.unique(g) if s != 0],
        ]:
            valid = m["live"] & mask
            print(
                label,
                mask.sum(),
                *[m[key][mask].sum() for key in ["live", "quiet", "good", "tight", "early", "loading", "limit_any"]],
                "|",
                *[
                    round(float(np.percentile(m[key][valid], pct)), 2)
                    for key, pct in [
                        ("support", 50),
                        ("error", 50),
                        ("drift", 50),
                        ("yaw", 50),
                        ("yaw", 95),
                        ("path", 50),
                        ("speed", 50),
                        ("edge", 50),
                        ("hip", 50),
                        ("ankle", 50),
                        ("residual", 50),
                        ("tilt", 95),
                    ]
                ],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("models", type=int, nargs="+")
    args = parser.parse_args()
    report(args.folder, args.models)
