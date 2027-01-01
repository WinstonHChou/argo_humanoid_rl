"""Paired V3.5B contact compliance sensitivity, not a material comparison."""

import argparse
from pathlib import Path

import numpy as np
from report_v36a import labels
from summary_v36e import qualification


def compare(run, seed):
    root = Path("outputs/v37d/qualification")
    path = Path(run.name) / "nominal" / str(seed)
    print(
        "model contact profile survived first pair h05_mm h50_mm launch_yaw95 force95_N speed_mps bilateral20"
    )
    for model in ("source", "parent"):
        for mode in ("baseline", "soft_proxy"):
            f = (root if mode == "baseline" else root / mode) / path / f"{model}.npz"
            q = qualification(f)
            with np.load(f) as data:
                if mode == "baseline":
                    static = data["static"]
                np.testing.assert_array_equal(static, data["static"])
                assert not data["delay"].any()
                a = data["frames"]
                for i, name in ((3, "long"), (4, "right")):
                    v = a[6:36, i * 320 : (i + 1) * 320, :7].copy()
                    v[:, :, 4:6] -= a[5, i * 320 : (i + 1) * 320, 4:6]
                    if i == 4:
                        v = v[:, :, [1, 0, 3, 2, 5, 4, 6]]
                    _, first, pair, h = labels(np.pad(v, ((6, 0), (0, 0), (0, 0))))
                    w = q[name]
                    assert pair.sum() == round(w["pair"] * 320)
                    print(
                        model,
                        mode,
                        name,
                        round(w["survival"] * 320),
                        first.sum(),
                        pair.sum(),
                        *np.round(np.percentile(h, [5, 50]), 2),
                        *[round(float(w[k]), 3) for k in ("yaw95", "peak_force95", "speed", "bilateral20")],
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--seed", type=int, default=3791)
    args = p.parse_args()
    compare(args.run, args.seed)
