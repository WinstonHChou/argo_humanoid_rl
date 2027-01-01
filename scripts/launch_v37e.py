"""Step-186 launch and step-231 yaw timing, stratified by unmeasured velocity prior."""

import argparse
from pathlib import Path

import numpy as np
from gate_v37e import MODELS, ROOT
from report_v36a import labels
from report_v36b import outcomes


def compare(run, step):
    seed = 3804 if step == 186 else 3803
    ref = {}
    for prior in ("restarts", "broad"):
        for model in MODELS:
            joined = []
            for label in ("v34g", "adaptive5920"):
                path = ROOT / prior / run / str(seed) / label / model / f"{step}_270.npz"
                with np.load(path) as f:
                    assert f["start"] == step and f["stop"] == 270 and f["seed"] == seed
                    s = f["static"]
                    np.testing.assert_allclose(s, ref.setdefault((prior, label), s), rtol=0, atol=1e-6)
                    joined.append(f["frames"])
            a = np.concatenate(joined, axis=1)
            alive, quiet, yaw = outcomes(a)
            delta = yaw - yaw[0]
            if step == 186:
                _, left, pair, h = labels(np.pad(a[:30, :, :7], ((6, 0), (0, 0), (0, 0))))
                maxyaw = np.abs(delta[:60]).max(0)
                ok = quiet & pair & (maxyaw < 10) & (a[83, :, 4:6].mean(1) > 0.15)
                valid = a[59, :, 6] == 0
                print(
                    prior,
                    model,
                    "n alive quiet first pair quiet_pair_progress_yaw10 first_mm_med valid245 yaw95_valid",
                    len(alive),
                    alive.sum(),
                    quiet.sum(),
                    left.sum(),
                    pair.sum(),
                    ok.sum(),
                    round(float(np.median(h[a[14, :, 6] == 0])), 2),
                    valid.sum(),
                    round(float(np.percentile(maxyaw[valid], 95)), 2),
                )
            else:
                v = a[14, :, 6] == 0
                index = [2, 4, 6, 8, 10, 12, 14]
                d = delta[index][:, v]
                print(
                    prior,
                    model,
                    "valid245",
                    v.sum(),
                    "median dyaw 233:2:245",
                    np.round(np.median(d, 1), 1),
                    "below -10deg",
                    (d < -10).sum(1),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--step", type=int, choices=(186, 231), default=186)
    args = p.parse_args()
    compare(args.run.name, args.step)
