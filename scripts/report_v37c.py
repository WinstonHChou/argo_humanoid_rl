"""Compare fixed-clock restart behavior by velocity prior, step and trace. No automatic promotion."""

import argparse
import csv
from pathlib import Path

import numpy as np
from report_v34c_launch import landing
from report_v36b import outcomes
from summary_v36e import qualification

ROOT = Path("outputs/v37c")


def score(a, start):
    alive, quiet, yaw = outcomes(a)
    dy = yaw - yaw[0]
    end = 245 - start
    valid = a[end, :, 6] == 0
    interval = a[231 - start : 246 - start]
    force = interval[:, :, 2:4]
    height = np.where((force[:, :, 1] < 1) & (force[:, :, 0] > 5), interval[:, :, 1] * 1000, 0)
    # Displacement referenced to position just before scheduled R swing, never before the restart.
    advance = interval[:, :, 5] - (a[230 - start, :, 5] if start < 231 else 0.0)
    right = landing(height, force[:, :, 1], advance) & valid
    peak = abs(dy[: end + 1]).max(0)
    return dict(
        n=len(alive),
        alive=alive.sum(),
        quiet=quiet.sum(),
        valid=valid.sum(),
        neg20=(valid & (dy[end] < -20)).sum(),
        pos20=(valid & (dy[end] > 20)).sum(),
        early10=(valid & (dy[6] < -10)).sum() if start == 224 else None,
        right=right.sum(),
        quiet_right20=(quiet & right & (peak < 20)).sum(),
        yaw95=np.percentile(peak[valid], 95),
        yaw50=np.median(peak[valid]),
        target95=np.percentile(np.rad2deg(a[: end + 1, valid, 11].max(0)), 95),
        travel=np.median(a[269 - start, alive, 4:6].mean(1)),
    )


def report(run, names, priors, seeds):
    rows = []
    refs = {}
    for prior in priors:
        for step in (224, 231):
            for name in names:
                frames = []
                for seed in seeds:
                    for trace in ("v34g", "adaptive5920"):
                        path = ROOT / prior / run / str(seed) / trace / name / f"{step}_270.npz"
                        with np.load(path) as z:
                            assert z["seed"] == seed and z["start"] == step and z["stop"] == 270
                            a = z["frames"]
                            s = z["static"]
                            key = (prior, step, seed, trace)
                            if name == names[0]:
                                refs[key] = s
                            np.testing.assert_array_equal(s[:, :-4], refs[key][:, :-4])
                            np.testing.assert_array_equal(s[:, -1], refs[key][:, -1])
                            np.testing.assert_allclose(s[:, -4:-1], refs[key][:, -4:-1], rtol=0, atol=1e-6)
                            rows.append(
                                dict(prior=prior, step=step, model=name, seed=seed, trace=trace, **score(a, step))
                            )
                            frames.append(a)
                row = dict(
                    prior=prior,
                    step=step,
                    model=name,
                    seed="all",
                    trace="both",
                    **score(np.concatenate(frames, 1), step),
                )
                rows.append(row)
                if len(rows) == 2 * len(seeds) + 1:
                    print(*row.keys())
                print(*(round(float(x), 3) if isinstance(x, np.floating) else x for x in row.values()))
    out = ROOT / run
    out.mkdir(exist_ok=True)
    with (out / ("local_" + "_".join(map(str, seeds)) + "_" + "_".join(priors) + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    settings = {}
    for path in sorted((ROOT / "qualification" / run).glob("*/*/*.npz")):
        with np.load(path) as z:
            static = z["static"]
            np.testing.assert_array_equal(static, settings.setdefault(path.parent, static))
            assert not z["delay"].any()
        q = qualification(path)
        w = q["long"]
        print(
            path.parent.parent.name,
            path.parent.name,
            path.stem,
            "alive",
            *[round(v["survival"] * 320) for v in q.values()],
            "pairs",
            *[round(v["pair"] * 320) for v in q.values() if "pair" in v],
            "long first",
            round(w["first"] * 320),
            "speed yaw95 power impact95 bilateral20",
            *[round(float(w[k]), 3) for k in ["speed", "yaw95", "power", "peak_force95", "bilateral20"]],
            np.round(w["clearance_mm"], 2),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--models", nargs="+", default=["source", "parent", "6080", "6160", "6239"])
    p.add_argument("--seeds", nargs="+", type=int, default=[3772])
    p.add_argument("--priors", nargs="+", default=["restarts", "broad"])
    p.add_argument("--screen-seed", type=int)
    p.add_argument("--output", type=Path, default=ROOT)
    args = p.parse_args()
    ROOT = args.output
    if args.screen_seed is not None:
        from report_v37b import report as screen

        screen(ROOT / "screen" / args.run.name, args.models, [args.screen_seed], ["base", "tail"], 4096)
    else:
        report(args.run.name, args.models, args.priors, args.seeds)
