"""V3.5C paired identification, on the V3.5B diagnostic tolerances."""

import csv
from pathlib import Path

import numpy as np
from identify_v35c import CASES, ISOLATED, ROOT
from report_v35b import load_log, metrics


def report(isolated=False):
    modes = ("fixed", *ISOLATED) if isolated else [k for k in CASES if k not in ISOLATED]
    p = load_log(Path("../../logs/walk_v34g_018_pla.jsonl"))
    cases = {k: [] for k in modes}
    masks = {k: [] for k in modes}
    for seed in (151, 284):
        ref = None
        for name in modes:
            with np.load(ROOT / str(seed) / f"{name}.npz") as d:
                assert d["seed"] == seed and d["first"] == 160
                params = np.c_[d["static"][:, :21], d["mu"]]
                if ref is None:
                    ref = params
                np.testing.assert_array_equal(params, ref)
                a = d["frames"]
                cases[name].append(metrics(a, d["samples"], p))
                masks[name].append(a[40, :, 17] == 0)
    common = np.logical_and.reduce([np.concatenate(v) for v in masks.values()])
    assert common.any()
    with (ROOT / ("isolated.csv" if isolated else "comparison.csv")).open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "case",
                "cohort",
                "n",
                "rmse",
                "roll192",
                "deltaRoll",
                "yaw192",
                "yaw200",
                "gap192",
                "maxRelative",
                "unloaded",
                "pass",
            ]
        )
        for k, values in cases.items():
            for title, sel in [("valid", np.concatenate(masks[k])), ("common", common)]:
                x = np.vstack(values)[sel]
                row = [
                    k,
                    title,
                    len(x),
                    *np.median(x[:, :7], 0).round(3).tolist(),
                    *x[:, 7:].sum(0).astype(int).tolist(),
                ]
                print(*row)
                writer.writerow(row)


if __name__ == "__main__":
    report()
    report(isolated=True)
