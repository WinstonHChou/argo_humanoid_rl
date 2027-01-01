"""Read completed V3.7B replay and qualification files; never pool velocity priors."""

import argparse
import json
from pathlib import Path

import numpy as np
from report_v36b import outcomes
from summary_v36e import qualification

ROOT = Path("outputs/v37b")


def local(path, start):
    with np.load(path) as z:
        a = z["frames"]
        s = z["static"]
        assert z["start"] == start
    alive, quiet, yaw = outcomes(a)
    delta = yaw - yaw[0]
    end = 245 - start
    valid = a[end, :, 6] == 0
    return dict(
        n=len(alive),
        alive=alive.sum(),
        quiet=quiet.sum(),
        valid245=valid.sum(),
        neg20=((delta[end] < -20) & valid).sum(),
        yaw245=np.median(delta[end, valid]),
        p95=np.percentile(abs(delta[: end + 1, valid]).max(0), 95),
        vx=np.median(s[:, -4]),
        vy=np.median(s[:, -3]),
        first_burst=int(((delta[6] < -10) & (a[6, :, 6] == 0)).sum()) if start == 224 else None,
    )


def main(run, names):
    out = {}
    for name in names:
        q = qualification(ROOT / "qualification" / run / "nominal" / "3751" / f"{name}.npz")
        out[name] = {"nominal": q}
        print(
            name,
            "survive",
            *[round(x["survival"] * 320) for x in q.values()],
            "pairs",
            *[round(x["pair"] * 320) for x in q.values() if "pair" in x],
            "long",
            *[round(float(q["long"][k]), 3) for k in ["speed", "yaw95", "power", "peak_force95", "bilateral20"]],
            np.round(q["long"]["clearance_mm"], 2),
        )
        for prior in ("restarts", "broad"):
            rows = {}
            for start in (224, 231):
                entries = []
                for label in ("v34g", "adaptive5920"):
                    item = local(ROOT / prior / run / "3761" / label / name / f"{start}_270.npz", start)
                    rows[f"{label}_{start}"] = item
                    entries.append(item)
                print(
                    name,
                    prior,
                    start,
                    "alive, negative spin, first burst",
                    *[sum(r[key] or 0 for r in entries) for key in ("alive", "neg20", "first_burst")],
                    "medians",
                    *[round(float(r["yaw245"]), 2) for r in entries],
                )
            out[name][prior] = rows
    (ROOT / run / "review.json").write_text(json.dumps(out, default=float, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--models", nargs="+", default=["source", "6000", "6040", "6079"])
    args = p.parse_args()
    main(args.run.name, args.models)
