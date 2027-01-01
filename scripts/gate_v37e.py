"""Fail-closed screen; passing is necessary but never authorizes a powered test."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from summary_v36e import qualification

ROOT = Path("outputs/v37e")
CASES = {
    "nominal": ("", "nominal", 3801),
    "combined": ("", "combined", 3802),
    "mid": ("mid_proxy", "nominal", 3801),
    "soft": ("soft_proxy", "nominal", 3801),
}
MODELS = ["parent", "6120", "6160", "6199"]


def blockers(scores, restarts):
    flags = []
    for case in CASES:
        if case not in scores:
            flags.append(f"{case}: missing")
            continue
        q = scores[case]
        for name in ("stand", "cancel", "short", "long", "right"):
            row = q[name]
            prefix = f"{case} {name}"
            if row["survival"] < (0.995 if name == "stand" else 0.99):
                flags.append(prefix + " survival")
            if row["quiet"] < 0.99:
                flags.append(prefix + " settling")
            if name in ("short", "long", "right"):
                if row["pair"] < 0.95:
                    flags.append(prefix + " pair")
                if row["yaw95"] >= 10:
                    flags.append(prefix + " launch yaw")
                if row["limiting"] >= 0.01:
                    flags.append(prefix + " limiting")
            if name in ("long", "right"):
                if row["power"] > 1.85:
                    flags.append(prefix + " power")
                if not 0.15 <= row["speed"] <= 0.17:
                    flags.append(prefix + " speed")
                if case == "nominal" and min(row["clearance_mm"]) < 20:
                    flags.append(prefix + " clearance")
    for prior in ("restarts", "broad"):
        for step in (224, 231):
            key = f"{prior}-{step}"
            if key not in restarts:
                flags.append(key + " missing")
                continue
            x = restarts[key]
            if int(x["alive"]) < 0.95 * int(x["n"]):
                flags.append(key + " survival")
            if float(x["yaw95"]) >= 10:
                flags.append(key + " yaw")
    return flags


def gate(run):
    refs = {}
    results = {}
    folder = ROOT / run
    with (folder / "local_3803_restarts_broad.csv").open() as f:
        rows = list(csv.DictReader(f))
    for model in MODELS:
        scores = {}
        for case, (proxy, kind, seed) in CASES.items():
            path = ROOT / "qualification" / proxy / run / kind / str(seed) / f"{model}.npz"
            with np.load(path) as f:
                static = f["static"]
                np.testing.assert_array_equal(static, refs.setdefault(seed, static))
                assert not f["delay"].any()
            q = qualification(path)
            scores[case] = q
            w = q["long"]
            print(
                model,
                case,
                "survival",
                *[round(x["survival"] * 320) for x in q.values()],
                "pairs",
                *[round(q[n]["pair"] * 320) for n in ("short", "long", "right")],
                "yaw95 speed power force95",
                *[round(float(w[k]), 3) for k in ("yaw95", "speed", "power", "peak_force95")],
                "clearance",
                np.round(w["clearance_mm"], 2),
            )
        local = {
            row["prior"] + "-" + row["step"]: row for row in rows if row["model"] == model and row["seed"] == "all"
        }
        fail = blockers(scores, local)
        print(model, "HOLD" if fail else "NEEDS EXTENDED REVIEW", len(fail), fail)
        results[model] = dict(scores=scores, local=local, blockers=fail)
    (folder / "gate.json").write_text(json.dumps(results, indent=2, allow_nan=False, default=float))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    args = p.parse_args()
    gate(args.run.name)
