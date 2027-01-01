"""Fit a one-class preparation model to successful G launches only."""

import json
from pathlib import Path

import numpy as np
from report_v36a import labels


def features(x):
    return np.column_stack([x[22:24, :, 0].mean(0), x[25:27, :, 0].mean(0), x[23:27, :, 2].mean(0)])


if __name__ == "__main__":
    root = Path("outputs/v36c")
    z = np.load(root / "normal_3651.npz")
    a = features(z["obs"])[labels(z["labels"])[2]]
    center = a.mean(0)
    inv = np.linalg.inv(np.cov(a.T))
    print(center.tolist(), inv.tolist())

    def score(x):
        d = features(x) - center
        return np.sqrt(((d @ inv) * d).sum(1))

    print("train", np.percentile(score(z["obs"]), [95, 99, 99.5, 99.9]))
    for m in ["normal", "partial", "switch", "short", "reverse", "whole"]:
        z = np.load(root / f"{m}_3652.npz")
        v = score(z["obs"])
        print(m, np.percentile(v, [1, 50, 95, 99, 99.5]), sum(v > 4))
    h = np.array(
        [
            r["obs"]
            for line in Path("../../logs/walk_v34g_018_pla.jsonl").read_text().splitlines()
            if (r := json.loads(line)).get("record_type") == "step"
        ]
    )[160:217, None, :]
    print("physical", features(h), score(h))
