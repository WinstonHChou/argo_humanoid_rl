"""Shallow policy tree: decide remaining preparation after six corrective observations."""

import json

import numpy as np
import torch
from report_v36e import ROOT, load, measure

OPTIONS = (6, 9, 12, 15, 18, 21)


def features(history):
    # Only observations available before choosing the action at 192.
    return torch.cat([history[6, :, :6], history[4:7, :, :3].mean(0), history[6, :, 3:5] - history[2, :, 3:5]], 1)


def fit(x, values, depth=3):
    total = values.sum(0)
    best = float(total.max())
    choice = None
    if depth and len(x) >= 240:
        for j in range(x.shape[1]):
            for threshold in np.unique(np.percentile(x[:, j], np.arange(5, 100, 5))):
                left = x[:, j] <= threshold
                if min(left.sum(), (~left).sum()) < 120:
                    continue
                val = values[left].sum(0)
                score = val.max() + (total - val).max()
                if score > best + 1e-6:
                    best = score
                    choice = (j, float(threshold), left)
    if choice is None:
        return OPTIONS[total.argmax()]
    j, t, m = choice
    return [j, t, fit(x[m], values[m], depth - 1), fit(x[~m], values[~m], depth - 1)]


def predict(tree, x):
    if isinstance(tree, int):
        return torch.full_like(x[:, 0], tree, dtype=torch.long)
    j, t, left, right = tree
    return torch.where(x[:, j] <= t, predict(left, x), predict(right, x))


def decide(branch, k, x):
    if k == 186:
        branch.extra.fill_(6)
    if k == 192:
        tree = json.loads((ROOT / "tree.json").read_text())
        branch.extra.copy_(predict(tree, features(torch.stack(branch.history))))


if __name__ == "__main__":
    scores = []
    survive = []
    seeds = [3691, 3692]
    for n in OPTIONS:
        a, obs, d, s = load(seeds, "d" + str(n))
        if n == 6:
            x = features(torch.tensor(obs[:7]))
            static = s
        np.testing.assert_array_equal(static, s)
        alive, quiet, first, pair, controlled, peak, travel = measure(a, d)
        scores.append(
            6.0 * alive + quiet + pair + 1.5 * (pair & controlled) - 0.015 * n - 0.4 * np.minimum(peak / 15, 2)
        )
        survive.append(alive)
    tree = fit(x.numpy(), np.stack(scores, 1))
    (ROOT / "tree.json").write_text(json.dumps(tree, indent=2))
    print(tree)
    print("d6..21 hindsight any survival", np.any(survive, 0).mean())
    print("delay counts", np.unique(predict(tree, x), return_counts=True))
    for mode in ["s9", "s15"]:
        a, _, d, s = load(seeds, mode)
        np.testing.assert_array_equal(static, s)
        survive.append(measure(a, d)[0])
        print("with", mode, "hindsight any survival", np.any(survive, 0).mean())
