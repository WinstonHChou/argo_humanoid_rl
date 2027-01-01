"""Sensitivity of the delay estimate, not a measured false positive rate."""

import numpy as np
import torch
from fit_v36d import features
from report_v36a import labels, physical

from argo_humanoid_rl.tasks.locomotion.config.argo.v36d_cfg import Timing


def delay(x):
    t = Timing(torch.zeros(x.shape[1]))
    z = torch.zeros_like(t.delay)
    for age in range(7):
        t.update(z + age, z, torch.tensor(x[age + 20, :, :3], dtype=torch.float32))
    return t.delay.numpy()


def main():
    rows = physical("walk_v34g_018_pla")
    x = np.array([r["obs"] for r in rows[160:217]])[:, None, :]
    samples = np.array([s for row in rows for s in row["imu_gyro_samples"]])
    t = samples[:, 0] * 1e-9
    end = np.array([r["imu_ts_ns"] * 1e-9 + r["imu_age_ms"] * 0.001 for r in rows[160:217]])
    i = np.searchsorted(t, end[:, None] - np.linspace(0, 0.020, 101), side="right") - 1
    y = x.repeat(101, axis=1)
    y[:, :, :3] = samples[i, 2:]
    print("physical delay", delay(x), "0-20ms sensitivity counts 0..9", np.bincount(delay(y), minlength=10))
    timer = Timing(torch.zeros(1))
    center = timer.center.numpy()
    precision = timer.precision.numpy()

    def compute(f):
        d = f - center
        return np.rint(2 * (np.sqrt(((d @ precision) * d).sum(-1)) - 4)).clip(0, 9)

    rest = np.array([r["obs"] for r in physical("stand_v34g_pla")[20:]])
    residual = features(np.stack([rest[j : j + 27] for j in range(len(rest) - 26)], 1))
    for profile, seeds in [("nominal", [3631, 3632]), ("combined", [3641, 3642])]:
        groups = []
        for seed in seeds:
            with np.load(f"outputs/v36a/{profile}_{seed}.npz") as z:
                obs = z["obs"]
                eligible, left, _, _ = labels(z["labels"])
                f = features(obs)
                np.testing.assert_array_equal(compute(f), delay(obs))
                groups.append(f[left & eligible])
        f = np.vstack(groups)
        d = compute(f)
        noisy = compute(f[:, None, :] + residual[None, :, :])
        print(
            profile,
            len(d),
            "delayed",
            sum(d > 0),
            "added standing movement fraction delayed",
            np.mean(noisy > 0),
            "mean frames",
            noisy.mean(),
            "max delay fraction",
            np.mean(noisy == 9),
        )


if __name__ == "__main__":
    main()
