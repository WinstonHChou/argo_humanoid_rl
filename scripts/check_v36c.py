"""How far does the continuous challenge match hardware beyond the selection criteria?"""

import numpy as np
from audit_v35c import usd
from launch_v36c import ROOT
from report_v35d import momentum
from report_v36a import physical
from scipy.spatial.transform import Rotation


def inspect():
    hw = np.array([row["obs"] for row in physical("walk_v34g_018_pla")[160:217]])
    for mode in ["normal", "switch", "partial"]:
        samples = []
        for seed in [3651, 3652]:
            with np.load(ROOT / f"{mode}_{seed}.npz") as z:
                a, b, c = z["obs"], z["labels"], z["kin"]
            r = np.arctan2(-a[:, :, 4], -a[:, :, 5])
            p = np.arcsin(a[:, :, 3].clip(-1, 1))
            y = c[:, :, 0]
            valid = b[20, :, 6] == 0
            low = b[6:20, :, 0].max(0) < 0.008
            match = (
                low
                & (abs(np.rad2deg(y[20]) - 25.71) < 8)
                & (abs(np.rad2deg(r[32]) + 2.19) < 3)
                & (abs(np.rad2deg(y[12]) - 12.03) < 5)
            )

            bodies = usd()

            def h(k, r=r, p=p, y=y, a=a, bodies=bodies):
                rot = Rotation.from_euler("xyz", np.stack((r[k], p[k], y[k - 20]), 1)).as_matrix()
                q = a[k, :, 9:19] + np.array([-0.2, 0, 0.4, -0.2, 0] * 2)
                return momentum(bodies, q, a[k, :, 19:29], rot, a[k, :, :3])[:, :3]

            delta = np.mean([h(31 + j) - h(26 + j) for j in (-1, 0, 1)], axis=0) * 1000
            e = np.rad2deg(a[:, :, 9:19] - hw[:, None, 9:19])
            e -= e[10:20].mean(0)
            rmse = np.sqrt((e[21:41] ** 2).mean((0, 2)))
            samples.append(
                np.column_stack((match, c[6, :, 2], rmse, delta[:, 0], delta[:, 2], np.rad2deg(y[20])))[valid]
            )
        x = np.vstack(samples)
        for name, d in [("all", x), ("similar", x[x[:, 0] > 0])]:
            if len(d):
                print(
                    mode,
                    name,
                    len(d),
                    "median vy186 / qRMSE / roll,yaw impulse approx / heading",
                    np.median(d[:, 1:], 0).round(3),
                    "opposite signs",
                    sum((d[:, 3] < 0) & (d[:, 4] > 0)),
                    "q<1.5",
                    sum(d[:, 2] < 1.5),
                )


if __name__ == "__main__":
    inspect()
