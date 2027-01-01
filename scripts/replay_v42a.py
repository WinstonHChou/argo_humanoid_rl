"""Evaluate simulation-only command-play sensitivity against post-mount right60 and standing control."""

from pathlib import Path

import numpy as np
from identify_v41b import pitch_play
from report_v36a import physical
from review_v41b import END, HOLD, delta
from scipy.spatial.transform import Rotation


def split(q):
    return q[..., 0] - q[..., 5]


def main():
    for mode in ["stand", "right60"]:
        rows = physical("v41b_200_" + mode + "_1")
        q = np.array([r["joint_pos_rad"] for r in rows])[120:]
        target = np.array([r["q_applied_rad"] for r in rows])
        base = np.roll([r["base_quat_wxyz"] for r in rows], -1, axis=1)[120:]
        yaw = np.degrees(np.unwrap(Rotation.from_quat(base).as_euler("ZYX")[:, 0]))
        print(
            mode,
            "encoder L-R pitch change hold/end, torso yaw hold/end",
            np.round(
                [
                    *[np.degrees(delta(split(q), phase)) for phase in (HOLD, END)],
                    *[delta(yaw, phase) for phase in (HOLD, END)],
                ],
                3,
            ),
        )
        for radius in [0.0, 0.3, 0.6, 1.0]:
            p = pitch_play(target, radius)[120:]
            print(
                "radius",
                radius,
                "offline target split hold/end",
                np.round([np.degrees(delta(split(p), phase)) for phase in (HOLD, END)], 3),
            )
    masks = []
    cases = {}
    ref = None
    for name in ["play0", "play0.6", "play1"]:
        with np.load(Path("outputs/v42a/replay") / (name + ".npz")) as a:
            if ref is None:
                ref = a["static"]
            np.testing.assert_array_equal(a["static"], ref)
            cases[name] = a["frames"]
            masks.append(~a["bad"])
            print(name, "survived", masks[-1].sum())
    valid = np.logical_and.reduce(masks)
    print("common survivors", valid.sum())
    for name, x in cases.items():
        joints = x[:, valid, 6:16]
        heading = np.degrees(np.unwrap(x[:, valid, 16], axis=0))
        both = np.ones(valid.sum(), dtype=bool)
        for label, phase in [("hold", HOLD), ("final", END)]:
            angle = delta(heading, phase)
            diff = np.degrees(delta(split(joints), phase))
            err = np.degrees(delta(joints, phase) - delta(q, phase))
            rms = np.sqrt(np.mean(err**2, 1))
            match = (abs(angle - delta(yaw, phase)) < 2) & (abs(diff - np.degrees(delta(split(q), phase))) < 0.5)
            print(
                name,
                label,
                "p05/50/95: split, yaw, joint RMS",
                *[np.percentile(z, [5, 50, 95]).round(3) for z in [diff, angle, rms]],
                "joint matches",
                match.sum(),
            )
            both &= match
        print(name, "matched both phases", both.sum())


if __name__ == "__main__":
    main()
