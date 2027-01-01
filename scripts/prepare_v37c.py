"""Build selected training starts only. No raw observations from either reserved decision."""

from pathlib import Path

import numpy as np
from diagnose_v2_gait import sole_vertices
from restart_v37b import recorded
from scipy.spatial.transform import Rotation as R

STEPS = (220, 221, 222, 226, 227, 228, 229, 232, 235, 236)


def build():
    rows = []
    for label in ("v34g", "adaptive5920"):
        raw = recorded(label)
        yaw = R.from_quat(np.roll(raw["base_quat_wxyz"][179], -1)).as_euler("xyz")[2]
        for k in STEPS:
            if not raw["joint_fresh"][k].all():
                continue
            rot = R.from_euler("z", -yaw) * R.from_quat(np.roll(raw["base_quat_wxyz"][k], -1))
            rows.append(
                dict(
                    step=k,
                    log=label,
                    rotation=rot.as_quat(),
                    obs=raw["obs"][k],
                    pos=raw["joint_pos_rad"][k],
                    queue=raw["q_applied_rad"][k - 3 : k][::-1],
                )
            )
    out = Path("outputs/v37c")
    out.mkdir(exist_ok=True, parents=True)
    np.savez(out / "starts.npz", hull=sole_vertices(), **{key: np.array([r[key] for r in rows]) for key in rows[0]})
    print([(r["log"], r["step"]) for r in rows])


if __name__ == "__main__":
    build()
