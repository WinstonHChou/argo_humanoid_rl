"""Offline parity against the parent repo, without connecting to hardware."""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from argo_humanoid_rl.tasks.locomotion.mdp.ankle import project_ankles_


def test_projection():
    import warp as wp

    wp.init()
    parent = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(parent / "src"))
    from argo_humanoid.ankle_kinematics import AnkleKinematics
    from argo_humanoid.rl.interface import ArgoRobotInterface

    config = json.loads((parent / "configs/robot.json").read_text())
    joints = next(v["joints"] for v in config.values() if isinstance(v, dict) and "joints" in v)
    ref = SimpleNamespace(
        _ankle_kin=AnkleKinematics(),
        _bus_joints=[SimpleNamespace(**j) for j in joints],
        _bus_index_by_id={j["servo_id"]: i for i, j in enumerate(joints)},
        _servo_limits_deg={j["servo_id"]: (j["min_deg"], j["max_deg"]) for j in joints},
        _usd_limits_rad={
            f"{side}_ankle_{axis}": tuple(map(math.radians, lim))
            for side in ("left", "right")
            for axis, lim in [("pitch", (-25, 35)), ("roll", (-20, 20))]
        },
    )
    q = torch.rand((4096, 10), generator=torch.Generator().manual_seed(42)) * 1.6 - 0.8
    q[0] = 0
    expected = q.clone()
    for i, row in enumerate(q.tolist()):
        for side, k in [("left", 3), ("right", 8)]:
            expected[i, k : k + 2] = torch.tensor(
                ArgoRobotInterface._project_ankle_target(ref, side, *row[k : k + 2], clamp=True)[2:4]
            )
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        actual = q.clone().to(device)
        project_ankles_(actual)
        print(device, "max error rad", (actual.cpu() - expected).abs().max().item())
        torch.testing.assert_close(actual.cpu(), expected, atol=4.0e-5, rtol=0)


if __name__ == "__main__":
    test_projection()
