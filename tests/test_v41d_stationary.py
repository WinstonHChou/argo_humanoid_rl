import runpy
from pathlib import Path

import numpy as np
import torch

from argo_humanoid_rl.tasks.locomotion.config.argo.v41d_cfg import (
    StationaryCfg,
    StationaryRunnerCfg,
    scrub_cost,
    yaw_delta,
)


def test_heading_wrap_and_loaded_cost():
    q = torch.deg2rad(torch.tensor([[179.0, -179.0]]))
    torch.testing.assert_close(torch.rad2deg(yaw_delta(-q, q)), torch.tensor([[2.0, -2.0]]), atol=0.0001, rtol=0)
    z = torch.zeros(1, 2)
    load = torch.tensor([[10.0, 0.0]])
    assert scrub_cost(load, z, z, z, z) == 0
    for i in range(4):
        args = [z.clone() for _ in range(4)]
        args[i][0, 1] = 0.1
        assert scrub_cost(load, *args) == 0
        args[i][0, 0] = 0.1
        assert scrub_cost(load, *args) > 0


def test_canonical_support_only():
    cfg = StationaryCfg()
    runner = StationaryRunnerCfg()
    assert cfg.commands.base_velocity.ranges.lin_vel_y == (-0.4, 0.0)
    assert runner.algorithm.symmetry_cfg is None
    assert cfg.rewards.scrub.weight < 0 and cfg.rewards.track_lin_vel_xy_exp.func.__name__ == "planted"
    assert cfg.decimation == 8 and cfg.actions.joint_pos.scale == 0.25


def test_long_neutral_does_not_replace_transfer_window():
    metrics = runpy.run_path(str(Path(__file__).parents[1] / "scripts/report_v41.py"))["metrics"]
    x = np.zeros((360, 2, 15))
    x[:, :, 9] = -1
    x[:, :, 1:3] = 10
    x[60:150, 0, 1:3] = (14, 6)
    x[60:150, 1, 1:3] = (6, 14)
    goal = np.array([0.4, -0.4])
    m = metrics(x, goal, hold_start=60)
    np.testing.assert_allclose(m["left"], [70, 30])
    assert m["good"].all()
    assert not metrics(x, goal)["good"].any()
