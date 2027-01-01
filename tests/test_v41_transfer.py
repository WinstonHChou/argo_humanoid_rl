import runpy
from pathlib import Path

import numpy as np
import torch

from argo_humanoid_rl.tasks.locomotion.config.argo.v41_cfg import SupportCommand, TransferCfg, profile, track_load


def test_smooth_stationary_probe():
    age = torch.arange(300)
    for ramp in (36, 66):
        for hold in (30, 90):
            x = profile(age, 0.8, ramp, hold)
            assert (x[:31] == 0).all() and (x[30 + 2 * ramp + hold :] == 0).all()
            assert (x[30 + ramp : 31 + ramp + hold] == 0.8).all()
            torch.testing.assert_close(x, -profile(age, -0.8, ramp, hold))
            assert (x.diff().abs() < 0.034).all()


def test_signed_load_and_no_flight_shortcut():
    s = torch.arange(-5, 6) / 5
    f = 10 * torch.stack((1 + s, 1 - s), 1)
    optimum = track_load(f, s)
    torch.testing.assert_close(optimum, torch.full_like(s, 11.0))
    torch.testing.assert_close(optimum, track_load(f.flip(1), -s))
    assert (track_load(0 * f, s) < optimum).all()
    assert (track_load(f.flip(1), s)[s != 0] < optimum[s != 0]).all()


def test_no_walking_rewards_or_clock_command():
    cfg = TransferCfg()
    assert cfg.commands.base_velocity.class_type is SupportCommand
    assert cfg.commands.base_velocity.ranges.lin_vel_y == (-1.0, 1.0)
    assert cfg.rewards.side_steps is cfg.rewards.balance is cfg.rewards.support is None
    assert cfg.decimation == 8 and cfg.actions.joint_pos.scale == 0.25


def test_load_without_clearance_is_not_single_leg_balance():
    metrics = runpy.run_path(str(Path(__file__).parents[1] / "scripts/report_v41.py"))["metrics"]
    x = np.zeros((240, 5, 15))
    x[:, :, 9] = -1
    x[:, :, 1:3] = 10
    x[60:150, :, 1:3] = (20, 0)
    x[60:150, 1:, 4] = 0.02
    x[60:150, 2, 1:3] = 0
    x[-1, 3, 14] = 1
    x[-30:, 4, 1:3] = (19, 1)
    result = metrics(x, np.ones(5))
    assert result["good"].tolist() == [True, True, False, False, False]
    assert result["air"].tolist() == [False, True, False, False, True]
