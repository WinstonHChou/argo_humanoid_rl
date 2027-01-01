"""Deployment contract and first swing gates for explicit launch."""

import math
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch

from argo_humanoid_rl.tasks.locomotion.config.argo.v34c_cfg import (
    LaunchCfg,
    LaunchRunnerCfg,
    landing_credit,
    mirror,
    startup_channels,
)


def test_independent_start_stop_sequence():
    # Stand, short interrupted ramp, restart, two swings, steady walking, stop.
    commands = [0.0] * 10 + [0.01] * 5 + [0.0] * 3 + [0.1] * 75 + [0.0]
    expected = []
    age = -1
    ages = []
    for vx in commands:
        age = age + 1 if vx > 0 else -1
        ages.append(age)
        if not vx:
            expected.append([0.0, 0.0, 0.0, 0.0])
            continue
        if age < 9:
            expected.append([0.0, 0.0, (age + 1) / 39, 1.0])
            continue
        theta = (age - 9) * math.tau / 30
        expected.append([math.sin(theta), math.cos(theta), min(1.0, (age + 1) / 39), 0.0])
    t = torch.tensor(ages)
    channels = startup_channels(t, torch.zeros_like(t))
    torch.testing.assert_close(channels, torch.tensor(expected), atol=8e-7, rtol=0)
    for width in (43, 46):
        obs = torch.randn(len(t), width)
        obs[:, -4:] = channels
        torch.testing.assert_close(mirror(mirror(obs)), obs)
        torch.testing.assert_close(mirror(obs)[:, -4:], startup_channels(t, torch.full_like(t, 15)), atol=8e-7, rtol=0)


def test_landing_pair_once_and_no_shuffle():
    h = torch.zeros((3, 2))
    cmd = NS(
        tick=torch.zeros(3, dtype=torch.long),
        phase_offset=torch.zeros(3, dtype=torch.long),
        prev_clear=h.clone(),
        raised=h.bool(),
        landed=h.bool(),
    )
    for i in range(2):
        cmd.tick.fill_(i * 15 + 5)
        force = h + 19.0
        force[:, i] = 0
        advance = h + 0.04
        advance[1] = 0.002
        landing_credit(cmd, force, h + 0.018, advance)
        clearance = h + 0.018
        clearance[2] = 0
        landing_credit(cmd, force, clearance, advance)
        score = landing_credit(cmd, h + 10.0, h, advance)
        torch.testing.assert_close(score, torch.tensor([20.0 + 15 * i, 0.0, 0.0]))
        assert not landing_credit(cmd, h + 10.0, h, advance).any()


def test_replay_metric_excludes_late_steps(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from report_v34c_launch import landing

    h = np.zeros((30, 2))
    f = h.copy()
    dx = h.copy()
    h[10:12] = 16
    f[12, 0] = 3
    f[16, 1] = 5
    dx[12:] = 0.04
    assert landing(h[:15], f[:15], dx[:15]).tolist() == [True, False]
    assert not landing(h[15:], f[15:], dx[15:]).any()


def test_launch_cfg():
    cfg = LaunchCfg()
    runner = LaunchRunnerCfg()
    assert cfg.decimation == 8 and not cfg.commands.base_velocity.random_start
    assert cfg.events.push_robot is None and runner.max_iterations == 600
    assert runner.algorithm.symmetry_cfg.use_mirror_loss
