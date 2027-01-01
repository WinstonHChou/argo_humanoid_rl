from pathlib import Path

import numpy as np
import torch

from argo_humanoid_rl.tasks.locomotion.config.argo.v36d_cfg import AdaptiveCfg, AdaptiveCommand, Timing


def test_timer_nominal_mirror_and_reset():
    cfg = AdaptiveCfg()
    assert cfg.commands.base_velocity.class_type is AdaptiveCommand
    assert cfg.events.push_robot is None and not cfg.commands.base_velocity.random_start
    timer = Timing(torch.zeros(4))
    side = torch.tensor([0, 15, 0, 15])
    sgn = torch.tensor([1.0, -1.0, 1.0, -1.0])
    for age in range(48):
        gyro = torch.zeros(4, 3)
        gyro[:, 0] = sgn * (-0.11 if age <= 3 else 0.10)
        gyro[2:, 2] = sgn[2:] * 0.2
        t = timer.update(torch.full_like(side, age), side, gyro)
        held = age if age < 6 else max(5, age - 9)
        assert t.tolist() == [age, age, held, held]
    timer.update(torch.full_like(side, -1), side, gyro)
    assert not timer.delay.any() and not timer.features.any()


def test_timing_only_uses_past():
    timer = Timing(torch.zeros(1))
    z = torch.zeros(1, dtype=torch.long)
    for age in range(50):
        timer.update(z + age, z, torch.full((1, 3), 0.0 if age <= 6 else 100.0))
        if age == 6:
            delay = timer.delay.clone()
        if age > 6:
            torch.testing.assert_close(delay, timer.delay)


def test_delayed_scoring(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from report_v36d import metrics

    a = np.zeros((180, 2, 13))
    a[:, :, 2:4] = 10
    for foot, start in enumerate((23, 38)):
        a[start : start + 4, :, foot] = 0.02
        a[start : start + 4, :, foot + 2] = 0
        a[start + 4 :, :, 4 + foot] = 0.18
    row = metrics(a, np.array([9, 0]), 0)
    assert row["absolute_pair"] == 0 and row["pair"] == 1 and row["controlled_pair"] == 1
    a[:, :, 4:6] = 0.2
    assert not metrics(a, np.array([9, 0]), 0)["pair"]
