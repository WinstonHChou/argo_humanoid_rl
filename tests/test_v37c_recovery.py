from pathlib import Path

import numpy as np
import torch

from argo_humanoid_rl.tasks.locomotion.config.argo.v34c_cfg import startup_channels
from argo_humanoid_rl.tasks.locomotion.config.argo.v37c_cfg import RecoveryCfg, previous_clock, reset_obs


def test_schedule_start_and_stop():
    k = torch.tensor([220, 222, 227, 229, 232, 236])
    age, launch, tick = previous_clock(k)
    for i in range(80):
        age += 1
        vx = 0.18 * torch.minimum(age - 60, 390 - age).div(30.0).clamp(0, 1)
        launch = torch.where(vx > 0, launch + 1, -1)
        tick = torch.where(vx > 0, tick + 1, -1)
        torch.testing.assert_close(vx, 0.006 * (270 - k - i).clamp(0, 30).float())
        torch.testing.assert_close(tick, torch.where(k + i < 270, k + i - 186, -1))
        torch.testing.assert_close(launch, torch.where(k + i < 270, k + i - 180, -1))
        if not i:
            assert (startup_channels(launch, torch.zeros_like(k), 6)[:, 2] == 1).all()


def test_offline_only_by_default(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from prepare_v37c import STEPS

    cfg = RecoveryCfg()
    assert not cfg.commands.base_velocity.random_start and cfg.events.push_robot is None
    assert 0 < cfg.recovery_fraction < 0.5 and not set(STEPS).intersection({224, 231})
    assert cfg.observations.policy.hardware.func is reset_obs


def test_evaluation_does_not_count_fall_or_pivot_as_recovery(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from report_v37c import score

    a = np.zeros((136, 4, 13))
    a[:, :, 2:4] = 10
    a[10:14, :, 1] = 0.020
    a[10:14, :, 3] = 0
    a[14:, :, 5] = 0.04
    a[22:, 1, 6] = 1
    a[9:, 2, 7] = -0.6
    a[14:, 3, 5] = 0.01
    row = score(a, 224)
    assert row["right"] == 3 and row["quiet"] == 3 and row["neg20"] == 1 and row["quiet_right20"] == 1
