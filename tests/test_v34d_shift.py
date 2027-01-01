"""Stage A must stop before any swing and not reward an impulse."""

from pathlib import Path

import numpy as np
import torch

from argo_humanoid_rl.tasks.locomotion.config.argo.v34d_cfg import ShiftCfg, prepare_velocity, shift_score


def test_cancel_before_swing():
    age = torch.arange(61)
    vx = prepare_velocity(age, 0.2, 30)
    assert torch.where(vx > 0)[0].tolist() == list(range(31, 40))
    torch.testing.assert_close(vx[31:40], torch.arange(1, 10) * 0.2 / 30)
    cfg = ShiftCfg()
    assert cfg.rewards.touchdown is None and cfg.rewards.paired_steps is None and cfg.rewards.transfer is None
    assert cfg.events.push_robot is None


def test_sided_load():
    force = torch.tensor([[2.0, 17.0], [17.0, 2.0], [0.0, 19.0], [2.0, 17.0]])
    for i in (0, 15):
        r = shift_score(
            torch.full((4,), 8),
            torch.full((4,), i),
            force if not i else force.flip(1),
            torch.tensor([0.0, 0.0, 0.0, 0.01]),
        )
        assert r[0] > r[1:].max()


def test_no_spike_or_early_step(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from report_v34d_shift import score

    a = np.zeros((40, 8, 3, 5, 6))
    b = np.zeros((720, 3, 5, 4))
    a[..., :2] = [2.0, 17.0]
    a[7:9, :, :, 1, :2] = [10.0, 9.0]
    a[7, :, :, 2, 2] = 0.005
    a[8, :, :, 3, 4] = 0.01
    b[188, :, 4, 2] = 1
    r, _ = score(a, b, 1)
    assert r["held"] == 4 and r["passed"] == 1
    r, _ = score(a, b, 2)
    assert r["passed"] == 0
