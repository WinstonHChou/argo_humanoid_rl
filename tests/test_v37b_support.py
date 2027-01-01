from pathlib import Path

import numpy as np
import torch

from argo_humanoid_rl.tasks.locomotion.config.argo.v34e_compact_cfg import CompactLaunch
from argo_humanoid_rl.tasks.locomotion.config.argo.v37b_cfg import (
    SupportAction,
    SupportCfg,
    support_cost,
    transfer_deficit,
)


def test_contract():
    cfg = SupportCfg()
    assert cfg.commands.base_velocity.class_type is CompactLaunch and CompactLaunch.prep_ticks == 6
    assert cfg.actions.joint_pos.class_type is SupportAction
    assert cfg.events.push_robot is None and cfg.rewards.support.weight < 0
    assert cfg.rewards.mid_swing.weight == -9 and cfg.rewards.impact.weight == -5


def test_contact_weight_and_rollover():
    zero = torch.zeros(5, 2)
    force = zero.clone()
    force[:, 0] = 19
    force[0] = 0
    xy = torch.zeros(5, 2, 2)
    xy[:, 0, 0] = 0.066
    xy[[0, 2, 3, 4], 0, 1] = -0.026
    slip = zero.clone()
    slip[[0, 3, 4], 0] = 0.10
    omega = zero.clone()
    omega[[0, 4], 0] = -2
    risk = support_cost(force, xy, slip, omega, zero, zero, zero, zero)
    assert risk[0] == risk[1] == 0 and 0 < risk[2] < risk[3] < risk[4]
    xy[:, :, 1] *= -1
    torch.testing.assert_close(
        support_cost(force.flip(1), xy.flip(1), slip.flip(1), -omega.flip(1), zero, zero, zero, zero), risk
    )


def test_velocity_uses_incoming_stance():
    t = torch.tensor([-1, 0, 4, 5, 15, 16, 30])
    vy = torch.tensor([0.0, -0.1, 0.1, 0.1, 0.1, -0.1, -0.1])
    offset = torch.zeros_like(t)
    risk = transfer_deficit(t, offset, vy)
    assert (risk > 0).tolist() == [False, False, True, False, False, True, False]
    torch.testing.assert_close(risk, transfer_deficit(t, offset + 15, -vy))


def test_spin_denominator_and_step_skips(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from report_v37b import summary

    g = dict(
        valid=np.array([True, True, False]),
        alive=np.array([True, False, False]),
        dy=np.array([-30.0, 5.0, -90.0]),
        early=np.zeros(3),
        all_lifts=np.zeros(3, dtype=bool),
        knee=np.ones(3),
    )
    r = summary(g)
    assert r["neg20"] == 1 and r["n"] == 3 and r["valid"] == 2 and r["all_lifts"] == 0
