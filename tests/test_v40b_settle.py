from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from argo_humanoid_rl.tasks.locomotion.config.argo.v40b_cfg import SettleCfg, heading, placement_cost, turn_cost


def test_heading_sign_and_stop():
    angle = torch.deg2rad(torch.tensor([0.0, 12.0, -12.0])) / 2
    q = torch.stack((angle * 0, angle * 0, angle.sin(), angle.cos()), 1)
    ref = q[:1].expand_as(q)
    cost = turn_cost(q, ref)
    assert cost[0] == 0 and cost[1] == cost[2] > 0
    torch.testing.assert_close(cost, turn_cost(-q, ref))
    c = SimpleNamespace(
        robot=SimpleNamespace(data=SimpleNamespace(root_quat_w=SimpleNamespace(torch=q))),
        age=torch.tensor([180, 30, 180]),
        reference=ref,
        stop_ref=ref,
        stopping=torch.tensor([True, False, True]),
    )
    env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda name: c))
    torch.testing.assert_close(heading(env), torch.tensor([0.0, 0.0, 1.65]) * cost)


def test_placement_separates_direction_and_stop():
    tick = torch.tensor([9, 14, 15, -1, -1])
    delta = torch.zeros(5, 2, 3)
    delta[0, 0, 1] = 0.036
    delta[3:, 0, 0] = 0.035
    torch.testing.assert_close(
        placement_cost(delta, tick, torch.tensor([46, 51, 52, 180, 12])),
        torch.tensor([0.0, 3 * (0.036 / 0.022) ** 2, 0.0, 0.5, 0.0]),
    )
    cfg = SettleCfg()
    assert cfg.commands.base_velocity.ranges.lin_vel_y == (0.04, 0.04) and cfg.events.push_robot is None


def test_stop_timing(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from report_v40b import metrics

    a = np.zeros((240, 2, 15))
    b = np.zeros((1920, 2, 2))
    a[:, :, 2:4] = 10
    a[:, :, 8] = 0.153
    a[125, :, 9] = 9
    a[126:, :, 9] = -7
    a[-1, 1, 11] = 1
    row = metrics(a, b, 0.04)
    assert row["reverse"] == 1 and row["turn50"] == 16 and row["walk_yaw95"] == 9 and row["alive"] == 1
