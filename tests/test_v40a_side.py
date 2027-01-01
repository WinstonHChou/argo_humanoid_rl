from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from argo_humanoid_rl.tasks.locomotion.config.argo.v34c_cfg import mirror, startup_channels
from argo_humanoid_rl.tasks.locomotion.config.argo.v40a_cfg import LeadCfg, SideCfg, schedule, side_score


def test_signed_schedule_and_clock():
    age = torch.arange(210)
    cycles = torch.full_like(age, 4)
    v, a, t = schedule(age, torch.full_like(age, 0.06, dtype=torch.float), cycles)
    assert (v > 0).sum() == 126 and t[37] == 0 and t[156] == 119 and a[157] == -1
    assert v[30] == v[157] == 0 and torch.isclose(v.sum() / 30, torch.tensor(0.194))
    x = torch.zeros(len(age), 43)
    x[:, 7] = v
    x[:, 39:] = startup_channels(a, torch.zeros_like(a), 6)
    y = mirror(x)
    torch.testing.assert_close(y[:, 7], -v)
    torch.testing.assert_close(y[:, 39:], startup_channels(a, torch.full_like(a, 15), 6), atol=1e-6, rtol=0)
    v, a, t = schedule(age, torch.zeros_like(v), cycles)
    assert (a == -1).all() and (t == -1).all()


def test_support_and_travel_symmetry():
    z = torch.zeros(2)
    flag = z.bool()
    c = SimpleNamespace(
        tick=z.long() + 5,
        phase_offset=torch.tensor([0, 15]),
        rows=torch.arange(2),
        last_clear=z,
        scored=flag.clone(),
        airborne=flag.clone(),
        goal=torch.tensor([0.06, -0.06]),
        cycles=z.long() + 4,
        path=z,
        launch_age=z.long() + 11,
    )
    pos = torch.tensor([[0.0, 0.195, 0.0]]).repeat(2, 1)
    move = torch.zeros(2, 2, 3)
    move[0, 0, 1] = 0.042
    move[1, 1, 1] = -0.042
    gap = torch.tensor([[0.02, 0.0], [0.0, 0.02]])
    force = torch.tensor([[0.0, 19.0], [19.0, 0.0]])
    for j in range(2):
        s = side_score(c, force, gap, pos, move, torch.zeros_like(pos))
        assert s[0] == s[1] and c.airborne.all() == bool(j)
    c.tick += 6
    force.fill_(10.0)
    land = side_score(c, force, gap, pos, move, torch.zeros_like(pos))
    again = side_score(c, force, gap, pos, move, torch.zeros_like(pos))
    assert (land - again > 70).all() and c.scored.all()


def test_lead_contract_and_history():
    cfg = LeadCfg()
    assert cfg.commands.base_velocity.ranges.lin_vel_y == (0.04, 0.075)
    assert cfg.rewards.arc_reserve.weight < 0
    x = torch.randn(12, 43)
    x[:, 7] = -0.06
    x[:, 39:] = startup_channels(torch.arange(12), torch.full((12,), 15), 6)
    mirrored = mirror(x)
    torch.testing.assert_close(mirror(mirrored), x)
    torch.testing.assert_close(mirrored[:, 29:39], mirror(x[:, 29:39]))
    torch.testing.assert_close(
        mirrored[:, 39:], startup_channels(torch.arange(12), torch.zeros(12), 6), atol=1e-6, rtol=0
    )


def test_no_forward_terms_or_pushes():
    cfg = SideCfg()
    assert cfg.commands.base_velocity.ranges.lin_vel_x == (0.0, 0.0) and cfg.events.push_robot is None
    assert cfg.rewards.paired_steps is None and cfg.rewards.lateral_error is None and cfg.rewards.touchdown is None


def test_cannot_slide_for_pair_credit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from report_v40a import analyze

    a = np.zeros((240, 2, 15))
    a[:, :, 2:4] = 10
    a[:, :, 8] = 0.153
    for j in range(8):
        i = 6 + 15 * j
        leg = j % 2
        a[i + 2 : i + 9, 0, leg] = 0.02
        a[i + 2 : i + 9, 0, 2 + leg] = 0
        a[i + 8 :, :, 6 + leg] += 0.05
    for sign in (1, -1):
        b = a.copy()
        if sign < 0:
            for i in (0, 2, 6):
                b[:, :, i : i + 2] = a[:, :, i : i + 2][:, :, ::-1]
            b[:, :, 6:8] *= -1
        row = analyze(b, 0.06 * sign)
        assert row["all_pairs"] == row["controlled"] == 1 and row["both_advance"] == 2
