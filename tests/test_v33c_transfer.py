"""Swing history and on-bus timeout behavior for the V3.3C curriculum."""

from types import SimpleNamespace

import torch
from test_hardware_action import action_term

from argo_humanoid_rl.tasks.locomotion.config.argo.v33c_comms_cfg import BurstAction, CommsEnvCfg
from argo_humanoid_rl.tasks.locomotion.mdp.transfer import stride_tracking, swing_score


def test_mirrored_swing_and_clearance():
    features = torch.tensor([[0.15, 0.65, 0.025, 0.03, 1.0]]).repeat(4, 1)
    features[2, 2] = 0.006
    previous = features.clone()
    previous[1, 0] = -0.3
    scale = torch.tensor([0.13, 0.13, 0.012, 0.055, 1.0])
    tick = torch.tensor([67, 67, 67, -1])
    vx = torch.tensor([0.2, 0.2, 0.2, 0.0])
    scores = swing_score(features, previous, scale, tick, torch.tensor([True, True, True, False]), vx)
    assert scores[0] > scores[1] > scores[2] > scores[3] == 0


def test_full_cycle_tracking():
    pos = torch.zeros(2, 3)
    cmd = SimpleNamespace(
        rows=torch.arange(2),
        strides=torch.full((2, 30, 4), 123.0),
        reference=torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(2, 1),
        vel_command_b=torch.tensor([[0.2, 0.0, 0.0]]).repeat(2, 1),
        robot=SimpleNamespace(data=SimpleNamespace(root_pos_w=SimpleNamespace(torch=pos))),
    )
    env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _: cmd))
    for i in range(31):
        cmd.tick = torch.full((2,), i)
        pos[0, 0] = i * 0.2 / 30
        reward = stride_tracking(env)
        if i < 30:
            assert not reward.any()
    assert reward[0] > 0.999 and reward[1] < 0.01


def test_burst_mask_and_recovery():
    # Reuse the V2 fixture's articulation, swapping only the action implementation.
    base = action_term()
    cfg = CommsEnvCfg().actions.joint_pos
    cfg.drop_prob = 0.0
    cfg.burst_prob = 1.0
    cfg.zero_deg = 0.0
    term = BurstAction(cfg, SimpleNamespace(scene={"robot": base._asset}, num_envs=2, device="cpu"))
    term.sample(0, 1 / 30)
    assert not term.burst.any()
    term._asset.data.joint_pos.torch += term.tick
    term.sample(1, 1 / 30)
    assert term.burst.all()
    assert ((term.age > 0).sum(1) >= 3).all()
    for i in [3, 8]:
        torch.testing.assert_close(term.age[:, i], term.age[:, i + 1])
    term.pending[1] += 0.1
    term.pending[2] += 0.1
    prev = term.target.clone()
    term.process_actions(torch.zeros(2, 10))
    torch.testing.assert_close(prev, term.target)
    term.cfg.burst_prob = 0.0
    term.sample(2, 1 / 30)
    assert not term.burst.any() and not term.age.any()
    term.reset()
    assert not term.burst.any()
