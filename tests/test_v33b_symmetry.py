"""V3.3B left/right mapping, clock and step-through reward."""

from types import SimpleNamespace

import torch
from tensordict import TensorDict

from argo_humanoid_rl.tasks.locomotion.config.argo.v33b_cfg import V33BEnvCfg
from argo_humanoid_rl.tasks.locomotion.mdp.reciprocal import (
    mirror_batch,
    reciprocal_clock,
    reflect,
    score_pair,
    touchdown,
)


def test_reflection():
    actor = torch.arange(1, 42).float()[None]
    critic = torch.arange(1, 45).float()[None]
    actions = torch.arange(1, 11).float()[None]
    obs = TensorDict({"policy": actor, "critic": critic}, batch_size=[1])
    x, y = mirror_batch(None, obs, actions)
    assert x["policy"][1, :9].tolist() == [-1, 2, -3, 4, -5, 6, 7, -8, -9]
    assert y[1].tolist() == [6, -7, 8, 9, -10, 1, -2, 3, 4, -5]
    assert x["critic"][1, 39:].tolist() == [40, -41, 42, -43, -44]
    for v in [actor, critic, actions]:
        torch.testing.assert_close(reflect(reflect(v)), v)
    torch.testing.assert_close(x["policy"][0], actor[0])


def test_random_start_does_not_change_standing_or_deployment():
    cfg = V33BEnvCfg()
    assert not cfg.commands.base_velocity.random_start
    cmd = SimpleNamespace(tick=torch.tensor([-1, 0, 0]), phase_offset=torch.tensor([15, 0, 15]))
    y = reciprocal_clock(SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _: cmd)))
    torch.testing.assert_close(y, torch.tensor([[0.0, 0.0], [0.0, 1.0], [0.0, -1.0]]), atol=1e-6, rtol=0)


def test_reciprocal_pair_beats_catchup_or_standing():
    x = torch.tensor([0.10, 0.04, 0.0, -0.04])
    y = torch.tensor([0.10, 0.14, 0.0, 0.14])
    target = torch.full_like(x, 0.10)
    score = score_pair(x, y, target)
    assert score[0] > score[1] > score[2] and score[0] > score[3]


def test_no_repeated_reward_on_planted_foot():
    force = torch.zeros(1, 2, 3)
    force[:, :, 2] = 9.0
    d = SimpleNamespace(
        root_quat_w=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, 0.0, 1.0]])),
        body_link_pos_w=SimpleNamespace(torch=torch.tensor([[[0.10, 0.08, 0.0], [0.0, -0.08, 0.0]]])),
    )
    cmd = SimpleNamespace(
        robot=SimpleNamespace(data=d),
        feet=[0, 1],
        sids=[0, 1],
        sensor=SimpleNamespace(data=SimpleNamespace(net_normal_forces_w=SimpleNamespace(torch=force))),
        air=torch.tensor([[4, 0]]),
        tick=torch.tensor([44]),
        vel_command_b=torch.tensor([[0.2, 0.0, 0.0]]),
        last_side=torch.tensor([1]),
        last_lead=torch.tensor([0.10]),
    )
    env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _: cmd))
    assert touchdown(env).item() > 2
    assert touchdown(env).item() == 0
