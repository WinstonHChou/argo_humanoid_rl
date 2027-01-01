"""Regression checks for the paired V3.1 score and hardware target penalty."""

from types import SimpleNamespace

import torch

from argo_humanoid_rl.tasks.locomotion.config.argo.v31_cfg import V31EnvCfg
from argo_humanoid_rl.tasks.locomotion.mdp.gait_v31 import PairedCommand, paired_steps, target_correction


def test_pair_requires_opposite_loaded_foot():
    # Identical poses; env 0 lifts left then right, env 1 misses the left swing.
    data = SimpleNamespace(
        body_link_pos_w=SimpleNamespace(torch=torch.zeros(2, 2, 3)),
        joint_pos=SimpleNamespace(torch=torch.zeros(2, 10)),
        root_quat_w=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(2, 1)),
    )
    force = torch.zeros(2, 2, 3)
    cmd = PairedCommand.__new__(PairedCommand)
    cmd.robot = SimpleNamespace(data=data)
    cmd.feet = cmd.sids = [0, 1]
    cmd.sensor = SimpleNamespace(data=SimpleNamespace(net_normal_forces_w=SimpleNamespace(torch=force)))
    cmd.age = torch.full((2,), 99)
    cmd.tick = torch.full((2,), 8)
    cmd.goal = torch.full((2,), 0.18)
    cmd.ramp = torch.full((2,), 30.0)
    cmd.vel_command_b = torch.zeros(2, 3)
    cmd.previous, cmd.current = torch.zeros(2), torch.zeros(2)
    env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _: cmd))
    cmd._update_command()
    force[0, 1, 2] = 19
    paired_steps(env)
    torch.testing.assert_close(cmd.current, torch.tensor([1.0, 0.0]))
    for _ in range(20):
        cmd._update_command()
    force.zero_()
    force[:, 0, 2] = 19
    score = paired_steps(env)
    torch.testing.assert_close(score[0] - score[1], torch.tensor(2.0))
    for _ in range(11):
        cmd._update_command()
    torch.testing.assert_close(cmd.previous, torch.ones(2))
    torch.testing.assert_close(cmd.current, torch.zeros(2))


def test_correction_uses_newest_projected_target_not_delayed_target():
    term = SimpleNamespace(
        pending=[torch.tensor([[0.0], [0.1]]), torch.ones(2, 1)],
        processed_actions=torch.zeros(2, 1),
        saturated=torch.tensor([False, True]),
    )
    env = SimpleNamespace(action_manager=SimpleNamespace(get_term=lambda _: term))
    torch.testing.assert_close(target_correction(env), torch.tensor([0.0, 2.0]))
    cfg = V31EnvCfg()
    assert cfg.commands.base_velocity.ranges.lin_vel_x == (0.15, 0.2)
    assert cfg.rewards.correction.weight < 0
