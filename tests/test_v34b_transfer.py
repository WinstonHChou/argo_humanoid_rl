"""Stage 1 support ordering and deployment invariants."""

from types import SimpleNamespace

import torch

from argo_humanoid_rl.tasks.locomotion.config.argo.v34b_transfer_cfg import (
    TransferCfg,
    TransferRunnerCfg,
    transfer_score,
)


def state():
    return SimpleNamespace(
        tick=torch.zeros(2, dtype=torch.long),
        phase_offset=torch.tensor([0, 15]),
        rows=torch.arange(2),
        ready=torch.zeros(2, dtype=torch.bool),
        lift=torch.zeros(2),
        prior=torch.zeros(2),
        last_force=torch.zeros(2, 2),
    )


def test_mirrored_support_and_unloaded_swing():
    cmd = state()
    zero = torch.zeros(2)
    force = torch.tensor([[0.0, 19.0], [19.0, 0.0]])
    cmd.tick.fill_(2)
    torch.testing.assert_close(transfer_score(cmd, force, zero, zero), torch.full((2,), 3.0))
    assert cmd.ready.all()
    cmd.tick.fill_(6)
    torch.testing.assert_close(transfer_score(cmd, force, zero + 0.018, zero), torch.full((2,), 4.0))
    assert (cmd.lift == 1).all()
    assert not transfer_score(cmd, force * 0, zero + 0.018, zero).any()
    assert not transfer_score(cmd, force.flip(1), zero + 0.018, zero).any()


def test_no_late_credit_or_standing_reward():
    cmd = state()
    zero = torch.zeros(2)
    force = torch.tensor([[0.0, 19.0], [19.0, 0.0]])
    for t in [-1, 9, 60]:
        cmd.tick.fill_(t)
        assert not transfer_score(cmd, force, zero + 0.018, zero).any()
    cmd.tick.fill_(29)
    cmd.lift.fill_(1.0)
    cmd.prior[1] = 0.5
    torch.testing.assert_close(transfer_score(cmd, force, zero, zero), torch.tensor([0.0, 6.0]))


def test_transfer_contract():
    cfg = TransferCfg()
    runner = TransferRunnerCfg()
    assert not cfg.commands.base_velocity.random_start
    assert cfg.decimation == 8 and cfg.actions.joint_pos.burst_prob == 0
    assert cfg.events.push_robot is None and runner.max_iterations == 600
    assert runner.algorithm.symmetry_cfg.use_mirror_loss
