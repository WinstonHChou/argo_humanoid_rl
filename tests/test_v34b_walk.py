"""Stage 2 pair credit, stance and acceleration regressions."""

from types import SimpleNamespace as NS

import torch

from argo_humanoid_rl.tasks.locomotion.config.argo.v34b_walk_cfg import (
    InitiationCommand,
    WalkCfg,
    WalkCommand,
    WalkRunnerCfg,
    swing_credit,
    target_accel,
)


def test_swing_needs_two_samples_and_prior_step():
    z = torch.zeros(4)
    cmd = NS(
        tick=torch.full((4,), 26),
        last_height=z.clone(),
        peak=z.clone(),
        other_peak=torch.tensor([0.022, 0.022, 0.0, 0.022]),
        vel_command_b=torch.full((4, 3), 0.2),
    )
    support = torch.tensor([True, False, True, True])
    lead = torch.tensor([0.08, 0.08, 0.08, -0.02])
    assert not swing_credit(cmd, z + 0.03, support, lead).any()
    cmd.tick += 1
    torch.testing.assert_close(swing_credit(cmd, z + 0.03, support, lead), support.float() * 1.4)
    cmd.tick += 2
    torch.testing.assert_close(swing_credit(cmd, z, support, lead), torch.tensor([14.0, 0.0, 0.0, 0.0]))
    cmd.tick.fill_(-1)
    assert not swing_credit(cmd, z + 0.03, support, lead).any()


def test_halfcycle_and_origin(monkeypatch):
    cmd = object.__new__(WalkCommand)
    cmd.tick = torch.tensor([0, 14, 15])
    cmd.origin = torch.zeros(3, 3)
    cmd.robot = NS(data=NS(root_pos_w=NS(torch=torch.ones(3, 3))))
    cmd.last_height = torch.full((3,), 0.010)
    cmd.peak = torch.tensor([0.0, 0.012, 0.02])
    cmd.other_peak = torch.zeros(3)
    monkeypatch.setattr(InitiationCommand, "_update_command", lambda self: None)
    cmd._update_command()
    torch.testing.assert_close(cmd.peak, torch.tensor([0.0, 0.012, 0.0]))
    torch.testing.assert_close(cmd.other_peak, torch.tensor([0.0, 0.0, 0.02]))
    assert cmd.last_height[2] == 0 and cmd.origin[0].all() and not cmd.origin[1:].any()
    monkeypatch.setattr(InitiationCommand, "_resample_command", lambda self, ids: None)
    cmd._resample_command([2])
    assert not cmd.other_peak.any() and cmd.peak[1] > 0


def test_target_accel_and_runner():
    z = torch.zeros(2, 10)
    term = NS(pending=[z + 0.08, z + 0.04, z])
    env = NS(action_manager=NS(get_term=lambda _: term))
    assert not target_accel(env).any()
    term.pending[0][0] = 0.04
    torch.testing.assert_close(target_accel(env), torch.tensor([1.0, 0.0]))
    cfg = WalkCfg()
    runner = WalkRunnerCfg()
    assert cfg.commands.base_velocity.class_type is WalkCommand
    assert cfg.events.push_robot is None and cfg.decimation == 8
    assert not cfg.commands.base_velocity.random_start and runner.max_iterations == 600
    assert runner.algorithm.learning_rate == 6e-5 and runner.algorithm.symmetry_cfg.use_mirror_loss
