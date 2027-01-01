"""Check the 30 Hz 41-input clock contract, including ramp boundaries."""

from types import SimpleNamespace

import torch

from argo_humanoid_rl.tasks.locomotion.config.argo.v3_cfg import V3EnvCfg
from argo_humanoid_rl.tasks.locomotion.mdp.gait import RampCommand, phase_vector


def test_clock():
    ticks = torch.tensor([-1, 0, 10, 20, 30, 40])
    expected = torch.tensor([[0, 0], [0, 1], [1, 0], [0, -1], [-1, 0], [0, 1]], dtype=torch.float32)
    torch.testing.assert_close(phase_vector(ticks), expected, atol=1e-6, rtol=0)


def test_ramp():
    cmd = SimpleNamespace(
        age=torch.zeros(3, dtype=torch.long),
        ramp=torch.tensor([45.0, 30.0, 30.0]),
        goal=torch.tensor([0.10, 0.20, 0.0]),
        tick=torch.full((3,), -1),
        vel_command_b=torch.zeros(3, 3),
    )
    for k in range(1, 391):
        RampCommand._update_command(cmd)
        assert cmd.tick[2] == -1
        assert cmd.tick[0] == (k - 61 if 60 < k < 390 else -1)
        if k == 90:
            torch.testing.assert_close(cmd.vel_command_b[:, 0], torch.tensor([0.10 * 2 / 3, 0.20, 0.0]))
    assert not cmd.vel_command_b.any()


def test_pla_config():
    cfg = V3EnvCfg()
    assert cfg.actions.joint_pos.scale == 0.25
    assert cfg.commands.base_velocity.class_type is RampCommand
    assert cfg.scene.ground.spawn.physics_material.static_friction == 0.4
    low, high = cfg.events.pla_mass.params["mass_distribution_params"]
    assert abs((low + high) / 2 - 0.049315) < 1e-8
