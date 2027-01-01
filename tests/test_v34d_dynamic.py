from types import SimpleNamespace

import torch

from argo_humanoid_rl.tasks.locomotion.config.argo.v34c_cfg import startup_channels
from argo_humanoid_rl.tasks.locomotion.config.argo.v34d_dynamic_cfg import DynamicCfg, DynamicCommand, first_pair


def test_clock():
    cfg = DynamicCfg()
    assert cfg.commands.base_velocity.class_type is DynamicCommand
    assert cfg.events.push_robot is None
    ages = torch.arange(-1, 38)
    offset = torch.zeros_like(ages)
    channels = startup_channels(ages, offset, DynamicCommand.prep_ticks)
    assert not channels[0].any() and not channels[1:7, :2].any()
    assert channels[1:7, 3].sum() == 6 and channels[7:, 3].sum() == 0
    torch.testing.assert_close(channels[7], torch.tensor([0.0, 1.0, 7 / 36, 0.0]))
    assert channels[36, 2] == 1


def test_cannot_skip_first():
    z = torch.zeros(3, 2)
    c = SimpleNamespace(
        phase_offset=torch.tensor([0, 15, 0]),
        tick=torch.zeros(3, dtype=torch.long),
        peak=z.clone(),
        raised=z.bool(),
        landed=z.bool(),
        prev_clear=z.clone(),
    )
    force = torch.tensor([[0.0, 19.0], [19.0, 0.0], [19.0, 19.0]])
    for i in range(2):
        c.tick.fill_(i * 15 + 4)
        if i:
            force = force.flip(1)
            force[2] = force[0]
        for _ in range(2):
            score = first_pair(c, force, z + 0.019, z + 0.04)
        assert score[0] == score[1] and score[0] > 0 and score[2] == 0
        landing = first_pair(c, z + 10.0, z, z + 0.04)
        assert landing[0] == landing[1] and landing[0] > 0 and landing[2] == 0
        assert not first_pair(c, z + 10.0, z, z + 0.04).any()
