"""V3.2 has its own clock, preserving 40-frame V3/V3.1 exports."""

from types import SimpleNamespace

import torch

from argo_humanoid_rl.tasks.locomotion.config.argo.v32_cfg import V32EnvCfg
from argo_humanoid_rl.tasks.locomotion.mdp.gait import phase_vector
from argo_humanoid_rl.tasks.locomotion.mdp.gait_v32 import CompactCommand, compact_clock


def test_compact_clock():
    ticks = torch.tensor([-1, 0, 15, 30])
    env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _: SimpleNamespace(tick=ticks)))
    torch.testing.assert_close(
        compact_clock(env), torch.tensor([[0.0, 0.0], [0.0, 1.0], [0.0, -1.0], [0.0, 1.0]]), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(phase_vector(ticks)[-1], torch.tensor([-1.0, 0.0]), atol=1e-6, rtol=0)
    cfg = V32EnvCfg()
    assert cfg.observations.policy.phase.func is cfg.observations.critic.phase.func is compact_clock
    assert cfg.rewards.stepping is None


def test_compact_boundary():
    cmd = SimpleNamespace(
        age=torch.tensor([100, 100]),
        ramp=torch.tensor([30.0, 30.0]),
        goal=torch.tensor([0.2, 0.2]),
        tick=torch.tensor([13, 14]),
        vel_command_b=torch.zeros(2, 3),
        previous=torch.zeros(2),
        current=torch.ones(2),
    )
    CompactCommand._update_command(cmd)
    torch.testing.assert_close(cmd.previous, torch.tensor([0.0, 1.0]))
    torch.testing.assert_close(cmd.current, torch.tensor([1.0, 0.0]))
