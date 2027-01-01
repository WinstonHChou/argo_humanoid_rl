import torch

from argo_humanoid_rl.tasks.locomotion.config.argo.v41b_cfg import request
from argo_humanoid_rl.tasks.locomotion.config.argo.v42b_cfg import ReversalCfg, ReversalRunnerCfg, advance


def test_play_reversal_and_independent_reset():
    history = torch.zeros(3, 3, 2)
    radius = torch.tensor([[0.0], [0.1], [0.1]])
    first = torch.ones(3, 1, dtype=torch.bool)
    for val in (0.0, 0.3, 0.25):
        target = torch.tensor([[val, -val]]).repeat(3, 1)
        history = advance(history, target, radius, first)
        first.zero_()
    torch.testing.assert_close(history[:, 0, 0], torch.tensor([0.25, 0.3, 0.0]))
    torch.testing.assert_close(history[:, 1, 0], torch.tensor([0.2, 0.2, 0.0]))
    first[2] = True
    out = advance(history, torch.zeros_like(target), radius, first)
    torch.testing.assert_close(out[0, :, 0], torch.tensor([0.0, 0.1, 0.0]))
    torch.testing.assert_close(out[:, :, 0], -out[:, :, 1])
    torch.testing.assert_close(out[1:], history[:2])


def test_native_only_profile():
    cfg = ReversalCfg()
    runner = ReversalRunnerCfg()
    assert cfg.commands.base_velocity.ranges.lin_vel_y == (-0.2, 0.0)
    assert runner.algorithm.class_name.endswith(":ReferencePPO")
    age = torch.arange(1, 541)
    s = request(age, torch.zeros(540), torch.full((540,), -0.2), torch.full((540,), 60), torch.full((540,), 90))
    assert not s[:30].any() and not s[239:].any()
    assert s.min() == -0.2 and s.max() == 0 and (s[90:180] == -0.2).all()
