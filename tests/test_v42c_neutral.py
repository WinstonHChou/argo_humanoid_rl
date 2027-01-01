import torch

from argo_humanoid_rl.tasks.locomotion.config.argo.v42a_cfg import ReferencePPO
from argo_humanoid_rl.tasks.locomotion.config.argo.v42c_cfg import (
    NeutralCfg,
    NeutralPPO,
    NeutralRunnerCfg,
    neutral_cost,
)


def test_neutral_deadband_and_mirror():
    q = torch.tensor([[-0.2, 0.0, 0.4, -0.2, 0.0] * 2] * 4)
    q[1, 0] += 0.01
    q[2, 2] += 0.11
    q[3, 1] += 0.09
    dx = torch.tensor([0.0, 0.003, 0.01, 0.005])
    s = torch.zeros(4)
    c = neutral_cost(q, dx, s)
    assert not c[:2].any() and (c[2:] > 0).all()
    mirrored = q.roll(5, 1)
    mirrored[:, [1, 4, 6, 9]] *= -1
    torch.testing.assert_close(c, neutral_cost(mirrored, -dx, -s))
    assert (neutral_cost(q, dx, s - 0.2)[2:] < c[2:]).all()


def test_parent_and_profile():
    assert NeutralPPO.teacher_path.name == "model_319.pt" and ReferencePPO.teacher_path.name == "model_200.pt"
    cfg = NeutralCfg()
    runner = NeutralRunnerCfg()
    assert cfg.commands.base_velocity.ranges.lin_vel_y == (-0.2, 0.0)
    assert cfg.rewards.alignment.weight < 0 and cfg.rewards.neutral_shape.weight < 0
    assert (
        runner.algorithm.class_name.endswith(":NeutralPPO") and not runner.algorithm.symmetry_cfg.use_data_augmentation
    )
