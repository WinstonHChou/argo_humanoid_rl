import torch

from argo_humanoid_rl.tasks.locomotion.config.argo.v34c_cfg import startup_channels
from argo_humanoid_rl.tasks.locomotion.config.argo.v37d_cfg import AnchoredCfg, AnchoredRunnerCfg, anchor_loss


def test_anchor_clock_and_gradients():
    ages = torch.tensor([-1, 0, 5, 6, 20, 34, 35, 44, 51])
    for side in (0, 15):
        x = torch.zeros(len(ages), 43)
        x[:, 39:] = startup_channels(ages, torch.full_like(ages, side), 6)
        x[:, 6] = 0.18 * (ages >= 0)
        mean = torch.ones(len(x), 10, requires_grad=True)
        teacher = torch.zeros_like(mean, requires_grad=True)
        loss = anchor_loss(x, mean, teacher)
        loss.backward()
        expected = torch.tensor([0.35, 1, 1, 1, 1, 1, 0, 0, 0])
        torch.testing.assert_close(loss, expected.mean())
        torch.testing.assert_close(mean.grad.sum(1) * len(x) / 2, expected)
        assert teacher.grad is None
        assert anchor_loss(x[-2:], mean[-2:], teacher[-2:]) == 0


def test_stress_and_runner():
    cfg = AnchoredCfg()
    run = AnchoredRunnerCfg()
    assert run.algorithm.class_name.endswith(":AnchoredPPO")
    assert cfg.events.hip_response is not None and cfg.events.push_robot is None
    assert cfg.scene.robot.actuators["hip_roll"].actuator_effort_limit == 2.8
    assert cfg.recovery_fraction == 0.25 and cfg.commands.base_velocity.random_start is False
