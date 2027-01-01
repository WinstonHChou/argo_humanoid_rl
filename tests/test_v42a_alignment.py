import importlib
from pathlib import Path

import numpy as np
import torch

from argo_humanoid_rl.tasks.locomotion.config.argo.v42a_cfg import AlignedCfg, AlignedRunnerCfg, kinematic_cost, retain


def test_alignment_and_return_weights():
    q = torch.zeros(4, 10)
    delta = torch.zeros(4, 3)
    delta[1:] = torch.tensor([0.01, 0.005, 0.06])
    q[1:, 2] = 0.05
    s = torch.tensor([0.0, -0.2, 0.2, 0.0])
    cost = kinematic_cost(delta, q, s)
    assert cost[0] == 0 and 0 < cost[1] == cost[2] < cost[3]
    torch.testing.assert_close(kinematic_cost(-delta, -q, s), cost)


def test_reference_actor_has_no_gradient():
    mean = torch.ones(2, 10, requires_grad=True)
    teacher = torch.zeros_like(mean, requires_grad=True)
    loss = retain(torch.tensor([0.0, -0.2]), mean, teacher)
    loss.backward()
    assert teacher.grad is None and mean.grad[0, 0] == 5 * mean.grad[1, 0]
    cfg = AlignedCfg()
    runner = AlignedRunnerCfg()
    assert cfg.commands.base_velocity.ranges.lin_vel_y == (-0.4, 0.0)
    assert (
        runner.algorithm.class_name.endswith(":ReferencePPO") and runner.algorithm.symmetry_cfg.mirror_loss_coeff == 1.0
    )
    assert not runner.algorithm.symmetry_cfg.use_data_augmentation


def test_stagger_heading_and_encoder_windows(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    posture = importlib.import_module("report_v42a").posture
    x = np.zeros((390, 2, 14))
    x[:30, :, 3] = np.deg2rad(179)
    x[30:, :, 3] = np.deg2rad(-179)
    x[90:180, :, 0] = -0.02
    x[90:180, :, 4] = np.deg2rad(3)
    x[90:180, :, 9] = np.deg2rad(-2)
    m = posture(x)
    for field, target in [("dx", 20), ("dx_end", 0), ("yaw_end", 2), ("split", 5), ("split_end", 0)]:
        np.testing.assert_allclose(m[field], target, atol=1e-6)


def test_pitch_play_retains_older_writes_and_other_joints(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    play = importlib.import_module("eval_v41d").PitchPlay

    class Bus:
        def process_actions(self, value):
            self.queue = torch.full((3, 1, 10), value)

    b = Bus()
    process = play(b, 0.1)
    for val in (0.0, 0.3, 0.25):
        process(val)
    torch.testing.assert_close(b.queue[:, 0, 0], torch.tensor([0.2, 0.2, 0.0]))
    torch.testing.assert_close(b.queue[:, 0, 5], b.queue[:, 0, 0])
    assert (b.queue[:, 0, 1] == 0.25).all()
