"""V2 state history and optional read-only physical log replay, without a simulator."""

import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
import warp as wp

from argo_humanoid_rl.tasks.locomotion.mdp.hardware import JOINTS, HardwareAction, HardwareActionCfg


class JointIDs(NS):
    def __len__(self):
        return len(self.torch)


def action_term():
    wp.init()
    q = torch.tensor([[-0.2, 0.0, 0.4, -0.2, 0.0] * 2] * 2)
    data = NS(joint_names=JOINTS, default_joint_pos=NS(torch=q), joint_pos=NS(torch=q.clone()))
    robot = NS(num_joints=10, data=data, find_joints=lambda *args, **kwargs: (JointIDs(torch=torch.arange(10)), JOINTS))
    env = NS(num_envs=2, device="cpu", scene={"robot": robot})
    cfg = HardwareActionCfg(asset_name="robot", joint_names=[".*"], scale=0.25, zero_deg=0.0, drop_prob=0.0)
    return HardwareAction(cfg, env)


def test_history():
    term = action_term()
    term.delay[:, 0] = torch.tensor([2, 3])
    a = torch.zeros(2, 10)
    a[:, 0] = 5.0
    term.process_actions(a)
    assert term.raw_actions[0, 0] == 4
    torch.testing.assert_close(term.pending[0][:, 0], torch.full((2,), 0.15))
    for _ in range(2):
        term.process_actions(a)
    torch.testing.assert_close(term.target[:, 0], torch.tensor([0.15, -0.2]))
    term.reset(torch.tensor([0]))
    term.process_actions(torch.zeros_like(a))
    torch.testing.assert_close(term.target[:, 0], torch.tensor([-0.2, 0.15]))
    assert term.acceleration[0].abs().sum() == 0


def test_packet_hold():
    term = action_term()
    term.sample(0, 1 / 30)
    term._asset.data.joint_pos.torch[:, 1] += term.tick[1] * 2
    term.cfg.drop_prob = 1.0
    term.sample(1, 1 / 30)
    assert term.velocity.abs().sum() == 0
    term.cfg.drop_prob = 0.0
    term.sample(2, 1 / 30)
    term.sample(2, 1 / 30)
    torch.testing.assert_close(term.velocity[:, 1], term.tick[1].expand(2) * 30)


def test_logged_targets():
    path = Path(__file__).resolve().parents[3] / "logs/stand_test.jsonl"
    if not path.exists():
        pytest.skip("Optional hardware log not present")
    term = action_term()
    errors = []
    for line in path.read_text().splitlines():
        frame = json.loads(line)
        term.process_actions(torch.tensor(frame["action"]).repeat(2, 1))
        errors.append((term.pending[0][0] - torch.tensor(frame["q_target_rad"])).abs().max().item())
    print("max logged target error (rad)", max(errors))
    assert max(errors) < 6e-5
