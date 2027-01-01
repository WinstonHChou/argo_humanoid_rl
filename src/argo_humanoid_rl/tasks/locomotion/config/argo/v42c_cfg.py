"""V4.2C: encourage a repeatable neutral posture, not just a return to the launch pose."""

from pathlib import Path

import torch

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

from .v42a_cfg import ReferencePPO, geometry
from .v42b_cfg import ReversalCfg, ReversalRunnerCfg


class NeutralPPO(ReferencePPO):
    teacher_path = Path("logs/rsl_rl/argo_sim2real_v42b_reversal/2026-12-19_15-35-09_return60/model_319.pt")
    teacher_sha = "84f0fe669d52124c6831e15eba310fadcb84e0bdf00bc5f567f5d8318b507c4e"


def neutral_cost(q, dx, s):
    # Absolute anatomical symmetry with dead zones; retain freedom to balance under load.
    def robust(v, dead, scale):
        return torch.sqrt(1 + ((v.abs() - dead).clamp_min(0) / scale).square()) - 1

    hip = q[:, 0] - q[:, 5]
    knee = q[:, 2] - q[:, 7]
    roll = q[:, 1] + q[:, 6]
    neutral = (1 - s.abs() / 0.15).clamp(0, 1)
    sagittal = robust(hip, 0.0175, 0.035) + robust(knee, 0.026, 0.052)
    return (
        neutral * (sagittal + 0.35 * robust(roll, 0.026, 0.052) + 0.5 * robust(dx, 0.004, 0.009))
        + (1 - neutral) * 0.18 * sagittal
    )


def symmetry(env):
    c = env.command_manager.get_term("base_velocity")
    q = c.robot.data.joint_pos.torch
    return (c.age > 25) * neutral_cost(q, geometry(c)[:, 0], c.vel_command_b[:, 1])


@configclass
class NeutralCfg(ReversalCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.neutral_shape = RewardTermCfg(func=symmetry, weight=-1.0)


@configclass
class NeutralRunnerCfg(ReversalRunnerCfg):
    experiment_name = "argo_sim2real_v42c_neutral"
    max_iterations = 100

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name = f"{__name__}:NeutralPPO"
        self.algorithm.learning_rate = 0.000018
