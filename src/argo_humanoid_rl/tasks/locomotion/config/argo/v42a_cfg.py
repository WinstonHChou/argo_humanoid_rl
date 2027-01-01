"""V4.2A: retain B200's bilateral support behavior while limiting torso-frame stagger."""

import hashlib
from copy import deepcopy
from pathlib import Path

import torch
from rsl_rl.algorithms import PPO

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse

from .v41b_cfg import PlantedCfg, PlantedRunnerCfg
from .v41d_cfg import StationaryCommand

PARENT = Path("logs/rsl_rl/argo_sim2real_v41b_planted/2026-12-18_23-12-18_planted/model_200.pt")
SHA = "4078316b51c34f1617deb9b60568244490aa179b0683c22ffc0e5c09918bba64"


def geometry(c):
    d = c.robot.data
    p = d.body_link_pos_w.torch[:, c.feet]
    sep = quat_apply_inverse(d.root_quat_w.torch, p[:, 0] - p[:, 1])
    q = d.joint_pos.torch
    return torch.stack((sep[:, 0], sep[:, 1], q[:, 0] - q[:, 5]), 1)


class AlignedCommand(StationaryCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.neutral = self.goal.new_zeros(env.num_envs, 3)
        self.neutral_q = self.goal.new_zeros(env.num_envs, 10)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        # Focus on the recorded operating point; retain a smaller 70/30 cohort.
        g = self.goal[env_ids]
        self.goal[env_ids] = torch.where((g != 0) & (torch.rand_like(g) < 0.45), -0.2, g)

    def _update_command(self):
        super()._update_command()
        early = (self.age <= 25)[:, None]
        self.neutral.copy_(torch.where(early, geometry(self), self.neutral))
        self.neutral_q.copy_(torch.where(early, self.robot.data.joint_pos.torch, self.neutral_q))


def kinematic_cost(delta, dq, command):
    x, y, hip = delta.unbind(1)

    # Robust penalties: keep a gradient on large deviations, allow small loaded adjustments.
    def soft(value, scale):
        return torch.sqrt(1 + (value / scale).square()) - 1

    shape = 1.25 * soft(x, 0.009) + 0.6 * soft(y, 0.008) + 0.45 * soft(hip, 0.055)
    rest = (1 - command.abs() / 0.10).clamp(0, 1)
    return (1 + 0.8 * rest) * shape + rest * 0.5 * soft(dq, 0.018).mean(1)


def alignment(env):
    c = env.command_manager.get_term("base_velocity")
    return (c.age > 25) * kinematic_cost(
        geometry(c) - c.neutral, c.robot.data.joint_pos.torch - c.neutral_q, c.vel_command_b[:, 1]
    )


def retain(s, mean, reference):
    weight = 32 + 128 * (1 - s.abs() / 0.2).clamp(0, 1)
    return (weight * (mean - reference.detach()).square().mean(1)).mean()


class ReferencePPO(PPO):
    teacher_path = PARENT
    teacher_sha = SHA

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if hashlib.sha256(self.teacher_path.read_bytes()).hexdigest() != self.teacher_sha:
            raise ValueError("Unexpected teacher checkpoint")
        teacher = deepcopy(self.actor)
        teacher.load_state_dict(
            torch.load(self.teacher_path, map_location=self.device, weights_only=False)["actor_state_dict"]
        )
        teacher.eval().requires_grad_(False)
        sym = self.symmetry
        if not sym or not sym.use_mirror_loss or sym.use_data_augmentation or sym.mirror_loss_coeff != 1.0:
            raise ValueError("Expected loss-only hook with unit coefficient")

        # Use the existing PPO loss hook in place of mirroring. Only train the native right branch.
        def anchored(actor, batch, original_batch_size):
            x = batch.observations[:original_batch_size]
            return retain(x["policy"][:, 7], actor(x), teacher(x))

        sym.compute_loss = anchored


@configclass
class AlignedCfg(PlantedCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.class_type = AlignedCommand
        self.commands.base_velocity.ranges.lin_vel_y = (-0.4, 0.0)
        self.rewards.alignment = RewardTermCfg(func=alignment, weight=-1.0)


@configclass
class AlignedRunnerCfg(PlantedRunnerCfg):
    experiment_name = "argo_sim2real_v42a_aligned"
    max_iterations = 160
    save_interval = 40

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name = f"{__name__}:ReferencePPO"
        self.algorithm.learning_rate = 0.000035
