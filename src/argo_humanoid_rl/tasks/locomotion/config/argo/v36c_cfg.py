"""Simulation-only recovery from an unexpected change of first swing side."""

import torch

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from .v34e_compact_cfg import CompactLaunch
from .v34g_cfg import CushionCfg, CushionRunnerCfg


def redirect(offset, age, when):
    # Swap exactly once, after a partial or complete preparation. Never while resting.
    return torch.where((age == when) & (age >= 0), 15 - offset, offset)


class CompactLaunchRecovery(CompactLaunch):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.change_at = torch.full_like(self.launch_age, -1)
        self.forward = self.origin.new_tensor([1.0, 0.0, 0.0]).expand_as(self.origin)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        sample = torch.rand_like(self.goal[env_ids])
        # Keep the trained cancellation and all ordinary starts. Randomized side during training only.
        enabled = (sample < 0.20) & ~self.cancel[env_ids] & self.cfg.random_start
        tick = torch.where(sample < 0.12, 6, torch.where(sample < 0.16, 5, 4))
        self.change_at[env_ids] = torch.where(enabled, tick, -1)

    def _update_command(self):
        super()._update_command()
        self.phase_offset.copy_(redirect(self.phase_offset, self.launch_age, self.change_at))


def recovery_cost(env):
    c = env.command_manager.get_term("base_velocity")
    d = c.robot.data
    direction = quat_apply_inverse(c.reference, quat_apply(d.root_quat_w.torch, c.forward))
    yaw = torch.atan2(direction[:, 1], direction[:, 0]).abs()
    rate = d.root_ang_vel_b.torch[:, 2].abs()
    active = (c.change_at >= 0) & (c.launch_age >= c.change_at) & (c.launch_age < 36)
    return active * (
        (yaw / 0.16).square().clamp_max(4.0) + 0.4 * ((rate - 0.45).clamp_min(0) / 0.8).square().clamp_max(4.0)
    )


@configclass
class RecoveryCfg(CushionCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.class_type = CompactLaunchRecovery
        self.rewards.mid_swing.weight = -9.0
        self.rewards.impact.weight = -5.0
        self.rewards.lateral_error.weight = -4.0
        self.rewards.recovery_cost = RewardTermCfg(func=recovery_cost, weight=-3.0)


@configclass
class RecoveryRunnerCfg(CushionRunnerCfg):
    experiment_name = "argo_sim2real_v36c_recovery"
    max_iterations = 160
    save_interval = 40

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 0.000025
