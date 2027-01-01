"""Pitch reserve during adaptive starts, gait and braking. No changes to inference inputs."""

import torch

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

from .v36d_cfg import AdaptiveCfg, AdaptiveCommand, AdaptiveRunnerCfg


class ReserveCommand(AdaptiveCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        # Vary the time available to settle. Never write a new state at launch.
        if self.cfg.random_start:
            draw = torch.rand_like(self.goal[env_ids])
            early = (draw < 0.35) & ~self.cancel[env_ids]
            self.age[env_ids] = torch.where(early, torch.randint(51, 60, draw.shape, device=draw.device), 30)
            self.change_at[env_ids] = torch.where(early, -1, self.change_at[env_ids])


def pitch_risk(sine, rate):
    # Small-angle prediction, symmetric for pitching forward and backward.
    projected = (sine + 0.14 * rate).abs()
    return ((projected - 0.045).clamp_min(0) / 0.07).square().clamp_max(6.0)


def pitch_reserve(env):
    d = env.scene["robot"].data
    return pitch_risk(d.projected_gravity_b.torch[:, 0], d.root_ang_vel_b.torch[:, 1])


@configclass
class PitchCfg(AdaptiveCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.class_type = ReserveCommand
        self.events.reset_base.params["velocity_range"].update(
            x=(-0.14, 0.14), y=(-0.14, 0.14), pitch=(-0.18, 0.18), roll=(-0.10, 0.10)
        )
        self.events.reset_robot_joints.params["position_range"] = (-0.045, 0.045)
        self.rewards.pitch_reserve = RewardTermCfg(func=pitch_reserve, weight=-4.0)
        self.rewards.recovery_cost.weight = -1.0


@configclass
class PitchRunnerCfg(AdaptiveRunnerCfg):
    experiment_name = "argo_sim2real_v36e_pitch"
    max_iterations = 160
