"""Simulation-only adaptive launch. Freeze the successful-preparation model during PPO."""

import torch

from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

from .v36c_cfg import CompactLaunchRecovery, RecoveryCfg, RecoveryRunnerCfg


class Timing:
    def __init__(self, like):
        # scripts/fit_v36d.py, supported pairs from seed 3651. No contact inputs at inference.
        self.center = like.new_tensor([-0.10975579, 0.09749276, 0.00818076])
        self.precision = like.new_tensor(
            [[553.33262, 54.14331, -26.05349], [54.14331, 794.09957, 330.91103], [-26.05349, 330.91103, 3126.98650]]
        )
        self.features = like.new_zeros((len(like), 3))
        self.delay = torch.zeros(len(like), dtype=torch.long, device=like.device)

    def update(self, age, side, gyro):
        self.features.masked_fill_((age <= 0)[:, None], 0)
        self.delay.masked_fill_(age <= 0, 0)
        self.features[:, 0] += ((age == 2) | (age == 3)) * gyro[:, 0] / 2
        self.features[:, 1] += ((age == 5) | (age == 6)) * gyro[:, 0] / 2
        self.features[:, 2] += ((age >= 3) & (age <= 6)) * gyro[:, 2] / 4
        d = self.features * torch.where(side == 0, 1.0, -1.0)[:, None] - self.center
        distance = ((d @ self.precision) * d).sum(1).clamp_min(0).sqrt()
        # One bounded extension at boundary; no phase rewind. Approximately 99.5th percentile onset.
        extra = ((distance - 4.0) * 2.0).round().clamp(0, 9).long()
        self.delay.copy_(torch.where(age == 6, extra, self.delay))
        return torch.where(age < 6, age, (age - self.delay).clamp_min(5))


class AdaptiveCommand(CompactLaunchRecovery):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.wall = self.launch_age.clone()
        self.timer = Timing(self.goal)
        self.sim_env = env

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self.wall[env_ids] = -1

    def _update_command(self):
        # Redirect and cancel on absolute command age, not on the extended phase clock.
        self.launch_age = self.wall
        super()._update_command()
        self.wall = self.launch_age
        bus = self.sim_env.action_manager.get_term("joint_pos")
        bus.sample(self.sim_env.common_step_counter, self.sim_env.step_dt)
        gyro = quat_apply(bus.mount, bus.imu_values()[0]) + torch.randn_like(bus.mount[:, :3]) * 0.005
        self.launch_age = self.timer.update(self.wall, self.phase_offset, gyro)
        self.tick = (self.launch_age - self.prep_ticks).clamp_min(-1)


@configclass
class AdaptiveCfg(RecoveryCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.class_type = AdaptiveCommand


@configclass
class AdaptiveRunnerCfg(RecoveryRunnerCfg):
    experiment_name = "argo_sim2real_v36d_adaptive"
    max_iterations = 120
