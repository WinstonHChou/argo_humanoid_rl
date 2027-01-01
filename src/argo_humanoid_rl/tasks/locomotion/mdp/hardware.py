"""30 Hz V2 runner model. All history is per environment and reset with the action term."""

import math

import torch

from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz

from .ankle import project_ankles_

JOINTS = [
    f"{side}_{name}"
    for side in ("left", "right")
    for name in ("hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch", "ankle_roll")
]


class HardwareAction(JointPositionAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if list(self._joint_names) != JOINTS or list(self._asset.data.joint_names) != JOINTS:
            raise ValueError(f"Unexpected V2 joint order: {self._joint_names}")
        q = self._offset
        self.lower = q.new_tensor([-90, -15, -15, -25, -20, -90, -50, -15, -25, -20]).deg2rad()
        self.upper = q.new_tensor([90, 50, 65, 35, 20, 90, 15, 65, 35, 20]).deg2rad()
        self.bias = torch.zeros_like(q)
        self.mount = q.new_zeros((len(q), 4))
        self.delay = q.new_zeros((len(q), 1), dtype=torch.long)
        self.pending = [q.clone() for _ in range(3)]
        self.target = q.clone()
        self.last_delta = torch.zeros_like(q)
        self.acceleration = torch.zeros_like(q)
        self.saturated = q.new_zeros(len(q), dtype=torch.bool)
        self.encoder = q.clone()
        self.velocity = torch.zeros_like(q)
        self.age = torch.zeros_like(q)
        self.sampled = q.new_full((len(q), 1), -1, dtype=torch.long)
        self.tick = q.new_tensor([1, 1, 1, 1 / 1.41, 1 / 1.26] * 2) * math.radians(0.24)
        self.reset()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        super().reset(ids)
        shape = self.bias[ids].shape
        self.bias[ids] = self.bias.new_empty(shape).uniform_(-1, 1) * math.radians(self.cfg.zero_deg)
        angles = self.bias.new_empty((shape[0], 2)).uniform_(-1, 1) * math.radians(self.cfg.mount_deg)
        self.mount[ids] = quat_from_euler_xyz(angles[:, 0], angles[:, 1], torch.zeros_like(angles[:, 0]))
        self.delay[ids] = torch.randint(self.cfg.min_delay, self.cfg.max_delay + 1, (shape[0], 1), device=self.device)
        for buf in [*self.pending, self.target, self.encoder]:
            buf[ids] = self._offset[ids]
        for buf in [self.last_delta, self.acceleration, self.velocity, self.age, self.saturated]:
            buf[ids] = 0
        self.sampled[ids] = -1

    def process_actions(self, actions):
        effective = actions.clamp(-4, 4)
        delta = effective - self._raw_actions
        self.acceleration = delta - self.last_delta
        self.last_delta = delta
        super().process_actions(effective)
        prev = self.pending[0]
        q = prev + (self._processed_actions - prev).clamp(-0.35, 0.35)
        q = q.clamp(self.lower, self.upper)
        project_ankles_(q)
        self.saturated = (q - self._processed_actions).abs().amax(1) > 1e-5
        # History starts at the ramped pose, not the first network output.
        self.target = torch.where(self.delay == 2, self.pending[1], self.pending[2]) - self.bias
        self.pending = [q, *self.pending[:2]]

    def apply_actions(self):
        self._asset.set_joint_position_target_index(target=self.target, joint_ids=self._joint_ids)

    def _fresh_mask(self, value, step):
        return torch.rand_like(value) >= self.cfg.drop_prob

    def _encoder_value(self):
        return self._asset.data.joint_pos.torch + self.bias

    def imu_values(self):
        data = self._asset.data
        return data.root_ang_vel_b.torch, data.projected_gravity_b.torch

    def sample(self, step, dt):
        # Encoder and command use the same static zero. Approximate the pitch/roll
        # encoder resolution via neutral Jacobian; this is not a linkage dynamics model.
        value = self._encoder_value()
        value = torch.round(value / self.tick) * self.tick
        fresh = self._fresh_mask(value, step)
        for k in (3, 8):
            fresh[:, k : k + 2] = fresh[:, k : k + 2].all(1, keepdim=True)
        first = self.sampled < 0
        update = self.sampled != step
        valid = update & (fresh | first)
        elapsed = self.age + dt
        vel = torch.where(valid, (value - self.encoder) / elapsed, self.velocity)
        self.velocity = torch.where(update & (first | (elapsed > 0.5)), 0.0, vel)
        self.age = torch.where(valid, 0.0, torch.where(update, elapsed, self.age))
        self.encoder = torch.where(valid, value, self.encoder)
        self.sampled.fill_(step)


@configclass
class HardwareActionCfg(JointPositionActionCfg):
    class_type: type = HardwareAction
    min_delay: int = 2
    max_delay: int = 3
    zero_deg: float = 1.5
    mount_deg: float = 2.0
    drop_prob: float = 0.001


def hardware_obs(env):
    term = env.action_manager.get_term("joint_pos")
    term.sample(env.common_step_counter, env.step_dt)
    data = env.scene["robot"].data
    angular, vertical = term.imu_values()
    gyro = quat_apply(term.mount, angular)
    gravity = quat_apply(term.mount, vertical)
    gyro = gyro + torch.randn_like(gyro) * 0.005
    gravity = torch.nn.functional.normalize(gravity + torch.randn_like(gravity) * 0.004, dim=1)
    return torch.cat(
        (
            gyro,
            gravity,
            env.command_manager.get_command("base_velocity"),
            term.encoder - data.default_joint_pos.torch,
            term.velocity,
            term.raw_actions,
        ),
        1,
    )


def action_acceleration(env):
    return env.action_manager.get_term("joint_pos").acceleration.square().sum(1)


def quiet_angular(env):
    still = env.command_manager.get_command("base_velocity").norm(dim=1) < 0.05
    return still * env.scene["robot"].data.root_ang_vel_b.torch.square().sum(1)
