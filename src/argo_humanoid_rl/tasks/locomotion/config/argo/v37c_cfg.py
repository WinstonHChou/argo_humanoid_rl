"""V3.7C: train on ordinary episodes and a minority of recorded second-cycle starts."""

from pathlib import Path

import numpy as np
import torch

from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

from ...mdp.hardware import hardware_obs
from .v34b_cfg import PhysicsEnv
from .v37b_cfg import SupportCfg, SupportRunnerCfg


def previous_clock(step):
    # Manager advances after autoreset. Count down to ramp end at wall decision 270.
    return step + 119, step - 181, step - 187


def reset_obs(env):
    obs = hardware_obs(env)
    if not hasattr(env, "recorded_at"):
        return obs
    term = env.action_manager.get_term("joint_pos")
    first = env.recorded_at == env.common_step_counter
    term.velocity.copy_(torch.where(first[:, None], env.initial_obs[:, 19:29], term.velocity))
    term.encoder.copy_(
        torch.where(first[:, None], env.initial_obs[:, 9:19] + term._asset.data.default_joint_pos.torch, term.encoder)
    )
    return torch.where(first[:, None], env.initial_obs[:, :39], obs)


class RecoveryEnv(PhysicsEnv):
    def _load_starts(self):
        with np.load(Path(self.cfg.start_bank), allow_pickle=False) as data:
            self.bank = {
                key: torch.as_tensor(data[key], dtype=torch.float32, device=self.device)
                for key in ("step", "pos", "obs", "queue", "rotation", "hull")
            }
        self.recorded_at = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self.initial_obs = torch.zeros(self.num_envs, 43, device=self.device)
        self.recorded_step = torch.zeros_like(self.recorded_at)
        self.start_counts = torch.zeros(2, dtype=torch.long, device=self.device)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if not self.cfg.commands.base_velocity.random_start or not self.common_step_counter:
            return
        if not hasattr(self, "bank"):
            self._load_starts()
        all_ids = (
            torch.arange(self.num_envs, device=self.device, dtype=torch.int32)[env_ids]
            if isinstance(env_ids, slice)
            else env_ids
        )
        self.recorded_at[all_ids] = -1
        self.recorded_step[all_ids] = 0
        ids = all_ids[torch.rand(len(all_ids), device=self.device) < self.cfg.recovery_fraction].contiguous()
        self.start_counts[0] += len(all_ids)
        self.start_counts[1] += len(ids)
        if not len(ids):
            return
        b = self.bank
        idx = torch.randint(len(b["step"]), (len(ids),), device=self.device)
        k = b["step"][idx].long()
        x = b["obs"][idx]
        rot = b["rotation"][idx]
        c = self.command_manager.get_term("base_velocity")
        robot = c.robot
        d = robot.data
        term = self.action_manager.get_term("joint_pos")
        self.recorded_at[ids] = self.common_step_counter
        self.recorded_step[ids] = k
        self.initial_obs[ids] = x
        pose = d.default_root_pose.torch[ids].clone()
        pose[:, :2] = d.root_pos_w.torch[ids, :2]
        pose[:, 2] = 0.45
        pose[:, 3:] = rot
        robot.write_joint_state_to_sim_index(
            position=b["pos"][idx] - term.bias[ids], velocity=x[:, 19:29].contiguous(), env_ids=ids
        )
        robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
        omega = quat_apply(rot, x[:, :3])
        zero = torch.zeros_like(omega)
        robot.write_root_com_velocity_to_sim_index(root_velocity=torch.cat((zero, omega), 1), env_ids=ids)

        def feet(t):
            return t[ids][:, c.feet, None, :]

        offset = quat_apply(feet(d.body_link_quat_w.torch), b["hull"][None])
        z = feet(d.body_link_pos_w.torch)[..., 2] + offset[..., 2]
        bottom = z.amin((1, 2))
        pose[:, 2] += torch.rand_like(bottom) * 0.0005 - bottom
        speed = feet(d.body_link_lin_vel_w.torch) + torch.linalg.cross(feet(d.body_link_ang_vel_w.torch), offset)
        near = (z < bottom[:, None, None] + 0.002).float()
        grounded = -(speed * near[..., None]).sum((1, 2)) / near.sum((1, 2))[:, None]
        # Interior interpolation only. Both pure priors are reserved for external evaluation.
        free = torch.rand_like(zero) * zero.new_tensor([0.32, 0.44, 0.24]) + zero.new_tensor([-0.1, -0.22, -0.12])
        mix = 0.15 + 0.7 * torch.rand_like(bottom[:, None])
        velocity = grounded * mix + free * (1 - mix)
        robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
        robot.write_root_com_velocity_to_sim_index(root_velocity=torch.cat((velocity, omega), 1), env_ids=ids)
        term.weight[ids] = 0
        state = term._state()[ids]
        for hist in term.history:
            hist[ids] = state
        targets = b["queue"][idx]
        for j, buf in enumerate(term.pending):
            buf[ids] = targets[:, j]
        term.last_delta[ids] = targets[:, 0] - targets[:, 1]
        term._raw_actions[ids] = x[:, 29:39]
        c.goal[ids] = 0.18
        c.cancel[ids] = False
        c.ramp[ids] = 30
        c.phase_offset[ids] = 0
        c.age[ids], c.launch_age[ids], c.tick[ids] = previous_clock(k)
        c.reference[ids] = rot.new_tensor([0, 0, 0, 1])
        c.origin[ids] = d.root_pos_w.torch[ids]
        c.start_feet[ids] = d.body_link_pos_w.torch[ids][:, c.feet]


@configclass
class RecoveryCfg(SupportCfg):
    start_bank: str = "outputs/v37c/starts.npz"
    recovery_fraction: float = 0.25

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 5.0
        self.observations.policy.hardware.func = reset_obs


@configclass
class RecoveryRunnerCfg(SupportRunnerCfg):
    experiment_name = "argo_sim2real_v37c_recovery"
    max_iterations = 200

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 0.000025
