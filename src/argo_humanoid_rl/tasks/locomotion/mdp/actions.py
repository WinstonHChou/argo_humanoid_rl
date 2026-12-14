# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Custom action terms for sim-to-real deployment (control-step command delay)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING

import torch

from isaaclab.envs import ManagerBasedEnv
from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.utils import configclass
from isaaclab.utils.buffers import DelayBuffer


class DelayedJointPositionAction(JointPositionAction):
    """Joint position action term with randomized control-step command delay.

    Delays processed joint position targets by ``min_delay..max_delay`` policy steps
    while preserving Newton-native ``DCMotorCfg`` CUDA-graph execution.
    """

    cfg: DelayedJointPositionActionCfg

    def __init__(self, cfg: DelayedJointPositionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._delay_buffer = DelayBuffer(
            history_length=cfg.max_delay,
            batch_size=self.num_envs,
            device=self.device,
        )
        self._delayed_actions = torch.zeros_like(self._processed_actions)
        self.reset(None)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        num_envs = len(range(self.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)
        time_lags = torch.randint(
            low=self.cfg.min_delay,
            high=self.cfg.max_delay + 1,
            size=(num_envs,),
            dtype=torch.int,
            device=self.device,
        )
        self._delay_buffer.set_time_lag(time_lags, env_ids)
        self._delay_buffer.reset(env_ids)

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        self._delayed_actions = self._delay_buffer.compute(self._processed_actions)

    def apply_actions(self) -> None:
        self._asset.set_joint_position_target_index(target=self._delayed_actions, joint_ids=self._joint_ids)


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    """Configuration for :class:`DelayedJointPositionAction`."""

    class_type: type = DelayedJointPositionAction

    min_delay: int = 0
    """Minimum command lag in policy control steps (env.step_dt)."""

    max_delay: int = 0
    """Maximum command lag in policy control steps (env.step_dt)."""
