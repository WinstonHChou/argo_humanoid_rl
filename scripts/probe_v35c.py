"""Snapshot the Isaac Lab Newton/MJWarp model after the first startup synchronization."""

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import warp as wp
from eval_v33_launch import add_launcher_args, launch_simulation, resolve_task_config
from eval_v34b import TASK


def snapshot(u, out):
    solver = u.sim.physics_manager._solver
    model = solver.mjw_model
    robot = u.scene["robot"]
    print(robot.body_names, robot.joint_names)
    print("MJ", solver.mj_model.body_parentid, solver.mj_model.jnt_bodyid)
    data = {}
    for field in [
        "body_mass",
        "body_ipos",
        "body_iquat",
        "body_inertia",
        "dof_armature",
        "body_pos",
        "body_quat",
        "jnt_axis",
    ]:
        v = wp.to_torch(getattr(model, field)).cpu().numpy().copy()
        print(field, v.shape, v[0] if v.ndim >= 3 or field in ("body_mass", "dof_armature") else v)
        data[field] = v
    data["names"] = robot.body_names
    data["joints"] = robot.joint_names
    data["parents"] = solver.mj_model.body_parentid
    data["jnt_bodyid"] = solver.mj_model.jnt_bodyid
    np.savez(out, **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/v35c/live.npz"))
    add_launcher_args(parser)
    args = parser.parse_args()
    sys.argv = sys.argv[:1]
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = 320
    cfg.seed = 151
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            with torch.inference_mode():
                env.reset(seed=151)
                env.step(torch.zeros(320, 10, device=env.unwrapped.device))
                snapshot(env.unwrapped, args.out)
        finally:
            env.close()
