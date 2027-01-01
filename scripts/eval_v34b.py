"""Closed-loop historical launch and optional recorded-target replay; no robot I/O."""

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import warp as wp
from diagnose_v2_gait import add_launcher_args, sole_vertices

from isaaclab.app import launch_simulation
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

from isaaclab_tasks.utils import resolve_task_config

import argo_humanoid_rl.tasks  # noqa: F401
from argo_humanoid_rl.tasks.locomotion.mdp.gait import phase_vector

TASK = "ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.4B-Physics"


@torch.inference_mode()
def evaluate(env, args):
    u = env.unwrapped
    d = u.scene["robot"].data
    term = u.action_manager.get_term("joint_pos")
    cmd = u.command_manager.get_term("base_velocity")
    dev = u.device
    solver = u.sim.physics_manager._solver
    actor = torch.jit.load("outputs/exported/argo_sim2real_v33b_30hz.jit.pt", map_location=dev).eval()
    hw = np.load("outputs/v34a/replay.npz")
    targets = torch.tensor(hw["target"], device=dev, dtype=torch.float32)
    hull = torch.tensor(sole_vertices(), device=dev, dtype=torch.float32)
    n = args.n
    count = n * 4
    obs, _ = env.reset(seed=args.seed)
    assert obs["policy"].shape == (count, 41) and obs["critic"].shape == (count, 44)
    assert solver.mj_model.geom_condim[6] == 4
    print(
        "groups", u.scene["robot"].actuators._group_joint_indices, "physics decimation", u._physics_handles_decimation
    )
    failed = torch.zeros(count, device=dev, dtype=torch.bool)
    records = []
    static = torch.cat((term.delay, term.bias, term.mount, term.offset_xy, term.weight, term.rest), 1).clone()
    for k in range(270):
        x = obs["policy"]
        vx = 0.2 * max(0, min(k - 179, 270 - k, 30)) / 30
        x[:, 6] = vx
        x[:, 39:] = phase_vector(torch.full((count,), k - 180 if vx > 0 else -1, device=dev), 30)
        a = actor(x)
        # Three extra groups receive the recorded targets instead of policy output.
        a[n:] = (targets[min(k, len(targets) - 1)].repeat_interleave(n, 0) - term._offset[n:]) / 0.25
        if k == 180:
            origin = d.root_pos_w.torch.clone()
            ref = yaw_quat(d.root_quat_w.torch)
        if k >= 160:
            pos = d.body_link_pos_w.torch[:, [5, 10]]
            rot = d.body_link_quat_w.torch[:, [5, 10]]
            h = (pos[:, :, None, :] + quat_apply(rot[:, :, None, :], hull[None]))[..., 2].amin(-1)
            force = cmd.sensor.data.net_normal_forces_w.torch[:, cmd.sids, 2].abs()
            if k >= 180:
                delta = quat_apply_inverse(ref, d.root_pos_w.torch - origin)
                forward = torch.zeros_like(delta)
                forward[:, 0] = 1
                direction = quat_apply_inverse(ref, quat_apply(yaw_quat(d.root_quat_w.torch), forward))
                yaw = torch.atan2(direction[:, 1], direction[:, 0])
            else:
                delta = torch.zeros_like(d.root_pos_w.torch)
                yaw = delta[:, 0]
            records.append(
                torch.cat(
                    (
                        term.encoder,
                        d.projected_gravity_b.torch,
                        d.root_ang_vel_b.torch,
                        force,
                        failed[:, None],
                        h,
                        x[:, 3:6],
                        yaw[:, None],
                        delta,
                        term.stale.sum(1, keepdim=True),
                    ),
                    1,
                )
            )
        obs, _, done, trunc, _ = env.step(a)
        assert term.substep == 8
        failed |= done | trunc | (d.projected_gravity_b.torch[:, 2] > -0.819152)
        if k in (180, 186, 205):
            data = solver.mjw_data
            size = int(wp.to_torch(data.nacon).item())
            c = data.contact
            pair = wp.to_torch(c.geom)[:size]
            foot = (pair == 0).any(1) & ((pair == 6) | (pair == 11)).any(1)
            twist = wp.to_torch(c.friction)[:size, 2][foot]
            assert twist.numel() and (wp.to_torch(c.dim)[:size][foot] == 4).all()
            print(
                "frame",
                k,
                "torsion",
                twist.min().item(),
                twist.max().item(),
                "target error",
                float((term.pending[0][n:] - targets[k].repeat_interleave(n, 0)).abs()[~failed[n:]].max()),
            )
    data = torch.stack(records).cpu().numpy().reshape(len(records), 4, n, -1)
    assert np.isfinite(data).all()
    root = Path("outputs/v34b")
    root.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        root / f"{args.profile}_{args.seed}_{n}.npz",
        data=data,
        static=static.cpu().numpy(),
        survived=(~failed).cpu().numpy().reshape(4, n),
    )
    print("closed-loop survivors", (~failed[:n]).sum().item(), "of", n)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--seed", type=int, default=151)
    p.add_argument(
        "--profile", choices=["timing", "poll", "load", "mass", "full", "fault", "nominal"], default="nominal"
    )
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.seed = args.seed
    cfg.scene.num_envs = args.n * 4
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    action = cfg.actions.joint_pos
    action.polling = action.imu_timing = args.profile != "timing"
    action.mass_bias = args.profile in ("mass", "full", "fault", "nominal")
    action.tether = args.profile in ("full", "fault", "nominal")
    action.burst_prob = 0.002 if args.profile == "fault" else 0.0
    if args.profile in ("load", "mass", "full", "fault"):
        from argo_humanoid_rl.tasks.locomotion.config.argo.v33c_load_cfg import LoadEvents

        cfg.events.hip_response = LoadEvents().hip_response
        roll = cfg.scene.robot.actuators["hip_roll"]
        roll.saturation_effort = roll.actuator_effort_limit = 2.8
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            evaluate(env, args)
        finally:
            env.close()


if __name__ == "__main__":
    main()
