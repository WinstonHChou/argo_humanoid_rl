"""Compare Stage 1 actuator and landing demands on a fresh, common seed."""

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import warp as wp
from eval_v33_launch import (
    MUS,
    ExportableArgoActor,
    N,
    add_launcher_args,
    launch_simulation,
    phase_vector,
    profile,
    quat_apply,
    quat_apply_inverse,
    resolve_task_config,
    sole_vertices,
    yaw_quat,
)
from eval_v34b import TASK
from eval_v34b_transfer import prep_length

from argo_humanoid_rl.tasks.locomotion.config.argo.v34c_cfg import startup_channels


@torch.inference_mode()
def run(env, paths, seed, output=Path("outputs/v34b/motion"), speed=0.2):
    u = env.unwrapped
    dev = u.device
    term = u.action_manager.get_term("joint_pos")
    d = u.scene["robot"].data
    cmd = u.command_manager.get_term("base_velocity")
    solver = u.sim.physics_manager._solver
    mu = torch.tensor(MUS, device=dev).repeat_interleave(64)
    friction = wp.to_torch(solver.mjw_model.geom_friction)[:, :, 0]
    hull = torch.tensor(sole_vertices(), device=dev, dtype=torch.float32)
    root = (output if speed == 0.20 else output / f"vx{speed:.2f}") / str(seed)
    root.mkdir(parents=True, exist_ok=True)
    baseline = None

    def record():
        force = cmd.sensor.data.net_normal_forces_w.torch[:, cmd.sids, 2].abs()
        pos = d.body_link_pos_w.torch[:, [5, 10]]
        rot = d.body_link_quat_w.torch[:, [5, 10]]
        h = (pos[:, :, None, :] + quat_apply(rot[:, :, None, :], hull[None]))[..., 2].amin(-1)
        power = (d.applied_torque.torch * d.joint_vel.torch).abs().sum(1)
        samples.append(torch.cat((force, h, power[:, None]), 1))

    for path in paths:
        actor = (
            ExportableArgoActor(torch.load(path, weights_only=False, map_location="cpu")["actor_state_dict"])
            .to(dev)
            .eval()
        )
        prep = prep_length(path, actor)
        obs, _ = env.reset(seed=seed)
        static = torch.cat((term.bias, term.delay, term.mount, term.offset_xy, term.weight, term.rest), 1).clone()
        if baseline is not None:
            torch.testing.assert_close(static, baseline, rtol=0, atol=0)
        baseline = static
        failed = torch.zeros(N, dtype=torch.bool, device=dev)
        frames = []
        samples = []
        for k in range(450):
            friction[:, [0, 6, 11]] = mu[:, None]
            if k == 176:
                u.recorder_manager.record_post_physics_decimation_step = record
            if k == 180:
                origin = d.root_pos_w.torch.clone()
                ref = yaw_quat(d.root_quat_w.torch)
            x = obs["policy"]
            x[:, 6] = profile(k, True) * (speed / 0.20)
            age = torch.full((N,), max(k - 180, -1), device=dev)
            if actor.obs_dim == 43:
                x = torch.cat((x[:, :39], startup_channels(age, torch.zeros_like(age), prep)), 1)
            else:
                x[:, 39:] = phase_vector(age, 30)
            prev = term.pending[0]
            obs, _, done, trunc, _ = env.step(actor(x))
            failed |= done | trunc | (d.projected_gravity_b.torch[:, 2] > -0.819152)
            if k < 176:
                continue
            before = (prev + (term.processed_actions - prev).clamp(-0.35, 0.35)).clamp(term.lower, term.upper)
            proj = (term.pending[0] - before).abs().amax(1)
            error = (term.pending[0] - term.encoder).abs()[:, [1, 6]]
            delta = (
                quat_apply_inverse(ref, d.root_pos_w.torch - origin)
                if k >= 180
                else torch.zeros_like(d.root_pos_w.torch)
            )
            frames.append(
                torch.cat(
                    (term.pending[0], d.root_ang_vel_b.torch, proj[:, None], error, delta[:, :2], failed[:, None]), 1
                )
            )
        u.recorder_manager.record_post_physics_decimation_step = lambda: None
        a = torch.stack(frames).cpu().numpy()
        s = torch.stack(samples).cpu().numpy()
        assert len(s) == 8 * len(a) and np.isfinite(s).all() and np.isfinite(a).all()
        print(
            path.stem,
            "survive",
            N - int(a[-1, :, -1].sum()),
            "force, height and power peaks",
            s.max((0, 1)),
            flush=True,
        )
        np.savez(root / (path.stem + ".npz"), frames=a, samples=s, static=static.cpu().numpy(), prep_ticks=prep)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--output", type=Path, default=Path("outputs/v34b/motion"))
    p.add_argument("--seed", type=int, default=417)
    p.add_argument("--speed", type=float, choices=[0.16, 0.18, 0.20], default=0.20)
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = N
    cfg.seed = args.seed
    cfg.episode_length_s = 20.0
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            run(env, args.paths, args.seed, args.output, args.speed)
        finally:
            env.close()


if __name__ == "__main__":
    main()
