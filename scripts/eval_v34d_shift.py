"""Stage A only. Independently generate nine positive decisions then cancel."""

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
    quat_apply,
    resolve_task_config,
    sole_vertices,
)
from eval_v34b import TASK


@torch.inference_mode()
def run(env, path, seed, ramp):
    u = env.unwrapped
    dev = u.device
    d = u.scene["robot"].data
    cmd = u.command_manager.get_term("base_velocity")
    term = u.action_manager.get_term("joint_pos")
    solver = u.sim.physics_manager._solver
    friction = wp.to_torch(solver.mjw_model.geom_friction)[:, :, 0]
    mu = torch.tensor(MUS, device=dev).repeat_interleave(64).repeat(3)
    hull = torch.tensor(sole_vertices(), device=dev, dtype=torch.float32)
    actor = (
        ExportableArgoActor(torch.load(path, weights_only=False, map_location="cpu")["actor_state_dict"]).to(dev).eval()
    )
    assert actor.obs_dim == 43
    obs, _ = env.reset(seed=seed)
    static = torch.cat((term.bias, term.delay, term.mount, term.offset_xy, term.weight, term.rest), 1).clone()
    samples = []
    frames = []
    failed = torch.zeros(3 * N, device=dev, dtype=torch.bool)

    def record():
        force = cmd.sensor.data.net_normal_forces_w.torch[:, cmd.sids, 2].abs()
        pos = d.body_link_pos_w.torch[:, [5, 10]]
        rot = d.body_link_quat_w.torch[:, [5, 10]]
        verts = pos[:, :, None, :] + quat_apply(rot[:, :, None, :], hull[None])
        travel = (pos[:, :, :2] - start).norm(dim=2)
        samples.append(torch.cat((force, verts[..., 2].amin(2), travel), 1))

    for k in range(720):
        friction[:, [0, 6, 11]] = mu[:, None]
        if k == 179:
            start = d.body_link_pos_w.torch[:, [5, 10], :2].clone()
            u.recorder_manager.record_post_physics_decimation_step = record
        if k == 219:
            u.recorder_manager.record_post_physics_decimation_step = lambda: None
        x = torch.nn.functional.pad(obs["policy"][:, :39], (0, 4))
        x[:, 6:9] = 0
        if 180 <= k < 189:
            x[N:, 6] = 0.20 * (k - 179) / ramp
            x[N:, 41] = (k - 179) / 39
            x[N : 2 * N, 42] = 1
            x[2 * N :, 42] = -1
        obs, _, done, trunc, _ = env.step(actor(x))
        tilt = torch.rad2deg(torch.acos((-d.projected_gravity_b.torch[:, 2]).clamp(-1, 1)))
        failed |= done | trunc | (tilt >= 35)
        frames.append(
            torch.stack((tilt, failed, term.saturated, (term.pending[0] - term.encoder).abs()[:, [1, 6]].amax(1)), 1)
        )
        if k == 187:
            data = solver.mjw_data
            size = int(wp.to_torch(data.nacon).item())
            c = data.contact
            pair = wp.to_torch(c.geom)[:size]
            foot = (pair == 0).any(1) & ((pair == 6) | (pair == 11)).any(1)
            ids = wp.to_torch(c.worldid)[:size][foot].long()
            assert ids.numel() and torch.allclose(wp.to_torch(c.friction)[:size, 0][foot], mu[ids])
    a = torch.stack(samples).reshape(40, 8, 3, N, 6).cpu().numpy()
    b = torch.stack(frames).reshape(720, 3, N, 4).cpu().numpy()
    assert np.isfinite(a).all() and np.isfinite(b).all()
    out = Path("outputs/v34d") / f"{seed}_{ramp}"
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out / path.stem, static=static.cpu().numpy(), samples=a, frames=b, source=str(path))
    print(path, "survived", N - b[-1, :, :, 1].sum(1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--seed", type=int, default=151)
    p.add_argument("--ramp", type=int, default=30)
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = 3 * N
    cfg.seed = args.seed
    cfg.episode_length_s = 26.0
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            run(env, args.path, args.seed, args.ramp)
        finally:
            env.close()
