"""Frozen Stage A diagnostics and optional V3.4C swing probes. No training or robot I/O."""

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from eval_v33_launch import (
    MUS,
    ExportableArgoActor,
    N,
    add_launcher_args,
    launch_simulation,
    resolve_task_config,
    sole_vertices,
)
from eval_v34b import TASK

from argo_humanoid_rl.tasks.locomotion.config.argo.v34c_cfg import startup_channels

PROBES = {
    "narrow6": 6,
    "narrow9": 9,
    "control": 9,
    "probe6": 6,
    "probe9": 9,
    "probe12": 12,
    "probe15": 15,
    "probe18": 18,
}

from argo_humanoid_rl.tasks.locomotion.config.argo.v34c_cfg import mirror

T = wp.to_torch
MODEL = Path("logs/rsl_rl/argo_sim2real_v34d_shift/2026-12-15_11-59-05_weight_shift/model_4600.pt")
MODES = [
    "base",
    "short",
    "long",
    "half",
    "slow",
    "mirror",
    "sync",
    "center",
    "free",
    "fastbus",
    "slowbus",
    "lowdrag",
    "highdrag",
    "slick",
    "grip",
]
DURATION = {"short": 6, "long": 12, "half": 15, "slow": 18}


class Balance:
    def __init__(self, solver, side):
        self.m = solver.mjw_model
        self.d = solver.mjw_data
        assert list(solver.mj_model.geom_bodyid) == list(range(12))
        self.ids = torch.arange(self.d.contact.geom.shape[0], device=side.device, dtype=torch.int32)
        self.w = wp.zeros(len(self.ids), dtype=wp.spatial_vector, device=str(side.device))
        self.side = side
        self.data = []

    def __call__(self):
        d = self.d
        mjw.subtree_vel(self.m, d)
        com = T(d.subtree_com)[:, 1]
        vel = T(d.subtree_linvel)[:, 1]
        mom = T(d.subtree_angmom)[:, 1]
        feet = T(d.xpos)[:, [6, 11]]
        if not self.data:
            self.origin = feet.mean(1).clone()
            axis = T(d.xmat)[:, 1, :2, 0]
            self.fwd = axis / axis.norm(dim=1, keepdim=True)
            self.lat = torch.stack((-self.fwd[:, 1], self.fwd[:, 0]), 1) * self.side[:, None]

        def project(v):
            return (v[:, :2] * self.lat).sum(1)

        foot = torch.where((self.side < 0)[:, None], feet[:, 1], feet[:, 0])
        cy = project(com - self.origin)
        vy = project(vel)
        fy = project(foot - self.origin)
        xcom = cy + vy * torch.sqrt(com[:, 2].clamp_min(0.01) / 9.81)
        c = d.contact
        mjw.contact_force(self.m, d, wp.from_torch(self.ids), True, self.w)
        pair = T(c.geom)
        mask = (self.ids < T(d.nacon)[0]) & (pair == 0).any(1)
        world = T(c.worldid)[mask].long()
        g = pair[mask]
        ft = T(self.w)[mask] * torch.where(g[:, :1] == 0, 1.0, -1.0)
        fz = ft[:, 2]
        pos = T(c.pos)[mask]
        r = pos[:, :2] - self.origin[world, :2]
        # Moment of the ground wrench about the z=0 plane, projected laterally.
        mxy = r * fz[:, None] - pos[:, 2:3] * ft[:, :2] + torch.stack((-ft[:, 4], ft[:, 3]), 1)
        parts = torch.stack(
            (
                fz * (g.sum(1) == 6),
                fz * (g.sum(1) == 11),
                (mxy * self.lat[world]).sum(1),
                (ft[:, :2] * self.lat[world]).sum(1),
            ),
            1,
        )
        w = com.new_zeros(len(com), 4).index_add_(0, world, parts)
        cop = w[:, 2] / w[:, :2].sum(1).clamp_min(1.0)
        s = torch.stack(
            (
                cy,
                vy,
                com[:, 2],
                fy,
                xcom,
                cop,
                w[:, 0],
                w[:, 1],
                w[:, 3],
                mom[:, 0],
                mom[:, 1],
                mom[:, 2],
                (foot - self.origin)[:, 2],
            ),
            1,
        )
        self.data.append(s)


@torch.inference_mode()
def run(env, args):
    u = env.unwrapped
    dev = u.device
    solver = u.sim.physics_manager._solver
    term = u.action_manager.get_term("joint_pos")
    d = u.scene["robot"].data
    actor = (
        ExportableArgoActor(torch.load(MODEL, weights_only=False, map_location="cpu")["actor_state_dict"])
        .to(dev)
        .eval()
    )
    if any(m in PROBES for m in args.modes):
        path = "logs/rsl_rl/argo_sim2real_v34c_launch/2026-12-15_03-23-56_prepared/model_4300.pt"
        walk = (
            ExportableArgoActor(torch.load(path, weights_only=False, map_location="cpu")["actor_state_dict"])
            .to(dev)
            .eval()
        )
        hull = torch.tensor(sole_vertices(), device=dev, dtype=torch.float32)
    fr = T(solver.mjw_model.geom_friction)
    orig = fr.clone()
    side = torch.ones(2 * N, device=dev)
    side[:N] = -1
    root = Path("outputs/v34d/balance") / str(args.seed)
    root.mkdir(parents=True, exist_ok=True)
    for mode in args.modes:
        duration = PROBES.get(mode, DURATION.get(mode, 9))
        fr.copy_(orig)
        term.cfg.polling = mode != "sync"
        torch.manual_seed(args.seed)
        obs, _ = env.reset(seed=args.seed)
        mu = torch.tensor(MUS, device=dev).repeat_interleave(64).repeat(2)
        if mode in ("slick", "grip"):
            mu.fill_(0.4 if mode == "slick" else 1.8)
        static = torch.cat(
            (term.bias, term.delay, term.mount, term.offset_xy, term.weight, term.rest, fr[:, [6, 11], 1]), 1
        ).clone()
        if mode == "center":
            term.offset_xy.zero_()
        if mode == "free":
            term.weight.zero_()
        if mode in ("fastbus", "slowbus"):
            term.delay.fill_(6 if mode == "fastbus" else 12)
        recorder = Balance(solver, side)
        failed = torch.zeros_like(side, dtype=torch.bool)
        log = []
        for k in range(180 + duration + (30 if mode in PROBES else 15)):
            fr[:, [0, 6, 11], 0] = mu[:, None]
            if mode in ("lowdrag", "highdrag"):
                fr[:, [6, 11], 1] = 0.001 if mode == "lowdrag" else 0.014
            if k == 177:
                u.recorder_manager.record_post_physics_decimation_step = recorder
            age = k - 180
            x = torch.nn.functional.pad(obs["policy"][:, :39], (0, 4))
            x[:, 6:9] = 0
            if 0 <= age < duration:
                x[:, 6] = 0.2 * (age + 1) / 30
                x[:, 41] = (age + 1) * 9 / (39 * duration)
                x[:, 42] = -side
            if age == 0:
                start = d.body_link_pos_w.torch[:, [5, 10]].clone()
            if mode in PROBES and age >= duration:
                x[:, 6] = 0.2 * min(age + 1, 30) / 30
                x[:, 39:] = startup_channels(
                    torch.full_like(side, age - duration + 9, dtype=torch.long), (side > 0).long() * 15
                )
            a = (
                walk(x)
                if mode == "control" or (mode.startswith("narrow") and age < 0) or (mode in PROBES and age >= duration)
                else actor(x)
            )
            reflected = mirror(actor(mirror(x)))
            obs, _, done, trunc, _ = env.step(reflected if mode == "mirror" else a)
            tilt = torch.rad2deg(torch.acos((-d.projected_gravity_b.torch[:, 2]).clamp(-1, 1)))
            failed |= done | trunc | (tilt >= 35)
            if age >= -3:
                error = (term.pending[0] - term.encoder).abs()[:, [1, 6]].amax(1)
                row = torch.stack((tilt, failed, term.saturated, error, (a - reflected).abs().amax(1) * 0.25), 1)
                if mode in PROBES:
                    pos = d.body_link_pos_w.torch[:, [5, 10]]
                    rot = d.body_link_quat_w.torch[:, [5, 10]]
                    from isaaclab.utils.math import quat_apply

                    gap = (pos[:, :, None, :] + quat_apply(rot[:, :, None, :], hull[None]))[..., 2].amin(-1)
                    dx = ((pos - (start if age >= 0 else pos))[:, :, :2] * recorder.fwd[:, None, :]).sum(2)
                    row = torch.cat((row, gap, dx), 1)
                log.append(row)
            if age == duration - 1:
                data = solver.mjw_data
                c = data.contact
                n = int(T(data.nacon).item())
                pair = T(c.geom)[:n]
                mask = (pair == 0).any(1) & ((pair == 6) | (pair == 11)).any(1)
                ids = T(c.worldid)[:n][mask].long()
                cf = T(c.friction)[:n][mask]
                assert len(ids) and torch.allclose(cf[:, 0], mu[ids])
                if mode in ("lowdrag", "highdrag"):
                    assert torch.allclose(cf[:, 2], fr[ids, 6, 1])
        u.recorder_manager.record_post_physics_decimation_step = lambda: None
        samples = torch.stack(recorder.data).cpu().numpy()
        frames = torch.stack(log).cpu().numpy()
        assert len(samples) == len(frames) * 8 and np.isfinite(samples).all()
        np.savez_compressed(root / mode, static=static.cpu().numpy(), samples=samples, frames=frames, duration=duration)
        print(
            "DONE",
            mode,
            "survive",
            int((~failed).sum()),
            "height",
            np.median(samples[0, :, 2]),
            "fz",
            np.median(samples[0, :, 6:8].sum(1)),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=151)
    p.add_argument("--modes", nargs="+", choices=MODES + ["weak"] + list(PROBES), default=MODES)
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = 2 * N
    cfg.seed = args.seed
    cfg.episode_length_s = 26.0
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    if "weak" in args.modes:
        assert args.modes == ["weak"]
        from argo_humanoid_rl.tasks.locomotion.config.argo.v33c_load_cfg import LoadEvents

        cfg.events.hip_response = LoadEvents().hip_response
        roll = cfg.scene.robot.actuators["hip_roll"]
        roll.saturation_effort = roll.actuator_effort_limit = 2.8
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            run(env, args)
        finally:
            env.close()
