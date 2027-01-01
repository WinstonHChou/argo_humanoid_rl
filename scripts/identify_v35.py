"""V3.5A: open-loop replay of the 5920 physical walk. No robot I/O or policy feedback."""

import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import warp as wp
from eval_v33_launch import add_launcher_args, launch_simulation, quat_apply, resolve_task_config, sole_vertices
from eval_v34b import TASK

START, FIRST, END = 100, 160, 259
CASES = {"d4": 4, "d6": 6, "d8": 8, "d10": 10, "d12": 12, "d14": 14, "clean": 8, "low": 8, "high": 8}


def load_log(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows = [r for r in rows if r["record_type"] == "step"]
    assert [r["step"] for r in rows] == list(range(END))
    fields = (
        "joint_pos_rad q_applied_rad joint_fresh servo_fresh projected_gravity base_ang_vel "
        "base_quat_wxyz base_lin_acc t_s obs raw_action"
    )
    raw = {key: np.array([r[key] for r in rows]) for key in fields.split()}
    assert raw["obs"].shape == (END, 43) and raw["obs"][179, 6] == 0 and raw["obs"][180, 6] > 0
    return raw


class Recorded:
    """Replace only target generation. Keep the physics queue, external loads and timed sampling."""

    def __init__(self, term, targets):
        self.term = term
        self.targets = targets
        self.k = START

    def __call__(self, actions):
        t = self.term
        t.substep = 0
        t.queue = self.targets[self.k - 2 : self.k + 1].flip(0)[:, None, :].expand(-1, len(actions), -1)
        t._loads()


@torch.inference_mode()
def run(env, args):
    u = env.unwrapped
    dev = u.device
    term = u.action_manager.get_term("joint_pos")
    cmd = u.command_manager.get_term("base_velocity")
    assert u.cfg.decimation == 8 and abs(u.physics_dt - 1 / 240) < 1e-8
    n = u.num_envs
    d = cmd.robot.data
    solver = u.sim.physics_manager._solver
    fr = wp.to_torch(solver.mjw_model.geom_friction)
    raw = load_log(args.log)
    hull = torch.tensor(sole_vertices(), device=dev, dtype=torch.float32)
    recorded = Recorded(term, torch.tensor(raw["q_applied_rad"], device=dev, dtype=torch.float32))
    term.process_actions = recorded
    stale = torch.tensor(~raw["servo_fresh"], device=dev)
    zeros = torch.zeros(n, 10, device=dev)
    mu = torch.tensor([0.4, 0.7, 1.0, 1.4, 1.8], device=dev).repeat_interleave(n // 5)
    ref = None
    orig = fr.clone()
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "physical.npz", **raw)

    def record():
        force = cmd.sensor.data.net_normal_forces_w.torch[:, cmd.sids, 2].abs()
        pos = d.body_link_pos_w.torch[:, cmd.feet]
        rot = d.body_link_quat_w.torch[:, cmd.feet]
        gap = (pos[:, :, None, :] + quat_apply(rot[:, :, None, :], hull[None]))[..., 2].amin(-1)
        samples.append(torch.cat((force, gap, d.root_ang_vel_b.torch), 1))

    for name in args.cases:
        fr.copy_(orig)
        obs, _ = env.reset(seed=args.seed)
        term.delay.fill_(CASES[name])
        failed = torch.zeros(n, dtype=torch.bool, device=dev)
        static = torch.cat(
            (term.bias, term.mount, term.offset_xy, term.weight, term.rest, term.imu_phase, fr[:, [6, 11], 1]), 1
        ).clone()
        if ref is None:
            ref = static
        torch.testing.assert_close(static, ref, atol=0, rtol=0)
        samples = []
        log = []
        torsion = {"low": 0.001, "high": 0.014}.get(name)
        for k in range(START, END):
            recorded.k = k
            fr[:, [0, 6, 11], 0] = mu[:, None]
            if torsion is not None:
                fr[:, [6, 11], 1] = torsion
            if k == FIRST:
                u.recorder_manager.record_post_physics_decimation_step = record
            if k >= FIRST:
                q = d.root_quat_w.torch
                axis = torch.zeros_like(q[:, :3])
                axis[:, 0] = 1
                v = quat_apply(q, axis)
                yaw = torch.atan2(v[:, 1], v[:, 0])
                log.append(
                    torch.cat(
                        (term.encoder, obs["policy"][:, :6], yaw[:, None], failed[:, None], term.extra.float()), 1
                    )
                )
                if name != "clean" and not raw["joint_fresh"][k].all():
                    held = ~raw["joint_fresh"][k]
                    assert torch.equal(log[-1][~failed][:, :10][:, held], log[-2][~failed][:, :10][:, held])
            # Observations at k were sampled at the end of k-1. Extra command latency remains latched for k.
            if name != "clean" and k + 1 < END:
                term.stale.copy_(stale[k + 1].expand(n, -1))
            obs, _, done, trunc, _ = env.step(zeros)
            failed |= done | trunc | (d.projected_gravity_b.torch[:, 2] > -0.819152)
            if k in (180, 192, 240):
                data = solver.mjw_data
                c = data.contact
                size = int(wp.to_torch(data.nacon).item())
                pair = wp.to_torch(c.geom)[:size]
                mask = (pair == 0).any(1) & ((pair == 6) | (pair == 11)).any(1)
                ids = wp.to_torch(c.worldid)[:size][mask].long()
                cf = wp.to_torch(c.friction)[:size][mask]
                assert len(ids) and torch.allclose(cf[:, 0], mu[ids])
                if torsion is not None:
                    assert torch.allclose(cf[:, 2], torch.full_like(cf[:, 2], torsion))
        u.recorder_manager.record_post_physics_decimation_step = lambda: None
        a = torch.stack(log).cpu().numpy()
        b = torch.stack(samples).cpu().numpy()
        assert len(b) == 8 * len(a) and np.isfinite(a).all() and np.isfinite(b).all()
        np.savez_compressed(
            args.out / name,
            frames=a,
            samples=b,
            static=static.cpu().numpy(),
            mu=mu.cpu().numpy(),
            seed=args.seed,
            delay=CASES[name],
            first=FIRST,
        )
        print(name, "valid at 180/200/215/230/240/258", n - a[[20, 40, 55, 70, 80, 98], :, 17].sum(1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log", type=Path, default=Path("../../logs/walk_v34g_018_pla.jsonl"))
    p.add_argument("--out", type=Path, default=Path("outputs/v35a/151"))
    p.add_argument("--seed", type=int, default=151)
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = 320
    cfg.seed = args.seed
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    cfg.actions.joint_pos.drop_prob = 0.0
    cfg.actions.joint_pos.burst_prob = 0.0
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            run(env, args)
        finally:
            env.close()
