"""Post-mount V4.1B identification. Compare native actor with recorded target replay, no robot I/O."""

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import warp as wp
from eval_v41 import MUS, TASK, add_launcher_args, launch_simulation, resolve_task_config
from identify_v35 import Recorded
from report_v36a import physical

ROOT = Path("outputs/v41b/physical")
N = 1600


def pitch_play(q, radius_deg):
    """Counterfactual play on hip pitch only, never applied to hardware."""
    radius = np.deg2rad(radius_deg)
    out = q.copy()
    for i in range(1, len(q)):
        out[i, ::5] = np.clip(out[i - 1, ::5], q[i, ::5] - radius, q[i, ::5] + radius)
    return out


@torch.inference_mode()
def compare(env, *, play=False):
    u = env.unwrapped
    dev = u.device
    c = u.command_manager.get_term("base_velocity")
    d = c.robot.data
    b = u.action_manager.get_term("joint_pos")
    solver = u.sim.physics_manager._solver
    fr = wp.to_torch(solver.mjw_model.geom_friction)
    rot = wp.to_torch(solver.mjw_data.xmat)
    rows = physical("v41b_200_right60_1")
    assert [r["step"] for r in rows] == list(range(540))
    q = torch.tensor([r["q_applied_rad"] for r in rows], device=dev)
    stale = ~torch.tensor([r["servo_fresh"] for r in rows], device=dev)
    actor = torch.jit.load(
        "outputs/exported/argo_v41b_200_experimental/argo_v41b_200_right_support_30hz.jit.pt", map_location=dev
    ).eval()
    recorded = Recorded(b, q)
    native = b.process_actions
    mu = torch.tensor(MUS, device=dev).repeat_interleave(N // 5)
    z = torch.zeros(N, 10, device=dev)
    env.reset(seed=4151)
    env.step(z)
    original = fr.clone()
    ref = None
    cases = ["play0", "play0.6", "play1"] if play else ["closed", "replay", "low_torsion", "high_torsion"]
    for case in cases:
        if play:
            recorded.targets = torch.as_tensor(pitch_play(q.cpu().numpy(), float(case[4:])), device=dev)
        fr.copy_(original)
        b.process_actions = native
        obs, _ = env.reset(seed=4151)
        static = torch.cat(
            (
                b.bias,
                b.mount,
                b.delay.reshape(-1, 1),
                b.weight,
                b.rest,
                b.offset_xy,
                b.imu_phase,
                d.body_mass.torch,
                mu[:, None],
                fr[:, [6, 11], 1],
            ),
            1,
        ).clone()
        if ref is None:
            ref = static
        torch.testing.assert_close(static, ref, atol=0, rtol=0)
        bad = torch.zeros_like(mu, dtype=torch.bool)
        frames = []
        torsion = {"low_torsion": 0.001, "high_torsion": 0.014}.get(case)
        for k in range(540):
            fr[:, [0, 6, 11], 0] = mu[:, None]
            if torsion is not None:
                fr[:, [6, 11], 1] = torsion
            if k == 60 and case != "closed":
                b.process_actions = recorded
            if k >= 120:
                r = rot[:, [1, 6, 11]]
                yaw = torch.atan2(r[:, :, 1, 0], r[:, :, 0, 0])
                force = c.sensor.data.net_normal_forces_w.torch[:, c.sids, 2].abs()
                before = torch.cat((obs["policy"][:, :6], b.encoder, yaw, force, bad[:, None]), 1)
            if k + 1 < 540:
                b.stale.copy_(stale[k + 1].expand(N, -1))
            if k < 60 or case == "closed":
                x = torch.nn.functional.pad(obs["policy"][:, :39], (0, 4))
                x[:, 6:9] = 0
                x[:, 7] = rows[k]["support_command_s"]
                a = actor(x)
            else:
                recorded.k = k
                a = z
            obs, _, done, trunc, _ = env.step(a)
            gravity = d.projected_gravity_b.torch[:, 2]
            bad |= done | trunc | (gravity > -0.819152) | ~torch.isfinite(gravity)
            if k >= 120:
                frames.append(torch.cat((before, b.pending[0] if case == "closed" else q[k].expand(N, -1)), 1))
            if k in (179, 260, 420):
                contact = solver.mjw_data.contact
                size = int(wp.to_torch(solver.mjw_data.nacon)[0])
                pairs = wp.to_torch(contact.geom)[:size]
                use = (pairs == 0).any(1) & ((pairs == 6) | (pairs == 11)).any(1)
                idx = wp.to_torch(contact.worldid)[:size][use].long()
                values = wp.to_torch(contact.friction)[:size][use]
                assert len(idx) and torch.allclose(values[:, 0], mu[idx])
                if torsion is not None:
                    assert torch.allclose(values[:, 2], torch.full_like(values[:, 2], torsion))
        np.savez(
            ROOT / f"{case}.npz",
            frames=torch.stack(frames).cpu().numpy(),
            static=static.cpu().numpy(),
            bad=bad.cpu().numpy(),
        )
        print(case, "alive", (~bad).sum().item(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--play", action="store_true", help="V4.2A paired recorded-target sensitivity")
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    if args.play:
        ROOT = Path("outputs/v42a/replay")
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.seed = 4151
    cfg.scene.num_envs = N
    cfg.episode_length_s = 20.0
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            compare(env, play=args.play)
        finally:
            env.close()
