"""Exercise actual same-step autoresets with mixed and ordinary cohorts."""

import argparse
import sys

import gymnasium as gym
import torch
from eval_v36b import add_launcher_args, launch_simulation, quat_apply, resolve_task_config

from argo_humanoid_rl.tasks.locomotion.config.argo.v34c_cfg import startup_channels

TASK = "ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.7C-Recovery"


@torch.inference_mode()
def check(env):
    u = env.unwrapped
    obs, _ = env.reset(seed=3771)
    c = u.command_manager.get_term("base_velocity")
    term = u.action_manager.get_term("joint_pos")
    d = c.robot.data
    model = torch.jit.load("outputs/exported/argo_sim2real_v34g_30hz.jit.pt", map_location=u.device).eval()
    steps = []
    peak = 0.0
    for _ in range(320):
        obs, _, done, trunc, _ = env.step(model(obs["policy"]))
        assert obs["policy"].shape == (512, 43) and obs["critic"].shape == (512, 46)
        if not hasattr(u, "bank"):
            continue
        mask = u.recorded_at == u.common_step_counter
        if mask.any():
            x = u.initial_obs[mask]
            k = u.recorded_step[mask]
            steps.extend(k.tolist())
            peak = max(peak, (obs["policy"][mask] - x).abs().max().item())
            assert not (mask & ~(done | trunc)).any()
            torch.testing.assert_close(c.tick[mask], k - 186)
            torch.testing.assert_close(c.vel_command_b[mask], x[:, 6:9])
            torch.testing.assert_close(term.raw_actions[mask], x[:, 29:39])
            torch.testing.assert_close(
                term.pending[0][mask], u.bank["queue"][torch.cdist(x, u.bank["obs"]).argmin(1), 0]
            )
            rot = d.body_link_quat_w.torch[mask][:, c.feet]
            pos = d.body_link_pos_w.torch[mask][:, c.feet]
            z = (pos[:, :, None] + quat_apply(rot[:, :, None], u.bank["hull"][None]))[..., 2].amin((1, 2))
            assert z.min() > -0.0001 and z.max() < 0.0006, (z.min(), z.max())
        current = u.recorded_step > 0
        if current.any():
            k = u.recorded_step[current] + u.common_step_counter - u.recorded_at[current]
            age = torch.where(k < 270, k - 180, -1)
            torch.testing.assert_close(obs["policy"][current, 39:], startup_channels(age, torch.zeros_like(age), 6))
            torch.testing.assert_close(obs["policy"][current, 6], 0.006 * (270 - k).clamp(0, 30).float())
    print("reset counts", u.start_counts, "steps", sorted(set(steps)), "peak", peak)
    assert peak < 1e-6 and len(steps) > 100 and not {224, 231}.intersection(steps)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.seed = 3771
    cfg.scene.num_envs = 512
    cfg.commands.base_velocity.random_start = True
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            check(env)
        finally:
            env.close()
