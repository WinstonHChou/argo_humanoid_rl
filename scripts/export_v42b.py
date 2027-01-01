"""Export one reviewed native V4.2B candidate; package only after CPU verification."""

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import gymnasium as gym
import torch
from export_v41b import TASK, N, add_launcher_args, export, fixtures, launch_simulation, resolve_task_config

RUN = Path("logs/rsl_rl/argo_sim2real_v42b_reversal/2026-12-19_15-35-09_return60")
K = 319
SHA = "84f0fe669d52124c6831e15eba310fadcb84e0bdf00bc5f567f5d8318b507c4e"
SEED = 4223
OUT = Path(f"outputs/exported/argo_v42b_{K}_experimental")
BASE = f"argo_v42b_{K}_right_support_30hz"
CONTRACT = f"argo.v42b.{K}.support.right.v1"


def package():
    scripts = Path(__file__).parent
    meta = json.loads((OUT / "policy.json").read_text())
    assert meta["contract"] == CONTRACT and meta["source_sha256"] == SHA
    for name in ("support_v41b", "verify_v41b_offline"):
        text = (scripts / (name + ".py")).read_text().replace("argo.v41b.200.support.right.v1", CONTRACT)
        text = text.replace("support_v41b", "support_v42b").replace("B200", f"V4.2B {K}").replace("== 200", f"== {K}")
        text = text.replace("c7fa77684aba9bebe08bcf2e516f94e2297da3b3e5443591c11397ae6ec47d2b", meta["onnx_sha256"])
        assert "v41b" not in text and "B200" not in text
        (OUT / (name.replace("41b", "42b") + ".py")).write_text(text)
    (OUT / "README.md").write_text(Path("docs/v42b_transfer.md").read_text())
    subprocess.run(
        ["uv", "run", "--no-project", "--with", "onnxruntime", "python", "-B", "verify_v42b_offline.py"],
        cwd=OUT,
        check=True,
    )
    files = sorted(p for p in OUT.iterdir() if p.is_file())
    assert len(files) == 8
    sums = OUT / "SHA256SUMS"
    sums.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files))
    archive = OUT.with_suffix(".zip")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for p in [*files, sums]:
            z.write(p, p.name)
    print(archive, hashlib.sha256(archive.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    torch.set_num_threads(1)
    state = export(
        checkpoint=RUN / f"model_{K}.pt",
        digest=SHA,
        output=OUT,
        base=BASE,
        contract=CONTRACT,
        iteration=K,
        reversal=True,
    )
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.seed = SEED
    cfg.scene.num_envs = N * 4
    cfg.episode_length_s = 20.0
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            fixtures(env, state, output=OUT, base=BASE, seed=SEED)
        finally:
            env.close()
    package()
