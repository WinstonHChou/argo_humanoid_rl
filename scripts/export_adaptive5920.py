"""Package the pinned G actor plus the simulation-tested D clock, not the E weights."""

import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch
from adaptive5920 import CENTER, CONTRACT, PRECISION
from export_onnx import ExportableArgoActor
from report_v36a import physical

from argo_humanoid_rl.tasks.locomotion.config.argo.v34c_cfg import startup_channels
from argo_humanoid_rl.tasks.locomotion.config.argo.v36d_cfg import Timing

ROOT = Path("outputs/exported")
BASE = ROOT / "argo_sim2real_v34g_30hz"
PIN = {
    ".json": "e34e25a292f98c90b5ac94b459a170b5a4204dbea2ed1f93cba3814d67cb92ab",
    ".onnx": "8be9b48e0f3b95529398fedbf93a42da8144106b1a5823b0fdde1754ff9d0fa6",
    ".jit.pt": "c36393fe27abb18c81165e4a1eb03acc14f9d285a08e862ebff1a0fd959dec63",
    ".parity.npz": "b238cc260907d2b813c4774e13f51668b22190c2704028f47e78e3b952375cb8",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def fixture(folder, meta):
    path = Path(meta["source_checkpoint"])
    assert digest(path) == meta["source_sha256"]
    actor = ExportableArgoActor(torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"]).eval()
    jit = torch.jit.load(str(folder / meta["torchscript_file"]), map_location="cpu").eval()
    with np.load(BASE.with_suffix(".parity.npz")) as z:
        raw = torch.from_numpy(z["obs"].reshape(720, 4, 43))
    # First four original streams, ten synthetic boundary responses, one physical gyro prefix.
    obs = raw[:, [0, 1, 2, 3] + [1] * 11].clone()
    rows = physical("walk_v34g_018_pla")
    obs[180:187, -1, :3] = torch.tensor([r["obs"][:3] for r in rows[180:187]])
    for j in range(10):
        obs[182:184, 4 + j, 0] = float(CENTER[0])
        obs[185:187, 4 + j, 0] = float(CENTER[1])
        obs[183:187, 4 + j, 2] = float(CENTER[2] + (4 + j / 2) / np.sqrt(PRECISION[2, 2]))
    # Exercise cancellation, second start after rest, and interruption during extended prep.
    obs[350:440, 4:14, 6] = obs[180:270, 1:2, 6]
    obs[190:270, 12, 6] = 0.0
    n = obs.shape[1]
    timer = Timing(torch.zeros(n))
    wall = torch.full((n,), -1, dtype=torch.long)
    side = torch.zeros_like(wall)
    last = torch.zeros(n, 10)
    ages = []
    delays = []
    actions = []
    for x in obs:
        wall = torch.where(x[:, 6] > 0, wall + 1, -1)
        age = timer.update(wall, side, x[:, :3])
        x[:, 39:] = startup_channels(age, side, 6)
        x[:, 29:39] = last
        y = actor(x)
        last = y.clip(-4, 4)
        ages.append(age)
        delays.append(timer.delay.clone())
        actions.append(y)
    y = torch.stack(actions)
    ds = torch.stack(delays)
    assert ds[186, 4:].tolist() == list(range(10)) + [9]
    pred = jit(obs.reshape(-1, 43)).reshape_as(y)
    torch.testing.assert_close(pred, y, rtol=0, atol=1e-5)
    np.savez_compressed(
        folder / meta["parity_file"],
        obs=obs.numpy(),
        actions=y.numpy(),
        age=torch.stack(ages).numpy(),
        delay=ds.numpy(),
    )
    return dict(
        samples=int(obs.shape[0] * n), jit_vs_source=float((pred - y).abs().max()), recorded_gyro_delay=int(ds[186, -1])
    )


def export():
    for ext, sha in PIN.items():
        if digest(BASE.with_suffix(ext)) != sha:
            raise ValueError(f"Unexpected G source: {ext}")
    meta = json.loads(BASE.with_suffix(".json").read_text())
    meta["source_task"] = meta.pop("task")
    meta["task"] = "Argo-Adaptive5920-Experimental"
    meta["contract"] = CONTRACT
    meta["status"] = "experimental_not_qualified_for_walking"
    meta["onnx_file"] = "adaptive5920.onnx"
    meta["torchscript_file"] = "adaptive5920.jit.pt"
    meta["parity_file"] = "adaptive5920.parity.npz"
    clock = meta["gait_clock"]
    clock.pop("qualified_plateau_m_s")
    clock.pop("qualified_ramp_steps")
    clock.update(
        advance=("Use adaptive5920.AdaptiveClock.step(vx,obs[:3]) once BEFORE inference. "
                 "age is effective, not wall_age."),
        implementation="adaptive5920.py",
        external_to_graph=True,
        nominal_preparation_steps=clock.pop("preparation_steps"),
        extra_steps=[0, 9],
        decision_wall_age=6,
        center=CENTER.tolist(),
        precision=PRECISION.tolist(),
        tested_plateau_m_s=0.18,
        tested_ramp_steps=30,
    )
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp)
        for ext in (".onnx", ".jit.pt"):
            (folder / ("adaptive5920" + ext)).write_bytes(BASE.with_suffix(ext).read_bytes())
        for file in ("adaptive5920.py", "verify_adaptive5920.py"):
            (folder / file).write_bytes(Path("scripts", file).read_bytes())
        (folder / "README.md").write_bytes(Path("docs/adaptive5920_transfer.md").read_bytes())
        meta["verification"]["adaptive_fixture"] = fixture(folder, meta)
        (folder / "adaptive5920.json").write_text(json.dumps(meta, indent=2) + "\n")
        (folder / "SHA256SUMS").write_text("".join(f"{digest(f)}  {f.name}\n" for f in sorted(folder.iterdir())))
        dest = ROOT / "argo_adaptive5920_experimental.zip"
        with zipfile.ZipFile(dest, "x", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(folder.iterdir()):
                z.write(f, f.name)
        print(dest, digest(dest), meta["verification"]["adaptive_fixture"])


if __name__ == "__main__":
    export()
