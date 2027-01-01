"""Same-input mean-action drift from frozen B6040, not closed-loop performance."""

import argparse
from pathlib import Path

import numpy as np
import torch
from export_onnx import ExportableArgoActor
from report_v36a import physical

B = Path("logs/rsl_rl/argo_sim2real_v37b_support/2026-12-15_21-44-35_edges")
C = Path("logs/rsl_rl/argo_sim2real_v37c_recovery/2026-12-15_22-11-56_mixed")


def targets(folder, k, x):
    state = torch.load(folder / f"model_{k}.pt", map_location="cpu", weights_only=False)["actor_state_dict"]
    return ExportableArgoActor(state).eval()(x).clamp(-4, 4) * 0.25


@torch.inference_mode()
def compare(run):
    torch.set_num_threads(1)
    obs = torch.tensor(
        np.array([[r["obs"] for r in physical(f"walk_{label}_018_pla")[:246]] for label in ("v34g", "adaptive5920")]),
        dtype=torch.float32,
    )
    assert obs.shape == (2, 246, 43)
    ref = targets(B, 6040, obs)
    print("RMS requested angle difference from B6040 (deg), pre-projection; same observations, not independent data")
    print("run iteration standing prep first_pair second_pair")
    for branch, folder, ks in [("C", C, [6080, 6120, 6160, 6239]), ("D", run, [6080, 6120, 6160, 6199])]:
        for k in ks:
            if not (folder / f"model_{k}.pt").exists():
                continue
            err = torch.rad2deg(targets(folder, k, obs) - ref).square()
            print(
                branch,
                k,
                *[
                    round(err[:, a:b].mean().sqrt().item(), 4)
                    for a, b in ((0, 180), (180, 186), (186, 216), (216, 246))
                ],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    compare(p.parse_args().run)
