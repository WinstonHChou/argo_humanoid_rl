"""Transfer standing and clock weights, not the untrained vy sensitivity, into a fresh side task."""

import hashlib
from pathlib import Path

import torch

SOURCE = Path("logs/rsl_rl/argo_sim2real_v37e_compliance/2026-12-16_22-28-20_contact/model_6199.pt")


def initialize(state):
    state["mlp.0.weight"][:, 7] = 0
    for key, val in [("_mean", 0.0), ("_std", 0.05), ("_var", 0.05**2)]:
        state["obs_normalizer." + key][:, 7] = val
    state["obs_normalizer.count"].fill_(4_000_000)


if __name__ == "__main__":
    assert (
        hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        == "d4d92e47100dbdc9678c398e1f513c8457c879bf1f165cfd6edbb936cdbce83b"
    )
    ck = torch.load(SOURCE, map_location="cpu", weights_only=False)
    for key in ("actor_state_dict", "critic_state_dict"):
        initialize(ck[key])
    ck["actor_state_dict"]["distribution.std_param"].fill_(0.09)
    ck.pop("optimizer_state_dict")
    ck["iter"] = 0
    out = Path("outputs/v40a/init/model_0.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        torch.save(ck, f)
