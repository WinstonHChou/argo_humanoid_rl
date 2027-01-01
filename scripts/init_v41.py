"""Reuse 498's standing representation, clear lateral velocity and clock dependence."""

import hashlib
from pathlib import Path

import torch

if __name__ == "__main__":
    ck = Path("logs/rsl_rl/argo_sim2real_v40b_settle/2026-12-16_23-47-31_square/model_498.pt")
    assert (
        hashlib.sha256(ck.read_bytes()).hexdigest()
        == "b41e1b3e4da9428d9a772b1dad2982b8b4ce9d055435467261ae3e90f7fdd0a0"
    )
    state = torch.load(ck, map_location="cpu", weights_only=False)
    for name in ("actor_state_dict", "critic_state_dict"):
        net = state[name]
        net["mlp.0.weight"][:, 7] = 0
        for k, v in [("_mean", 0.0), ("_std", 0.5), ("_var", 0.25)]:
            net["obs_normalizer." + k][:, 7] = v
        net["obs_normalizer.count"].fill_(4000000)
    state["actor_state_dict"]["distribution.std_param"].fill_(0.075)
    state.pop("optimizer_state_dict")
    state["iter"] = 0
    path = Path("outputs/v41/init/model_0.pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        torch.save(state, f)
