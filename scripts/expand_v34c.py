"""Expand V3.4B networks without changing either function. Fresh optimizer required."""

from pathlib import Path

import torch
from export_onnx import ExportableArgoActor

SOURCE = Path("logs/rsl_rl/argo_sim2real_v34b_transfer/2026-12-15_01-59-09_support/model_4000.pt")
OUT = Path("outputs/v34c/init/model_4000.pt")


def expand(sd, width):
    result = sd.copy()
    for key, pad in [
        ("mlp.0.weight", 0.0),
        ("obs_normalizer._mean", 0.0),
        ("obs_normalizer._std", 1.0),
        ("obs_normalizer._var", 1.0),
    ]:
        val = sd[key]
        assert val.shape[1] == width
        result[key] = torch.nn.functional.pad(val, (0, 2), value=pad)
    return result


@torch.inference_mode()
def main():
    torch.manual_seed(651)
    data = torch.load(SOURCE, map_location="cpu", weights_only=False)
    assert data["iter"] == 4000
    for name, width in [("actor", 41), ("critic", 44)]:
        key = name + "_state_dict"
        sd = data[key]
        new = expand(sd, width)
        x = torch.randn(8192, width + 2)
        baseline = ExportableArgoActor(sd).eval()(x[:, :width].contiguous())
        expanded = ExportableArgoActor(new).eval()(x)
        torch.testing.assert_close(expanded, baseline, atol=1e-5, rtol=1e-5)
        print(name, width, "->", width + 2, "max_abs", float((baseline - expanded).abs().max()))
        data[key] = new
    data.pop("optimizer_state_dict", None)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("xb") as f:
        torch.save(data, f)


if __name__ == "__main__":
    main()
