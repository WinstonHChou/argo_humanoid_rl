"""Compare 60 s stand rollouts and export only simulation-qualified candidates."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from export_onnx import export_checkpoint
from scipy.signal import welch

RESULTS = Path("outputs/v2")


def report(names, export):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    summary = {}
    for name in names:
        stats = json.loads((RESULTS / f"{name}.json").read_text())
        samples = np.load(RESULTS / f"{name}.npz")["samples"]
        if (stats["seconds"], stats["n"], stats["push"], stats["vx_cmd"]) != (60, 256, False, 0.0):
            raise ValueError(f"{name} is not the 256-env 60 s zero-command unassisted trial")
        if samples.shape != (1800, 256, 8) or not np.isfinite(samples).all():
            raise ValueError(f"Invalid samples for {name}")
        good = ~samples[:, :, 5].astype(bool).any(0)
        if not good.any():
            summary[name] = {"passed": False, "reason": "No survivors"}
            continue
        yaw = samples[:, good, 2]
        freq, power = welch(yaw[60:], fs=30, nperseg=240, axis=0)
        axes[0].semilogy(freq, np.maximum(1e-10, power.mean(1)), label=name)
        rms = np.sqrt(np.mean(yaw.reshape(-1, 30, good.sum()) ** 2, axis=1))
        axes[1].plot(np.arange(len(rms)) + 0.5, np.percentile(rms, 95, axis=1), label=name)
        axes[2].plot(
            np.arange(len(rms)) + 0.5,
            np.percentile(samples[:, good, 4].reshape(-1, 30 * good.sum()), 95, axis=1),
            label=name,
        )
        # Detect a sustained late rise in the oscillatory band, not just a high single FFT bin.
        chunks = yaw.reshape(-1, 150, good.sum())
        freqs = np.fft.rfftfreq(150, 1 / 30)
        spectra = np.abs(np.fft.rfft(chunks, axis=1) / 150) ** 2
        band = np.sqrt(2 * spectra[:, (freqs >= 3) & (freqs <= 6)].sum(1))
        early = np.median(band[1:4], 0)
        late = np.median(band[-3:], 0)
        growing = int(np.count_nonzero((late > 2 * early) & (late > 0.05)))
        gates = {
            "survival": stats["survival"] >= 0.99,
            "yaw": stats["yaw_rms"] < 0.05,
            "tilt": stats["tilt_mean"] < 3,
            "limits": stats["limited_fraction"] == 0,
            "no_late_growth": growing == 0,
            "quiet_band": stats["yaw_band_rms_p95"] < 0.05,
        }
        if name == "general":
            walk = json.loads((RESULTS / "walk.json").read_text())
            gates["walk"] = (
                walk["model"] == stats["model"]
                and walk["seconds"] == 60
                and walk["n"] == 256
                and walk["vx_cmd"] == 0.25
                and not walk["push"]
                and walk["survival"] >= 0.99
                and walk.get("vx", 0) >= 0.20
            )
        summary[name] = {"gates": gates, "late_growth_count": growing, "passed": all(gates.values())}
        if name != "v1" and all(gates.values()) and export:
            task = "ArgoHumanoidRl-Locomotion-Argo-Sim2RealV2" + ("-Stand" if name == "stand" else "")
            dest = Path("outputs/exported") / f"argo_sim2real_v2_{name}_30hz.onnx"
            export_checkpoint(Path(stats["model"]), dest, task_name=task)
            summary[name]["exported"] = str(dest)
    axes[0].axvspan(3, 6, color="grey", alpha=0.15)
    axes[0].set(xlabel="Frequency (Hz)", ylabel="Mean yaw PSD ((rad/s)²/Hz)", xlim=(0, 12))
    axes[1].set(xlabel="Time (s)", ylabel="95th percentile yaw RMS (rad/s)")
    axes[2].set(xlabel="Time (s)", ylabel="95th percentile tilt (deg)")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle("Argo • 60 s unassisted standing in simulation | surviving trials only")
    fig.savefig(RESULTS / "comparison.png", dpi=180)
    (RESULTS / "qualification.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("names", nargs="+", choices=["v1", "stand", "general"])
    args = parser.parse_args()
    report(args.names, args.export)
