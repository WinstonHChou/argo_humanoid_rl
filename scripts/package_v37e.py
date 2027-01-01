"""Package the verified V3.7E 6199 fixed-clock export without replacing prior bundles."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def package():
    root = Path("outputs/exported")
    stem = "argo_sim2real_v37e_6199_30hz"
    files = {
        p.name: p.read_bytes()
        for p in (root / f"{stem}.{suffix}" for suffix in ("onnx", "jit.pt", "json", "parity.npz"))
    }
    meta = json.loads(files[stem + ".json"])
    if (
        meta["contract"] != "argo.v37e.6199.fixed.left.v1"
        or meta["gait_clock"]["adaptive"]
        or meta["iteration"] != 6199
    ):
        raise ValueError("Incorrect fixed-clock artifact")
    if (
        hashlib.sha256(files[stem + ".onnx"]).hexdigest()
        != "a534c10c19a39adb291e18434a4dcc93224dc872805db22f4d1425b2ad0ef70e"
    ):
        raise ValueError("Unexpected graph; repeat checkpoint and parity review")
    # Same four interleaved fixtures and clock as G, with an explicit new identity.
    template = Path(__file__).with_name("verify_v34g_offline.py").read_text()
    verifier = (
        template.replace("V3.4G", "V3.7E").replace("argo_sim2real_v34g_30hz", stem).replace("(5920, 43,", "(6199, 43,")
    )
    files["verify_v37e_offline.py"] = verifier.encode()
    files["README.md"] = Path("docs/v37e_6199_transfer.md").read_bytes()
    files["transfer.json"] = Path("outputs/v37e/transfer/transfer.json").read_bytes()
    files["SHA256SUMS"] = "".join(f"{hashlib.sha256(b).hexdigest()}  {n}\n" for n, b in sorted(files.items())).encode()
    dest = root / "argo_v37e_6199_experimental.zip"
    with ZipFile(dest, "x", compression=ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    print(dest, dest.stat().st_size, hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    package()
