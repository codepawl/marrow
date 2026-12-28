"""Compare two independent CUDA processes with unsharded CPU SGD and AdamW."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from ddp_processes import ROOT, check_scaling, check_sharding, check_training

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def build(ws):
    template = ROOT / "examples" / "hybrid25"
    shutil.copy2(ROOT / "package.lock", ws)
    workspace = (template / "workspace.blood").read_text(encoding="utf-8")
    workspace = workspace.replace('"app",', '"pkg/marrow_dist",\n        "app",')
    (ws / "workspace.blood").write_text(workspace, encoding="utf-8")
    for name in ("core", "autograd", "io", "optim", "nn", "cuda", "dist"):
        package = f"marrow_{name}"
        shutil.copytree(ROOT / "pkg" / package, ws / "pkg" / package,
                        ignore=shutil.ignore_patterns("workspace.blood", "kernels"))
    app = ws / "app"
    shutil.copytree(ROOT / "examples" / "ddp", app)
    shutil.copy2(ROOT / "tests" / "gpu_ddp.blood", app / "main.blood")
    manifest = app / "package.blood"
    package = manifest.read_text(encoding="utf-8")
    package = package.replace("deps: [", 'deps: [\n        Dep { name: "marrow_cuda", allow_ffi: true }')
    manifest.write_text(package, encoding="utf-8")
    blood = os.environ.get("BLOOD_BIN", "blood")
    subprocess.run([blood, "pkg", "fetch"], cwd=ws, check=True)
    binary = ws / ("gpu_ddp.exe" if os.name == "nt" else "gpu_ddp")
    subprocess.run([blood, "build", "marrow_ddp.main", "--release", "--frozen",
                    "-o", str(binary)], cwd=ws, check=True)
    return binary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", action="store_true",
                        help="Measure the same 256-example batch on one GPU and on two ranks.")
    parser.add_argument("--devices", default="0,1", help="Two CUDA devices. Use 0,0 for a single-GPU test.")
    parser.add_argument("--cubin", type=Path, default=ROOT / "build" / "marrow_cuda_train_ops.cubin")
    args = parser.parse_args()
    ids = args.devices.split(",")
    if len(ids) != 2 or any(not item.isdecimal() for item in ids) or not args.cubin.is_file():
        parser.error("Pass two CUDA indices and an existing --cubin.")
    os.environ["MARROW_DDP_CUBIN"] = str(args.cubin.resolve())
    os.environ["MARROW_DDP_DEVICES"] = args.devices
    print(f"Requested CUDA devices by rank: {ids}", flush=True)
    with tempfile.TemporaryDirectory(prefix="marrow-gpu-ddp-") as tmp:
        ws = Path(tmp)
        binary = build(ws)
        if args.scale:
            check_scaling(binary, ws)
            return
        check_training(binary, ws)
        check_sharding(binary, ws)


if __name__ == "__main__":
    main()
