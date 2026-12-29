"""Build a standalone Blood consumer from a read-only Marrow checkout."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
EXAMPLE = Path(__file__).resolve().parent
PACKAGES = ("core", "autograd", "nn", "io", "optim", "cuda")


def build(root, work, cuda):
    shutil.copytree(EXAMPLE / "app", work / "app")
    shutil.copy2(EXAMPLE / "workspace.blood", work)
    shutil.copy2(root / "package.lock", work)
    for name in PACKAGES:
        package = f"marrow_{name}"
        shutil.copytree(root / "pkg" / package, work / "pkg" / package,
                        ignore=shutil.ignore_patterns("workspace.blood", "kernels", ".blood", "__pycache__"))
    blood = os.environ.get("BLOOD_BIN", "blood")
    subprocess.run([blood, "pkg", "fetch"], cwd=work, check=True)
    exe = work / ("hybrid25.exe" if os.name == "nt" else "hybrid25")
    subprocess.run([blood, "build", "hybrid25.main", "--release", "--frozen",
                    "-o", str(exe)], cwd=work, check=True)
    if not cuda:
        return exe, "cpu"
    cubin = work / "train_ops.cubin"
    subprocess.run([sys.executable, "-B", str(root / "tools" / "build_cuda_train.py"),
                    "--output", str(cubin)], cwd=work, check=True)
    return exe, str(cubin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marrow", type=Path, default=EXAMPLE.parent.parent)
    parser.add_argument("--bin-dir", type=Path, help="Use the Hybrid trainer from this trusted Marrow installation")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--tiny", action="store_true", help="32-token vocabulary for a smoke test")
    parser.add_argument("--tokens", type=Path, required=True, help="little-endian u16 token IDs")
    parser.add_argument("--steps", type=int, default=4, help="number of additional updates to run")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seq", type=int, default=128)
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--weights", type=Path, help="load weights with a fresh AdamW state")
    start.add_argument("--resume", type=Path, help="continue from a Hybrid 25M .mckpt with the same token stream")
    parser.add_argument("--output", type=Path, required=True,
                        help="use .mckpt to keep training state, .safetensors for weights only")
    args = parser.parse_args()
    if os.path.lexists(args.output):
        parser.error("Choose a new output path to preserve the existing file.")
    if args.steps < 1 or not 1 <= args.batch <= 128 or not 1 <= args.seq <= 128:
        parser.error("Expected positive steps and batch and sequence lengths in 1..128.")
    root = args.marrow.resolve()
    required = [root / "package.lock", *(root / "pkg" / f"marrow_{p}" / "package.blood" for p in PACKAGES)]
    if args.device == "cuda":
        required.append(root / "tools" / "build_cuda_train.py")
    for path in required:
        if not path.is_file():
            parser.error(f"--marrow needs a source checkout. Missing {path}")
    if not args.tokens.is_file():
        parser.error(f"--tokens needs a readable token file. Check {args.tokens}")
    checkpoint = args.resume or args.weights
    if checkpoint is not None and not checkpoint.is_file():
        flag = "--resume" if args.resume else "--weights"
        parser.error(f"{flag} needs a checkpoint file. Check {checkpoint}")
    size = args.tokens.stat().st_size
    if size % 2 or size // 2 <= args.steps * args.batch * args.seq:
        parser.error("Provide at least steps * batch * seq + 1 complete u16 tokens.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hybrid25-") as tmp:
        work = Path(tmp)
        if args.bin_dir:
            exe = args.bin_dir.resolve() / ("marrow_hybrid25.exe" if os.name == "nt" else "marrow_hybrid25")
            if not exe.is_file():
                parser.error("Rebuild the Hybrid trainer with the source installer.")
            backend = "cpu"
            if args.device == "cuda":
                cubin = exe.with_name("marrow_cuda_train_ops.cubin")
                if not cubin.is_file():
                    cubin = work / "train_ops.cubin"
                    subprocess.run([sys.executable, "-B", str(root / "tools/build_cuda_train.py"),
                                    "--output", str(cubin)], cwd=work, check=True)
                backend = str(cubin)
        else:
            exe, backend = build(root, work, args.device == "cuda")
        with tempfile.TemporaryDirectory(prefix=".hybrid25-", dir=args.output.parent) as stage:
            full_state = args.output.suffix.lower() == ".mckpt"
            pending = Path(stage).resolve() / ("state.mckpt" if full_state else "weights.safetensors")
            cmd = [str(exe), backend, str(args.tokens.resolve()), str(args.steps),
                   str(checkpoint.resolve()) if checkpoint else "-", str(pending),
                   str(args.batch), str(args.seq), "tiny" if args.tiny else "full"]
            if args.resume:
                cmd.append("--resume")
            subprocess.run(cmd, cwd=work, check=True)
            # Publish atomically only if no other run has claimed the same path.
            if os.name == "nt":
                os.rename(pending, args.output)
            else:
                os.link(pending, args.output)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
    except OSError as exc:
        sys.exit(f"Hybrid 25M could not complete the run. {exc}")
