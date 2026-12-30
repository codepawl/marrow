"""Test the Windows CUDA build and compile Linux or Windows release kernels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REDIST = "https://developer.download.nvidia.com/compute/cuda/redist/"
MANIFEST = "redistrib_13.5.0.json"
MANIFEST_SHA256 = "401529e951b845788177f999c0756c520c4d0db1cd4cd05c0a295e331884b596"


def download(path, digest, dest):
    subprocess.run([
        "curl.exe" if os.name == "nt" else "curl", "-fsSL", "--max-time", "150",
        "--retry", "3", REDIST + path, "-o", dest,
    ], check=True)
    if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
        raise RuntimeError(f"SHA-256 mismatch for {path}")


def install_compiler(folder):
    manifest = folder / MANIFEST
    download(MANIFEST, MANIFEST_SHA256, manifest)
    packages = json.loads(manifest.read_bytes())
    windows = os.name == "nt"
    for name in ("cuda_nvcc", "cuda_crt", "cuda_cudart", "libnvvm", "cccl"):
        item = packages[name]["windows-x86_64" if windows else "linux-x86_64"]
        archive = folder / Path(item["relative_path"]).name
        download(item["relative_path"], item["sha256"], archive)
        tar = "tar.exe" if windows else "tar"
        subprocess.run([tar, "-xf", archive, "-C", folder, "--strip-components", "1"], check=True)
    return folder / "bin" / ("nvcc.exe" if windows else "nvcc")


def check(directory, compiler, fatbins=False):
    env = os.environ.copy()
    if compiler:
        env["PATH"] = str(compiler.parent) + os.pathsep + env["PATH"]
        env["CUDA_PATH"] = str(compiler.parent.parent)
        if Path(shutil.which("nvcc", path=env["PATH"]) or "") != compiler:
            raise RuntimeError("Expected the downloaded nvcc on PATH")
    subprocess.run([compiler or "nvcc", "--version"], env=env, check=True)
    temporary_path = directory / "user profile" / "temporary files"
    temporary_path.mkdir(parents=True)
    env.update(TEMP=str(temporary_path), TMP=str(temporary_path))
    for name in ("train", "graph", "hybrid"):
        output = directory / "build with spaces" / f"{name}.cubin"
        subprocess.run([
            sys.executable, ROOT / "tools" / f"build_cuda_{name}.py",
            "--arch", "sm_86", "--output", output,
        ], check=True, env=env, cwd=directory)
        with output.open("rb") as cubin:
            header = cubin.read(20)
        if header[:4] != b"\x7fELF" or header[18:20] != b"\xbe\x00":
            raise RuntimeError(f"Invalid CUDA binary: {output.name}")
    print("PASS nvcc with spaces in TEMP, TMP and output paths")
    if fatbins:
        subprocess.run([
            sys.executable, ROOT / "tools/cuda_build.py", "--all", "--arch", "fatbin",
        ], check=True, env=env, cwd=ROOT)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-nvcc", action="store_true", help="download the CUDA 13.5 compiler into a temporary directory")
    parser.add_argument("--fatbins", action="store_true", help="also build all multi-architecture runtime modules")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as workspace:
        root = Path(workspace)
        check(root, install_compiler(root) if args.download_nvcc else None, args.fatbins)
