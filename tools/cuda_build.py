"""Build one CUDA kernel module in an isolated compiler working directory."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def host_compiler():
    if os.name != "nt":
        return []
    ccbin = os.environ.get("NVCC_CCBIN", "").strip()
    if ccbin:
        return ["-ccbin", ccbin]
    if shutil.which("cl"):
        return []
    program_files = os.environ.get("ProgramFiles(x86)", "")
    if program_files:
        vswhere = Path(program_files) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
        if vswhere.is_file():
            candidates = subprocess.check_output([
                str(vswhere), "-latest", "-products", "*", "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-find", r"VC\Tools\MSVC\*\bin\Hostx64\x64\cl.exe",
            ], text=True).splitlines()
            if candidates:
                return ["-ccbin", str(Path(sorted(candidates)[-1]).parent)]
    raise FileNotFoundError("Run from a Visual Studio x64 developer shell or set NVCC_CCBIN")


DEFAULT_FATBIN_ARCHES = ("sm_75", "sm_80", "sm_86", "sm_87", "sm_89", "sm_90")
DEFAULT_PTX_ARCHES = ("compute_75", "compute_80", "compute_90")


def _nvcc_supports_arch(sm: str) -> bool:
    try:
        out = subprocess.check_output(
            ["nvcc", "--help"], text=True, stderr=subprocess.STDOUT, timeout=15
        )
        return sm in out
    except Exception:
        return False


def _detect_native_arch() -> str:
    cap = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader", "--id=0"],
        text=True,
    ).strip()
    major, minor = cap.split(".")
    return f"sm_{int(major)}{int(minor)}"


def build_cubin(source: Path, output: Path, arch: str, check_spills: bool = False):
    output = output.absolute()
    output.parent.mkdir(exist_ok=True, parents=True)
    if arch == "native":
        arch = _detect_native_arch()
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="cuda-") as temp:
        target = Path(temp) / output.name
        # nvcc can fail while setting up MSVC if its temporary path contains spaces.
        # Use the compiler's private working directory without changing the parent environment.
        env = dict(os.environ, TEMP=".", TMP=".") if os.name == "nt" else None
        extra = ["-Xptxas=-v"] if check_spills else []
        if arch == "fatbin":
            arches = list(DEFAULT_FATBIN_ARCHES)
            for opt_sm in ("sm_100", "sm_120"):
                if _nvcc_supports_arch(opt_sm):
                    arches.append(opt_sm)
            gencode_flags = []
            for sm in arches:
                cap = sm.replace("sm_", "compute_")
                gencode_flags.extend(["-gencode", f"arch={cap},code={sm}"])
            for ptx in DEFAULT_PTX_ARCHES:
                gencode_flags.extend(["-gencode", f"arch={ptx},code={ptx}"])
            cmd = [
                "nvcc", "--fatbin", "-O3", *extra, *gencode_flags, *host_compiler(),
                str(source.absolute()), "-o", str(target),
            ]
        elif arch.startswith("sm_"):
            # Embed both native SASS and matching PTX in a fatbin so newer GPUs JIT cleanly.
            cap = arch.replace("sm_", "compute_")
            cmd = [
                "nvcc", "--fatbin", "-O3", *extra,
                "-gencode", f"arch={cap},code={arch}",
                "-gencode", f"arch={cap},code={cap}",
                *host_compiler(),
                str(source.absolute()), "-o", str(target),
            ]
        else:
            cmd = [
                "nvcc", "--cubin", "-O3", *extra, f"-arch={arch}", *host_compiler(),
                str(source.absolute()), "-o", str(target),
            ]
        proc = subprocess.run(cmd, check=True, cwd=temp, env=env, capture_output=check_spills, text=True)
        if check_spills:
            log = (proc.stderr or "") + (proc.stdout or "")
            spills = [ln.strip() for ln in log.splitlines() if "spill stores" in ln and "0 bytes spill stores" not in ln]
            if spills:
                print(f"[SPILL] {output.name}: {len(spills)} kernel(s) spilled registers:")
                for ln in spills[:10]:
                    print(f"  {ln}")
            else:
                print(f"[SPILL] {output.name}: 0 register spills")
        target.replace(output)
    # Keep top-level runtime cubin copies in sync with freshly built fatbins.
    if output.parent.name == "cuda" and output.suffix == ".fatbin":
        with output.open("rb") as fh:
            magic = fh.read(4)
        if magic != b"\x50\xed\x55\xba":
            raise RuntimeError(f"Invalid fatbin magic in {output}: {magic.hex()}")
        runtime_copy = output.parent.parent / f"marrow_cuda_{output.stem}.cubin"
        shutil.copy2(output, runtime_copy)
        print(f"Synced {runtime_copy.name} from {output.name}")
    print(f"Built {output.name} ({arch})")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Build Marrow CUDA kernel modules")
    parser.add_argument("--all", action="store_true", help="Build all .cu files under pkg/marrow_cuda/")
    parser.add_argument("--arch", default="fatbin", help="Target architecture (default: fatbin)")
    parser.add_argument("--check-spills", action="store_true", help="Pass -Xptxas=-v and report register spills")
    parser.add_argument("--source", type=Path, help="Single .cu source file to build")
    parser.add_argument("--out", type=Path, help="Output file path for --source")
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    if args.all:
        cuda_dir = repo_root / "pkg" / "marrow_cuda" / "kernels"
        sources = sorted(p for p in cuda_dir.glob("*.cu") if not p.name.endswith(".inc.cu"))
        if not sources:
            raise SystemExit(f"No .cu files found under {cuda_dir}")
        out_dir = repo_root / "build" / "cuda"
        ext = "fatbin" if args.arch == "fatbin" else "cubin"
        for src in sources:
            out_path = out_dir / f"{src.stem}.{ext}"
            build_cubin(src, out_path, args.arch, check_spills=args.check_spills)
    elif args.source:
        ext = "fatbin" if args.arch == "fatbin" else "cubin"
        out_path = args.out or (repo_root / "build" / "cuda" / f"{args.source.stem}.{ext}")
        build_cubin(args.source, out_path, args.arch, check_spills=args.check_spills)
    else:
        parser.error("Specify --all or --source")


if __name__ == "__main__":
    main()
