"""Package and exercise the same relocatable archive users download."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ("marrow_run", "marrow_hub", "marrow_serve", "marrow_mcp", "marrow_bench")
MODULES = ("train_ops", "graph_ops", "hybrid_ops", "e4_ops")
TARGETS = ("windows-x86_64", "linux-x86_64", "macos-arm64")
EXT = ".exe" if os.name == "nt" else ""


def add_sources(folder):
    # Only tracked sources. Local data and build output must never enter an archive.
    paths = subprocess.check_output([
        "git", "ls-files", "-z", "--", "AGENTS.md", "LICENSE", "README.md", "CHANGELOG.md",
        "ROADMAP.md", "VERIFICATION.md", "package.lock", "workspace.blood", "assets", "docs",
        "skill", "pkg", "scripts", "examples", "specs", "tools", "tests", "results", "python",
    ], cwd=ROOT).decode("utf-8").split("\0")
    for name in filter(None, paths):
        src = ROOT / name
        if src.is_symlink():
            raise ValueError(f"Unexpected symlink in release: {name}")
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, path)


def dlpack_lib_name(target):
    if target == "windows-x86_64":
        return "marrow_dlpack.dll"
    if target == "macos-arm64":
        return "libmarrow_dlpack.dylib"
    return "libmarrow_dlpack.so"


def build_dlpack_bridge(build, target):
    src = ROOT / "pkg/marrow_py/dlpack_bridge.c"
    out = build / dlpack_lib_name(target)
    if target == "windows-x86_64":
        cc = os.environ.get("BLOOD_CC") or shutil.which("clang") or shutil.which("cc")
        if not cc:
            raise RuntimeError("No C compiler found for marrow_dlpack.dll (set BLOOD_CC or install clang)")
        cmd = [cc, "-O2", "-shared", str(src), "-o", str(out)]
    elif target == "macos-arm64":
        cc = shutil.which("clang") or shutil.which("cc")
        if not cc:
            raise RuntimeError("No C compiler found for libmarrow_dlpack.dylib")
        cmd = [cc, "-O2", "-fPIC", "-dynamiclib", str(src), "-o", str(out), "-lpthread", "-lm"]
    else:
        cc = shutil.which("cc") or shutil.which("clang")
        if not cc:
            raise RuntimeError("No C compiler found for libmarrow_dlpack.so")
        cmd = [cc, "-O2", "-fPIC", "-shared", str(src), "-o", str(out), "-lpthread", "-ldl", "-lm"]
    subprocess.run(cmd, check=True, cwd=ROOT)
    return out


def prepare(folder, dist, target):
    add_sources(folder)
    build = folder / "build"
    build.mkdir()
    for tool in TOOLS:
        shutil.copy2(dist / f"{tool}-{target}{EXT}", build / (tool + EXT))
    subprocess.run([
        sys.executable, ROOT / "scripts/build_cli.py", build, "--portable", "--with-hybrid",
    ], check=True, cwd=ROOT)
    build_dlpack_bridge(build, target)
    if target != "macos-arm64":
        for module in MODULES:
            src = ROOT / "build/cuda" / f"{module}.fatbin"
            # Existing drivers load multi-architecture images under the same module names.
            with src.open("rb") as stream:
                if stream.read(4) != bytes.fromhex("50ed55ba"):
                    raise ValueError(f"Expected a CUDA fat binary for {module}")
            shutil.copyfile(src, build / f"marrow_cuda_{module}.cubin")
    else:
        subprocess.run([sys.executable, ROOT / "tools/build_metal_glimmer.py"], check=True, cwd=ROOT)
        mlib = ROOT / "build/marrow_metal_glimmer.metallib"
        if not mlib.is_file():
            raise ValueError(f"Missing Glimmer metallib: {mlib}")
        shutil.copy2(mlib, build / "marrow_metal_glimmer.metallib")


def verify(folder, version, target):
    from marrow_bundle import verify as verify_release
    verify_release(folder, version, target)
    build = folder / "build"
    if not (folder / "AGENTS.md").is_file() or not (build / ("marrow_hybrid25" + EXT)).is_file():
        raise ValueError("Missing agent instructions or hybrid trainer")
    if target == "macos-arm64":
        if not (build / "marrow_metal_glimmer.metallib").is_file():
            raise ValueError("Missing marrow_metal_glimmer.metallib in macOS release bundle")
    dlpack_path = build / dlpack_lib_name(target)
    if not dlpack_path.is_file():
        raise ValueError(f"Missing DLPack shared library: {dlpack_path}")
    py_env = os.environ.copy()
    py_env["PYTHONPATH"] = str(folder / "python")
    py_env.pop("MARROW_DLPACK_LIB", None)
    check_code = (
        "import marrow\n"
        "lib = marrow.load_dlpack_bridge()\n"
        "a = marrow.Tensor.from_f32([1.0, 2.0, 3.0, 4.0], (2, 2), lib=lib)\n"
        "b = marrow.Tensor.from_f32([5.0, 6.0, 7.0, 8.0], (2, 2), lib=lib)\n"
        "c = a @ b\n"
        "assert c.shape == (2, 2), c.shape\n"
        "assert c.to_list() == [19.0, 22.0, 43.0, 50.0], c.to_list()\n"
        "assert a.__dlpack_device__() == (1, 0), a.__dlpack_device__()\n"
        "d = marrow.Tensor.from_dlpack(a, lib=lib)\n"
        "assert d.to_list() == [1.0, 2.0, 3.0, 4.0], d.to_list()\n"
        "d.close(); c.close(); b.close(); a.close()\n"
        "live = int(lib.marrow_py_live_handles())\n"
        "assert live == 0, f'live_handles={live}'\n"
    )
    subprocess.run([sys.executable, "-c", check_code], check=True, cwd=folder.parent, env=py_env)
    for test, arg in (("agent_quickstart", build), ("mcp_client_regression", build / ("marrow_mcp" + EXT))):
        subprocess.run([sys.executable, folder / f"tests/{test}.py", arg], check=True, cwd=folder.parent)
    cli = build / ("marrow" + EXT)
    env = os.environ.copy()
    env.pop("MARROW_BIN_DIR", None)
    with tempfile.TemporaryDirectory(prefix="marrow project ") as temp:
        work = Path(temp)
        tokens = work / "tokens.bin"
        tokens.write_bytes(bytes(18))
        subprocess.run([
            build / ("marrow_hybrid25" + EXT), "cpu", tokens, "1", "-", "tiny.mckpt", "1", "8", "tiny",
        ], check=True, cwd=work, env=env)

        def run(*args):
            return subprocess.check_output([cli, *args], env=env, cwd=work, text=True, encoding="utf-8").strip()

        if run("--version") != "marrow_run " + version:
            raise ValueError("The portable launcher selected a different runner")
        if "marrow update" not in run("update", "--help"):
            raise ValueError("Missing release updater")
        run("new", "birds")
        work = work / "birds"
        run("train", "--steps", "1", "--device", "cpu", "--json")
        run("resume", "--steps", "1", "--device", "cpu", "--json")
        if json.loads(run("inspect", "--json"))["step"] != 2:
            raise ValueError("Training did not resume from the packaged launcher")


def package(dist, target):
    manifest = (ROOT / "pkg/marrow_core/package.blood").read_text(encoding="utf-8")
    version = re.search(r'version:\s*"([^"]+)"', manifest).group(1)
    stem = f"marrow-{version}"
    with tempfile.TemporaryDirectory(prefix="marrow bundle ") as tmp:
        prepare(Path(tmp) / stem, dist, target)
        marker = Path(tmp) / stem / "build/marrow-release.json"
        marker.write_text(json.dumps(dict(version=version, target=target)), encoding="utf8")
        archive = Path(shutil.make_archive(
            str(dist / f"{stem}-{target}"), "zip" if EXT else "gztar", root_dir=tmp, base_dir=stem,
        ))
    with tempfile.TemporaryDirectory(prefix="installed marrow ") as tmp:
        shutil.unpack_archive(archive, tmp)
        verify(Path(tmp) / stem, version, target)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_name(archive.name + ".sha256").write_bytes(f"{digest} *{archive.name}\n".encode())
    print(f"Verified {archive.name} ({digest})")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=TARGETS)
    parser.add_argument("--dist", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    package(args.dist.resolve(), args.target)
