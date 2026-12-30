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


def prepare(folder, dist, target):
    add_sources(folder)
    build = folder / "build"
    build.mkdir()
    for tool in TOOLS:
        shutil.copy2(dist / f"{tool}-{target}{EXT}", build / (tool + EXT))
    subprocess.run([
        sys.executable, ROOT / "scripts/build_cli.py", build, "--portable", "--with-hybrid",
    ], check=True, cwd=ROOT)
    if target != "macos-arm64":
        for module in MODULES:
            src = ROOT / "build/cuda" / f"{module}.fatbin"
            # Existing drivers load multi-architecture images under the same module names.
            with src.open("rb") as stream:
                if stream.read(4) != bytes.fromhex("50ed55ba"):
                    raise ValueError(f"Expected a CUDA fat binary for {module}")
            shutil.copyfile(src, build / f"marrow_cuda_{module}.cubin")


def verify(folder, version):
    build = folder / "build"
    if not (folder / "AGENTS.md").is_file() or not (build / ("marrow_hybrid25" + EXT)).is_file():
        raise ValueError("Missing agent instructions or hybrid trainer")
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
        archive = Path(shutil.make_archive(
            str(dist / f"{stem}-{target}"), "zip" if EXT else "gztar", root_dir=tmp, base_dir=stem,
        ))
    with tempfile.TemporaryDirectory(prefix="installed marrow ") as tmp:
        shutil.unpack_archive(archive, tmp)
        verify(Path(tmp) / stem, version)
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
