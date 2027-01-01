"""Exercise the published quickstart and check skill coverage against live CLIs."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def check(build: Path, work: Path) -> None:
    def invoke(tool, *args, expected=0):
        binary = build / (tool + (".exe" if os.name == "nt" else ""))
        proc = subprocess.run([binary, *args], cwd=work, capture_output=True, encoding="utf-8", timeout=60)
        assert proc.returncode == expected, (tool, args, proc.returncode, proc.stderr)
        return proc.stdout

    def run(*args):
        return json.loads(invoke("marrow_run", *args))

    skill = ROOT / "skill/SKILL.md"
    guide = skill.read_text(encoding="utf-8")
    instructions = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    for path in ("skill/SKILL.md", "docs/agent-quickstart.md", "skill/marrow.sig"):
        assert f"]({path})" in instructions and (ROOT / path).is_file(), path
    assert len(guide.splitlines()) <= 100 and len(guide.encode()) <= 8000
    for dest in re.findall(r"\]\(([^)#]+)", guide):
        assert (skill.parent / dest).is_file(), dest
    info = run("--info")
    for tool in ("marrow_run", "marrow_hub", "marrow_serve", "marrow_bench", "marrow_mcp"):
        assert tool in guide, tool
    for tool in ("marrow_run", "marrow_hub"):
        assert invoke(tool, "--version").strip() == f"{tool} {info['version']}"
    assert "pack" in info["commands"] and ".marrow" in info["formats"]
    assert ".marrow" in invoke("marrow_run", "hybrid", "--help")
    for command in info["commands"]:
        assert f"marrow_run {command} " in guide, command
    for command in ("generate", "perplexity"):
        usage = invoke("marrow_run", command, "--help")
        assert "--kv-quant-start" in usage and "q4_0" in usage
    quant = invoke("marrow_run", "quantize", "--help")
    assert "--imatrix" in quant and "iq4_xs" in quant
    for flag in ("--help", "-h"):
        assert "usage: marrow_bench" in invoke("marrow_bench", flag)
    for flag in ("--unknown", "--host-tag"):
        invoke("marrow_bench", flag, expected=2)
    assert not list(work.iterdir()), "CLI help or bad flags created files"

    doctor = run("doctor", "--json")
    assert doctor["status"] == "ok" and doctor["pure_core_packages"] == 11, doctor
    train = ("train", "--demo", "--device", "cpu", "--steps", "1")
    assert run(*train, "--save-ckpt", "first-run", "--json")["step"] == 1
    info = run("inspect", "first-run", "--json")
    assert info["step"] == 1 and info["can_generate"] is False
    weights = "first-run/model-1-of-1.safetensors"
    assert json.loads(invoke("marrow_hub", "inspect", weights))["tensor_count"] > 0
    assert run(*train, "--resume", "first-run", "--json")["step"] == 2

    sys.path.insert(0, str(ROOT / "python"))
    import marrow as marrow_py
    old_default = marrow_py.default_binary
    try:
        suffix = ".exe" if os.name == "nt" else ""
        marrow_py.default_binary = lambda name="marrow_run": build / f"{name}{suffix}"
        py_doc = marrow_py.doctor()
        assert py_doc["status"] == "ok" and "cuda_sm" in py_doc, py_doc
        py_models = marrow_py.models()
        assert py_models["status"] == "ok" and isinstance(py_models["models"], list), py_models
    finally:
        marrow_py.default_binary = old_default


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    with tempfile.TemporaryDirectory() as temp:
        check(parser.parse_args().build.resolve(), Path(temp))
    print("OK: native command coverage, help, CPU training, inspection and resume")
