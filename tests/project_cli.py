"""Exercise the installed command, including paths with spaces and clean JSON streams."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXT = ".exe" if os.name == "nt" else ""


def test(args, work):
    bin_dir = work / "cli tools"
    subprocess.run([sys.executable, ROOT / "scripts/build_cli.py", bin_dir], check=True)
    for path, stem in ((args.runner, "marrow_run"), (args.hub, "marrow_hub")):
        shutil.copyfile(path, bin_dir / (stem + EXT))
        (bin_dir / (stem + EXT)).chmod(0o755)
    exe = bin_dir / ("marrow" + EXT)
    env = dict(os.environ, MARROW_HOME=str(work / "local models"), BLOOD_THREADS="2")
    project = work / "new user"

    def call(*argv, cwd=project, success=True, machine=False):
        p = subprocess.run([exe, *argv, *(["--json"] if machine else [])], env=env, cwd=cwd,
                           capture_output=True, timeout=120)
        assert (p.returncode == 0) == success, (argv, p)
        if machine:
            assert not (p.stderr if success else p.stdout), p
            return json.loads(p.stdout if success else p.stderr)
        return (p.stdout + p.stderr).decode("utf8", errors="replace")

    assert "marrow update" in call("update", "--help", cwd=work)
    assert "update [--check]" in call("--help", cwd=work)
    env["MARROW_OFFLINE"] = "1"
    err = call("update", "--check", cwd=work, success=False, machine=True)
    assert err["status"] == "error" and "MARROW_OFFLINE" in err["message"]
    del env["MARROW_OFFLINE"]
    call("new", project, cwd=work)
    call("new", project, cwd=work, success=False)
    ignored = (project / ".gitignore").read_text(encoding="utf8").splitlines()
    assert {"runs/", "*.gguf", "*.marrow", "*.marrow.tmp", "*.log"} <= set(ignored)
    assert ".marrow" in call("pack", "--help")
    assert "hybrid25" in call("templates", machine=True)
    assert "marrow_hub" in call("hub", "--version")
    assert "train" in call("trian", success=False)
    assert "steps" in call("train", "--help")
    demo = call("train", machine=True)
    assert demo["last_loss"] < demo["first_loss"]
    for record in (project / "train.jsonl").read_text(encoding="utf8").splitlines():
        sentence = json.loads(record)["text"]
        prefix = sentence.split(" bird ")[0] + " bird"
        assert prefix + call("generate", prefix, machine=True)["text"] == sentence
    (project / "train.jsonl").rename(project / "custom data.jsonl")
    first = call("train", "--steps", "3", "--data", "custom data.jsonl", machine=True)
    assert first["step"] == 3
    before = project / "runs/current.json"
    old = before.read_bytes()
    bad = call("resume", "--data", "missing.jsonl", success=False, machine=True)
    assert bad["status"] == "error" and "missing.jsonl" in bad["message"]
    assert before.read_bytes() == old
    next_run = call("resume", "--steps", "2", machine=True)
    assert next_run["step"] == 5 and first["checkpoint"] != next_run["checkpoint"]
    assert next_run["data"] == "custom data.jsonl"
    assert call("inspect", machine=True)["step"] == 5
    assert call("inspect", first["checkpoint"], machine=True)["step"] == 3
    bad = call("benchmark", "--against", Path("runs") / next_run["run"], machine=True, success=False)
    assert "distinct" in bad["message"]
    prompt = 'Two birds "sing" & fly'
    gen = call("generate", prompt, "--max-tokens", "8", machine=True)
    assert gen["prompt_tokens"] == len(prompt.encode("utf8")) and gen["generated_tokens"] == 8
    call("register", "old", first["checkpoint"])
    assert "@old" in call("registry", machine=True)
    call("register", "old", project, success=False)
    assert call("generate", "@old", "--prompt", prompt, "--max-tokens", "4", machine=True)["step"] == 3
    out = project / "exported model.safetensors"
    call("export", "--out", out, "--format", "safetensors")
    assert out.is_file()
    call("export", "--out", out, success=False)
    assert call("inspect", out, machine=True)["status"] == "ok"
    weights = out.read_bytes()
    for alias in ("./" + out.name, "other.safetensors"):
        if not alias.startswith("."):
            os.link(out, project / alias)
        call("quantize", out, "--out", alias, "--mode", "i8", success=False)
        assert out.read_bytes() == weights
    call("quantize", out, "--out", "compressed.safetensors", "--mode", "i8")
    assert 0 < (project / "compressed.safetensors").stat().st_size < len(weights)
    bench = call("benchmark", "--against", "@old", "--runs", "2", "--max-tokens", "4", machine=True)
    assert len(bench["results"]) == 2
    for row in bench["results"]:
        assert row["median_ms"] > 0 and row["median_bytes_s"] > 0
        assert len(row["samples"]) == 2
        assert row["prefill_ms"] == sum(s["prefill_ms"] for s in row["samples"]) / 2
        assert row["warmup"]["prompt_tokens"] > 0 and row["prefill_ms"] >= 0
        assert all(s["token_ids"] == row["warmup"]["token_ids"] for s in row["samples"])
    for name in ("train", "generate", "eval", "finetune"):
        help_text = call(name, "--help", cwd=work)
        assert max(map(len, help_text.splitlines())) <= 80, help_text
    assert "train" in call("trian", "--help", cwd=work, success=False)
    assert "usage" in call("new", "--help")
    call("new", work / "hybrid", "--arch", "hybrid", "--params", "25M", cwd=work)
    call("train", cwd=work / "hybrid", success=False)
    print("PASS create train resume inspect generate register benchmark export and failure paths")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--hub", type=Path, required=True)
    if not __debug__:
        sys.exit("Run tests with assertions enabled")
    with tempfile.TemporaryDirectory(prefix="marrow user ") as folder:
        test(parser.parse_args(), Path(folder))
