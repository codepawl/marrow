"""Exercise a new user's train, resume, inspect, generate and export path on CPU."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from phase_e2_qlora_training_gate import write_mini_qwen3_hf


def run_suite(exe: Path, work: Path) -> None:
    def run(*args: str, success: bool = True) -> subprocess.CompletedProcess[bytes]:
        result = subprocess.run(
            [exe, *args], cwd=work, stdin=subprocess.DEVNULL, capture_output=True, timeout=90
        )
        assert (result.returncode == 0) == success, (args, result)
        return result

    def cli(*args: str, success: bool = True) -> dict:
        result = run(*args, "--json", success=success)
        assert not (result.stderr if success else result.stdout), (args, result)
        data = json.loads(result.stdout if success else result.stderr)
        assert data["status"] == ("ok" if success else "error")
        if not success:
            assert data["code"] == result.returncode
        return data

    (work / "text.jsonl").write_text(json.dumps({"text": "ab" * 40}) + "\n", encoding="utf-8")
    train = ("train", "--device", "cpu", "--data", "text.jsonl")
    weights = "model-1-of-1.safetensors"
    for arch in ("tiny", "small"):
        out = arch + " checkpoint"
        config = ("--arch", arch, "--seq-len", "16", "--grad-accum", "2")
        result = cli(*train, *config, "--steps", "9", "--save-ckpt", out)
        assert result["step"] == 9 and result["updates"] == 9
        inspected = cli("inspect", out)
        assert inspected["can_generate"] and inspected["arch"] == arch
        assert inspected["step"] == 9 and inspected["seq_len"] == 16
        resumed = cli(*train, "--resume", out, "--steps", "9", "--save-ckpt", out)
        assert resumed["step"] == 18 and resumed["microbatches"] == 18
        cli(*train, *config, "--steps", "18", "--save-ckpt", "full")
        assert (work / out / weights).read_bytes() == (work / "full" / weights).read_bytes()
        sample = cli("generate", out, "--prompt", "ab", "--max-tokens", "5")
        assert sample["token_ids"] == list(b"ababa"), sample
        assert sample["text"] == "ababa" and sample["step"] == 18
        assert sample["generated_tokens"] == 5 and sample["prompt_tokens"] == 2
        assert sample["device"] == "cpu" and sample["decode_tok_s"] >= 0
        raw = run("generate", out, "--prompt", "ab", "--device", "cpu", "--max-tokens", "5")
        assert raw.stdout.strip() == b"ababa" and not raw.stderr
        for flag, literal in [("-p", "--help"), ("--prompt", "--json")]:
            generated = cli("generate", out, flag, literal, "--max-tokens", "4")
            assert generated["prompt_tokens"] == len(literal)
            plain = run("generate", out, flag, literal, "--max-tokens", "4")
            assert plain.stdout.decode("utf-8").replace("\r\n", "\n") == generated["text"] + "\n"
        cli("generate", out, "-p", "one", "--prompt", "two", success=False)
        utf = cli("generate", out, "--prompt", "Đỏ 🌱", "--max-tokens", "7")
        assert utf["prompt_tokens"] == len("Đỏ 🌱".encode("utf-8"))
        text_bytes = bytes(x for x in utf["token_ids"] if x < 256)
        assert text_bytes.decode("utf-8") == utf["text"]
        path = arch + ".safetensors"
        result = cli("export", out, "--out", path, "--format", "safetensors")
        assert result["weights_only"] and result["bytes"] == (work / path).stat().st_size
        assert (work / path).read_bytes() == (work / out / weights).read_bytes()
        assert cli("export", out, "--out", path, success=False)["code"] != 0
        for unsupported in [("--max-tokens", "0"), ("--device", "cuda"), ("--temp", "0.8")]:
            cli("generate", out, "--prompt", "ab", *unsupported, success=False)
        cli(*train, "--resume", out, "--grad-accum", "3", success=False)
    cli("train", "--device", "cpu", "--demo", "--steps", "1", "--save-ckpt", "demo")
    assert not cli("inspect", "demo")["can_generate"]
    err = cli("generate", "demo", "--prompt", "Hi", success=False)
    assert "--data" in err["message"] and "demo" in err["message"]
    shutil.copytree(work / "full", work / "damaged")
    (work / "damaged" / weights).write_bytes(b"broken")
    cli("generate", "damaged", "--prompt", "ab", success=False)
    cli("inspect", "damaged", success=False)
    cli("export", "damaged", "--out", "unsafe.safetensors", success=False)
    assert not (work / "unsafe.safetensors").exists()
    shutil.copytree(work / "full", work / "incomplete")
    (work / "incomplete" / "meta.json").unlink()
    assert "meta.json" in cli("generate", "incomplete", "--prompt", "ab", success=False)["message"]
    result = run(*train, "--steps", "3", "--save-ckpt", "run", "--progress")
    for label in (b"3/3", b"100%", b"loss", b"tok/s", b"ETA", b"trainable parameters", b"low . to high @"):
        assert label in result.stderr, result.stderr
    assert b"generate" in result.stdout and b"--resume" in result.stdout
    assert b"MiB" not in result.stderr and b"\r" not in result.stderr.replace(b"\r\n", b"\n")
    assert not run(*train, "--steps", "2", "--no-progress").stderr
    assert cli(*train, "--steps", "2", "--progress")["updates"] == 2
    cli(*train, "--no-progress", "--progress", success=False)
    run(*train, "--interactive", "--save-ckpt", "unused", success=False)
    assert not (work / "unused").exists()
    def check_live(*args: str, name: str, start: int) -> None:
        live = name + " live.jsonl"
        final = name + " final.jsonl"
        cli(*args, "--steps", "3", "--live-telemetry", live, "--telemetry", final)
        rows = (work / live).read_bytes()
        assert rows == (work / final).read_bytes() and rows.endswith(b"\n")
        assert [json.loads(row)["step"] for row in rows.splitlines()] == list(range(start, start + 3))

    check_live(*train, "--resume", "run", name="resume", start=3)
    write_mini_qwen3_hf(work / "base")
    chat = {"messages": [{"role": "user", "content": "abc"}, {"role": "assistant", "content": "defg"}]}
    (work / "chat.jsonl").write_text(json.dumps(chat) + "\n", encoding="utf-8")
    finetune = (
        "finetune", "base", "--device", "cpu", "--data", "chat.jsonl", "--out", "adapter",
        "--lora", "--rank", "8", "--seq-len", "24", "--grad-accum", "2",
    )
    check_live(*finetune, name="lora", start=0)
    cli(*finetune, "--live-telemetry", "adapter/adapter_config.json", success=False)
    cli(*train, "--live-telemetry", "run/meta.json", "--save-ckpt", "run", success=False)
    cli(*train, "--live-telemetry", "./same.jsonl", "--telemetry", "same.jsonl", success=False)
    assert not (work / "same.jsonl").exists()
    cli(*train, "--live-telemetry", "text.jsonl", success=False)
    cli(*train, "--live-telemetry", "missing/events.jsonl", success=False)
    active = work / "watch.jsonl"
    prior = work / "history.jsonl"
    prior.write_bytes(b"previous run\n")
    with subprocess.Popen(
        [exe, *train, "--steps", "50000", "--live-telemetry", active.name, "--telemetry", prior.name, "--json"],
        cwd=work, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ) as child:
        try:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                if child.poll() is not None:
                    raise AssertionError(child.communicate())
                prefix = active.read_bytes() if active.exists() else b""
                if prefix.count(b"\n") >= 3:
                    break
                time.sleep(0.02)
            assert child.poll() is None and prefix.count(b"\n") >= 3
            assert [json.loads(row)["step"] for row in prefix.splitlines()[:3]] == [0, 1, 2]
            error = cli(*train, "--steps", "1", "--live-telemetry", active.name, success=False)
            assert error["code"] == 8 and "--live-telemetry" in error["message"]
        finally:
            child.terminate()
            child.wait(timeout=10)
    assert active.read_bytes().startswith(prefix)
    assert prior.read_bytes() == b"previous run\n"
    print("PASS live training and LoRA telemetry, resume parity, collisions and interruption")
    print("PASS native checkpoint generation, verified export, resume, corruption handling and progress")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    with tempfile.TemporaryDirectory(prefix="marrow user ") as directory:
        run_suite(Path(sys.argv[1]).resolve(), Path(directory))
