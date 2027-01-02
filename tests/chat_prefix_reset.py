"""Check GPU chat prefix accounting with a local Qwen3 checkpoint."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def run(exe: Path, model: Path, device: str) -> None:
    command = [
        str(exe.resolve()), "chat", str(model.resolve()), "--device", device,
        "--chat-format", "raw", "--max-tokens", "1", "--max-seq", "128",
        "--quant", "f16", "--kv-dtype", "fp16", "--deterministic", "--json",
    ]
    prompt = "What is the capital of France?"
    # The last reset must survive rejection of the next oversized turn.
    turns = [prompt, prompt, "/reset", prompt, "/clear", prompt,
             "/reset", " word" * 192, prompt, "/quit"]
    proc = subprocess.run(command, input="\n".join(turns) + "\n", text=True,
                          capture_output=True, encoding="utf-8", timeout=120)
    assert proc.returncode == 2 and "--max-seq" in proc.stderr, proc.stderr
    rows = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(rows) == 5, rows
    size = rows[0]["prompt_tokens"]
    assert size > 1
    for row, reuse in zip(rows, (0, size - 1, 0, 0, 0)):
        assert row["device"] == device and row["prompt_tokens"] == size, row
        assert row["reused_prefix_tokens"] == reuse, row
        assert row["prefill_tokens"] == size - reuse, row
        assert row["token_ids"] == rows[0]["token_ids"], row
    print(f"PASS {device} prefix reuse, /reset, /clear and rejected turn recovery")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", default="cuda", choices=("cuda", "metal"))
    opts = parser.parse_args()
    run(opts.exe, opts.model, opts.device)
