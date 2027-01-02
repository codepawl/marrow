"""Verify CPU weight storage and all 48 greedy IDs from the Qwen3-0.6B issue 22 repro."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from bench_cuda_prefill import MODEL_SHA, PARAMETERS, WEIGHTS
from bench_prefill import digest, token_digest


PROMPT = "Explain why the sky is blue in two sentences."
# The integer paths retain their own greedy output. Their embeddings stay in BF16.
EXPECTED = {
    "f32": (4 * PARAMETERS, "3b88bab73eb11821"),
    "f16": (WEIGHTS, "3b88bab73eb11821"),
    "auto": (WEIGHTS, "3b88bab73eb11821"),
    "i8": (753_205_248, "20b24a606d4c46df"),
    "i4": (586_678_272, "19006582758ab52b"),
}


def run(exe: Path, model: Path):
    if digest(model / "model.safetensors") != MODEL_SHA:
        raise ValueError("Use the BF16 Qwen3-0.6B checkpoint from issue 22.")
    command = [exe, "generate", model, "--prompt", PROMPT, "--max-tokens", "48",
               "--temp", "0", "--device", "cpu", "--max-seq", "2048", "--bench"]
    outputs = {}
    for mode, (size, expected) in EXPECTED.items():
        result = subprocess.run([*command, "--quant", mode], capture_output=True, timeout=180)
        if result.returncode:
            raise RuntimeError((mode, result.returncode, result.stderr[-600:], result.stdout[-300:]))
        row = json.loads(result.stdout)
        ids = row["token_ids"]
        if (row["status"] != "ok" or row["device"] != "cpu" or row["arch"] != "qwen3"
                or row["kv_dtype"] != "f32" or row["kv_bytes"] != 469_762_048
                or row["weight_bytes"] != size or row["prompt_tokens"] != 19
                or row["generated_tokens"] != 48 or len(ids) != 48
                or row["token_digest"] != expected or token_digest(ids) != expected):
            raise AssertionError((mode, size, expected, row))
        outputs[mode] = ids
        print(f"PASS {mode} {size} weight bytes, {expected}", flush=True)
    if outputs["auto"] != outputs["f32"] or outputs["f16"] != outputs["f32"]:
        raise AssertionError("BF16 output differs from the F32 baseline.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    run(args.exe.resolve(), args.model.resolve())
