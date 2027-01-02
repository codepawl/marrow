"""Check dense Hugging Face generation and chat. Use --require-gpu on AMD hosts."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from phase_e4_serve_grammar_gate import write_mini_hf_model


def run(runner, *args, stdin=None, status=0):
    command = [runner, *args, "--json"]
    result = subprocess.run(command, text=True, input=stdin, capture_output=True, timeout=180)
    if result.returncode != status:
        raise AssertionError((command, result.returncode, result.stdout[-500:], result.stderr[-500:]))
    if status:
        error = json.loads(result.stderr or result.stdout)
        assert error["status"] == "error" and error["code"] == status, error
        assert "token_ids" not in error, error
        return error["message"]
    rows = [json.loads(line) for line in result.stdout.splitlines() if line]
    assert rows and all(row["status"] == "ok" for row in rows), rows
    return rows


def compare(runner, model, gpu, chat=False, extra_model=False):
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    depth = config["num_hidden_layers"]
    dim = config["hidden_size"]
    hidden = config["intermediate_size"]
    heads = config["num_attention_heads"]
    head_dim = config.get("head_dim", dim // heads)
    kv_heads = config.get("num_key_value_heads", heads)
    layer = dim * (2 * head_dim * (heads + kv_heads) + 3 * hidden)
    device_bytes = 4 * (layer * depth + dim * config["vocab_size"])
    projections = depth * 7 + 1
    args = ["chat" if chat else "generate", model, "--deterministic", "--max-seq", "128",
            "--max-tokens", "6"]
    stdin = "a b c\n/reset\nb a\n/quit\n" if chat else None
    if not chat:
        args.extend(["--prompt", "Hello" if extra_model else "a b c", "--chat-format", "raw"])
    reference = run(runner, *args, "--device", "cpu", "--quant", "f32", stdin=stdin)
    assert len(reference) == (2 if chat else 1)
    for row in reference:
        assert row["device"] == "cpu" and "rocm_gemm_calls" not in row
        assert row["generated_tokens"] == len(row["token_ids"]) > 0
        if not extra_model:
            assert row["generated_tokens"] == 6
    if not gpu:
        message = run(runner, *args, "--device", "rocm", stdin=stdin, status=4)
        assert "ROCm unavailable" in message, message
        return
    opts = ["--quant", "f32", "--kv-dtype", "f32"] if chat else []
    results = run(runner, *args, "--device", "rocm", *opts, stdin=stdin)
    assert len(results) == len(reference)
    for row, ref in zip(results, reference):
        assert row["device"] == "rocm" and row["backend"] == "rocBLAS+CpuSimd", row
        assert row["kv_dtype"] == "f32" and row["kv_bytes"] == ref["kv_bytes"]
        assert row["weight_bytes"] == ref["weight_bytes"]
        assert row["rocm_gemm_calls"] == projections * len(ref["token_ids"]), row
        assert row["rocm_weight_uploads"] == projections, row
        assert row["rocm_weight_bytes"] == device_bytes, row
        assert row["prompt_digest"] == ref["prompt_digest"]
        assert row["token_ids"] == ref["token_ids"], (row, ref)


def test(runner, root, require_gpu, extra):
    gpu = run(runner, "doctor")[0]["rocm"]
    model = root / "qwen3"
    write_mini_hf_model(model)
    generate = ["generate", model, "--device", "rocm", "--prompt", "a b c", "--deterministic"]
    for option, value in (("--quant", "f16"), ("--quant", "i4"), ("--kv-dtype", "int8"),
                          ("--kv-quant-start", "1"), ("--gpu-layers", "0"), ("--gpu-layers", "auto"),
                          ("--speculative", "ngram")):
        message = run(runner, *generate, option, value, status=2)
        assert "ROCm generation" in message, message
    for ext in (".gguf", ".marrow"):
        archive = root / ("other" + ext)
        archive.write_bytes(b"GGUF" if ext == ".gguf" else b"MRW1")
        message = run(runner, "generate", archive, "--prompt", "a", "--device", "rocm", status=2)
        assert "ROCm generation" in message, message
    print("PASS ROCm rejects nine incompatible decoder options and formats")
    compare(runner, model, gpu)
    compare(runner, model, gpu, chat=True)
    if extra:
        compare(runner, extra, gpu, extra_model=True)
    if not gpu:
        if require_gpu:
            raise RuntimeError("AMD GPU, HIP and rocBLAS required")
        print("PASS CPU generation, chat and explicit ROCm rejection. AMD execution untested.")
        return
    print("PASS ROCm projection count, resident bytes, reuse after chat reset and CPU greedy parity")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--model", type=Path, help="Also compare a local dense HF model.")
    options = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        test(options.runner.resolve(), Path(temp), options.require_gpu, options.model)
