"""Exercise the production CPU decoder with a tiny checkpoint and scalar SSD oracle."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

from phase_e4_serve_grammar_gate import make_rand, write_mini_tokenizer, write_safetensors

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
CONFIG = dict(model_type="marrow_ssd", architectures=["MarrowSSDForCausalLM"],
              hidden_size=32, intermediate_size=64, num_hidden_layers=2,
              num_attention_heads=4, num_key_value_heads=2, head_dim=8,
              vocab_size=32, max_position_embeddings=128, hidden_act="silu",
              tie_word_embeddings=True, bos_token_id=1, eos_token_id=2,
              ssd_layers=[1], state_size=3)


def fixture(folder):
    """Identity embedding, residual first layer and FFN. Only the second mixer changes logits."""
    weights = {"model.norm.weight": ([32], [1.] * 32),
               "model.embed_tokens.weight": ([32, 32], [float(j % 33 == 0) for j in range(1024)])}
    projections = {}
    for i in range(2):
        layer = f"model.layers.{i}"
        for norm in ("input_layernorm", "post_attention_layernorm"):
            weights[f"{layer}.{norm}.weight"] = [32], [1.] * 32
        for name, shape in (("gate", [64, 32]), ("up", [64, 32]), ("down", [32, 64])):
            weights[f"{layer}.mlp.{name}_proj.weight"] = shape, [0.] * 2048
        for j, name in enumerate("qkvo"):
            rows = 16 if name in "kv" else 32
            matrix = make_rand(rows * 32, 210 + j, 0.35) if i else [0.] * (rows * 32)
            weights[f"{layer}.self_attn.{name}_proj.weight"] = [rows, 32], matrix
            projections[name] = matrix
    write_mini_tokenizer(folder / "tokenizer.json", 32)
    write_safetensors(folder / "model.safetensors", weights)
    return projections


def oracle(weights, prompt, count):
    memory = [[0.] * 3 for _ in range(32)]
    prev = [0.] * 32
    scale = 1. / math.sqrt(1. / 32 + 1e-5)
    out = []
    tokens = list(prompt)
    for i in range(len(prompt) + count - 1):
        token = tokens[i]
        q, k, v = ([w * scale for w in weights[name][token::32]] for name in "qkv")
        mixed = []
        for d in range(32):
            base = (d // 8) * 4
            decay = 1 / (1 + math.exp(k[base] - 2))
            gate = 1 / (1 + math.exp(-v[base]))
            x = q[d] + 0.25 * prev[d]
            for m in range(3):
                memory[d][m] = memory[d][m] * decay + (1 - decay) * x * k[base + m + 1]
            mixed.append(gate * (x + sum(s * v[base + 1 + m] for m, s in enumerate(memory[d]))))
        prev = q
        if i < len(prompt) - 1:
            continue
        # Final RMSNorm rescales by a common positive factor. The tied head is identity.
        scores = [int(j == token) + sum(weights["o"][32 * j + k] * mixed[k] for k in range(32))
                  for j in range(32)]
        best = max(range(32), key=scores.__getitem__)
        out.append(best)
        tokens.append(best)
        if best == 2:
            break
    return out


def check(runner, folder):
    def config(**changes):
        (folder / "config.json").write_text(json.dumps({**CONFIG, **changes}), encoding="utf8")

    def cli(command, *opts, ok=True):
        cmd = [runner, command, folder, "--json", *opts]
        result = subprocess.run(cmd, input=b"", capture_output=True, timeout=45)
        assert not (result.stderr if ok else result.stdout), (opts, result)
        record = json.loads(result.stdout if ok else result.stderr)
        assert (result.returncode == 0) == ok, (opts, record)
        assert record["status"] == ("ok" if ok else "error"), record
        if not ok:
            assert "token_ids" not in record and record["message"]
        return record

    def invoke(*opts, ok=True):
        return cli("generate", "--deterministic", "--max-tokens", "9", *opts, ok=ok)

    weights = fixture(folder)
    expected = oracle(weights, [1, 16], 9)
    assert len(expected) >= 4 and len(set(expected)) > 1
    config()
    plan = cli("fit", "--vram-mb", "1024")
    assert plan["generation"] == "ssd_cpu" and plan["device"] == "cpu"
    assert not plan["gpu_supported"] and not plan["fits"]
    assert plan["max_seq"] == 128
    for text, device in [("a", "cpu"), ("<|im_start|>a", "auto")]:
        got = invoke("--prompt", text, "--device", device)
        assert got["token_ids"] == expected, (expected, got)
        assert got["prompt_tokens"] == 2 and got["device"] == "cpu"
        assert got["kv_bytes"] == plan["kv_bytes"] == (128 * 16 * 2 + 32 * 4) * 4
        assert got["weight_bytes"] == plan["weight_bytes"]
    # Exercise both sides of the parallel attention threshold and partial
    # key panels. Compare the recurrent state through all cached steps.
    for length in (15, 16, 17, 31, 33, 119):
        text = ("abcd" * 30)[:length - 1]
        prompt = [1, *(16 + i % 4 for i in range(len(text)))]
        got = invoke("--device", "cpu", "--prompt", text)
        assert got["prompt_tokens"] == length, got
        assert got["token_ids"] == oracle(weights, prompt, 9), (length, got)
    cli("chat", "--device", "cpu", ok=False)
    for options in (["--device", "cuda"], ["--gpu-layers", "1"], ["--max-seq", "9"],
                    ["--kv-dtype", "int8"], ["--quant", "i4"], ["--chat-format", "llama3"]):
        invoke("--prompt", "a", *options, ok=False)
    for invalid in (dict(state_size=4), dict(ssd_layers=[0]), dict(model_type="llama"),
                    dict(model_type="unknown_decoder"), dict(bos_token_id=-1),
                    dict(hidden_activation="relu"), dict(hidden_activation=None),
                    dict(hidden_act="relu", hidden_activation="silu"),
                    dict(ssm_state_size=4), dict(ssm_state_size="3"),
                    dict(num_local_experts=0, num_experts=2), dict(num_local_experts="0"),
                    dict(architectures=["LlamaForCausalLM"]), dict(max_position_embeddings=512)):
        config(**invalid)
        invoke("--prompt", "a", "--device", "cpu", ok=False)
    cfg = folder / "config.json"
    aliases = {**CONFIG, "hidden_activation": "silu", "ssm_state_size": 3}
    del aliases["state_size"], aliases["hidden_act"]
    cfg.write_text(json.dumps(aliases), encoding="utf8")
    assert invoke("--prompt", "a", "--device", "cpu")["token_ids"] == expected
    dense = {**CONFIG, "model_type": "llama", "architectures": ["LlamaForCausalLM"]}
    del dense["ssd_layers"], dense["state_size"]
    cfg.write_text(json.dumps(dense), encoding="utf8")
    ordinary = invoke("--prompt", "<|im_start|>a", "--device", "cpu")
    assert ordinary["token_ids"] != expected
    disabled = dict(state_size=0, ssm_state_size=0, num_local_experts=0, num_experts=0)
    cfg.write_text(json.dumps({**dense, **disabled}), encoding="utf8")
    assert invoke("--prompt", "<|im_start|>a", "--device", "cpu")["token_ids"] == ordinary["token_ids"]
    for key in disabled:
        for invalid in (2, -1, "0", None, True, 0.25):
            cfg.write_text(json.dumps({**dense, **disabled, key: invalid}), encoding="utf8")
            invoke("--prompt", "a", "--device", "cpu", ok=False)
        cli("fit", "--vram-mb", "1024", ok=False)
    del dense["model_type"]
    cfg.write_text(json.dumps(dense), encoding="utf8")
    legacy = invoke("--prompt", "<|im_start|>a", "--device", "cpu")
    assert legacy["token_ids"] == ordinary["token_ids"]
    del dense["architectures"]
    cfg.write_text(json.dumps(dense), encoding="utf8")
    invoke("--prompt", "a", "--device", "cpu", ok=False)
    print("PASS SSD prefill, cached decoding, BOS, incompatible routes and layouts", expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", required=True, type=Path)
    with tempfile.TemporaryDirectory() as temp:
        check(parser.parse_args().runner.resolve(), Path(temp))
