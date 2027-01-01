"""Flagship Demo WOW 2: one-command QLoRA fine-tune, rival comparison, merge-lora, and continuous-batching marrow_serve."""
from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import math
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]

SFT_ROWS = [
    {"messages": [{"role": "user", "content": "Explain gravity in one sentence."}, {"role": "assistant", "content": "Gravity attracts every mass toward every other mass."}]},
    {"messages": [{"role": "user", "content": "What does a transformer attention head do?"}, {"role": "assistant", "content": "It weighs relevant earlier tokens to build context."}]},
    {"messages": [{"role": "user", "content": "Define learning rate briefly."}, {"role": "assistant", "content": "The learning rate scales each optimizer weight update."}]},
    {"messages": [{"role": "user", "content": "Why use LoRA for fine-tuning?"}, {"role": "assistant", "content": "LoRA freezes base weights and trains tiny low-rank adapters."}]},
    {"messages": [{"role": "user", "content": "What is a KV cache?"}, {"role": "assistant", "content": "It stores past key and value vectors to skip recomputation."}]},
    {"messages": [{"role": "user", "content": "Summarize RMSNorm."}, {"role": "assistant", "content": "RMSNorm scales activations by their root mean square magnitude."}]},
    {"messages": [{"role": "user", "content": "Why quantize weights to INT4?"}, {"role": "assistant", "content": "INT4 shrinks memory footprint and speeds up memory-bound decode."}]},
    {"messages": [{"role": "user", "content": "What is gradient checkpointing?"}, {"role": "assistant", "content": "It trades extra forward compute for lower activation memory."}]},
    {"messages": [{"role": "user", "content": "Define continuous batching."}, {"role": "assistant", "content": "It schedules finished and new requests per decode step."}]},
    {"messages": [{"role": "user", "content": "What does marrow optimize for?"}, {"role": "assistant", "content": "Fast native zero-Python inference and clean agent-written models."}]},
]


def blood_env() -> dict[str, str]:
    env = os.environ.copy()
    if sys.platform == "win32":
        blood_dir = r"D:\tools\blood-0.0.30\bin"
        llvm_dir = r"D:\tools\llvm-21.1.8\bin"
        env["PATH"] = f"{blood_dir};{llvm_dir};{env.get('PATH', '')}"
        env["BLOOD_CC"] = rf"{llvm_dir}\clang.exe"
    return env


def make_rand(count: int, seed: int) -> list[float]:
    state = seed & 0xFFFFFFFF
    values: list[float] = []
    for _ in range(count):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        values.append(((state / 4294967296.0) - 0.5) * 0.12)
    return values


def write_safetensors(path: Path, tensors: dict[str, tuple[list[int], list[float]]]) -> None:
    header: dict[str, object] = {}
    body = bytearray()
    offset = 0
    for name, (shape, data) in tensors.items():
        raw = struct.pack(f"<{len(data)}f", *data)
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        body.extend(raw)
        offset += len(raw)
    header_bytes = json.dumps(header).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(body))


def write_mini_qwen3(model_dir: Path) -> dict[str, object]:
    model_dir.mkdir(parents=True, exist_ok=True)
    depth, dim, hidden, heads, kv_heads, vocab = 4, 128, 256, 4, 2, 256
    head_dim = dim // heads
    config = {
        "model_type": "qwen3",
        "hidden_size": dim,
        "intermediate_size": hidden,
        "num_hidden_layers": depth,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "hidden_act": "silu",
        "tie_word_embeddings": True,
        "bos_token_id": 0,
        "eos_token_id": 0,
    }
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    vocab_map = {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2}
    seed_tokens = [
        "user", "assistant", "\n", " ", ".", ",", "?", "-",
        "hello", "world", "Explain", "gravity", "in", "one", "sentence", "What", "does", "a", "the", "is", "to", "for", "and", "of",
    ]
    for token in seed_tokens:
        if token not in vocab_map:
            vocab_map[token] = len(vocab_map)
    for code in range(32, 127):
        ch = chr(code)
        if ch not in vocab_map and len(vocab_map) < vocab:
            vocab_map[ch] = len(vocab_map)
    while len(vocab_map) < vocab:
        vocab_map[f"tok_{len(vocab_map)}"] = len(vocab_map)
    tokenizer_obj = {
        "added_tokens": [
            {"id": 0, "content": "<|endoftext|>", "special": True},
            {"id": 1, "content": "<|im_start|>", "special": True},
            {"id": 2, "content": "<|im_end|>", "special": True},
        ],
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "decoder": {"type": "Fuse"},
        "model": {"type": "BPE", "vocab": vocab_map, "merges": []},
    }
    (model_dir / "tokenizer.json").write_text(json.dumps(tokenizer_obj), encoding="utf-8")
    tensors: dict[str, tuple[list[int], list[float]]] = {
        "model.embed_tokens.weight": ([vocab, dim], make_rand(vocab * dim, 101)),
        "model.norm.weight": ([dim], [1.0] * dim),
    }
    for layer_idx in range(depth):
        prefix = f"model.layers.{layer_idx}"
        tensors[f"{prefix}.input_layernorm.weight"] = ([dim], [1.0] * dim)
        tensors[f"{prefix}.post_attention_layernorm.weight"] = ([dim], [1.0] * dim)
        tensors[f"{prefix}.self_attn.q_norm.weight"] = ([head_dim], [1.0] * head_dim)
        tensors[f"{prefix}.self_attn.k_norm.weight"] = ([head_dim], [1.0] * head_dim)
        tensors[f"{prefix}.self_attn.q_proj.weight"] = ([dim, dim], make_rand(dim * dim, 200 + layer_idx * 10))
        tensors[f"{prefix}.self_attn.k_proj.weight"] = ([kv_heads * head_dim, dim], make_rand(kv_heads * head_dim * dim, 201 + layer_idx * 10))
        tensors[f"{prefix}.self_attn.v_proj.weight"] = ([kv_heads * head_dim, dim], make_rand(kv_heads * head_dim * dim, 202 + layer_idx * 10))
        tensors[f"{prefix}.self_attn.o_proj.weight"] = ([dim, dim], make_rand(dim * dim, 203 + layer_idx * 10))
        tensors[f"{prefix}.mlp.gate_proj.weight"] = ([hidden, dim], make_rand(hidden * dim, 204 + layer_idx * 10))
        tensors[f"{prefix}.mlp.up_proj.weight"] = ([hidden, dim], make_rand(hidden * dim, 205 + layer_idx * 10))
        tensors[f"{prefix}.mlp.down_proj.weight"] = ([dim, hidden], make_rand(dim * hidden, 206 + layer_idx * 10))
    write_safetensors(model_dir / "model.safetensors", tensors)
    return config


def resolve_model_dir(work_dir: Path) -> tuple[Path, str, int]:
    env_override = os.environ.get("MARROW_QWEN3_DIR", "").strip()
    candidates = []
    if env_override:
        candidates.append(Path(env_override))
    candidates.append(Path.home() / ".cache" / "models" / "hf_marrow" / "Qwen3-0.6B")
    for candidate in candidates:
        if candidate.exists() and (candidate / "config.json").exists() and (candidate / "tokenizer.json").exists():
            config = json.loads((candidate / "config.json").read_text(encoding="utf-8"))
            return candidate, "Qwen3-0.6B", int(config["hidden_size"])
    fallback_dir = work_dir / "mini_qwen3"
    config = write_mini_qwen3(fallback_dir)
    return fallback_dir, "mini_qwen3", int(config["hidden_size"])


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_server_ready(port: int, timeout: float = 45.0) -> dict[str, object]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            conn.close()
            if resp.status == 200:
                return json.loads(body)
        except Exception:
            time.sleep(0.2)
    raise RuntimeError(f"marrow_serve failed to respond on port {port} within {timeout}s")


def run_pytorch_rival(model_dir: Path, steps: int, seq_len: int, rank: int) -> dict[str, object]:
    rival_code = r"""
import json, math, sys, time
from pathlib import Path
t_import0 = time.perf_counter()
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors import safe_open
except Exception as err:
    print(json.dumps({"status": "unavailable", "reason": str(err)}))
    raise SystemExit(0)

if torch.cuda.is_available():
    device = torch.device("cuda")
    device_name = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
    device_name = "mps"
else:
    print(json.dumps({"status": "unavailable", "reason": "no GPU torch backend (cuda/mps)"}))
    raise SystemExit(0)

model_dir = Path(sys.argv[1])
steps = int(sys.argv[2])
seq_len = int(sys.argv[3])
rank = int(sys.argv[4])

model_config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
dim = model_config["hidden_size"]
hidden = model_config["intermediate_size"]
depth = model_config["num_hidden_layers"]
heads = model_config["num_attention_heads"]
kv_heads = model_config["num_key_value_heads"]
head_dim = model_config.get("head_dim", dim // heads)
vocab = model_config["vocab_size"]
eps = model_config.get("rms_norm_eps", 1e-6)
rope_theta = model_config.get("rope_theta", 10000.0)
tie_emb = model_config.get("tie_word_embeddings", True)

idx_path = model_dir / "model.safetensors.index.json"
weights = {}
if idx_path.exists():
    wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    files = {}
    for key, fname in wmap.items():
        if fname not in files:
            files[fname] = safe_open(str(model_dir / fname), framework="pt", device="cpu")
        weights[key] = files[fname].get_tensor(key)
else:
    with safe_open(str(model_dir / "model.safetensors"), framework="pt", device="cpu") as sf:
        for key in sf.keys():
            weights[key] = sf.get_tensor(key)

dtype = torch.bfloat16 if device_name == "cuda" else torch.float16
tok_emb = weights["model.embed_tokens.weight"].to(device=device, dtype=dtype)
final_norm = weights["model.norm.weight"].to(device=device, dtype=torch.float32)
lm_head = tok_emb if tie_emb else weights["lm_head.weight"].to(device=device, dtype=dtype)

def make_lora_pair(out_dim, in_dim):
    a_param = nn.Parameter(torch.randn(rank, in_dim, device=device, dtype=torch.float32) * (1.0 / math.sqrt(in_dim)))
    b_param = nn.Parameter(torch.zeros(out_dim, rank, device=device, dtype=torch.float32))
    return a_param, b_param

layers = []
params = []
scale = (rank * 2.0) / rank
for layer_idx in range(depth):
    pfx = f"model.layers.{layer_idx}"
    entry = {
        "n1": weights[f"{pfx}.input_layernorm.weight"].to(device=device, dtype=torch.float32),
        "n2": weights[f"{pfx}.post_attention_layernorm.weight"].to(device=device, dtype=torch.float32),
        "qn": weights.get(f"{pfx}.self_attn.q_norm.weight"),
        "kn": weights.get(f"{pfx}.self_attn.k_norm.weight"),
    }
    if entry["qn"] is not None:
        entry["qn"] = entry["qn"].to(device=device, dtype=torch.float32)
    if entry["kn"] is not None:
        entry["kn"] = entry["kn"].to(device=device, dtype=torch.float32)
    for proj_name, suffix in (
        ("q", "self_attn.q_proj.weight"),
        ("k", "self_attn.k_proj.weight"),
        ("v", "self_attn.v_proj.weight"),
        ("o", "self_attn.o_proj.weight"),
        ("gate", "mlp.gate_proj.weight"),
        ("up", "mlp.up_proj.weight"),
        ("down", "mlp.down_proj.weight"),
    ):
        base_w = weights[f"{pfx}.{suffix}"].to(device=device, dtype=dtype)
        lora_a, lora_b = make_lora_pair(base_w.shape[0], base_w.shape[1])
        entry[proj_name] = (base_w, lora_a, lora_b)
        params.extend([lora_a, lora_b])
    layers.append(entry)

if device_name == "cuda":
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
cold_start_ms = (time.perf_counter() - t_import0) * 1000.0

opt = torch.optim.AdamW(params, lr=2e-4)
input_ids = torch.arange(seq_len, device=device) % vocab
targets = (input_ids + 1) % vocab
inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
positions = torch.arange(seq_len, device=device, dtype=torch.float32)
freqs = torch.outer(positions, inv_freq)
cos_t = freqs.cos().to(dtype)
sin_t = freqs.sin().to(dtype)

def rms_norm(x, w):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w).to(dtype)

def lora_lin(x, pack):
    base_w, lora_a, lora_b = pack
    return F.linear(x, base_w) + (F.linear(F.linear(x, lora_a.to(dtype)), lora_b.to(dtype)) * scale)

def apply_rope(t):
    half = head_dim // 2
    x1, x2 = t[..., :half], t[..., half:]
    return torch.cat([x1 * cos_t - x2 * sin_t, x1 * sin_t + x2 * cos_t], dim=-1)

losses = []
t_train0 = time.perf_counter()
for _ in range(steps):
    opt.zero_grad(set_to_none=True)
    h = F.embedding(input_ids, tok_emb)
    for entry in layers:
        u = rms_norm(h, entry["n1"])
        query = lora_lin(u, entry["q"]).view(seq_len, heads, head_dim)
        key = lora_lin(u, entry["k"]).view(seq_len, kv_heads, head_dim)
        value = lora_lin(u, entry["v"]).view(seq_len, kv_heads, head_dim)
        if entry["qn"] is not None:
            query = rms_norm(query, entry["qn"])
        if entry["kn"] is not None:
            key = rms_norm(key, entry["kn"])
        query = apply_rope(query.transpose(0, 1))
        key = apply_rope(key.transpose(0, 1))
        value = value.transpose(0, 1)
        if heads != kv_heads:
            key = key.repeat_interleave(heads // kv_heads, dim=0)
            value = value.repeat_interleave(heads // kv_heads, dim=0)
        attn_out = F.scaled_dot_product_attention(query.unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0), is_causal=True)
        attn_out = attn_out.squeeze(0).transpose(0, 1).contiguous().view(seq_len, heads * head_dim)
        h = h + lora_lin(attn_out, entry["o"])
        normed = rms_norm(h, entry["n2"])
        ffn = F.silu(lora_lin(normed, entry["gate"])) * lora_lin(normed, entry["up"])
        h = h + lora_lin(ffn, entry["down"])
    logits = F.linear(rms_norm(h, final_norm), lm_head)
    loss = F.cross_entropy(logits.float(), targets)
    loss.backward()
    opt.step()
    losses.append(float(loss.item()))

if device_name == "cuda":
    torch.cuda.synchronize()
    peak_mem = int(torch.cuda.max_memory_allocated())
elif device_name == "mps":
    torch.mps.synchronize()
    peak_mem = int(torch.mps.current_allocated_memory())
else:
    peak_mem = 0
train_ms = (time.perf_counter() - t_train0) * 1000.0
tok_s = (steps * seq_len) / (train_ms / 1000.0) if train_ms > 0 else 0.0
print(json.dumps({
    "status": "ok",
    "device": device_name,
    "dtype": str(dtype),
    "cold_start_ms": round(cold_start_ms, 1),
    "train_ms": round(train_ms, 1),
    "tok_s": round(tok_s, 2),
    "peak_vram_bytes": peak_mem,
    "first_loss": round(losses[0], 5),
    "last_loss": round(losses[-1], 5),
}))
"""
    cmd = ["uv", "run", "--no-project", "--with", "torch", "--with", "safetensors", "python", "-c", rival_code, str(model_dir), str(steps), str(seq_len), str(rank)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240)
        if proc.returncode != 0:
            return {"status": "unavailable", "reason": (proc.stderr or proc.stdout).strip()[-400:]}
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as err:
        return {"status": "unavailable", "reason": str(err)}


def run_serve_checks(serve_exe: Path, merged_dir: Path, hidden_size: int, quant_mode: str) -> dict[str, object]:
    port = free_port()
    proc = subprocess.Popen(
        [
            str(serve_exe), str(merged_dir),
            "--host", "127.0.0.1", "--port", str(port),
            "--max-batch", "8", "--max-seq", "256",
            "--quant", quant_mode, "--kv-dtype", "fp16",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
        env=blood_env(),
    )
    try:
        health = wait_server_ready(port)
        assert health.get("paged_batch") is True, f"paged_batch not enabled: {health}"

        def sse_client(client_index: int) -> tuple[int, bool, int]:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=45)
            payload = json.dumps({
                "model": "qwen3",
                "messages": [{"role": "user", "content": f"hello world {client_index}"}],
                "max_tokens": 16,
                "temperature": 0.0,
                "stream": True,
            })
            conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            conn.close()
            return (resp.status, "data: [DONE]" in raw, raw.count("data: {"))

        t_sse0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            sse_results = list(executor.map(sse_client, range(8)))
        sse_ms = (time.perf_counter() - t_sse0) * 1000.0
        for status_code, has_done, num_chunks in sse_results:
            assert status_code == 200 and has_done, f"SSE client failed: status={status_code} done={has_done} chunks={num_chunks}"
        total_chunks = sum(item[2] for item in sse_results)

        # Single streaming request for TTFT & decode tok/s
        stream_conn = http.client.HTTPConnection("127.0.0.1", port, timeout=45)
        payload_single = json.dumps({
            "model": "qwen3",
            "messages": [{"role": "user", "content": "Explain gravity in one sentence."}],
            "max_tokens": 32,
            "temperature": 0.0,
            "stream": True,
        })
        t_single0 = time.perf_counter()
        stream_conn.request("POST", "/v1/chat/completions", body=payload_single, headers={"Content-Type": "application/json"})
        stream_resp = stream_conn.getresponse()
        ttft_ms = 0.0
        single_chunks = 0
        while True:
            raw_line = stream_resp.readline()
            if not raw_line:
                break
            line_text = raw_line.decode("utf-8", errors="replace").strip()
            if line_text.startswith("data: {"):
                if ttft_ms == 0.0:
                    ttft_ms = (time.perf_counter() - t_single0) * 1000.0
                single_chunks += 1
        single_total_ms = (time.perf_counter() - t_single0) * 1000.0
        stream_conn.close()
        decode_ms = max(single_total_ms - ttft_ms, 0.001)
        decode_tok_s = (max(single_chunks - 1, 1)) / (decode_ms / 1000.0)

        # Structured tool_calls request
        tools_payload = [
            {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
        ]
        tool_conn = http.client.HTTPConnection("127.0.0.1", port, timeout=45)
        tool_conn.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps({
                "model": "qwen3",
                "messages": [{"role": "user", "content": "Check weather in Tokyo"}],
                "tools": tools_payload,
                "max_tokens": 24,
                "temperature": 0.0,
            }),
            headers={"Content-Type": "application/json"},
        )
        tool_resp = tool_conn.getresponse()
        tool_body = json.loads(tool_resp.read().decode("utf-8", errors="replace"))
        tool_conn.close()
        assert tool_resp.status == 200
        choice_msg = tool_body["choices"][0]["message"]
        has_tool_or_content = ("tool_calls" in choice_msg) or (choice_msg.get("content") is not None)
        assert has_tool_or_content

        # Embeddings L2 norm check
        emb_conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        emb_conn.request("POST", "/v1/embeddings", body=json.dumps({"model": "qwen3", "input": "hello world"}), headers={"Content-Type": "application/json"})
        emb_resp = emb_conn.getresponse()
        emb_body = json.loads(emb_resp.read().decode("utf-8", errors="replace"))
        emb_conn.close()
        embedding = emb_body["data"][0]["embedding"]
        emb_norm = math.sqrt(sum(value * value for value in embedding))
        assert emb_resp.status == 200 and len(embedding) == hidden_size and abs(emb_norm - 1.0) < 0.05

        return {
            "quant": quant_mode,
            "paged_batch": True,
            "sse_8_clients_ms": round(sse_ms, 2),
            "sse_8_total_chunks": total_chunks,
            "single_ttft_ms": round(ttft_ms, 2),
            "single_chunks": single_chunks,
            "single_decode_tok_s": round(decode_tok_s, 2),
            "tool_calls_status": tool_resp.status,
            "tool_calls_present": "tool_calls" in choice_msg,
            "embedding_dim": len(embedding),
            "embedding_norm": round(emb_norm, 6),
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--rank", type=int, default=8)
    args = parser.parse_args()

    is_macos = sys.platform == "darwin"
    run_exe = ROOT / "build" / ("marrow_run" if is_macos else "marrow_run.exe")
    serve_exe = ROOT / "build" / ("marrow_serve" if is_macos else "marrow_serve.exe")
    if not run_exe.exists() or not serve_exe.exists():
        raise FileNotFoundError(f"missing binary: run={run_exe.exists()} serve={serve_exe.exists()}")

    work_dir = Path(tempfile.mkdtemp(prefix="marrow_demo_wow2_"))
    try:
        model_dir, model_kind, hidden_size = resolve_model_dir(work_dir)
        sft_path = work_dir / "custom_sft.jsonl"
        sft_path.write_text("\n".join(json.dumps(row) for row in SFT_ROWS[:4]) + "\n", encoding="utf-8")
        adapter_dir = work_dir / "adapter"
        merged_dir = work_dir / "merged"
        telemetry_path = work_dir / "telemetry.jsonl"

        # Stage 1: One-command Marrow QLoRA fine-tune
        print(f"[1/4] One-command marrow_run finetune ({model_kind}, QLoRA + grad-ckpt + BF16)...")
        ft_cmd = [
            str(run_exe), "finetune", str(model_dir),
            "--qlora", "--grad-checkpoint", "--bf16", "--pack",
            "--data", str(sft_path),
            "--out", str(adapter_dir),
            "--telemetry", str(telemetry_path),
            "--rank", str(args.rank),
            "--lr", "5e-4",
            "--steps", str(args.steps),
            "--seq-len", str(args.seq_len),
            "--batch", "1",
            "--format", "json",
        ]
        t_ft0 = time.perf_counter()
        ft_proc = subprocess.run(ft_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=blood_env(), timeout=300)
        cold_plus_train_ms = (time.perf_counter() - t_ft0) * 1000.0
        if ft_proc.returncode != 0:
            raise RuntimeError(f"marrow_run finetune failed ({ft_proc.returncode}):\n{ft_proc.stdout}\n{ft_proc.stderr}")
        ft_json = json.loads(ft_proc.stdout.strip().splitlines()[-1])
        assert ft_json["status"] == "ok" and ft_json["qlora"] is True and ft_json["grad_checkpoint"] is True
        assert ft_json["last_loss"] < ft_json["first_loss"], f"loss did not drop: {ft_json}"
        assert (adapter_dir / "adapter_model.safetensors").exists() and (adapter_dir / "adapter_config.json").exists()
        assert telemetry_path.exists() and telemetry_path.stat().st_size > 0
        ft_json["cold_plus_train_ms"] = round(cold_plus_train_ms, 1)
        ft_json["telemetry_bytes"] = telemetry_path.stat().st_size
        ft_json["adapter_dir"] = "<temp>/adapter"
        print("  Marrow QLoRA OK:", json.dumps(ft_json))

        # Stage 2: Fair PyTorch rival comparison
        print(f"[2/4] Running PyTorch rival comparison ({model_kind})...")
        rival_json = run_pytorch_rival(model_dir, args.steps, args.seq_len, args.rank)
        print("  PyTorch rival:", json.dumps(rival_json))

        # Stage 3: merge-lora export
        print("[3/4] Running marrow_run merge-lora...")
        merge_cmd = [str(run_exe), "merge-lora", str(model_dir), "--adapter", str(adapter_dir), "--out", str(merged_dir), "--format", "json"]
        t_merge0 = time.perf_counter()
        merge_proc = subprocess.run(merge_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=blood_env(), timeout=240)
        merge_ms = (time.perf_counter() - t_merge0) * 1000.0
        if merge_proc.returncode != 0:
            raise RuntimeError(f"merge-lora failed ({merge_proc.returncode}):\n{merge_proc.stdout}\n{merge_proc.stderr}")
        merge_json = json.loads(merge_proc.stdout.strip().splitlines()[-1])
        assert merge_json["status"] == "ok" and merge_json["merged_layers"] > 0
        assert (merged_dir / "model.safetensors").exists() and (merged_dir / "config.json").exists() and (merged_dir / "tokenizer.json").exists()
        merge_json["merge_ms"] = round(merge_ms, 1)
        merge_json["out_dir"] = "<temp>/merged"
        print("  Merge OK:", json.dumps(merge_json))

        # Stage 4: Live continuous-batching marrow_serve on merged model
        quant_mode = "i4" if model_kind == "Qwen3-0.6B" else "f32"
        print(f"[4/4] Serving merged model via marrow_serve (--quant {quant_mode} --kv-dtype fp16 --max-batch 8)...")
        serve_json = run_serve_checks(serve_exe, merged_dir, hidden_size, quant_mode)
        print("  Serve OK:", json.dumps(serve_json))

        report = {
            "platform": "macos" if is_macos else "windows",
            "demo": "wow2_qlora_merge_serve",
            "model_kind": model_kind,
            "hidden_size": hidden_size,
            "steps": args.steps,
            "seq_len": args.seq_len,
            "rank": args.rank,
            "marrow_finetune": ft_json,
            "pytorch_rival": rival_json,
            "merge_lora": merge_json,
            "marrow_serve": serve_json,
        }
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"Wrote {out_path}")
        return 0
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
