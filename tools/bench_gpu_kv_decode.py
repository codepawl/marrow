"""Verify GPU-resident KV-cache decode parity (vs CPU + PyTorch) and benchmark tok/s on CUDA or Metal."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
BACKEND = "metal" if sys.platform == "darwin" else "cuda"
GPU = f"marrow_{BACKEND}"
SYS = f"{GPU}.{BACKEND.capitalize()}TrainSys"
BUILD = ROOT / "build"
CUBIN = BUILD / "marrow_cuda_train_ops.cubin"


def driver_source() -> str:
    init = (
        f"if {SYS}.init() != 0i32 {{ return 2u8 }}"
        if BACKEND == "metal"
        else 'marrow_cuda.cuda_train_init_path(std.os.args()[0u64]) catch { _ => { return 2u8 } }'
    )
    arg_off = "0u64" if BACKEND == "metal" else "1u64"
    return f"""namespace gpu_kv_decode

fn parse_u64_arg(s: str) -> u64 {{
    let b = std.bytes.of_str(s)
    let acc = 0u64
    for i in 0u64..b.len() {{
        let c = b[i]
        if c >= 48u8 && c <= 57u8 {{
            acc = acc * 10u64 + (c - 48u8).to_u64()
        }}
    }}
    acc
}}

pub fn main() -> u8 needs {{ std.sys.Stdio, std.sys.Env, std.sys.Fs }} {{
    provide {{ marrow_core.Backend.CpuSimd, {SYS}, {GPU}_nn.DecoderInfer }} {{
        {init}
        let args = std.os.args()
        let cmd = args[{arg_off}]
        let before = {SYS}.live_allocs()
        if cmd == "verify" {{
            let (d32, d16) = verify_all_kv() catch {{
                err => {{
                    std.sys.Stdio.eprintln(std.text.show(err))
                    return 3u8
                }}
            }}
            if {SYS}.live_allocs() != before {{
                std.sys.Stdio.eprintln("LEAK: live_allocs before=${{before}} after=${{{SYS}.live_allocs()}}")
                return 4u8
            }}
            let msg = "VERIFY_OK backend={BACKEND} max_diff_f32="
            std.text.push_f64(mut msg, d32.to_f64(), 7u8)
            msg.push(" max_diff_fp16=")
            std.text.push_f64(mut msg, d16.to_f64(), 7u8)
            msg.push(" live_allocs=${{{SYS}.live_allocs()}}\n")
            std.sys.Stdio.write_out(msg) catch {{ _ => {{}} }}
            return 0u8
        }}
        if cmd == "pytorch_parity" {{
            let wpath = args[{arg_off} + 1u64]
            export_and_run_parity(wpath, 16u64, 16u64, 2u64, 64u64, 128u64, 4u64, 2u64, 64u64) catch {{
                err => {{
                    std.sys.Stdio.eprintln(std.text.show(err))
                    return 5u8
                }}
            }}
            if {SYS}.live_allocs() != before {{
                std.sys.Stdio.eprintln("LEAK in pytorch_parity")
                return 6u8
            }}
            return 0u8
        }}
        if cmd == "bench" {{
            let depth = parse_u64_arg(args[{arg_off} + 1u64])
            let dim = parse_u64_arg(args[{arg_off} + 2u64])
            let hidden = parse_u64_arg(args[{arg_off} + 3u64])
            let heads = parse_u64_arg(args[{arg_off} + 4u64])
            let kv_heads = parse_u64_arg(args[{arg_off} + 5u64])
            let vocab = parse_u64_arg(args[{arg_off} + 6u64])
            let prompt_len = parse_u64_arg(args[{arg_off} + 7u64])
            let gen_len = parse_u64_arg(args[{arg_off} + 8u64])
            let mode = args[{arg_off} + 9u64]
            let fp16 = mode == "fp16"
            bench_decode(depth, dim, hidden, heads, kv_heads, vocab, prompt_len, gen_len, fp16, 3u64, 10u64) catch {{
                err => {{
                    std.sys.Stdio.eprintln(std.text.show(err))
                    return 7u8
                }}
            }}
            if {SYS}.live_allocs() != before {{
                std.sys.Stdio.eprintln("LEAK in bench")
                return 8u8
            }}
            return 0u8
        }}
        std.sys.Stdio.eprintln("unknown cmd")
        return 9u8
    }}
}}
"""


def build_runner(ws: Path) -> Path:
    packages = ["marrow_core", "marrow_autograd", "marrow_optim", "marrow_nn", "marrow_io", GPU, GPU + "_nn"]
    for package in packages:
        shutil.copytree(
            ROOT / "pkg" / package,
            ws / "pkg" / package,
            ignore=shutil.ignore_patterns("workspace.blood", "kernels", "*.metal", "nax_bench.m"),
        )
    shutil.copy2(ROOT / "package.lock", ws / "package.lock")
    members = ",\n".join(f'        "pkg/{package}"' for package in packages)
    (ws / "workspace.blood").write_text(
        "Workspace {\n    members: [\n" + members + ',\n        "app",\n    ]\n}\n',
        encoding="utf-8",
    )
    app = ws / "app"
    app.mkdir()
    (app / "package.blood").write_text(
        f"""Package {{
    name: "gpu_kv_decode"
    version: "0.3.10"
    entry: "gpu_kv_decode.main"
    caps: [.Stdio, .Env, .Fs]
    deps: [
        Dep {{ name: "marrow_core" }}
        Dep {{ name: "marrow_autograd" }}
        Dep {{ name: "marrow_nn" }}
        Dep {{ name: "marrow_io" }}
        Dep {{ name: "{GPU}", allow_ffi: true }}
        Dep {{ name: "{GPU}_nn", allow_ffi: true }}
    ]
}}
""",
        encoding="utf-8",
    )
    shutil.copy2(ROOT / "tests" / "gpu_kv_decode.blood", app / "gpu_kv_decode.blood")
    (app / "main.blood").write_text(driver_source(), encoding="utf-8")
    exe = ws / ("gpu_kv_decode.exe" if os.name == "nt" else "gpu_kv_decode")
    subprocess.run(
        [os.environ.get("BLOOD_BIN", "blood"), "build", "gpu_kv_decode.main", "--release", "-o", str(exe)],
        cwd=ws,
        check=True,
    )
    return exe


def run_exe(executable: Path, cli_args: list[str]) -> str:
    command = [str(executable)]
    if BACKEND == "cuda":
        command.append(str(CUBIN))
    command.extend(cli_args)
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"Command failed ({completed.returncode}): {command}\nSTDERR:\n{completed.stderr}\nSTDOUT:\n{completed.stdout}")
    return completed.stdout


def load_safetensors_numpy(path: Path) -> dict[str, "np.ndarray"]:
    import numpy as np

    raw = path.read_bytes()
    header_len = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    base = 8 + header_len
    tensors = {}
    for key, info in header.items():
        if key == "__metadata__":
            continue
        start, end = info["data_offsets"]
        shape = tuple(info["shape"])
        tensor_array = np.frombuffer(raw[base + start : base + end], dtype=np.float32).reshape(shape).copy()
        tensors[key] = tensor_array
    return tensors


def torch_kv_forward_and_bench(
    weights: dict[str, "np.ndarray"] | None,
    depth: int,
    dim: int,
    hidden: int,
    heads: int,
    kv_heads: int,
    vocab: int,
    prompt_len: int,
    gen_len: int,
    bench_device: str | None = None,
    fp16: bool = False,
):
    import torch
    import torch.nn.functional as F

    device = torch.device(bench_device or "cpu")
    dtype = torch.float16 if fp16 else torch.float32
    head_dim = dim // heads
    group = heads // kv_heads
    eps = 1e-5
    theta = 10000.0

    def to_tensor(array_data):
        return torch.from_numpy(array_data).to(device=device, dtype=dtype)

    if weights is not None:
        tok_emb = to_tensor(weights["0.weight"])
        layers = []
        for layer_index in range(depth):
            prefix = f"{layer_index + 1}"
            layers.append(
                {
                    "n1": to_tensor(weights[f"{prefix}.norm1.weight"]),
                    "wq": to_tensor(weights[f"{prefix}.q_proj.weight"]),
                    "wk": to_tensor(weights[f"{prefix}.k_proj.weight"]),
                    "wv": to_tensor(weights[f"{prefix}.v_proj.weight"]),
                    "wo": to_tensor(weights[f"{prefix}.o_proj.weight"]),
                    "n2": to_tensor(weights[f"{prefix}.norm2.weight"]),
                    "wg": to_tensor(weights[f"{prefix}.gate_proj.weight"]),
                    "wu": to_tensor(weights[f"{prefix}.up_proj.weight"]),
                    "wd": to_tensor(weights[f"{prefix}.down_proj.weight"]),
                }
            )
        n_fin = to_tensor(weights[f"{depth + 1}.weight"])
        lm_head = to_tensor(weights[f"{depth + 2}.weight"])
    else:
        torch.manual_seed(99)
        scale_init = 0.02
        tok_emb = (torch.randn(vocab, dim) * scale_init).to(device=device, dtype=dtype)
        layers = []
        for _ in range(depth):
            layers.append(
                {
                    "n1": torch.ones(dim, device=device, dtype=dtype),
                    "wq": (torch.randn(dim, dim) * scale_init).to(device=device, dtype=dtype),
                    "wk": (torch.randn(kv_heads * head_dim, dim) * scale_init).to(device=device, dtype=dtype),
                    "wv": (torch.randn(kv_heads * head_dim, dim) * scale_init).to(device=device, dtype=dtype),
                    "wo": (torch.randn(dim, dim) * scale_init).to(device=device, dtype=dtype),
                    "n2": torch.ones(dim, device=device, dtype=dtype),
                    "wg": (torch.randn(hidden, dim) * scale_init).to(device=device, dtype=dtype),
                    "wu": (torch.randn(hidden, dim) * scale_init).to(device=device, dtype=dtype),
                    "wd": (torch.randn(dim, hidden) * scale_init).to(device=device, dtype=dtype),
                }
            )
        n_fin = torch.ones(dim, device=device, dtype=dtype)
        lm_head = (torch.randn(vocab, dim) * scale_init).to(device=device, dtype=dtype)

    max_seq = prompt_len + gen_len
    d_idx = torch.arange(0, head_dim // 2, device=device, dtype=torch.float32)
    freqs = theta ** (-2.0 * d_idx / float(head_dim))
    pos_all = torch.arange(0, max_seq, device=device, dtype=torch.float32)
    angles = torch.outer(pos_all, freqs)
    cos_tab = torch.cos(angles).to(dtype)
    sin_tab = torch.sin(angles).to(dtype)

    k_caches = [torch.zeros(1, kv_heads, max_seq, head_dim, device=device, dtype=dtype) for _ in range(depth)]
    v_caches = [torch.zeros(1, kv_heads, max_seq, head_dim, device=device, dtype=dtype) for _ in range(depth)]

    def rmsnorm(x, weight_tensor):
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (xf * inv).to(dtype) * weight_tensor

    def apply_rope(x, pos_offset):
        seq = x.shape[2]
        cos_slice = cos_tab[pos_offset : pos_offset + seq].unsqueeze(0).unsqueeze(0)
        sin_slice = sin_tab[pos_offset : pos_offset + seq].unsqueeze(0).unsqueeze(0)
        half = head_dim // 2
        x0 = x[..., :half]
        x1 = x[..., half:]
        return torch.cat([x0 * cos_slice - x1 * sin_slice, x0 * sin_slice + x1 * cos_slice], dim=-1)

    @torch.inference_mode()
    def step(tok_tensor, pos_offset):
        seq_q = tok_tensor.shape[1]
        x = F.embedding(tok_tensor, tok_emb)
        for layer_i, layer_weights in enumerate(layers):
            norm_hidden = rmsnorm(x, layer_weights["n1"])
            query = F.linear(norm_hidden, layer_weights["wq"]).view(1, seq_q, heads, head_dim).transpose(1, 2)
            key = F.linear(norm_hidden, layer_weights["wk"]).view(1, seq_q, kv_heads, head_dim).transpose(1, 2)
            value = F.linear(norm_hidden, layer_weights["wv"]).view(1, seq_q, kv_heads, head_dim).transpose(1, 2)
            query = apply_rope(query, pos_offset)
            key = apply_rope(key, pos_offset)
            k_caches[layer_i][:, :, pos_offset : pos_offset + seq_q, :] = key
            v_caches[layer_i][:, :, pos_offset : pos_offset + seq_q, :] = value
            kv_len = pos_offset + seq_q
            key_full = k_caches[layer_i][:, :, :kv_len, :].repeat_interleave(group, dim=1)
            val_full = v_caches[layer_i][:, :, :kv_len, :].repeat_interleave(group, dim=1)
            attn = F.scaled_dot_product_attention(query, key_full, val_full, is_causal=(seq_q > 1 and pos_offset == 0))
            attn = attn.transpose(1, 2).contiguous().view(1, seq_q, dim)
            x = x + F.linear(attn, layer_weights["wo"])
            norm_ffn = rmsnorm(x, layer_weights["n2"])
            ffn = F.silu(F.linear(norm_ffn, layer_weights["wg"])) * F.linear(norm_ffn, layer_weights["wu"])
            x = x + F.linear(ffn, layer_weights["wd"])
        last = rmsnorm(x[:, -1:, :], n_fin)
        return F.linear(last, lm_head).squeeze(0).squeeze(0)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()

    if weights is not None:
        prompt = [i % vocab for i in range(prompt_len)]
        p_t = torch.tensor([prompt], dtype=torch.long, device=device)
        first_logits = step(p_t, 0).float().cpu().numpy()
        nxt = int(torch.argmax(torch.from_numpy(first_logits)).item())
        tokens = list(prompt) + [nxt]
        pos = prompt_len
        for _ in range(1, gen_len):
            lg = step(torch.tensor([[nxt]], dtype=torch.long, device=device), pos)
            nxt = int(torch.argmax(lg).item())
            tokens.append(nxt)
            pos += 1
        return tokens, first_logits

    # Benchmark mode
    prompt_t = torch.tensor([[(i * 7 + 3) % vocab for i in range(prompt_len)]], dtype=torch.long, device=device)
    one_t = torch.zeros((1, 1), dtype=torch.long, device=device)
    for _ in range(3):
        lg = step(prompt_t, 0)
        nxt = int(torch.argmax(lg).item())
        for s_idx in range(1, gen_len):
            one_t[0, 0] = nxt
            lg = step(one_t, prompt_len + s_idx - 1)
            nxt = int(torch.argmax(lg).item())
    sync()
    prefill_times = []
    decode_times = []
    for _ in range(10):
        sync()
        t0 = time.perf_counter()
        lg = step(prompt_t, 0)
        nxt = int(torch.argmax(lg).item())
        sync()
        t1 = time.perf_counter()
        for s_idx in range(1, gen_len):
            one_t[0, 0] = nxt
            lg = step(one_t, prompt_len + s_idx - 1)
            nxt = int(torch.argmax(lg).item())
        sync()
        t2 = time.perf_counter()
        prefill_times.append((t1 - t0) * 1000.0)
        decode_times.append((t2 - t1) * 1000.0)
    pre_ms = statistics.median(prefill_times)
    dec_ms = statistics.median(decode_times)
    return {
        "prefill_ms": round(pre_ms, 4),
        "decode_ms": round(dec_ms, 4),
        "decode_tok_s": round((gen_len - 1) * 1000.0 / dec_ms, 2),
    }


def parse_bench_line(out: str) -> dict:
    for line in out.splitlines():
        if line.startswith("BENCH_RESULT "):
            parts = dict(item.split("=", 1) for item in line.split()[1:])
            return {
                "mode": parts["mode"],
                "weight_bytes": int(parts["weight_bytes"]),
                "kv_bytes": int(parts["kv_bytes"]),
                "prefill_ms": float(parts["prefill_ms"]),
                "decode_ms": float(parts["decode_ms"]),
                "decode_tok_s": float(parts["decode_tok_s"]),
                "hash": int(parts["hash"]),
            }
    raise RuntimeError(f"Missing BENCH_RESULT in output:\n{out}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--skip-bench", action="store_true")
    args = parser.parse_args()

    source = ROOT / "pkg" / "marrow_cuda" / "kernels" / "train_ops.cu"
    if BACKEND == "cuda" and (not CUBIN.exists() or source.stat().st_mtime_ns > CUBIN.stat().st_mtime_ns):
        subprocess.run([sys.executable, str(ROOT / "tools" / "build_cuda_train.py")], check=True)

    BUILD.mkdir(exist_ok=True)
    receipt: dict = {
        "backend": BACKEND,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }

    with tempfile.TemporaryDirectory(dir=BUILD, prefix="kv-decode-") as work:
        ws = Path(work)
        exe = build_runner(ws)

        # 1. Multi-config CPU parity + sampling + chunked prefill + zero-leak check
        verify_out = run_exe(exe, ["verify"]).strip()
        print(verify_out)
        receipt["verify_cpu_and_leak"] = verify_out

        # 2. Exact PyTorch F32 parity check using identical exported safetensors weights
        wpath = ws / "parity_model.safetensors"
        par_out = run_exe(exe, ["pytorch_parity", str(wpath)])
        marrow_tokens = None
        marrow_logits = None
        for line in par_out.splitlines():
            if line.startswith("PARITY_TOKENS "):
                marrow_tokens = [int(x) for x in line.split()[1:]]
            elif line.startswith("PARITY_LOGITS "):
                marrow_logits = [float(x) for x in line.split()[1:]]
        assert marrow_tokens is not None and marrow_logits is not None

        import numpy as np

        weights = load_safetensors_numpy(wpath)
        torch_tokens, torch_logits = torch_kv_forward_and_bench(
            weights, 2, 64, 128, 4, 2, 64, 16, 16
        )
        max_logit_diff = float(np.max(np.abs(np.array(marrow_logits, dtype=np.float32) - torch_logits)))
        tokens_exact = marrow_tokens == torch_tokens
        print(f"PYTORCH_PARITY tokens_exact={tokens_exact} max_logit_diff={max_logit_diff:.7f}")
        if not tokens_exact or max_logit_diff > 5e-4:
            raise AssertionError(
                f"PyTorch parity failed: tokens_exact={tokens_exact}, max_logit_diff={max_logit_diff}"
            )
        receipt["pytorch_parity"] = {
            "tokens_exact": tokens_exact,
            "max_logit_diff": max_logit_diff,
            "num_tokens": len(marrow_tokens),
        }

        if not args.skip_bench:
            # Benchmark two realistic decoder workloads:
            # 1) llama_4l_512 (4L, dim=512, hidden=1376, heads=8, kv=2, vocab=4096, prompt=64, gen=128)
            # 2) llama_8l_768 (8L, dim=768, hidden=2048, heads=12, kv=4, vocab=8192, prompt=64, gen=128)
            workloads = [
                ("llama_4l_d512", 4, 512, 1376, 8, 2, 4096, 64, 128),
                ("llama_8l_d768", 8, 768, 2048, 12, 4, 8192, 64, 128),
            ]
            bench_rows = {}
            torch_dev = "mps" if BACKEND == "metal" else "cuda"
            for name, depth, dim, hidden, heads, kv_heads, vocab, plen, glen in workloads:
                row = {}
                for mode in ("f32", "fp16"):
                    bout = run_exe(
                        exe,
                        [
                            "bench",
                            str(depth),
                            str(dim),
                            str(hidden),
                            str(heads),
                            str(kv_heads),
                            str(vocab),
                            str(plen),
                            str(glen),
                            mode,
                        ],
                    )
                    m_res = parse_bench_line(bout)
                    t_res = torch_kv_forward_and_bench(
                        None, depth, dim, hidden, heads, kv_heads, vocab, plen, glen,
                        bench_device=torch_dev, fp16=(mode == "fp16"),
                    )
                    row[f"marrow_{mode}"] = m_res
                    row[f"pytorch_{torch_dev}_{mode}"] = t_res
                    print(
                        f"[{name} {mode}] marrow={m_res['decode_tok_s']} tok/s "
                        f"({m_res['decode_ms']} ms / {glen-1} tok, wt={m_res['weight_bytes']/1e6:.2f}MB) | "
                        f"pytorch_{torch_dev}={t_res['decode_tok_s']} tok/s ({t_res['decode_ms']} ms)"
                    )
                bench_rows[name] = row
            receipt["benchmarks"] = bench_rows

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"Saved receipt to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
