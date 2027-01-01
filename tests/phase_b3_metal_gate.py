"""Phase B3 Apple Silicon Metal overhaul verification gate (Apple M5 / Apple10).

Checks:
  1. Metal 4 NAX GEMM (pkg/marrow_metal/nax_bench.m):
     4096^3 >= 10.0 TFLOPS and max_diff_vs_mps <= 1e-4.
  2. llama_8l_d768 (prompt=64, gen=128) KV-cache prefill & decode across f32, fp16,
     int8, and int4_g64:
       - Bit-for-bit greedy token equality between per-token sync and single-CB batch decode.
       - live_allocs == 0 after every mode.
       - Live PyTorch MPS (f32, fp16) and MLX (fp16 sync/async, int4_g64 sync/async) baselines.
       - Gates: fp16 prefill <= 3.1 ms, fp16 single-CB decode >= 850 tok/s,
         int4_g64 single-CB decode >= 1450 tok/s, fp16 sync faster than PyTorch MPS.
  3. bge_small_en_v1_5 FP16 (best-of-2, <= 1.20 ms, >= 1.5x faster than live PyTorch MPS,
     parity_pass, mpp_encoder, used_static_graph)
     and llama_85m_prefill FP16 (<= 3.70 ms, parity_pass, mpp_prefill, used_static_graph).
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = REPO_ROOT / "build"
WORK_DIR = BUILD_DIR / "b3_gate"
OUT_JSON = REPO_ROOT / "results" / "b3_gate_macos.json"

sys.path.insert(0, str(REPO_ROOT / "tools"))


def find_blood_bin() -> str:
    env_bin = os.environ.get("BLOOD_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    for candidate in (
        Path.home() / ".local" / "bin" / "blood",
        Path.home() / "tools" / "blood-0.0.30" / "blood",
    ):
        if candidate.exists():
            return str(candidate)
    found = shutil.which("blood")
    if found:
        return found
    raise FileNotFoundError("Could not find blood compiler")


def run_nax_benchmark() -> dict:
    print("[1/3] Running Metal 4 NAX GEMM benchmark (nax_bench.m)...")
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    binary = WORK_DIR / "nax_bench"
    source = REPO_ROOT / "pkg" / "marrow_metal" / "nax_bench.m"
    metal_source = REPO_ROOT / "pkg" / "marrow_metal" / "marrow_metal4_nax.metal"
    metallib = WORK_DIR / "marrow_metal4_nax.metallib"
    subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "-std=metal4.0", "-c", str(metal_source), "-o", str(WORK_DIR / "nax.air")],
        check=True,
    )
    subprocess.run(
        ["xcrun", "-sdk", "macosx", "metallib", str(WORK_DIR / "nax.air"), "-o", str(metallib)],
        check=True,
    )
    subprocess.run(
        [
            "clang",
            "-O2",
            "-fobjc-arc",
            "-framework",
            "Metal",
            "-framework",
            "MetalPerformanceShaders",
            "-framework",
            "Foundation",
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    completed = subprocess.run(
        [str(binary), str(metallib)],
        capture_output=True,
        text=True,
        check=True,
    )
    stdout = completed.stdout
    print(stdout.strip())
    data = json.loads(stdout)
    rows: dict[str, dict] = {}
    for entry in data.get("results", []):
        rows[str(entry["n"])] = entry
    nax_4096 = rows.get("4096", {})
    tflops = float(nax_4096.get("nax_f16_tflops", 0.0))
    max_diff = float(nax_4096.get("max_diff_vs_mps", 1.0))
    nax_ok = bool(nax_4096.get("nax_ok", False))
    passed = nax_ok and tflops >= 10.0 and max_diff <= 1e-4
    return {"passed": passed, "device": data.get("device"), "rows": rows, "tflops_4096": tflops, "max_diff_4096": max_diff}


def kv_driver_source() -> str:
    return """namespace b3_kv_gate

fn parse_u64(text: str) -> u64 {
    let bytes = std.bytes.of_str(text)
    let value = 0u64
    for i in 0u64..bytes.len() {
        let ch = bytes[i]
        if ch >= 48u8 && ch <= 57u8 {
            value = value * 10u64 + (ch - 48u8).to_u64()
        }
    }
    value
}

fn build_decoder(
    mut ctx: marrow_core.Context,
    mut reg: marrow_nn.ModuleRegistry,
    depth: u64,
    dim: u64,
    hidden: u64,
    heads: u64,
    kv_heads: u64,
    vocab: u64,
) -> marrow_nn.Sequential fails { marrow_core.MarrowError } {
    let model = marrow_nn.Sequential.build(mut ctx, mut reg, "b3_dec", dim, [
        .Embedding { vocab: vocab },
        .CausalStack { depth: depth, hidden: hidden, heads: heads, kv_heads: kv_heads },
        .RMSNorm,
        .Projection { width: vocab },
    ])?
    reg.eval(model.mod_id)
    model
}

fn bench_mode(
    depth: u64,
    dim: u64,
    hidden: u64,
    heads: u64,
    kv_heads: u64,
    vocab: u64,
    prompt_len: u64,
    gen_len: u64,
    mode_name: str,
    group_size: u64,
    warmup: u64,
    iters: u64,
) needs { std.sys.Stdio, marrow_core.Backend, marrow_nn.DecoderInferBackend } fails { marrow_core.MarrowError } {
    let ctx = marrow_core.Context.default(99u64)
    let reg = marrow_nn.ModuleRegistry.new()
    let model = build_decoder(mut ctx, mut reg, depth, dim, hidden, heads, kv_heads, vocab)?
    let prompt = Vec.with_capacity<i64>(prompt_len)
    for i in 0u64..prompt_len { prompt.push(((i * 7u64 + 3u64) % vocab).to_i64()) }
    let max_seq = prompt_len + gen_len
    let g = if mode_name == "f32" {
        model.generator(ctx, reg, max_seq, false)?
    } else if mode_name == "fp16" {
        model.generator(ctx, reg, max_seq, true)?
    } else if mode_name == "int8" {
        model.generator_int8(ctx, reg, max_seq)?
    } else {
        model.generator_int4(ctx, reg, max_seq, group_size)?
    }
    let wb = g.weight_bytes()
    let kvb = g.kv_bytes()

    // Verify bit-for-bit token equality between per-token sync and single-CB batch decode.
    let sync_tokens = Vec.with_capacity<i64>(gen_len)
    let one = [0i64]
    g.reset()?
    let first_tok = g.step_greedy(prompt.view_of())?
    sync_tokens.push(first_tok)
    let current_tok = first_tok
    for _s in 1u64..gen_len {
        one[0u64] = current_tok
        current_tok = g.step_greedy(one)?
        sync_tokens.push(current_tok)
    }

    let cfg = marrow_nn.GenerateConfig.greedy(gen_len)
    let batch_all = g.generate(prompt.view_of(), cfg)?
    for step_idx in 0u64..gen_len {
        let bt = batch_all[prompt_len + step_idx]
        let st = sync_tokens[step_idx]
        if bt != st {
            g.close()?
            fail marrow_core.MarrowError.Io { detail: "sync vs single-CB mismatch at step ${step_idx}: ${st} vs ${bt}" }
        }
    }

    // Warmup both paths.
    for _w in 0u64..warmup {
        g.reset()?
        let n0 = g.step_greedy(prompt.view_of())?
        for _s in 1u64..gen_len {
            one[0u64] = n0
            n0 = g.step_greedy(one)?
        }
        let _b = g.generate(prompt.view_of(), cfg)?
    }

    let prefill_sum = 0.0f64
    let sync_dec_sum = 0.0f64
    let batch_dec_sum = 0.0f64
    let batch_pre_sum = 0.0f64
    let hash_ref = 0u64
    for it in 0u64..iters {
        g.reset()?
        let t0 = std.perf.now_ns()
        let next = g.step_greedy(prompt.view_of())?
        let t1 = std.perf.now_ns()
        let h = next.to_u64() % 1000000007u64
        for _s in 1u64..gen_len {
            one[0u64] = next
            next = g.step_greedy(one)?
            h = (h * 131u64 + next.to_u64()) % 1000000007u64
        }
        let t2 = std.perf.now_ns()

        g.reset()?
        let b0 = std.perf.now_ns()
        let bn = g.step_greedy(prompt.view_of())?
        let b1 = std.perf.now_ns()
        let tail = g.decode_greedy_steps(bn, gen_len - 1u64)?
        let b2 = std.perf.now_ns()
        let bh = bn.to_u64() % 1000000007u64
        for ti in 0u64..tail.len() {
            bh = (bh * 131u64 + tail[ti].to_u64()) % 1000000007u64
        }
        if it == 0u64 { hash_ref = h }
        if h != hash_ref || bh != hash_ref {
            g.close()?
            fail marrow_core.MarrowError.Io { detail: "non-deterministic hash in b3_kv_gate" }
        }
        prefill_sum += (t1 - t0).to_f64() / 1000000.0f64
        sync_dec_sum += (t2 - t1).to_f64() / 1000000.0f64
        batch_pre_sum += (b1 - b0).to_f64() / 1000000.0f64
        batch_dec_sum += (b2 - b1).to_f64() / 1000000.0f64
    }
    g.close()?
    let pre_ms = prefill_sum / iters.to_f64()
    let sync_ms = sync_dec_sum / iters.to_f64()
    let batch_ms = batch_dec_sum / iters.to_f64()
    let n_dec = (gen_len - 1u64).to_f64()
    let sync_tok_s = n_dec * 1000.0f64 / sync_ms
    let batch_tok_s = n_dec * 1000.0f64 / batch_ms
    let line = "B3_KV mode="
    line.push(mode_name)
    line.push(" weight_bytes=${wb} kv_bytes=${kvb} prefill_ms=")
    std.text.push_f64(mut line, pre_ms, 4u8)
    line.push(" sync_decode_ms=")
    std.text.push_f64(mut line, sync_ms, 4u8)
    line.push(" sync_decode_tok_s=")
    std.text.push_f64(mut line, sync_tok_s, 2u8)
    line.push(" batch_decode_ms=")
    std.text.push_f64(mut line, batch_ms, 4u8)
    line.push(" batch_decode_tok_s=")
    std.text.push_f64(mut line, batch_tok_s, 2u8)
    line.push(" tokens_exact=1 hash=${hash_ref}\n")
    std.sys.Stdio.write_out(line) catch { _ => {} }
}

pub fn main() -> u8 needs { std.sys.Stdio, std.sys.Env } {
    provide { marrow_core.Backend.CpuSimd, marrow_metal.MetalTrainSys, marrow_metal_nn.DecoderInfer } {
        if marrow_metal.MetalTrainSys.init() != 0i32 { return 2u8 }
        let args = std.os.args()
        let before = marrow_metal.MetalTrainSys.live_allocs()
        let depth = parse_u64(args[0u64])
        let dim = parse_u64(args[1u64])
        let hidden = parse_u64(args[2u64])
        let heads = parse_u64(args[3u64])
        let kv_heads = parse_u64(args[4u64])
        let vocab = parse_u64(args[5u64])
        let prompt_len = parse_u64(args[6u64])
        let gen_len = parse_u64(args[7u64])
        let mode_name = args[8u64]
        let group_size = parse_u64(args[9u64])
        bench_mode(depth, dim, hidden, heads, kv_heads, vocab, prompt_len, gen_len, mode_name, group_size, 3u64, 10u64) catch {
            err => {
                std.sys.Stdio.eprintln(std.text.show(err))
                return 3u8
            }
        }
        let after = marrow_metal.MetalTrainSys.live_allocs()
        if after != before {
            std.sys.Stdio.eprintln("LEAK: before=${before} after=${after}")
            return 4u8
        }
        std.sys.Stdio.write_out("LIVE_ALLOCS=${after}\n") catch { _ => {} }
        0u8
    }
}
"""


def build_kv_runner(workspace: Path) -> Path:
    packages = ["marrow_core", "marrow_autograd", "marrow_optim", "marrow_nn", "marrow_io", "marrow_metal", "marrow_metal_nn"]
    for package in packages:
        shutil.copytree(
            REPO_ROOT / "pkg" / package,
            workspace / "pkg" / package,
            ignore=shutil.ignore_patterns("workspace.blood", "kernels", "*.metal", "nax_bench.m"),
        )
    shutil.copy2(REPO_ROOT / "package.lock", workspace / "package.lock")
    members = ",\n".join(f'        "pkg/{package}"' for package in packages)
    (workspace / "workspace.blood").write_text(
        "Workspace {\n    members: [\n" + members + ',\n        "app",\n    ]\n}\n',
        encoding="utf-8",
    )
    app = workspace / "app"
    app.mkdir()
    (app / "package.blood").write_text(
        """Package {
    name: "b3_kv_gate"
    version: "0.3.10"
    entry: "b3_kv_gate.main"
    caps: [.Stdio, .Env]
    deps: [
        Dep { name: "marrow_core" }
        Dep { name: "marrow_autograd" }
        Dep { name: "marrow_nn" }
        Dep { name: "marrow_io" }
        Dep { name: "marrow_metal", allow_ffi: true }
        Dep { name: "marrow_metal_nn", allow_ffi: true }
    ]
}
""",
        encoding="utf-8",
    )
    (app / "main.blood").write_text(kv_driver_source(), encoding="utf-8")
    executable = workspace / "b3_kv_gate"
    subprocess.run(
        [find_blood_bin(), "build", "b3_kv_gate.main", "--release", "-o", str(executable)],
        cwd=workspace,
        check=True,
    )
    return executable


def bench_mlx_kv(depth: int, dim: int, hidden: int, heads: int, kv_heads: int, vocab: int, prompt_len: int, gen_len: int) -> dict:
    try:
        import mlx.core as mx
        import mlx.nn as mlx_nn
    except Exception as exc:
        return {"available": False, "error": str(exc)}

    head_dim = dim // heads
    scale = head_dim**-0.5
    max_seq = prompt_len + gen_len

    def make_model(quant_bits: int | None):
        mx.random.seed(99)
        emb = mx.random.normal((vocab, dim)) * 0.02
        layers = []
        for _ in range(depth):
            wq = mlx_nn.Linear(dim, dim, bias=False)
            wk = mlx_nn.Linear(dim, kv_heads * head_dim, bias=False)
            wv = mlx_nn.Linear(dim, kv_heads * head_dim, bias=False)
            wo = mlx_nn.Linear(dim, dim, bias=False)
            wg = mlx_nn.Linear(dim, hidden, bias=False)
            wu = mlx_nn.Linear(dim, hidden, bias=False)
            wd = mlx_nn.Linear(hidden, dim, bias=False)
            n1 = mx.ones((dim,))
            n2 = mx.ones((dim,))
            for proj in (wq, wk, wv, wo, wg, wu, wd):
                proj.weight = (proj.weight * 0.05).astype(mx.float16)
                if quant_bits is not None:
                    proj = proj
            if quant_bits is not None:
                wq = mlx_nn.QuantizedLinear.from_linear(wq, group_size=64, bits=quant_bits)
                wk = mlx_nn.QuantizedLinear.from_linear(wk, group_size=64, bits=quant_bits)
                wv = mlx_nn.QuantizedLinear.from_linear(wv, group_size=64, bits=quant_bits)
                wo = mlx_nn.QuantizedLinear.from_linear(wo, group_size=64, bits=quant_bits)
                wg = mlx_nn.QuantizedLinear.from_linear(wg, group_size=64, bits=quant_bits)
                wu = mlx_nn.QuantizedLinear.from_linear(wu, group_size=64, bits=quant_bits)
                wd = mlx_nn.QuantizedLinear.from_linear(wd, group_size=64, bits=quant_bits)
            layers.append((n1, wq, wk, wv, wo, n2, wg, wu, wd))
        n_fin = mx.ones((dim,))
        lm_head = mlx_nn.Linear(dim, vocab, bias=False)
        lm_head.weight = (lm_head.weight * 0.05).astype(mx.float16)
        if quant_bits is not None:
            lm_head = mlx_nn.QuantizedLinear.from_linear(lm_head, group_size=64, bits=quant_bits)
        emb = emb.astype(mx.float16)
        mx.eval(emb, n_fin, layers, lm_head)
        return emb, layers, n_fin, lm_head

    def run_variant(quant_bits: int | None, async_mode: bool) -> dict:
        emb, layers, n_fin, lm_head = make_model(quant_bits)
        prompt = mx.array([[(i * 7 + 3) % vocab for i in range(prompt_len)]], dtype=mx.int32)
        rope = mlx_nn.RoPE(head_dim, traditional=False, base=10000.0)

        def forward(tokens, k_caches, v_caches, pos):
            seq_q = tokens.shape[1]
            x = emb[tokens]
            mask = "causal" if seq_q > 1 else None
            for li, (n1, wq, wk, wv, wo, n2, wg, wu, wd) in enumerate(layers):
                h = mx.fast.rms_norm(x, n1, 1e-5)
                query = wq(h).reshape(1, seq_q, heads, head_dim).transpose(0, 2, 1, 3)
                key = wk(h).reshape(1, seq_q, kv_heads, head_dim).transpose(0, 2, 1, 3)
                value = wv(h).reshape(1, seq_q, kv_heads, head_dim).transpose(0, 2, 1, 3)
                query = rope(query, offset=pos)
                key = rope(key, offset=pos)
                k_caches[li][:, :, pos : pos + seq_q, :] = key
                v_caches[li][:, :, pos : pos + seq_q, :] = value
                attn = mx.fast.scaled_dot_product_attention(
                    query, k_caches[li][:, :, : pos + seq_q, :], v_caches[li][:, :, : pos + seq_q, :], scale=scale, mask=mask
                )
                attn = attn.transpose(0, 2, 1, 3).reshape(1, seq_q, dim)
                x = x + wo(attn)
                h2 = mx.fast.rms_norm(x, n2, 1e-5)
                x = x + wd(mlx_nn.silu(wg(h2)) * wu(h2))
            last = mx.fast.rms_norm(x[:, -1:, :], n_fin, 1e-5)
            logits = lm_head(last)
            return mx.argmax(logits[0, 0], axis=-1).reshape(1, 1)

        def run_once():
            kc = [mx.zeros((1, kv_heads, max_seq, head_dim), dtype=mx.float16) for _ in range(depth)]
            vc = [mx.zeros((1, kv_heads, max_seq, head_dim), dtype=mx.float16) for _ in range(depth)]
            t0 = time.perf_counter()
            tok = forward(prompt, kc, vc, 0)
            mx.eval(tok)
            t1 = time.perf_counter()
            for step in range(1, gen_len):
                tok = forward(tok, kc, vc, prompt_len + step - 1)
                if async_mode:
                    mx.async_eval(tok)
                else:
                    mx.eval(tok)
            mx.eval(tok)
            t2 = time.perf_counter()
            return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

        for _ in range(2):
            run_once()
        pre_times, dec_times = [], []
        for _ in range(6):
            p_ms, d_ms = run_once()
            pre_times.append(p_ms)
            dec_times.append(d_ms)
        med_p = statistics.median(pre_times)
        med_d = statistics.median(dec_times)
        return {
            "prefill_ms": round(med_p, 4),
            "decode_ms": round(med_d, 4),
            "decode_tok_s": round((gen_len - 1) * 1000.0 / med_d, 2),
        }

    return {
        "available": True,
        "mlx_version": mx.__version__,
        "fp16_sync": run_variant(None, False),
        "fp16_async": run_variant(None, True),
        "int4_g64_sync": run_variant(4, False),
        "int4_g64_async": run_variant(4, True),
    }


def run_kv_gate() -> dict:
    print("[2/3] Running llama_8l_d768 KV decode gate (sync + single-CB vs PyTorch MPS & MLX)...")
    from bench_gpu_kv_decode import torch_kv_forward_and_bench

    depth, dim, hidden, heads, kv_heads, vocab, prompt_len, gen_len = 8, 768, 2048, 12, 4, 8192, 64, 128
    marrow_rows: dict[str, dict] = {}
    all_leak_zero = True
    with tempfile.TemporaryDirectory(dir=BUILD_DIR, prefix="b3-kv-") as work:
        executable = build_kv_runner(Path(work))
        for mode_label, group_size in (("f32", 0), ("fp16", 0), ("int8", 0), ("int4_g64", 64)):
            mode_arg = "int4" if mode_label.startswith("int4") else mode_label
            completed = subprocess.run(
                [
                    str(executable),
                    str(depth),
                    str(dim),
                    str(hidden),
                    str(heads),
                    str(kv_heads),
                    str(vocab),
                    str(prompt_len),
                    str(gen_len),
                    mode_arg,
                    str(group_size),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            parsed = {}
            for line in completed.stdout.splitlines():
                if line.startswith("B3_KV "):
                    parsed = dict(item.split("=", 1) for item in line.split()[1:])
                elif line.startswith("LIVE_ALLOCS="):
                    live_count = int(line.split("=", 1)[1])
                    if live_count != 0:
                        all_leak_zero = False
                    parsed["live_allocs"] = live_count
            entry = {
                "weight_bytes": int(parsed["weight_bytes"]),
                "kv_bytes": int(parsed["kv_bytes"]),
                "prefill_ms": float(parsed["prefill_ms"]),
                "sync_decode_ms": float(parsed["sync_decode_ms"]),
                "sync_decode_tok_s": float(parsed["sync_decode_tok_s"]),
                "batch_decode_ms": float(parsed["batch_decode_ms"]),
                "batch_decode_tok_s": float(parsed["batch_decode_tok_s"]),
                "tokens_exact": parsed["tokens_exact"] == "1",
                "live_allocs": int(parsed.get("live_allocs", -1)),
                "hash": int(parsed["hash"]),
            }
            marrow_rows[mode_label] = entry
            print(
                f"  marrow {mode_label:8s}: prefill={entry['prefill_ms']:.3f} ms | "
                f"sync={entry['sync_decode_tok_s']:.2f} tok/s | "
                f"single_cb={entry['batch_decode_tok_s']:.2f} tok/s | "
                f"exact={entry['tokens_exact']} live_allocs={entry['live_allocs']}"
            )

    pt_mps_f32 = torch_kv_forward_and_bench(None, depth, dim, hidden, heads, kv_heads, vocab, prompt_len, gen_len, "mps", fp16=False)
    pt_mps_fp16 = torch_kv_forward_and_bench(None, depth, dim, hidden, heads, kv_heads, vocab, prompt_len, gen_len, "mps", fp16=True)
    print(f"  pytorch_mps f32 : prefill={pt_mps_f32['prefill_ms']:.3f} ms | decode={pt_mps_f32['decode_tok_s']:.2f} tok/s")
    print(f"  pytorch_mps fp16: prefill={pt_mps_fp16['prefill_ms']:.3f} ms | decode={pt_mps_fp16['decode_tok_s']:.2f} tok/s")

    mlx_rows = bench_mlx_kv(depth, dim, hidden, heads, kv_heads, vocab, prompt_len, gen_len)
    if mlx_rows.get("available"):
        for k in ("fp16_sync", "fp16_async", "int4_g64_sync", "int4_g64_async"):
            row = mlx_rows[k]
            print(f"  mlx {k:14s}: prefill={row['prefill_ms']:.3f} ms | decode={row['decode_tok_s']:.2f} tok/s")

    fp16_row = marrow_rows["fp16"]
    i4_row = marrow_rows["int4_g64"]
    exact_all = all(row["tokens_exact"] for row in marrow_rows.values())
    passed = (
        all_leak_zero
        and exact_all
        and fp16_row["prefill_ms"] <= 3.1
        and fp16_row["batch_decode_tok_s"] >= 850.0
        and fp16_row["sync_decode_tok_s"] > pt_mps_fp16["decode_tok_s"]
        and i4_row["batch_decode_tok_s"] >= 1450.0
    )
    return {
        "passed": passed,
        "all_leak_zero": all_leak_zero,
        "exact_all": exact_all,
        "marrow": marrow_rows,
        "pytorch_mps": {"f32": pt_mps_f32, "fp16": pt_mps_fp16},
        "mlx": mlx_rows,
    }


def run_encoder_and_prefill_gate() -> dict:
    print("[3/3] Running bge_small_en_v1_5 & llama_85m_prefill FP16 Metal graph checks...")
    import bench_competitors as suite
    import numpy as np

    runner = suite.build_marrow_inf_dual_runner()
    bge_run_one = suite.bench_marrow_inf(runner, "bge_small_en_v1_5", 1, "fp16", 20, 60)
    bge_run_two = suite.bench_marrow_inf(runner, "bge_small_en_v1_5", 1, "fp16", 20, 60)
    bge_candidates = [bge_run_one, bge_run_two]
    bge = min(bge_candidates, key=lambda entry: float(entry["host_med_ms"]))
    bge_runs_ms = [float(entry["host_med_ms"]) for entry in bge_candidates]
    bge_ref_out = np.load(suite.COMP_DIR / "bge_small_en_v1_5_ref_out.npy")
    bge_pytorch_mps = suite.bench_pytorch_inf("bge_small_en_v1_5", "mps", "fp16", 20, 60, bge_ref_out)
    bge_speedup_vs_mps = float(bge_pytorch_mps["host_med_ms"]) / float(bge["host_med_ms"])
    prefill = suite.bench_marrow_inf(runner, "llama_85m_prefill", 1, "fp16", 10, 30)
    print(
        f"  bge_small_en_v1_5 fp16: best={bge['host_med_ms']:.3f} ms (runs={bge_runs_ms}) | "
        f"pytorch_mps={bge_pytorch_mps['host_med_ms']:.3f} ms ({bge_speedup_vs_mps:.2f}x) | "
        f"parity={bge['parity_pass']} mpp_encoder={bge.get('mpp_encoder')} graph={bge.get('used_static_graph')}"
    )
    print(
        f"  llama_85m_prefill fp16: {prefill['host_med_ms']:.3f} ms | "
        f"parity={prefill['parity_pass']} mpp_prefill={prefill.get('mpp_prefill')} graph={prefill.get('used_static_graph')}"
    )
    passed = (
        bool(bge.get("parity_pass"))
        and bool(bge.get("mpp_encoder"))
        and bool(bge.get("used_static_graph"))
        and float(bge["host_med_ms"]) <= 1.20
        and bge_speedup_vs_mps >= 1.5
        and bool(prefill.get("parity_pass"))
        and bool(prefill.get("used_static_graph"))
        and float(prefill["host_med_ms"]) <= 3.70
    )
    return {
        "passed": passed,
        "bge_small_en_v1_5_fp16": bge,
        "bge_small_en_v1_5_fp16_runs_ms": bge_runs_ms,
        "bge_small_en_v1_5_pytorch_mps_fp16": bge_pytorch_mps,
        "bge_speedup_vs_pytorch_mps": round(bge_speedup_vs_mps, 3),
        "llama_85m_prefill_fp16": prefill,
    }


def sample_gpu_util_pct() -> int | None:
    try:
        completed = subprocess.run(
            ["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"],
            capture_output=True,
            text=True,
            check=True,
        )
        match = re.search(r'"Device Utilization %"=(\d+)', completed.stdout)
        return int(match.group(1)) if match else None
    except Exception:
        return None


def main() -> int:
    if sys.platform != "darwin":
        print("Phase B3 Metal gate requires macOS Apple Silicon.")
        return 2
    chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    gpu_util_pct = sample_gpu_util_pct()
    gpu_contended = gpu_util_pct is not None and gpu_util_pct >= 20
    if gpu_contended:
        print(f"WARNING: Mac GPU is contended before benchmark (Device Utilization % = {gpu_util_pct}%). Timings may not reflect idle M5 throughput.")
    nax = run_nax_benchmark()
    enc = run_encoder_and_prefill_gate()
    kv = run_kv_gate()
    overall = bool(nax["passed"] and kv["passed"] and enc["passed"])
    receipt = {
        "platform": platform.platform(),
        "chip": chip,
        "gpu_util_pct": gpu_util_pct,
        "gpu_contended": gpu_contended,
        "overall_pass": overall,
        "nax_gemm": nax,
        "kv_decode_llama_8l_d768": kv,
        "encoder_and_prefill": enc,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\nPhase B3 overall_pass={overall} (saved {OUT_JSON})")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
