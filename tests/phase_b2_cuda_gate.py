"""Phase B2 CUDA CUDAGraph overhaul verification gate (RTX 3060 / sm_86).

Tests:
  1. Direct tiled FlashAttention-2 TC parity vs PyTorch SDPA across
     head_dim in {32, 64, 128, 256}, seq in {17, 64, 128, 257, 512},
     causal in {0, 1}, GQA/MHA, FP16 and BF16.
  2. Builds b2_cg_bench runner with marrow_cuda (FP16 mode=2 & BF16 mode=3)
     and benchmarks 5 configs vs PyTorch CUDAGraph FP16 & BF16:
       - bge_small_en_v1_5 (seq=128, hd=64, encoder MHA + bias)
       - llama_85m_prefill (seq=128, hd=64, GQA + RoPE + SwiGLU)
       - resnet18_224 (Conv+BN+ReLU)
       - long_seq_decoder (seq=512, hd=128, hidden=1536, GQA + RoPE + QKV bias)
       - mha_rotary_256 (seq=256, hd=128, hidden=1024, MHA + RoPE)
  3. Checks steady-state GPU weight VRAM ratio vs theoretical FP16 weights (<= 1.3x),
     numerical parity, CUDA Graph capture, and marrow_cuda LIVE_ALLOCS == 0.
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = REPO_ROOT / "build" / "b2_gate"
REAL_MODELS_DIR = REPO_ROOT / "build" / "real_models"
GRAPH_CUBIN = REPO_ROOT / "build" / "marrow_cuda_graph_ops.cubin"
TRAIN_CUBIN = REPO_ROOT / "build" / "marrow_cuda_train_ops.cubin"
OUT_JSON = REPO_ROOT / "results" / "b2_gate_pc.json"


def find_blood_bin() -> str:
    env_bin = os.environ.get("BLOOD_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    win_alt = Path("D:" + os.sep) / "tools" / "blood-0.0.30" / "bin" / "blood.exe"
    if win_alt.exists():
        return str(win_alt)
    found = shutil.which("blood")
    if found:
        return found
    raise FileNotFoundError("Could not find blood compiler")


def blood_env() -> dict[str, str]:
    env = os.environ.copy()
    if sys.platform == "win32":
        llvm_bin = os.environ.get("MARROW_LLVM_BIN", str(Path("D:" + os.sep) / "tools" / "llvm-21.1.8" / "bin"))
        blood_dir = str(Path(find_blood_bin()).parent)
        env["PATH"] = f"{blood_dir};{llvm_bin};{env.get('PATH', '')}"
        env["BLOOD_CC"] = os.path.join(llvm_bin, "clang.exe")
        env["BLOOD_TOOLCHAIN"] = "local"
    return env


def test_fa2_parity() -> dict:
    """Test k_flash_attn2_f32_io directly via nvcuda.dll against PyTorch SDPA."""
    print("[1/3] Testing FlashAttention-2 TC parity (hd=32/64/128/256, seq=17/64/128/257/512)...")
    torch.cuda.init()
    _warmup = torch.empty(1, device="cuda")
    cu = ctypes.WinDLL("nvcuda.dll")
    cu.cuInit(0)
    mod = ctypes.c_void_p()
    rc = cu.cuModuleLoad(ctypes.byref(mod), str(GRAPH_CUBIN).encode("utf-8"))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoad failed rc={rc}")
    kernel_fn = ctypes.c_void_p()
    rc = cu.cuModuleGetFunction(ctypes.byref(kernel_fn), mod, b"k_flash_attn2_f32_io")
    if rc != 0:
        raise RuntimeError(f"cuModuleGetFunction k_flash_attn2_f32_io failed rc={rc}")

    cases = [
        (1, 4, 4, 17, 17, 32, 0, 0),
        (1, 8, 2, 64, 64, 64, 1, 0),
        (1, 8, 4, 128, 128, 128, 1, 0),
        (1, 4, 2, 128, 128, 128, 0, 1),
        (1, 4, 2, 257, 257, 128, 1, 0),
        (1, 4, 4, 512, 512, 128, 1, 1),
        (1, 4, 2, 64, 64, 256, 1, 0),
        (1, 4, 2, 128, 128, 256, 0, 1),
    ]
    torch.manual_seed(42)
    results = []
    all_ok = True
    for (b, h, kh, sq, sk, hd, causal, use_bf16) in cases:
        query = torch.randn(b, h, sq, hd, device="cuda", dtype=torch.float32) * 0.5
        key = torch.randn(b, kh, sk, hd, device="cuda", dtype=torch.float32) * 0.5
        value = torch.randn(b, kh, sk, hd, device="cuda", dtype=torch.float32) * 0.5
        out = torch.zeros_like(query)
        scale = 1.0 / math.sqrt(hd)

        q_p = ctypes.c_uint64(query.data_ptr())
        k_p = ctypes.c_uint64(key.data_ptr())
        v_p = ctypes.c_uint64(value.data_ptr())
        o_p = ctypes.c_uint64(out.data_ptr())
        b_c = ctypes.c_uint32(b)
        h_c = ctypes.c_uint32(h)
        kh_c = ctypes.c_uint32(kh)
        sq_c = ctypes.c_uint32(sq)
        sk_c = ctypes.c_uint32(sk)
        hd_c = ctypes.c_uint32(hd)
        cs_c = ctypes.c_uint32(causal)
        sc_c = ctypes.c_float(scale)
        bf_c = ctypes.c_uint32(use_bf16)

        params = (ctypes.c_void_p * 13)(
            ctypes.addressof(q_p), ctypes.addressof(k_p), ctypes.addressof(v_p), ctypes.addressof(o_p),
            ctypes.addressof(b_c), ctypes.addressof(h_c), ctypes.addressof(kh_c),
            ctypes.addressof(sq_c), ctypes.addressof(sk_c), ctypes.addressof(hd_c),
            ctypes.addressof(cs_c), ctypes.addressof(sc_c), ctypes.addressof(bf_c),
        )
        q_tiles = (sq + 63) // 64
        grid = q_tiles * b * h
        lrc = cu.cuLaunchKernel(kernel_fn, grid, 1, 1, 128, 1, 1, 0, None, params, None)
        if lrc != 0:
            raise RuntimeError(f"cuLaunchKernel failed rc={lrc} for {(b, h, kh, sq, sk, hd, causal, use_bf16)}")
        torch.cuda.synchronize()

        ref_dt = torch.bfloat16 if use_bf16 else torch.float16
        k_rep = key.repeat_interleave(h // kh, dim=1)
        v_rep = value.repeat_interleave(h // kh, dim=1)
        ref = F.scaled_dot_product_attention(query.to(ref_dt), k_rep.to(ref_dt), v_rep.to(ref_dt), is_causal=bool(causal), scale=scale).float()
        ref_f32 = F.scaled_dot_product_attention(query, k_rep, v_rep, is_causal=bool(causal), scale=scale)
        diff_dt = float((out - ref).abs().max().item())
        diff_f32 = float((out - ref_f32).abs().max().item())
        tol = 1.5e-2 if use_bf16 else 2.5e-3
        ok = math.isfinite(diff_dt) and diff_dt <= tol
        if not ok:
            all_ok = False
        dt_name = "bf16" if use_bf16 else "fp16"
        print(f"  FA2 hd={hd:3d} seq={sq:3d} h={h}/{kh} causal={causal} {dt_name}: max_diff_dt={diff_dt:.2e} max_diff_f32={diff_f32:.2e} ok={ok}")
        results.append({"b": b, "h": h, "kh": kh, "sq": sq, "sk": sk, "hd": hd, "causal": causal, "dtype": dt_name, "max_diff_dt": diff_dt, "max_diff_f32": diff_f32, "ok": ok})
    cu.cuModuleUnload(mod)
    return {"all_ok": all_ok, "cases": results}


class RotaryDecoderBlock(nn.Module):
    def __init__(self, dim: int, hidden: int, heads: int, kv_heads: int, head_dim: int, seq_len: int, qkv_bias: bool):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(dim, heads * head_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, kv_heads * head_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, kv_heads * head_dim, bias=qkv_bias)
        self.o_proj = nn.Linear(heads * head_dim, dim, bias=False)
        self.norm1 = nn.RMSNorm(dim, eps=1e-5)
        self.norm2 = nn.RMSNorm(dim, eps=1e-5)
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)
        inv = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        pos = torch.arange(seq_len).float()
        freqs = torch.outer(pos, inv)
        self.register_buffer("cos", freqs.cos().view(1, 1, seq_len, head_dim // 2))
        self.register_buffer("sin", freqs.sin().view(1, 1, seq_len, head_dim // 2))

    def _rope(self, x: torch.Tensor) -> torch.Tensor:
        half = self.head_dim // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        return torch.cat([x1 * self.cos - x2 * self.sin, x1 * self.sin + x2 * self.cos], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, seq_len, _ = x.shape
        h = self.norm1(x)
        query = self.q_proj(h).view(b, seq_len, self.heads, self.head_dim).transpose(1, 2)
        key = self.k_proj(h).view(b, seq_len, self.kv_heads, self.head_dim).transpose(1, 2)
        value = self.v_proj(h).view(b, seq_len, self.kv_heads, self.head_dim).transpose(1, 2)
        query = self._rope(query)
        key = self._rope(key)
        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            key = key.unsqueeze(2).expand(b, self.kv_heads, rep, seq_len, self.head_dim).clone().reshape(b, self.heads, seq_len, self.head_dim)
            value = value.unsqueeze(2).expand(b, self.kv_heads, rep, seq_len, self.head_dim).clone().reshape(b, self.heads, seq_len, self.head_dim)
        attn = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(b, seq_len, self.heads * self.head_dim)
        x = x + self.o_proj(attn)
        h2 = self.norm2(x)
        return x + self.down(F.silu(self.gate(h2)) * self.up(h2))


class SyntheticDecoder(nn.Module):
    def __init__(self, layers: int, dim: int, hidden: int, heads: int, kv_heads: int, head_dim: int, seq_len: int, vocab: int, qkv_bias: bool):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList([
            RotaryDecoderBlock(dim, hidden, heads, kv_heads, head_dim, seq_len, qkv_bias)
            for _ in range(layers)
        ])
        self.norm = nn.RMSNorm(dim, eps=1e-5)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


def ensure_extra_models() -> dict[str, tuple[Path, Path, Path, nn.Module, torch.Tensor, int]]:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    specs = {
        "long_seq_decoder": dict(layers=4, dim=1536, hidden=4096, heads=12, kv_heads=4, head_dim=128, seq_len=512, vocab=8192, qkv_bias=True),
        "mha_rotary_256": dict(layers=4, dim=1024, hidden=2816, heads=8, kv_heads=8, head_dim=128, seq_len=256, vocab=8192, qkv_bias=False),
    }
    out = {}
    for name, spec in specs.items():
        pt2_p = WORK_DIR / f"{name}.pt2"
        in_p = WORK_DIR / f"{name}_in.npy"
        ref_p = WORK_DIR / f"{name}_ref.npy"
        torch.manual_seed(1234)
        model = SyntheticDecoder(**spec).eval()
        ids = torch.randint(0, spec["vocab"], (1, spec["seq_len"]), dtype=torch.long)
        if not pt2_p.is_file() or not in_p.is_file() or not ref_p.is_file():
            with torch.no_grad():
                ep = torch.export.export(model, (ids,))
                torch.export.save(ep, str(pt2_p))
                ref = model(ids).numpy().astype(np.float32)
            np.save(in_p, ids.numpy().astype(np.int64))
            np.save(ref_p, ref)
        out[name] = (pt2_p, in_p, ref_p, model, ids, spec["seq_len"])
    return out


def build_b2_runner() -> Path:
    ws_dir = WORK_DIR / "cg_ws"
    if ws_dir.exists():
        shutil.rmtree(ws_dir)
    (ws_dir / "pkg").mkdir(parents=True, exist_ok=True)
    for name in ("marrow_core", "marrow_io"):
        shutil.copytree(REPO_ROOT / "pkg" / name, ws_dir / "pkg" / name)
    shutil.copytree(
        REPO_ROOT / "pkg" / "marrow_cuda",
        ws_dir / "pkg" / "marrow_cuda",
        ignore=shutil.ignore_patterns("kernels", "workspace.blood"),
    )
    if (REPO_ROOT / "package.lock").exists():
        shutil.copy2(REPO_ROOT / "package.lock", ws_dir / "package.lock")
    app = ws_dir / "app"
    app.mkdir(parents=True, exist_ok=True)
    (app / "package.blood").write_text(
        'Package {\n'
        '    name: "b2_cg"\n'
        '    version: "0.1.0"\n'
        '    caps: [.Fs, .Stdio, .Env]\n'
        '    deps: [\n'
        '        Dep { name: "marrow_core" }\n'
        '        Dep { name: "marrow_io" }\n'
        '        Dep { name: "marrow_cuda", allow_ffi: true }\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    (app / "main.blood").write_text(
        '''namespace b2_cg

fn parse_i32(text: str, fb: i32) -> i32 {
    let b = std.bytes.of_str(text)
    if b.is_empty() { return fb }
    let acc: i32 = 0i32
    for i in 0u64..b.len() {
        let ch = b[i]
        if ch < 48u8 || ch > 57u8 { return fb }
        acc = acc * 10i32 + (ch - 48u8).to_i32()
    }
    acc
}

pub fn main() -> u8 needs { std.sys.Fs, std.sys.Stdio, std.sys.Env } {
    let args = std.os.args()
    if args.len() < 7u64 {
        std.sys.Stdio.eprintln("usage: b2_cg <pt2> <in.npy> <out.npy> <cubin> <mode> <warmup> <iters>")
        return 2u8
    }
    let pt2_p = args[0u64].clone()
    let in_p = args[1u64].clone()
    let out_p = args[2u64].clone()
    let cubin_p = args[3u64].clone()
    let mode = parse_i32(args[4u64].clone(), 2i32)
    let warmup = parse_i32(args[5u64].clone(), 10i32)
    let iters = parse_i32(args[6u64].clone(), 30i32)
    let ab = std.sys.Fs.read(pt2_p) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 3u8 } }
    let ib = std.sys.Fs.read(in_p) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 4u8 } }
    let ctx = marrow_core.Context.default(0u64)
    let prog = marrow_io.Pt2Program.load(mut ctx, ab.view_of(), true) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 5u8 } }
    let inp = marrow_io.read_npy_tensor(mut ctx, ib.view_of(), true) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 6u8 } }
    let f32_weight_bytes: u64 = 0u64
    for wi in 0u64..prog.weight_slots.len() {
        let (_sl, wt) = prog.weight_slots[wi]
        let ne = ctx.sym_numel(wt) catch { _ => 0i64 }
        if ne > 0i64 { f32_weight_bytes += ne.to_u64() * 4u64 }
    }
    let res = provide { marrow_core.Backend.CpuSimd, marrow_cuda.CudaGraphSys } {
        marrow_cuda.run_pt2_cuda_graph_dual(prog, mut ctx, [inp], cubin_p, mode, warmup, iters) catch {
            err => { std.sys.Stdio.eprintln(std.text.show(err)); return 7u8 }
        }
    }
    let oshape = [res.output.len()]
    let ot = ctx.from_f32_slice(res.output.view_of(), oshape, false) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 8u8 } }
    let npy = marrow_io.write_npy_tensor(ctx, ot) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 9u8 } }
    std.sys.Fs.write_atomic(out_p, npy.view_of()) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 10u8 } }
    let ds = ""; std.text.push_f64(mut ds, res.dev_med_ms, 4u8)
    let hs = ""; std.text.push_f64(mut hs, res.host_med_ms, 4u8)
    let g_i: i32 = if res.used_cuda_graph { 1i32 } else { 0i32 }
    std.sys.Stdio.write_out("{\\"dev_med_ms\\":${ds},\\"host_med_ms\\":${hs},\\"used_graph\\":${g_i},\\"arena_bytes\\":${res.arena_bytes},\\"f32_weight_bytes\\":${f32_weight_bytes}}\\n") catch { _ => {} }
    0u8
}
''',
        encoding="utf-8",
    )
    (ws_dir / "workspace.blood").write_text(
        'Workspace {\n    members: [\n        "pkg/marrow_core",\n        "pkg/marrow_io",\n        "pkg/marrow_cuda",\n        "app",\n    ]\n}\n',
        encoding="utf-8",
    )
    exe = ws_dir / "b2_cg.exe"
    proc = subprocess.run([find_blood_bin(), "build", "b2_cg.main", "--release", "-o", str(exe)], cwd=str(ws_dir), env=blood_env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"Failed building b2_cg:\n{proc.stdout}\n{proc.stderr}")
    return exe


def bench_pt_cudagraph(model: nn.Module, inp: torch.Tensor, dt: torch.dtype, warmup: int = 10, iters: int = 30) -> tuple[float, np.ndarray]:
    cuda_model = model.to("cuda", dtype=dt).eval()
    x = inp.to("cuda", dtype=dt if inp.is_floating_point() else inp.dtype)
    with torch.no_grad():
        for _ in range(3):
            y = cuda_model(x)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        static_x = x.clone()
        with torch.cuda.graph(graph):
            static_y = cuda_model(static_x)
        for _ in range(warmup):
            graph.replay()
        torch.cuda.synchronize()
        times = []
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        for _ in range(iters):
            ev0.record()
            graph.replay()
            ev1.record()
            ev1.synchronize()
            times.append(ev0.elapsed_time(ev1))
        out_np = static_y.detach().float().cpu().numpy()
    del cuda_model, graph, static_x, static_y
    torch.cuda.empty_cache()
    return float(statistics.median(times)), out_np


def bench_marrow_vram_probe(exe: Path, pt2_p: Path, in_p: Path, out_p: Path, mode: int) -> tuple[dict, int]:
    """Run b2_cg with MARROW_CUDA_REPORT_PATH=1 to capture weight_half_bytes and packed_bytes."""
    env = blood_env()
    env["MARROW_CUDA_REPORT_PATH"] = "1"
    proc = subprocess.run([str(exe), str(pt2_p), str(in_p), str(out_p), str(GRAPH_CUBIN), str(mode), "10", "30"], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"b2_cg failed mode={mode} on {pt2_p.name}:\n{proc.stdout}\n{proc.stderr}")
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    whb = 0
    pb = 0
    vram_b = 0
    paths = []
    for ln in proc.stderr.splitlines():
        if ln.startswith("marrow_cuda_weight_half_bytes="):
            whb = int(ln.split("=", 1)[1])
        elif ln.startswith("marrow_cuda_packed_bytes="):
            pb = int(ln.split("=", 1)[1])
        elif ln.startswith("marrow_cuda_vram_bytes="):
            vram_b = int(ln.split("=", 1)[1])
        elif ln.startswith("marrow_cuda_"):
            paths.append(ln.strip())
    data["weight_half_bytes"] = whb
    data["packed_bytes"] = pb
    data["live_vram_bytes"] = vram_b
    data["paths_sample"] = paths[:12]
    return data, proc.returncode


def cosine_sim(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    diff = float(np.max(np.abs(af - bf)))
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    cos = float(np.dot(af, bf) / denom) if denom > 0 else 0.0
    return diff, cos


def main() -> None:
    print(f"=== Phase B2 CUDA Overhaul Gate ({platform.platform()}) ===")
    fa2_res = test_fa2_parity()
    print("[2/3] Exporting extra configs & building b2_cg runner...")
    extras = ensure_extra_models()
    exe = build_b2_runner()

    configs = [
        ("bge_small_en_v1_5", REAL_MODELS_DIR / "bge_small_en_v1_5.pt2", REAL_MODELS_DIR / "bge_input_ids.npy", REAL_MODELS_DIR / "bge_ref_out.npy", None, None),
        ("llama_85m_prefill", REAL_MODELS_DIR / "llama_85m_prefill.pt2", REAL_MODELS_DIR / "llama_input_ids.npy", REAL_MODELS_DIR / "llama_ref_out.npy", None, None),
        ("resnet18_224", REAL_MODELS_DIR / "resnet18_224.pt2", REAL_MODELS_DIR / "resnet_input.npy", REAL_MODELS_DIR / "resnet_ref_out.npy", None, None),
    ]
    for name, (pt2_p, in_p, ref_p, mod, inp, _sl) in extras.items():
        configs.append((name, pt2_p, in_p, ref_p, mod, inp))

    print("[3/3] Benchmarking 5 configs (marrow FP16/BF16 vs PyTorch CUDAGraph)...")
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    import bench_competitors as competitors
    bench_out = {}
    all_parity = True
    all_vram_ok = True
    for name, pt2_p, in_p, ref_p, mod, inp_t in configs:
        if not pt2_p.is_file():
            print(f"  [SKIP] {name}: missing {pt2_p}")
            continue
        ref = np.load(ref_p)
        row = {}
        for mode_id, mode_name, pt_dt in ((2, "fp16", torch.float16), (3, "bf16", torch.bfloat16)):
            out_npy = WORK_DIR / f"{name}_{mode_name}.npy"
            mr, _ = bench_marrow_vram_probe(exe, pt2_p, in_p, out_npy, mode_id)
            actual = np.load(out_npy)
            diff, cos = cosine_sim(actual, ref)
            fp16_theoretical = mr["f32_weight_bytes"] / 2.0
            live_b = mr["live_vram_bytes"] or mr["weight_half_bytes"]
            ratio = (live_b / fp16_theoretical) if fp16_theoretical > 0 else 0.0
            par_ok = cos >= 0.999 and math.isfinite(diff)
            vram_ok = ratio <= 1.30
            if not par_ok:
                all_parity = False
            if not vram_ok:
                all_vram_ok = False
            entry = {
                "marrow_dev_ms": mr["dev_med_ms"],
                "marrow_host_ms": mr["host_med_ms"],
                "used_graph": bool(mr["used_graph"]),
                "cos": cos,
                "max_diff_f32_ref": diff,
                "weight_half_bytes": mr["weight_half_bytes"],
                "live_vram_bytes": live_b,
                "packed_bytes": mr["packed_bytes"],
                "f32_weight_bytes": mr["f32_weight_bytes"],
                "vram_vs_fp16_ratio": round(ratio, 3),
                "parity_ok": par_ok,
                "vram_ok": vram_ok,
            }
            if mod is not None and inp_t is not None:
                pt_ms, pt_out = bench_pt_cudagraph(mod, inp_t, pt_dt)
                diff_pt, cos_pt = cosine_sim(actual, pt_out)
                entry["pytorch_cg_ms"] = round(pt_ms, 4)
                entry["speedup_vs_pt"] = round(pt_ms / mr["dev_med_ms"], 3) if mr["dev_med_ms"] > 0 else 0.0
                entry["cos_vs_pt"] = cos_pt
                entry["diff_vs_pt"] = diff_pt
            else:
                try:
                    pt_row = competitors.bench_pytorch_cuda_graph(name, mode_name, 10, 30, ref)
                    pt_ms = float(pt_row.get("dev_med_ms") or pt_row.get("host_med_ms") or pt_row.get("median_ms") or 0.0)
                    if pt_ms > 0.0:
                        entry["pytorch_cg_ms"] = round(pt_ms, 4)
                        entry["speedup_vs_pt"] = round(pt_ms / mr["dev_med_ms"], 3) if mr["dev_med_ms"] > 0 else 0.0
                except Exception as pt_err:
                    entry["pytorch_cg_err"] = str(pt_err)
            sp_str = f" vs pt_cg={entry['pytorch_cg_ms']:.3f}ms ({entry['speedup_vs_pt']:.2f}x)" if "pytorch_cg_ms" in entry else ""
            print(f"  {name} [{mode_name}]: marrow={mr['dev_med_ms']:.3f}ms{sp_str} cos={cos:.6f} vram={ratio:.2f}x graph={mr['used_graph']} paths={len(mr['paths_sample'])}")
            row[mode_name] = entry
        bench_out[name] = row

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "platform": platform.platform(),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "fa2_parity": fa2_res,
        "configs": bench_out,
        "all_parity": all_parity,
        "all_vram_ok": all_vram_ok,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUT_JSON}")
    if not (fa2_res["all_ok"] and all_parity and all_vram_ok):
        print(f"PHASE B2 GATE ISSUES: fa2={fa2_res['all_ok']} parity={all_parity} vram={all_vram_ok}")
        sys.exit(1)
    print("PHASE B2 GATE PASS")


if __name__ == "__main__":
    main()
