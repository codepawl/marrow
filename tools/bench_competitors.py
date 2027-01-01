"""Fair cross-framework benchmark suite comparing marrow against PyTorch, ONNX Runtime, MLX, and Candle.

Implements all 8 rules in docs/benchmark-methodology.md across three tracks:
  Track 1: Warm inference (dual timers: host_e2e_ms + device_kernel_ms, warmup=10, iters=30)
  Track 2: Native GPU training (dual timers, exact saved .bin weights, fair PyTorch + MLX)
  Track 3: Fair cold-start, peak RSS, and runtime disk footprint (5 fresh processes)

Usage (Windows):
  build\\bench_venv_cuda\\Scripts\\python.exe tools\\bench_competitors.py --track all
Usage (macOS):
  build/bench_venv_mac/bin/python tools/bench_competitors.py --track all
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import re
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Make the toolkit visible to child processes. Preload ORT dependencies
# only inside its own CUDA runner so that PyTorch can load its own runtime.
if os.name == "nt":
    _cuda_candidates = sorted(Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA").glob("v*/bin/x64"), reverse=True)
    # An overlay environment can put the interpreter and PyTorch in
    # separate directories. Locate its cuDNN DLLs without importing torch.
    from importlib.util import find_spec
    _torch_spec = find_spec("torch")
    _torch_lib = Path(_torch_spec.origin).parent / "lib" if _torch_spec and _torch_spec.origin else None
    _extra_dll_dirs = [str(path) for path in _cuda_candidates if path.exists()]
    if _torch_lib is not None and _torch_lib.is_dir():
        _extra_dll_dirs.append(str(_torch_lib))
    _dll_handles = []
    for _dll_dir in _extra_dll_dirs:
        os.environ["PATH"] = _dll_dir + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            _dll_handles.append(os.add_dll_directory(_dll_dir))

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_DIR = REPO_ROOT / "build" / "real_models"
COMP_DIR = REPO_ROOT / "build" / "competitor_models"
P10_DIR = REPO_ROOT / "build" / "phase10_gate"
RESULTS_DIR = REPO_ROOT / "results"


def find_blood_bin() -> str:
    env_bin = os.environ.get("BLOOD_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    if os.name == "nt":
        candidate = Path(r"D:\tools\blood-0.0.30\bin\blood.exe")
        if candidate.exists():
            return str(candidate)
    else:
        for candidate in (Path.home() / ".local" / "bin" / "blood", Path.home() / "tools" / "blood-0.0.30" / "blood"):
            if candidate.exists():
                return str(candidate)
    found = shutil.which("blood")
    if found:
        return found
    raise FileNotFoundError("Could not find blood compiler")


def blood_env() -> dict[str, str]:
    env = os.environ.copy()
    if os.name == "nt":
        llvm_bin = r"D:\tools\llvm-21.1.8\bin"
        env["PATH"] = f"D:\\tools\\blood-0.0.30\\bin;{llvm_bin};{env.get('PATH', '')}"
        env["BLOOD_CC"] = os.path.join(llvm_bin, "clang.exe")
    else:
        hb_bin = os.path.join(os.sep, "opt", "homebrew", "bin")
        local_bin = str(Path.home() / ".local" / "bin")
        env["PATH"] = f"{hb_bin}:{local_bin}:{env.get('PATH', '')}"
    return env


def cosine_sim(left: np.ndarray, right: np.ndarray) -> float:
    flat_left = left.astype(np.float64).reshape(-1)
    flat_right = right.astype(np.float64).reshape(-1)
    denom = float(np.linalg.norm(flat_left) * np.linalg.norm(flat_right))
    if denom == 0.0:
        return 0.0
    return float(np.clip(np.dot(flat_left, flat_right) / denom, -1.0, 1.0))


def timing_trace(host, device=None):
    """Keep every sample in launch order. Report jitter separately from latency."""
    host = np.asarray(host, dtype=np.float64)
    trace = {"host_ms": host.tolist()}
    if device is not None:
        device = np.asarray(device, dtype=np.float64)
        if device.shape != host.shape or not np.all(np.isfinite(device) & (device >= 0)):
            raise ValueError("invalid paired device samples")
        trace["device_ms"] = device.tolist()
        if len(device) > 1 and device.mean() > 0:
            trace["device_cv_pct"] = float(device.std(ddof=1) / device.mean() * 100)
            trace["host_minus_device_std_ms"] = float((host - device).std(ddof=1))
    return trace


def summarize_times(host_samples: list[float], dev_samples: list[float] | None = None) -> dict:
    host_arr = np.asarray(host_samples, dtype=np.float64)
    if not host_arr.size or not np.all(np.isfinite(host_arr) & (host_arr > 0)):
        raise ValueError("host timings must be finite and positive")
    mean_val = float(np.mean(host_arr))
    std_val = float(np.std(host_arr, ddof=1)) if len(host_arr) > 1 else 0.0
    entry = {
        "host_med_ms": round(float(np.median(host_arr)), 4),
        "host_min_ms": round(float(np.min(host_arr)), 4),
        "host_p95_ms": round(float(np.percentile(host_arr, 95, method="inverted_cdf")), 4),
        "host_cv_pct": std_val / mean_val * 100.0,
    }
    if dev_samples is not None:
        dev_arr = np.asarray(dev_samples, dtype=np.float64)
        if dev_arr.shape != host_arr.shape or not np.all(np.isfinite(dev_arr) & (dev_arr >= 0)):
            raise ValueError("device timings must match host samples and be finite and nonnegative")
        entry["dev_med_ms"] = round(float(np.median(dev_arr)), 4)
        entry["dev_min_ms"] = round(float(np.min(dev_arr)), 4)
    if os.environ.get("MARROW_BENCH_TRACE"):
        entry["timing_trace"] = timing_trace(host_samples, dev_samples)
    return entry


def check_accuracy_gate(precision: str, cos_val: float) -> bool:
    threshold = 0.9999 if precision == "f32" else 0.999
    return threshold <= cos_val <= 1.0 + 1e-12


def inference_quality(actual: np.ndarray, reference: np.ndarray, precision: str) -> dict:
    if actual.shape != reference.shape or not np.isfinite(actual).all() or not np.isfinite(reference).all():
        return {"parity_pass": False, "error": "output shape mismatch or nonfinite values"}
    expected = reference.astype(np.float64).reshape(-1)
    denominator = float(np.linalg.norm(expected))
    if denominator == 0:
        return {"parity_pass": False, "error": "zero reference norm"}
    relative_l2 = float(np.linalg.norm(actual.reshape(-1) - expected)) / denominator
    cosine = cosine_sim(actual, reference)
    limit = 0.02 if precision == "f32" else 0.05
    return {
        "cosine_sim": cosine,
        "relative_l2": relative_l2,
        "parity_pass": check_accuracy_gate(precision, cosine) and relative_l2 <= limit,
    }


def cooldown(seconds: float = 1.0) -> None:
    if seconds > 0.0:
        time.sleep(seconds)


def run_with_cv_guard(bench_callable, max_cv_pct: float = 10.0, cooldown_s: float = 3.0) -> dict:
    """Keep the first measurement. A diagnostic retry never replaces a noisy result."""
    first = bench_callable()
    if "error" in first or float(first.get("host_cv_pct", 0.0)) <= max_cv_pct:
        return first
    cooldown(cooldown_s)
    try:
        retry = bench_callable()
    except Exception as exc:
        retry = {"error": str(exc)[:240]}
    return {**first, "retried": True, "first_cv_pct": first["host_cv_pct"], "retry": retry}


# ---------------------------------------------------------------------------
# Dual-timed Blood runner builders (inference + training)
# ---------------------------------------------------------------------------

def build_marrow_inf_dual_runner() -> Path:
    blood_exe = find_blood_bin()
    is_win = os.name == "nt"
    ws_dir = REPO_ROOT / "build" / ("p12_cg_dual_ws" if is_win else "p12_mg_dual_ws")
    if ws_dir.exists():
        shutil.rmtree(ws_dir)
    (ws_dir / "pkg").mkdir(parents=True, exist_ok=True)
    for pkg_name in ("marrow_core", "marrow_io"):
        shutil.copytree(REPO_ROOT / "pkg" / pkg_name, ws_dir / "pkg" / pkg_name)
    if is_win:
        shutil.copytree(
            REPO_ROOT / "pkg" / "marrow_cuda",
            ws_dir / "pkg" / "marrow_cuda",
            ignore=shutil.ignore_patterns("kernels", "workspace.blood"),
        )
    else:
        shutil.copytree(
            REPO_ROOT / "pkg" / "marrow_metal",
            ws_dir / "pkg" / "marrow_metal",
            ignore=shutil.ignore_patterns("workspace.blood", "*.metal", "nax_bench.m"),
        )
    if (REPO_ROOT / "package.lock").exists() and is_win:
        shutil.copy2(REPO_ROOT / "package.lock", ws_dir / "package.lock")

    dep_name = "marrow_cuda" if is_win else "marrow_metal"
    app_dir = ws_dir / "app"
    app_dir.mkdir(parents=True, exist_ok=True)
    (app_dir / "package.blood").write_text(
        '/// Dual-timed Phase 12 inference benchmark runner.\n'
        'Package {\n'
        '    name: "p12_inf"\n'
        '    version: "0.1.0"\n'
        '    entry: "p12_inf.main"\n'
        '    caps: [.Fs, .Stdio, .Env]\n'
        '    deps: [\n'
        '        Dep { name: "marrow_core" }\n'
        '        Dep { name: "marrow_io" }\n'
        f'        Dep {{ name: "{dep_name}", allow_ffi: true }}\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )

    if is_win:
        call_block = (
            '    let cubin_path = args[3u64].clone()\n'
            '    let dtype_mode = parse_i32_arg(args[4u64].clone(), 0i32)\n'
            '    let warmup = parse_i32_arg(args[5u64].clone(), 10i32)\n'
            '    let iters = parse_i32_arg(args[6u64].clone(), 30i32)\n'
            '    let result = provide { marrow_core.Backend.CpuSimd, marrow_cuda.CudaGraphSys } {\n'
            '        marrow_cuda.run_pt2_cuda_graph_dual(prog, mut ctx, [inp], cubin_path, dtype_mode, warmup, iters) catch {\n'
            '            err => { std.sys.Stdio.eprintln(std.text.show(err)); return 7u8 }\n'
            '        }\n'
            '    }\n'
            '    let used_graph: i32 = if result.used_cuda_graph { 1i32 } else { 0i32 }\n'
        )
        min_args = "7u64"
    else:
        call_block = (
            '    let dtype_mode = parse_i32_arg(args[3u64].clone(), 0i32)\n'
            '    let warmup = parse_i32_arg(args[4u64].clone(), 10i32)\n'
            '    let iters = parse_i32_arg(args[5u64].clone(), 30i32)\n'
            '    let result = provide { marrow_core.Backend.CpuSimd, marrow_metal.MetalGraphSys } {\n'
            '        marrow_metal.run_pt2_metal_graph_dual(prog, mut ctx, [inp], dtype_mode, warmup, iters) catch {\n'
            '            err => { std.sys.Stdio.eprintln(std.text.show(err)); return 7u8 }\n'
            '        }\n'
            '    }\n'
            '    let used_graph: i32 = 1i32\n'
        )
        min_args = "6u64"

    (app_dir / "main.blood").write_text(
        'namespace p12_inf\n\n'
        'fn parse_i32_arg(text: str, fallback: i32) -> i32 {\n'
        '    let bytes = std.bytes.of_str(text)\n'
        '    if bytes.is_empty() { return fallback }\n'
        '    let acc: i32 = 0i32\n'
        '    for index in 0u64..bytes.len() {\n'
        '        let ch = bytes[index]\n'
        '        if ch < 48u8 || ch > 57u8 { return fallback }\n'
        '        acc = acc * 10i32 + (ch - 48u8).to_i32()\n'
        '    }\n'
        '    acc\n'
        '}\n\n'
        'fn fmt_f(val: f64) -> str {\n'
        '    let out = ""\n'
        '    std.text.push_f64(mut out, val, 4u8)\n'
        '    out\n'
        '}\n\n'
        'pub fn main() -> u8 needs { std.sys.Fs, std.sys.Stdio, std.sys.Env } {\n'
        '    let args = std.os.args()\n'
        f'    if args.len() < {min_args} {{ return 2u8 }}\n'
        '    let model_path = args[0u64].clone()\n'
        '    let in_path = args[1u64].clone()\n'
        '    let out_path = args[2u64].clone()\n'
        '    let archive_bytes = std.sys.Fs.read(model_path) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 3u8 } }\n'
        '    let in_bytes = std.sys.Fs.read(in_path) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 4u8 } }\n'
        '    let ctx = marrow_core.Context.default(0u64)\n'
        '    let prog = marrow_io.Pt2Program.load(mut ctx, archive_bytes.view_of(), true) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 5u8 } }\n'
        '    let inp = marrow_io.read_npy_tensor(mut ctx, in_bytes.view_of(), true) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 6u8 } }\n'
        f'{call_block}'
        '    let out_shape = [result.output.len()]\n'
        '    let out_t = ctx.from_f32_slice(result.output.view_of(), out_shape, false) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 8u8 } }\n'
        '    let npy_out = marrow_io.write_npy_tensor(ctx, out_t) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 9u8 } }\n'
        '    std.sys.Fs.write_atomic(out_path, npy_out.view_of()) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 10u8 } }\n'
        '    std.sys.Stdio.write_out("{\\"dev_med_ms\\":${fmt_f(result.dev_med_ms)},\\"dev_min_ms\\":${fmt_f(result.dev_min_ms)},\\"host_med_ms\\":${fmt_f(result.host_med_ms)},\\"host_p95_ms\\":${fmt_f(result.host_p95_ms)},\\"host_cv_pct\\":${fmt_f(result.host_cv_pct)},\\"used_cuda_graph\\":${used_graph},\\"arena_bytes\\":${result.arena_bytes}}\\n") catch { _ => {} }\n'
        '    0u8\n'
        '}\n',
        encoding="utf-8",
    )
    (ws_dir / "workspace.blood").write_text(
        'Workspace {\n'
        '    members: [\n'
        '        "pkg/marrow_core",\n'
        '        "pkg/marrow_io",\n'
        f'        "pkg/{dep_name}",\n'
        '        "app",\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    if not is_win:
        lock_proc = subprocess.run([blood_exe, "pkg", "lock"], cwd=str(ws_dir), env=blood_env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if lock_proc.returncode != 0:
            raise RuntimeError(f"pkg lock failed:\n{lock_proc.stdout}\n{lock_proc.stderr}")
    suffix = ".exe" if is_win else ""
    out_exe = ws_dir / f"p12_inf{suffix}"
    proc = subprocess.run([blood_exe, "build", "p12_inf.main", "--release", "-o", str(out_exe)], cwd=str(ws_dir), env=blood_env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"Failed building p12_inf:\n{proc.stdout}\n{proc.stderr}")
    return out_exe


def build_marrow_train_dual_runner() -> Path:
    blood_exe = find_blood_bin()
    is_win = os.name == "nt"
    backend = "cuda" if is_win else "metal"
    ws_dir = REPO_ROOT / "build" / f"p12_train_{backend}_ws"
    if ws_dir.exists():
        shutil.rmtree(ws_dir)
    (ws_dir / "pkg").mkdir(parents=True, exist_ok=True)
    for pkg_name in ("marrow_core", "marrow_io"):
        shutil.copytree(REPO_ROOT / "pkg" / pkg_name, ws_dir / "pkg" / pkg_name)
    if is_win:
        shutil.copytree(REPO_ROOT / "pkg" / "marrow_cuda", ws_dir / "pkg" / "marrow_cuda", ignore=shutil.ignore_patterns("kernels", "workspace.blood"))
    else:
        shutil.copytree(REPO_ROOT / "pkg" / "marrow_metal", ws_dir / "pkg" / "marrow_metal", ignore=shutil.ignore_patterns("workspace.blood", "*.metal", "nax_bench.m"))
    if (REPO_ROOT / "package.lock").exists() and is_win:
        shutil.copy2(REPO_ROOT / "package.lock", ws_dir / "package.lock")

    dep = "marrow_cuda" if is_win else "marrow_metal"
    sys_mod = "marrow_cuda.CudaTrainSys" if is_win else "marrow_metal.MetalTrainSys"
    xfer = "marrow_cuda.CudaTransfer" if is_win else "marrow_metal.MetalTransfer"
    gp_fn = "marrow_cuda.gpu_param_from_f32" if is_win else "marrow_metal.mt_gpu_param_from_f32"
    lcfg_ty = "marrow_cuda.LlamaTrainConfig" if is_win else "marrow_metal.MtLlamaTrainConfig"
    llayer_ty = "marrow_cuda.LlamaLayerGpu" if is_win else "marrow_metal.MtLlamaLayerGpu"
    lmodel_ty = "marrow_cuda.LlamaModelGpu" if is_win else "marrow_metal.MtLlamaModelGpu"
    lstep_fn = "marrow_cuda.llama_gpu_train_step_ex" if is_win else "marrow_metal.mt_llama_gpu_train_step_ex"
    report_mpp = "" if is_win else 'say("MPP_HITS=${marrow_metal.MetalTrainSys.get_mpp_hits()}")'
    rcfg_ty = "marrow_cuda.ResNetTrainConfig" if is_win else "marrow_metal.MtResNetTrainConfig"
    rmodel_ty = "marrow_cuda.ResNetModelGpu" if is_win else "marrow_metal.MtResNetModelGpu"
    rstep_fn = "marrow_cuda.resnet_gpu_train_step" if is_win else "marrow_metal.mt_resnet_gpu_train_step"
    alloc_pin = "marrow_cuda.gpu_alloc_pinned_f32" if is_win else "marrow_metal.mt_alloc_pinned_f32"
    gparam_ty = "marrow_cuda.GpuParam" if is_win else "marrow_metal.MtGpuParam"
    init_block = (
        '    marrow_cuda.cuda_train_init_path(cubin_path) catch { _ => return 10u8 }\n'
        if is_win
        else f'    if {sys_mod}.init() != 0i32 {{ return 10u8 }}\n'
    )

    app_dir = ws_dir / "app"
    app_dir.mkdir(parents=True, exist_ok=True)
    (app_dir / "package.blood").write_text(
        f'/// Phase 12 dual-timed {backend} training benchmark driver.\n'
        'Package {\n'
        '    name: "p12_train"\n'
        '    version: "0.1.0"\n'
        '    entry: "p12_train.main"\n'
        '    caps: [.Fs, .Stdio, .Env]\n'
        '    deps: [\n'
        '        Dep { name: "marrow_core" }\n'
        '        Dep { name: "marrow_io" }\n'
        f'        Dep {{ name: "{dep}", allow_ffi: true }}\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    (app_dir / "main.blood").write_text(
        f'''namespace p12_train

fn say(msg: str) needs {{ std.sys.Stdio }} {{
    std.sys.Stdio.write_out("${{msg}}\\n") catch {{ _ => {{}} }}
}}

fn fmt_f(val: f64) -> str {{
    let out = ""
    std.text.push_f64(mut out, val, 6u8)
    out
}}

fn read_f32_bin(path: str) -> Vec<f32> needs {{ std.sys.Fs }} fails {{ marrow_core.MarrowError }} {{
    let raw = std.sys.Fs.read(path) catch {{ _ => fail marrow_core.MarrowError.Io {{ detail: "read failed" }} }}
    let count = raw.len() / 4u64
    let out = Vec.with_capacity<f32>(count)
    for index in 0u64..count {{
        let bits = std.bytes.load_u32_le(raw.view_of(), index * 4u64)
        out.push(std.f32.from_bits(bits))
    }}
    out
}}

fn read_u32_bin(path: str) -> Vec<u32> needs {{ std.sys.Fs }} fails {{ marrow_core.MarrowError }} {{
    let raw = std.sys.Fs.read(path) catch {{ _ => fail marrow_core.MarrowError.Io {{ detail: "read failed" }} }}
    let count = raw.len() / 4u64
    let out = Vec.with_capacity<u32>(count)
    for index in 0u64..count {{
        out.push(std.bytes.load_u32_le(raw.view_of(), index * 4u64))
    }}
    out
}}

fn load_param(dir: str, name: str) -> {gparam_ty} needs {{ std.sys.Fs, {sys_mod} }} fails {{ marrow_core.MarrowError }} {{
    let data = read_f32_bin("${{dir}}/${{name}}.bin")?
    {gp_fn}(data.view_of())?
}}

fn run_llama(mut ctx: marrow_core.Context, data_dir: str) -> u8 needs {{ std.sys.Fs, std.sys.Stdio, {sys_mod}, marrow_core.DeviceTransfer }} {{
    let meta = read_f32_bin("${{data_dir}}/cfg.bin") catch {{ _ => return 20u8 }}
    let cfg = {lcfg_ty} {{
        n_layers: meta[0u64].to_u64(), batch: meta[1u64].to_u64(), seq_len: meta[2u64].to_u64(),
        dim: meta[3u64].to_u64(), heads: meta[4u64].to_u64(), kv_heads: meta[5u64].to_u64(),
        head_dim: meta[6u64].to_u64(), hidden_dim: meta[7u64].to_u64(), vocab: meta[8u64].to_u64(),
        eps: meta[9u64], rope_theta: meta[10u64],
    }}
    let lr = meta[11u64]
    let wd = meta[12u64]
    let prec = meta[13u64].to_i32()
    let warmup = meta[14u64].to_u64()
    let iters = meta[15u64].to_u64()
    let loss_scale = if meta.len() > 16u64 {{ meta[16u64] }} else {{ 1.0f32 }}
    let check_inf = if meta.len() > 17u64 {{ meta[17u64] > 0.5f32 }} else {{ false }}
    let tok_emb = load_param(data_dir, "tok_emb") catch {{ _ => return 21u8 }}
    let layers = Vec.new<{llayer_ty}>()
    for li in 0u64..cfg.n_layers {{
        let ly = {llayer_ty} {{
            rms_att: load_param(data_dir, "l${{li}}_rms_att") catch {{ _ => return 21u8 }},
            wq: load_param(data_dir, "l${{li}}_wq") catch {{ _ => return 21u8 }},
            wk: load_param(data_dir, "l${{li}}_wk") catch {{ _ => return 21u8 }},
            wv: load_param(data_dir, "l${{li}}_wv") catch {{ _ => return 21u8 }},
            wo: load_param(data_dir, "l${{li}}_wo") catch {{ _ => return 21u8 }},
            rms_ffn: load_param(data_dir, "l${{li}}_rms_ffn") catch {{ _ => return 21u8 }},
            w_gate: load_param(data_dir, "l${{li}}_w_gate") catch {{ _ => return 21u8 }},
            w_up: load_param(data_dir, "l${{li}}_w_up") catch {{ _ => return 21u8 }},
            w_down: load_param(data_dir, "l${{li}}_w_down") catch {{ _ => return 21u8 }},
        }}
        layers.push(ly)
    }}
    let rms_final = load_param(data_dir, "rms_final") catch {{ _ => return 21u8 }}
    let lm_head = load_param(data_dir, "lm_head") catch {{ _ => return 21u8 }}
    let model = {lmodel_ty} {{ cfg: cfg, tok_emb: tok_emb, layers: move layers, rms_final: rms_final, lm_head: lm_head, step: 0u64 }}
    let toks = read_u32_bin("${{data_dir}}/tokens.bin") catch {{ _ => return 22u8 }}
    let tgts = read_u32_bin("${{data_dir}}/targets.bin") catch {{ _ => return 23u8 }}
    let d_tok: u64 = 0u64
    let d_tgt: u64 = 0u64
    let _a1 = {sys_mod}.alloc(toks.len() * 4u64, mut d_tok)
    let _a2 = {sys_mod}.alloc(tgts.len() * 4u64, mut d_tgt)
    let _h1 = {sys_mod}.h2d_u32(d_tok, toks.view_of(), toks.len())
    let _h2 = {sys_mod}.h2d_u32(d_tgt, tgts.view_of(), tgts.len())
    {sys_mod}.reset_prec_stats()
    let (loss0, _nm0, _inf0, _ms0) = {lstep_fn}(mut ctx, mut model, d_tok, d_tgt, prec, lr, 0.9f32, 0.999f32, 1e-8f32, wd, loss_scale, false, false, check_inf) catch {{ _ => return 24u8 }}
    let f16_hits = {sys_mod}.get_f16_hits()
    let f32_hits = {sys_mod}.get_f32_hits()
    say("LOSS0=${{fmt_f(loss0.to_f64())}}")
    say("PREC_HITS f16=${{f16_hits}} f32=${{f32_hits}}")
    for _warm in 0u64..warmup {{
        let _r = {lstep_fn}(mut ctx, mut model, d_tok, d_tgt, prec, lr, 0.9f32, 0.999f32, 1e-8f32, wd, loss_scale, false, true, check_inf) catch {{ _ => return 30u8 }}
    }}
    for it in 0u64..iters {{
        let t0 = std.perf.now_ns()
        let (loss_val, _nm, _inf, dev_ms) = {lstep_fn}(mut ctx, mut model, d_tok, d_tgt, prec, lr, 0.9f32, 0.999f32, 1e-8f32, wd, loss_scale, false, true, check_inf) catch {{ _ => return 31u8 }}
        let t1 = std.perf.now_ns()
        let host_ms = (t1 - t0).to_f64() * 1e-6
        say("SAMPLE ${{fmt_f(host_ms)}} ${{fmt_f(dev_ms)}} ${{fmt_f(loss_val.to_f64())}}")
    }}
    say("UPDATES=${{model.step}}")
    {report_mpp}
    model.free()
    {sys_mod}.free(d_tok)
    {sys_mod}.free(d_tgt)
    0u8
}}

fn run_resnet(mut ctx: marrow_core.Context, data_dir: str) -> u8 needs {{ std.sys.Fs, std.sys.Stdio, {sys_mod}, marrow_core.DeviceTransfer }} {{
    let meta = read_f32_bin("${{data_dir}}/cfg.bin") catch {{ _ => return 40u8 }}
    let cfg = {rcfg_ty} {{
        batch: meta[0u64].to_u64(), c_in: meta[1u64].to_u64(), c_hid: meta[2u64].to_u64(),
        h: meta[3u64].to_u64(), w: meta[4u64].to_u64(), num_classes: meta[5u64].to_u64(),
        eps: meta[6u64], momentum: meta[7u64],
    }}
    let lr = meta[8u64]
    let wd = meta[9u64]
    let prec = meta[10u64].to_i32()
    let warmup = meta[11u64].to_u64()
    let iters = meta[12u64].to_u64()
    let ch = cfg.c_hid
    let stem_rm = {alloc_pin}(ch) catch {{ _ => return 41u8 }}
    let stem_rv = {alloc_pin}(ch) catch {{ _ => return 41u8 }}
    let b1_rm1 = {alloc_pin}(ch) catch {{ _ => return 41u8 }}
    let b1_rv1 = {alloc_pin}(ch) catch {{ _ => return 41u8 }}
    let b1_rm2 = {alloc_pin}(ch) catch {{ _ => return 41u8 }}
    let b1_rv2 = {alloc_pin}(ch) catch {{ _ => return 41u8 }}
    let b2_rm1 = {alloc_pin}(ch) catch {{ _ => return 41u8 }}
    let b2_rv1 = {alloc_pin}(ch) catch {{ _ => return 41u8 }}
    let b2_rm2 = {alloc_pin}(ch) catch {{ _ => return 41u8 }}
    let b2_rv2 = {alloc_pin}(ch) catch {{ _ => return 41u8 }}
    let ones = Vec.with_capacity<f32>(ch)
    for _idx in 0u64..ch {{ ones.push(1.0f32) }}
    let _ = {sys_mod}.h2d_f32(stem_rv, ones.view_of(), ch)
    let _ = {sys_mod}.h2d_f32(b1_rv1, ones.view_of(), ch)
    let _ = {sys_mod}.h2d_f32(b1_rv2, ones.view_of(), ch)
    let _ = {sys_mod}.h2d_f32(b2_rv1, ones.view_of(), ch)
    let _ = {sys_mod}.h2d_f32(b2_rv2, ones.view_of(), ch)
    let model = {rmodel_ty} {{
        cfg: cfg,
        stem_w: load_param(data_dir, "stem_w") catch {{ _ => return 41u8 }},
        stem_bn_w: load_param(data_dir, "stem_bn_w") catch {{ _ => return 41u8 }},
        stem_bn_b: load_param(data_dir, "stem_bn_b") catch {{ _ => return 41u8 }},
        stem_rm: stem_rm, stem_rv: stem_rv,
        b1_c1_w: load_param(data_dir, "b1_c1_w") catch {{ _ => return 41u8 }},
        b1_bn1_w: load_param(data_dir, "b1_bn1_w") catch {{ _ => return 41u8 }},
        b1_bn1_b: load_param(data_dir, "b1_bn1_b") catch {{ _ => return 41u8 }},
        b1_rm1: b1_rm1, b1_rv1: b1_rv1,
        b1_c2_w: load_param(data_dir, "b1_c2_w") catch {{ _ => return 41u8 }},
        b1_bn2_w: load_param(data_dir, "b1_bn2_w") catch {{ _ => return 41u8 }},
        b1_bn2_b: load_param(data_dir, "b1_bn2_b") catch {{ _ => return 41u8 }},
        b1_rm2: b1_rm2, b1_rv2: b1_rv2,
        b2_c1_w: load_param(data_dir, "b2_c1_w") catch {{ _ => return 41u8 }},
        b2_bn1_w: load_param(data_dir, "b2_bn1_w") catch {{ _ => return 41u8 }},
        b2_bn1_b: load_param(data_dir, "b2_bn1_b") catch {{ _ => return 41u8 }},
        b2_rm1: b2_rm1, b2_rv1: b2_rv1,
        b2_c2_w: load_param(data_dir, "b2_c2_w") catch {{ _ => return 41u8 }},
        b2_bn2_w: load_param(data_dir, "b2_bn2_w") catch {{ _ => return 41u8 }},
        b2_bn2_b: load_param(data_dir, "b2_bn2_b") catch {{ _ => return 41u8 }},
        b2_rm2: b2_rm2, b2_rv2: b2_rv2,
        fc_w: load_param(data_dir, "fc_w") catch {{ _ => return 41u8 }},
        fc_b: load_param(data_dir, "fc_b") catch {{ _ => return 41u8 }},
        step: 0u64,
    }}
    let x_host = read_f32_bin("${{data_dir}}/x.bin") catch {{ _ => return 42u8 }}
    let tgts = read_u32_bin("${{data_dir}}/targets.bin") catch {{ _ => return 43u8 }}
    let d_x: u64 = 0u64
    let d_tgt: u64 = 0u64
    let _a1 = {sys_mod}.alloc(x_host.len() * 4u64, mut d_x)
    let _a2 = {sys_mod}.alloc(tgts.len() * 4u64, mut d_tgt)
    let _h1 = {sys_mod}.h2d_f32(d_x, x_host.view_of(), x_host.len())
    let _h2 = {sys_mod}.h2d_u32(d_tgt, tgts.view_of(), tgts.len())
    {sys_mod}.reset_prec_stats()
    let (loss0, _ms0) = {rstep_fn}(mut ctx, mut model, d_x, d_tgt, prec, lr, 0.9f32, 0.999f32, 1e-8f32, wd, false) catch {{ _ => return 44u8 }}
    let f16_hits = {sys_mod}.get_f16_hits()
    let f32_hits = {sys_mod}.get_f32_hits()
    say("LOSS0=${{fmt_f(loss0.to_f64())}}")
    say("PREC_HITS f16=${{f16_hits}} f32=${{f32_hits}}")
    for _warm in 0u64..warmup {{
        let _r = {rstep_fn}(mut ctx, mut model, d_x, d_tgt, prec, lr, 0.9f32, 0.999f32, 1e-8f32, wd, true) catch {{ _ => return 48u8 }}
    }}
    for it in 0u64..iters {{
        let t0 = std.perf.now_ns()
        let (loss_val, dev_ms) = {rstep_fn}(mut ctx, mut model, d_x, d_tgt, prec, lr, 0.9f32, 0.999f32, 1e-8f32, wd, true) catch {{ _ => return 49u8 }}
        let t1 = std.perf.now_ns()
        let host_ms = (t1 - t0).to_f64() * 1e-6
        say("SAMPLE ${{fmt_f(host_ms)}} ${{fmt_f(dev_ms)}} ${{fmt_f(loss_val.to_f64())}}")
    }}
    say("UPDATES=${{model.step}}")
    model.free()
    {sys_mod}.free(d_x)
    {sys_mod}.free(d_tgt)
    0u8
}}

pub fn main() -> u8 needs {{ std.sys.Fs, std.sys.Stdio, std.sys.Env }} {{
    let args = std.os.args()
    if args.len() < 3u64 {{ return 2u8 }}
    let mode = args[0u64].clone()
    let cubin_path = args[1u64].clone()
    let data_dir = args[2u64].clone()
    let ctx = marrow_core.Context.default(42u64)
    provide {{ {sys_mod}, {xfer} }} {{
{init_block}
        if mode == "llama" {{ return run_llama(mut ctx, data_dir) }}
        if mode == "resnet" {{ return run_resnet(mut ctx, data_dir) }}
    }}
    3u8
}}
''',
        encoding="utf-8",
    )
    (ws_dir / "workspace.blood").write_text(
        'Workspace {\n'
        '    members: [\n'
        '        "pkg/marrow_core",\n'
        '        "pkg/marrow_io",\n'
        f'        "pkg/{dep}",\n'
        '        "app",\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    if not is_win:
        lock_proc = subprocess.run([blood_exe, "pkg", "lock"], cwd=str(ws_dir), env=blood_env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if lock_proc.returncode != 0:
            raise RuntimeError(f"pkg lock failed:\n{lock_proc.stdout}\n{lock_proc.stderr}")
    suffix = ".exe" if is_win else ""
    out_exe = ws_dir / f"p12_train{suffix}"
    proc = subprocess.run([blood_exe, "build", "p12_train.main", "--release", "-o", str(out_exe)], cwd=str(ws_dir), env=blood_env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"Failed building p12_train:\n{proc.stdout}\n{proc.stderr}")
    return out_exe


# ---------------------------------------------------------------------------
# Track 1: Warm Inference
# ---------------------------------------------------------------------------

def sync_torch_device(torch_mod, device: str) -> None:
    if device == "cuda":
        torch_mod.cuda.synchronize()
    elif device == "mps":
        torch_mod.mps.synchronize()


def bench_pytorch_inf(model_name: str, device: str, precision: str, warmup: int, iters: int, ref_out: np.ndarray) -> dict:
    import torch
    from safetensors.torch import load_file
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    import bench_real_models as real_models

    torch.backends.cuda.matmul.allow_tf32 = (precision == "tf32")
    torch.backends.cudnn.allow_tf32 = (precision == "tf32")

    if model_name == "bge_small_en_v1_5":
        model = real_models.BgeSmallEncoder().eval()
    elif model_name == "llama_85m_prefill":
        model = real_models.LlamaPrefillModel().eval()
    else:
        model = real_models.ResNet18().eval()

    state = load_file(str(COMP_DIR / f"{model_name}.safetensors"))
    model.load_state_dict(state, strict=True)
    dtype = torch.float16 if precision == "fp16" else torch.float32
    model = model.to(device=device, dtype=dtype)
    sample_np = np.load(COMP_DIR / f"{model_name}_input.npy")
    sample = torch.from_numpy(sample_np).to(device=device)
    if sample.is_floating_point():
        sample = sample.to(dtype=dtype)

    use_cuda_events = (device == "cuda")
    host_samples: list[float] = []
    dev_samples: list[float] = []
    with torch.inference_mode():
        for _ in range(warmup):
            out = model(sample)
        sync_torch_device(torch, device)
        ev_start = torch.cuda.Event(enable_timing=True) if use_cuda_events else None
        ev_end = torch.cuda.Event(enable_timing=True) if use_cuda_events else None
        for _ in range(iters):
            t0 = time.perf_counter()
            if use_cuda_events:
                ev_start.record()
            out = model(sample)
            if use_cuda_events:
                ev_end.record()
            sync_torch_device(torch, device)
            t1 = time.perf_counter()
            host_samples.append((t1 - t0) * 1000.0)
            if use_cuda_events:
                dev_samples.append(float(ev_start.elapsed_time(ev_end)))
        out_np = out.detach().float().cpu().numpy()
    result = summarize_times(host_samples, dev_samples if use_cuda_events else None)
    result.update({"tier": "eager", "precision": precision, **inference_quality(out_np, ref_out, precision)})
    return result


def bench_pytorch_cuda_graph(model_name: str, precision: str, warmup: int, iters: int, ref_out: np.ndarray) -> dict:
    import torch
    from safetensors.torch import load_file
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    import bench_real_models as real_models

    torch.backends.cuda.matmul.allow_tf32 = (precision == "tf32")
    torch.backends.cudnn.allow_tf32 = (precision == "tf32")
    if model_name == "bge_small_en_v1_5":
        model = real_models.BgeSmallEncoder().eval()
    elif model_name == "llama_85m_prefill":
        model = real_models.LlamaPrefillModel().eval()
    else:
        model = real_models.ResNet18().eval()
    state = load_file(str(COMP_DIR / f"{model_name}.safetensors"))
    model.load_state_dict(state, strict=True)
    dtype = torch.float16 if precision == "fp16" else torch.float32
    model = model.to(device="cuda", dtype=dtype)
    sample_np = np.load(COMP_DIR / f"{model_name}_input.npy")
    static_in = torch.from_numpy(sample_np).to(device="cuda")
    if static_in.is_floating_point():
        static_in = static_in.to(dtype=dtype)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), torch.inference_mode():
        for _ in range(3):
            static_out = model(static_in)
    torch.cuda.current_stream().wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), torch.inference_mode():
        static_out = model(static_in)

    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()
    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)
    host_samples: list[float] = []
    dev_samples: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        ev_start.record()
        graph.replay()
        ev_end.record()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        host_samples.append((t1 - t0) * 1000.0)
        dev_samples.append(float(ev_start.elapsed_time(ev_end)))
    out_np = static_out.detach().float().cpu().numpy()
    result = summarize_times(host_samples, dev_samples)
    result.update({"tier": "static_graph", "precision": precision, **inference_quality(out_np, ref_out, precision)})
    return result


def bench_pytorch_cuda_compile(model_name: str, precision: str, warmup: int, iters: int, ref_out: np.ndarray) -> dict:
    import torch
    from safetensors.torch import load_file
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    import bench_real_models as real_models

    torch.backends.cuda.matmul.allow_tf32 = (precision == "tf32")
    torch.backends.cudnn.allow_tf32 = (precision == "tf32")
    if model_name == "bge_small_en_v1_5":
        model = real_models.BgeSmallEncoder().eval()
    elif model_name == "llama_85m_prefill":
        model = real_models.LlamaPrefillModel().eval()
    else:
        model = real_models.ResNet18().eval()
    state = load_file(str(COMP_DIR / f"{model_name}.safetensors"))
    model.load_state_dict(state, strict=True)
    dtype = torch.float16 if precision == "fp16" else torch.float32
    model = model.to(device="cuda", dtype=dtype)
    sample_np = np.load(COMP_DIR / f"{model_name}_input.npy")
    sample = torch.from_numpy(sample_np).to(device="cuda")
    if sample.is_floating_point():
        sample = sample.to(dtype=dtype)
    compiled = torch.compile(model, mode="reduce-overhead")
    with torch.inference_mode():
        for _ in range(warmup):
            out = compiled(sample)
        torch.cuda.synchronize()
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        host_samples: list[float] = []
        dev_samples: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            ev_start.record()
            out = compiled(sample)
            ev_end.record()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            host_samples.append((t1 - t0) * 1000.0)
            dev_samples.append(float(ev_start.elapsed_time(ev_end)))
        out_np = out.detach().float().cpu().numpy()
    result = summarize_times(host_samples, dev_samples)
    result.update({"tier": "compiled", "precision": precision, **inference_quality(out_np, ref_out, precision)})
    return result


def bench_ort(model_name: str, provider_kind: str, precision: str, warmup: int, iters: int, ref_out: np.ndarray) -> dict:
    import onnxruntime as ort

    model_precision = "f32" if precision == "tf32" else precision
    onnx_path = COMP_DIR / f"{model_name}_{model_precision}.onnx"
    if not onnx_path.exists():
        return {"error": f"missing {onnx_path.name}"}
    sample_np = np.load(COMP_DIR / f"{model_name}_input.npy")
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if provider_kind == "cuda_graph":
        if os.name == "nt" and _cuda_candidates and hasattr(ort, "preload_dlls"):
            ort.preload_dlls(directory=str(_cuda_candidates[0]))
        providers = [("CUDAExecutionProvider", {
            "enable_cuda_graph": True,
            "cudnn_conv_algo_search": "EXHAUSTIVE",
            "use_tf32": int(precision == "tf32"),
        }), "CPUExecutionProvider"]
    elif provider_kind == "coreml":
        providers = [("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}), "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
    active_providers = sess.get_providers()
    required = {"cuda_graph": "CUDAExecutionProvider", "coreml": "CoreMLExecutionProvider", "cpu": "CPUExecutionProvider"}[provider_kind]
    if required not in active_providers:
        return {"error": f"missing {required}", "active_providers": active_providers}
    if provider_kind == "cuda_graph":
        options = sess.get_provider_options()[required]
        for key, expected in (("use_tf32", precision == "tf32"), ("enable_cuda_graph", True)):
            if str(options.get(key)).lower() not in {str(int(expected)), str(expected).lower()}:
                return {"error": f"could not verify {required} {key}={expected}", "active_providers": active_providers}
    out_meta = sess.get_outputs()[0]
    out_name = out_meta.name

    host_samples: list[float] = []
    if provider_kind == "cuda_graph":
        in_ort = ort.OrtValue.ortvalue_from_numpy(sample_np, "cuda", 0)
        out_ort = ort.OrtValue.ortvalue_from_shape_and_type(list(ref_out.shape), np.float32, "cuda", 0)
        binding = sess.io_binding()
        binding.bind_ortvalue_input("input", in_ort)
        binding.bind_ortvalue_output(out_name, out_ort)
        for _ in range(warmup):
            sess.run_with_iobinding(binding)
            binding.synchronize_outputs()
        for _ in range(iters):
            t0 = time.perf_counter()
            sess.run_with_iobinding(binding)
            binding.synchronize_outputs()
            t1 = time.perf_counter()
            host_samples.append((t1 - t0) * 1000.0)
        out_np = out_ort.numpy()
    else:
        for _ in range(warmup):
            out_np = sess.run([out_name], {"input": sample_np})[0]
        for _ in range(iters):
            t0 = time.perf_counter()
            out_np = sess.run([out_name], {"input": sample_np})[0]
            t1 = time.perf_counter()
            host_samples.append((t1 - t0) * 1000.0)

    provider_node_counts: dict[str, int] = {}
    if provider_kind == "coreml":
        # Avoid instrumenting the measured session. CoreML may leave every op on CPU.
        with tempfile.TemporaryDirectory(prefix="marrow_ort_profile_") as directory:
            opts.enable_profiling = True
            opts.profile_file_prefix = str(Path(directory) / "coreml")
            probe = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
            probe.run([out_name], {"input": sample_np})
            events = json.loads(Path(probe.end_profiling()).read_text(encoding="utf-8"))
            for event in events:
                provider = event.get("args", {}).get("provider")
                if provider:
                    provider_node_counts[provider] = provider_node_counts.get(provider, 0) + 1
            if not provider_node_counts.get(required):
                return {"error": "no CoreML nodes", "provider_node_counts": provider_node_counts}

    tier = "static_graph" if provider_kind == "cuda_graph" else "compiled"
    result = summarize_times(host_samples, None)
    result.update({
        "tier": tier,
        "precision": precision,
        "active_providers": active_providers,
        **inference_quality(out_np, ref_out, precision),
    })
    if provider_node_counts:
        result["provider_node_counts"] = provider_node_counts
    return result


def mlx_load_and_build(model_name: str, precision: str):
    import mlx.core as mx
    import mlx.nn as mlx_nn

    raw_weights = mx.load(str(COMP_DIR / f"{model_name}.safetensors"))
    target_dt = mx.float16 if precision == "fp16" else mx.float32
    weights = {}
    for key, array in raw_weights.items():
        if array.dtype == mx.float32 or array.dtype == mx.float16 or array.dtype == mx.bfloat16:
            weights[key] = array.astype(target_dt)
        else:
            weights[key] = array
    sample_np = np.load(COMP_DIR / f"{model_name}_input.npy")
    sample = mx.array(sample_np)
    if sample_np.dtype == np.float32:
        sample = sample.astype(target_dt)

    if model_name == "bge_small_en_v1_5":
        seq_len = int(sample_np.shape[1])
        pos_ids = mx.arange(seq_len)[None, :]
        type_ids = mx.zeros((1, seq_len), dtype=mx.int32)
        scale = 1.0 / math.sqrt(32.0)

        def forward_fn(input_ids):
            hidden = weights["word_embeddings.weight"][input_ids] + weights["position_embeddings.weight"][pos_ids] + weights["token_type_embeddings.weight"][type_ids]
            hidden = mx.fast.layer_norm(hidden, weights["embed_norm.weight"], weights["embed_norm.bias"], 1e-12)
            for index in range(12):
                pfx = f"layers.{index}"
                queries = (hidden @ weights[f"{pfx}.attention.query.weight"].T + weights[f"{pfx}.attention.query.bias"]).reshape(1, seq_len, 12, 32).transpose(0, 2, 1, 3)
                keys = (hidden @ weights[f"{pfx}.attention.key.weight"].T + weights[f"{pfx}.attention.key.bias"]).reshape(1, seq_len, 12, 32).transpose(0, 2, 1, 3)
                values = (hidden @ weights[f"{pfx}.attention.value.weight"].T + weights[f"{pfx}.attention.value.bias"]).reshape(1, seq_len, 12, 32).transpose(0, 2, 1, 3)
                attn = mx.fast.scaled_dot_product_attention(queries, keys, values, scale=scale)
                merged = attn.transpose(0, 2, 1, 3).reshape(1, seq_len, 384)
                attn_out = mx.fast.layer_norm(hidden + merged @ weights[f"{pfx}.attention.dense.weight"].T + weights[f"{pfx}.attention.dense.bias"], weights[f"{pfx}.attention.layer_norm.weight"], weights[f"{pfx}.attention.layer_norm.bias"], 1e-12)
                ffn_mid = mlx_nn.gelu(attn_out @ weights[f"{pfx}.ffn_in.weight"].T + weights[f"{pfx}.ffn_in.bias"])
                ffn_out = ffn_mid @ weights[f"{pfx}.ffn_out.weight"].T + weights[f"{pfx}.ffn_out.bias"]
                hidden = mx.fast.layer_norm(attn_out + ffn_out, weights[f"{pfx}.output_norm.weight"], weights[f"{pfx}.output_norm.bias"], 1e-12)
            cls_vec = hidden[:, 0, :]
            norm = mx.sqrt(mx.sum(cls_vec * cls_vec, axis=-1, keepdims=True) + 1e-12)
            return (cls_vec / norm).astype(mx.float32)

        return mx, forward_fn, sample

    if model_name == "llama_85m_prefill":
        seq_len = int(sample_np.shape[1])
        cos = weights["rope_cos"]
        sin = weights["rope_sin"]
        scale = 1.0 / math.sqrt(64.0)

        def forward_fn(input_ids):
            hidden = weights["tok_emb.weight"][input_ids]
            for index in range(12):
                pfx = f"layers.{index}"
                norm1 = mx.fast.rms_norm(hidden, weights[f"{pfx}.norm1.weight"], 1e-5)
                queries = (norm1 @ weights[f"{pfx}.q_proj.weight"].T).reshape(1, seq_len, 12, 64).transpose(0, 2, 1, 3)
                keys = (norm1 @ weights[f"{pfx}.k_proj.weight"].T).reshape(1, seq_len, 4, 64).transpose(0, 2, 1, 3)
                values = (norm1 @ weights[f"{pfx}.v_proj.weight"].T).reshape(1, seq_len, 4, 64).transpose(0, 2, 1, 3)
                q_first, q_second = queries[..., :32], queries[..., 32:]
                k_first, k_second = keys[..., :32], keys[..., 32:]
                queries = mx.concatenate([q_first * cos - q_second * sin, q_first * sin + q_second * cos], axis=-1)
                keys = mx.concatenate([k_first * cos - k_second * sin, k_first * sin + k_second * cos], axis=-1)
                attn = mx.fast.scaled_dot_product_attention(queries, keys, values, scale=scale, mask="causal")
                merged = attn.transpose(0, 2, 1, 3).reshape(1, seq_len, 768)
                hidden = hidden + merged @ weights[f"{pfx}.o_proj.weight"].T
                norm2 = mx.fast.rms_norm(hidden, weights[f"{pfx}.norm2.weight"], 1e-5)
                gate = norm2 @ weights[f"{pfx}.gate_proj.weight"].T
                up_val = norm2 @ weights[f"{pfx}.up_proj.weight"].T
                swiglu = mlx_nn.silu(gate) * up_val
                hidden = hidden + swiglu @ weights[f"{pfx}.down_proj.weight"].T
            hidden = mx.fast.rms_norm(hidden, weights["norm.weight"], 1e-5)
            return (hidden @ weights["lm_head.weight"].T).astype(mx.float32)

        return mx, forward_fn, sample

    # resnet18_224 (NHWC layout for MLX)
    conv_w = {}
    bn_ss = {}
    for key, array in weights.items():
        if key.endswith(".weight") and array.ndim == 4:
            conv_w[key] = array.transpose(0, 2, 3, 1)
    for pfx in ("bn1", "layer1.0.bn1", "layer1.0.bn2", "layer1.1.bn1", "layer1.1.bn2",
                "layer2.0.bn1", "layer2.0.bn2", "layer2.0.downsample.1", "layer2.1.bn1", "layer2.1.bn2",
                "layer3.0.bn1", "layer3.0.bn2", "layer3.0.downsample.1", "layer3.1.bn1", "layer3.1.bn2",
                "layer4.0.bn1", "layer4.0.bn2", "layer4.0.downsample.1", "layer4.1.bn1", "layer4.1.bn2"):
        gamma = weights[f"{pfx}.weight"]
        beta = weights[f"{pfx}.bias"]
        r_mean = weights[f"{pfx}.running_mean"]
        r_var = weights[f"{pfx}.running_var"]
        inv_std = mx.rsqrt(r_var + 1e-5)
        bn_ss[pfx] = ((gamma * inv_std).reshape(1, 1, 1, -1), (beta - r_mean * gamma * inv_std).reshape(1, 1, 1, -1))
    sample = sample.transpose(0, 2, 3, 1)

    def apply_bn(tensor, pfx):
        scale, shift = bn_ss[pfx]
        return tensor * scale + shift

    stages = [
        ("layer1.0", 1, False), ("layer1.1", 1, False),
        ("layer2.0", 2, True), ("layer2.1", 1, False),
        ("layer3.0", 2, True), ("layer3.1", 1, False),
        ("layer4.0", 2, True), ("layer4.1", 1, False),
    ]
    pool_fn = mlx_nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    def forward_fn(img_nhwc):
        current = mlx_nn.relu(apply_bn(mx.conv2d(img_nhwc, conv_w["conv1.weight"], stride=2, padding=3), "bn1"))
        current = pool_fn(current)
        for pfx, stride, has_down in stages:
            identity = apply_bn(mx.conv2d(current, conv_w[f"{pfx}.downsample.0.weight"], stride=stride, padding=0), f"{pfx}.downsample.1") if has_down else current
            hidden = mlx_nn.relu(apply_bn(mx.conv2d(current, conv_w[f"{pfx}.conv1.weight"], stride=stride, padding=1), f"{pfx}.bn1"))
            out = apply_bn(mx.conv2d(hidden, conv_w[f"{pfx}.conv2.weight"], stride=1, padding=1), f"{pfx}.bn2")
            current = mlx_nn.relu(out + identity)
        gap = mx.mean(current, axis=(1, 2))
        return (gap @ weights["fc.weight"].T + weights["fc.bias"]).astype(mx.float32)

    return mx, forward_fn, sample


def bench_mlx_inf(model_name: str, precision: str, compiled: bool, warmup: int, iters: int, ref_out: np.ndarray) -> dict:
    mx, forward_fn, sample = mlx_load_and_build(model_name, precision)
    runner = mx.compile(forward_fn) if compiled else forward_fn
    for _ in range(warmup):
        out = runner(sample)
        mx.eval(out)
    host_samples: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = runner(sample)
        mx.eval(out)
        t1 = time.perf_counter()
        host_samples.append((t1 - t0) * 1000.0)
    out_np = np.array(out, copy=False)
    result = summarize_times(host_samples, None)
    result.update({
        "tier": "compiled" if compiled else "eager",
        "precision": precision,
        **inference_quality(out_np, ref_out, precision),
    })
    return result


def bench_candle_inf(model_name: str, device: str, precision: str, warmup: int, iters: int) -> dict:
    candle_bin = REPO_ROOT / "tools" / "candle_bench" / "target" / "release" / "candle_bench"
    if not candle_bin.exists():
        return {"error": f"missing {candle_bin}"}
    dtype_arg = "f16" if precision == "fp16" else "f32"
    cmd = [
        str(candle_bin),
        model_name,
        str(COMP_DIR / f"{model_name}.safetensors"),
        str(COMP_DIR / f"{model_name}_input.npy"),
        str(COMP_DIR / f"{model_name}_ref_out.npy"),
        dtype_arg,
        device,
        str(warmup),
        str(iters),
    ]
    with tempfile.TemporaryDirectory(prefix="marrow_candle_") as directory:
        output_path = Path(directory) / "out.npy"
        proc = subprocess.run([*cmd, str(output_path)], capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            return {"error": proc.stderr.strip()[-400:]}
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
        out_np = np.load(output_path)
        ref_out = np.load(COMP_DIR / f"{model_name}_ref_out.npy")
    return {
        "tier": "native_binary",
        "precision": precision,
        "host_med_ms": round(float(parsed["host_med_ms"]), 4),
        "host_min_ms": round(float(parsed["host_min_ms"]), 4),
        "host_p95_ms": round(float(parsed["host_p95_ms"]), 4),
        "host_cv_pct": float(parsed["host_cv_pct"]),
        **inference_quality(out_np, ref_out, precision),
    }


def bench_marrow_inf(runner_exe: Path, model_name: str, mode_id: int, precision: str,
                     warmup: int, iters: int, *, cuda_cubin: Path | None = None) -> dict:
    is_win = os.name == "nt"
    pt2_path = COMP_DIR / f"{model_name}.pt2"
    in_path = COMP_DIR / f"{model_name}_input.npy"
    ref_path = COMP_DIR / f"{model_name}_ref_out.npy"
    with tempfile.TemporaryDirectory(prefix="marrow_p12_") as tmp_dir:
        out_npy = Path(tmp_dir) / "out.npy"
        if is_win:
            cmd = [str(runner_exe), str(pt2_path), str(in_path), str(out_npy), str(cuda_cubin or REPO_ROOT / "build" / "marrow_cuda_graph_ops.cubin"), str(mode_id), str(warmup), str(iters)]
        else:
            cmd = [str(runner_exe), str(pt2_path), str(in_path), str(out_npy), str(mode_id), str(warmup), str(iters)]
        env = blood_env()
        env["MARROW_CUDA_REPORT_PATH" if is_win else "MARROW_METAL_REPORT_PATH"] = "1"
        if os.environ.get("MARROW_BENCH_TRACE"):
            env["MARROW_CUDA_TIMING_TRACE" if is_win else "MARROW_METAL_TIMING_TRACE"] = "1"
        started = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            return {"error": proc.stderr.strip()[-400:]}
        process_ms = (time.perf_counter() - started) * 1000
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
        out_arr = np.load(out_npy)
        ref_arr = np.load(ref_path)
    details = {}
    if os.environ.get("MARROW_BENCH_TRACE"):
        pairs = re.findall(r"marrow_timing_ms=([0-9.]+),([0-9.]+)", proc.stderr)
        if pairs:
            if len(pairs) != iters:
                raise ValueError("incomplete timing trace")
            host, device = np.asarray(pairs, dtype=np.float64).T
            details["timing_trace"] = timing_trace(host, device if is_win else None)
    # The Blood graph ABI serializes a single contiguous vector.
    if out_arr.shape == (ref_arr.size,):
        out_arr = out_arr.reshape(ref_arr.shape)
    return {
        "tier": "static_graph",
        "precision": precision,
        "host_med_ms": round(float(parsed["host_med_ms"]), 4),
        "host_p95_ms": round(float(parsed["host_p95_ms"]), 4),
        "host_cv_pct": float(parsed["host_cv_pct"]),
        # MPSGraph may split a submission across command buffers. Its fallback
        # elapsed time includes host work, so it is not a device event duration.
        **({"dev_med_ms": round(float(parsed["dev_med_ms"]), 4),
            "dev_min_ms": round(float(parsed["dev_min_ms"]), 4)} if os.name == "nt" else {}),
        "process_ms_including_all_iterations": process_ms,
        **details,
        "used_static_graph": bool(parsed["used_cuda_graph"]),
        **({"mpp_encoder": "marrow_metal_encoder=mpp" in proc.stderr,
            "mpp_prefill": "marrow_metal_prefill=mpp" in proc.stderr} if not is_win else {
            "half_columns": "marrow_cuda_conv=half_columns" in proc.stderr,
            "float_columns": "marrow_cuda_conv=float_columns" in proc.stderr,
            "conv_relu": "marrow_cuda_conv=relu" in proc.stderr,
            "conv_residual_relu": "marrow_cuda_conv=relu residual=1" in proc.stderr,
            "short_sdpa": "marrow_cuda_sdpa=mma" in proc.stderr,
            "grouped_sdpa": any(int(n) > 1 for n in re.findall(r"marrow_cuda_sdpa=mma group=(\d+)", proc.stderr)),
            "packed_sdpa": "marrow_cuda_sdpa=mma group=1 packed=1" in proc.stderr,
            "strided_sdpa": "marrow_cuda_sdpa=strided packed=1" in proc.stderr,
            "rotary_heads": "marrow_cuda_rotary=fused strided=1" in proc.stderr,
            "total_weight_half_bytes": max(map(int, re.findall(r"marrow_cuda_weight_half_bytes=(\d+)", proc.stderr)), default=0),
            "shared_weight_bytes": max(map(int, re.findall(r"marrow_cuda_shared_weight_bytes=(\d+)", proc.stderr)), default=0),
            "warp_value": "marrow_cuda_value=warp" in proc.stderr,
            "packed_weight_bytes": max(map(int, re.findall(r"marrow_cuda_packed_bytes=(\d+)", proc.stderr)), default=0),
            "projection_choices": re.findall(r"marrow_cuda_projection=([0-9,]+ choice=\d+)", proc.stderr),
            "rotary": "marrow_cuda_rotary=fused" in proc.stderr,
            "packed_rotary": "marrow_cuda_rotary=fused packed=1" in proc.stderr,
            "packed_gate": "marrow_cuda_cast=swiglu packed=1" in proc.stderr,
            "fused_float_norm": "marrow_cuda_norm=fused" in proc.stderr,
            "norm_cast": "marrow_cuda_cast=norm" in proc.stderr,
            "gelu_cast": "marrow_cuda_cast=gelu" in proc.stderr,
            "swiglu_cast": "marrow_cuda_cast=swiglu" in proc.stderr,
        }),
        "arena_mb": round(float(parsed["arena_bytes"]) / (1024 * 1024), 2),
        **inference_quality(out_arr, ref_arr, precision),
    }


def run_track1(warmup: int, iters: int, cuda_repeat: bool = False) -> dict:
    is_win = os.name == "nt"
    runner_exe = build_marrow_inf_dual_runner()
    models = ["bge_small_en_v1_5", "llama_85m_prefill", "resnet18_224"]
    results: dict[str, dict] = {}
    for model_name in models:
        print(f"\n=== Track 1: {model_name} (warmup={warmup}, iters={iters}) ===")
        ref_out = np.load(COMP_DIR / f"{model_name}_ref_out.npy")
        entry: dict = {}
        jobs = []
        modes = ("f32", "tf32", "fp16") if is_win else ("f32", "fp16")
        backend = "cuda" if is_win else "metal"
        device = "cuda" if is_win else "mps"
        for mode, precision in enumerate(modes):
            shared = (warmup, iters, ref_out)
            jobs.extend([
                (f"marrow_{backend}_graph_{precision}", bench_marrow_inf, (runner_exe, model_name, mode, precision, warmup, iters)),
                (f"pytorch_{device}_eager_{precision}", bench_pytorch_inf, (model_name, device, precision, *shared)),
            ])
            if is_win:
                jobs.extend([
                    (f"pytorch_cuda_graph_{precision}", bench_pytorch_cuda_graph, (model_name, precision, *shared)),
                    (f"pytorch_cuda_compile_{precision}", bench_pytorch_cuda_compile, (model_name, precision, *shared)),
                    (f"ort_cuda_graph_{precision}", bench_ort, (model_name, "cuda_graph", precision, *shared)),
                ])
            else:
                jobs.extend([
                    (f"mlx_eager_{precision}", bench_mlx_inf, (model_name, precision, False, *shared)),
                    (f"mlx_compile_{precision}", bench_mlx_inf, (model_name, precision, True, *shared)),
                    (f"ort_coreml_{precision}", bench_ort, (model_name, "coreml", precision, *shared)),
                    (f"candle_metal_{precision}", bench_candle_inf, (model_name, "metal", precision, warmup, iters)),
                ])
        cpu_args = (model_name, "cpu", "f32", warmup, iters, ref_out)
        jobs.extend([("pytorch_cpu_f32", bench_pytorch_inf, cpu_args), ("ort_cpu_f32", bench_ort, cpu_args)])
        if not is_win:
            jobs.append(("candle_cpu_f32", bench_candle_inf, cpu_args[:-1]))
        if cuda_repeat:
            jobs = [job for job in jobs if job[0].startswith((
                "marrow_cuda_graph_", "pytorch_cuda_graph_", "pytorch_cuda_compile_",
            ))]
        for label, benchmark, args in jobs:
            try:
                result = run_with_cv_guard(lambda: benchmark(*args))
            except Exception as exc:
                result = {"error": str(exc)[:240]}
            entry[label] = {**result, "warmup": warmup, "iters": iters}
            print(f"  {label:24s}: {json.dumps(result)}", flush=True)
            cooldown(0.5 if is_win else 1.5)
        results[model_name] = entry
    return results


# ---------------------------------------------------------------------------
# Track 2: Fair Native GPU Training
# ---------------------------------------------------------------------------

def make_fair_torch_llama(config: dict, data_dir: Path, device: str):
    import torch
    import torch.nn.functional as F

    class FairRefLlama(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            model_dim = config["dim"]
            q_dim = config["heads"] * config["head_dim"]
            kv_dim = config["kv_heads"] * config["head_dim"]
            hidden_dim = config["hidden_dim"]
            self.tok_emb = torch.nn.Parameter(torch.from_numpy(np.fromfile(data_dir / "tok_emb.bin", dtype=np.float32).reshape(config["vocab"], model_dim).copy()))
            self.layers = torch.nn.ModuleList()
            for li in range(config["n_layers"]):
                layer = torch.nn.ParameterDict({
                    "rms_att": torch.nn.Parameter(torch.from_numpy(np.fromfile(data_dir / f"l{li}_rms_att.bin", dtype=np.float32).copy())),
                    "wq": torch.nn.Parameter(torch.from_numpy(np.fromfile(data_dir / f"l{li}_wq.bin", dtype=np.float32).reshape(q_dim, model_dim).copy())),
                    "wk": torch.nn.Parameter(torch.from_numpy(np.fromfile(data_dir / f"l{li}_wk.bin", dtype=np.float32).reshape(kv_dim, model_dim).copy())),
                    "wv": torch.nn.Parameter(torch.from_numpy(np.fromfile(data_dir / f"l{li}_wv.bin", dtype=np.float32).reshape(kv_dim, model_dim).copy())),
                    "wo": torch.nn.Parameter(torch.from_numpy(np.fromfile(data_dir / f"l{li}_wo.bin", dtype=np.float32).reshape(model_dim, q_dim).copy())),
                    "rms_ffn": torch.nn.Parameter(torch.from_numpy(np.fromfile(data_dir / f"l{li}_rms_ffn.bin", dtype=np.float32).copy())),
                    "w_gate": torch.nn.Parameter(torch.from_numpy(np.fromfile(data_dir / f"l{li}_w_gate.bin", dtype=np.float32).reshape(hidden_dim, model_dim).copy())),
                    "w_up": torch.nn.Parameter(torch.from_numpy(np.fromfile(data_dir / f"l{li}_w_up.bin", dtype=np.float32).reshape(hidden_dim, model_dim).copy())),
                    "w_down": torch.nn.Parameter(torch.from_numpy(np.fromfile(data_dir / f"l{li}_w_down.bin", dtype=np.float32).reshape(model_dim, hidden_dim).copy())),
                })
                self.layers.append(layer)
            self.rms_final = torch.nn.Parameter(torch.from_numpy(np.fromfile(data_dir / "rms_final.bin", dtype=np.float32).copy()))
            self.lm_head = torch.nn.Parameter(torch.from_numpy(np.fromfile(data_dir / "lm_head.bin", dtype=np.float32).reshape(config["vocab"], model_dim).copy()))
            # Pre-allocate RoPE cos/sin once outside the timed step
            seq_len = config["seq_len"]
            head_dim = config["head_dim"]
            half = head_dim // 2
            pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
            dim_idx = torch.arange(half, dtype=torch.float32).unsqueeze(0)
            freqs = pos * (config["rope_theta"] ** (-2.0 * dim_idx / float(head_dim)))
            self.register_buffer("rope_cos", torch.cos(freqs).unsqueeze(0).unsqueeze(0))
            self.register_buffer("rope_sin", torch.sin(freqs).unsqueeze(0).unsqueeze(0))

        def _rmsnorm(self, tensor: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            variance = tensor.pow(2).mean(dim=-1, keepdim=True)
            return tensor * torch.rsqrt(variance + config["eps"]) * weight

        def _rope(self, tensor: torch.Tensor) -> torch.Tensor:
            half = config["head_dim"] // 2
            first, second = tensor[..., :half], tensor[..., half:]
            return torch.cat([first * self.rope_cos - second * self.rope_sin, first * self.rope_sin + second * self.rope_cos], dim=-1)

        def forward(self, tokens: torch.Tensor) -> torch.Tensor:
            batch, seq_len = tokens.shape
            heads = config["heads"]
            kv_heads = config["kv_heads"]
            head_dim = config["head_dim"]
            group = heads // kv_heads
            hidden = F.embedding(tokens, self.tok_emb)
            for layer in self.layers:
                normed = self._rmsnorm(hidden, layer["rms_att"])
                queries = F.linear(normed, layer["wq"]).view(batch, seq_len, heads, head_dim).transpose(1, 2)
                keys = F.linear(normed, layer["wk"]).view(batch, seq_len, kv_heads, head_dim).transpose(1, 2)
                values = F.linear(normed, layer["wv"]).view(batch, seq_len, kv_heads, head_dim).transpose(1, 2)
                queries = self._rope(queries)
                keys = self._rope(keys)
                if group > 1:
                    keys = keys.repeat_interleave(group, dim=1)
                    values = values.repeat_interleave(group, dim=1)
                attn = F.scaled_dot_product_attention(queries, keys, values, is_causal=True)
                merged = attn.transpose(1, 2).contiguous().view(batch, seq_len, heads * head_dim)
                mid = hidden + F.linear(merged, layer["wo"])
                mid_norm = self._rmsnorm(mid, layer["rms_ffn"])
                swiglu = F.silu(F.linear(mid_norm, layer["w_gate"])) * F.linear(mid_norm, layer["w_up"])
                hidden = mid + F.linear(swiglu, layer["w_down"])
            return F.linear(self._rmsnorm(hidden, self.rms_final), self.lm_head)

    model = FairRefLlama().to(device)
    tokens = torch.from_numpy(np.fromfile(data_dir / "tokens.bin", dtype=np.uint32).astype(np.int64).reshape(config["batch"], config["seq_len"])).to(device)
    targets = torch.from_numpy(np.fromfile(data_dir / "targets.bin", dtype=np.uint32).astype(np.int64).reshape(config["batch"], config["seq_len"])).to(device)
    return model, tokens, targets


def make_fair_torch_resnet(config: dict, data_dir: Path, device: str):
    import torch
    import torch.nn.functional as F

    class FairMiniResNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            c_in, c_hid, n_cls = config["c_in"], config["c_hid"], config["num_classes"]
            eps, mom = config["eps"], config["momentum"]
            self.stem_c = torch.nn.Conv2d(c_in, c_hid, 3, stride=1, padding=1, bias=False)
            self.stem_bn = torch.nn.BatchNorm2d(c_hid, eps=eps, momentum=mom)
            self.b1_c1 = torch.nn.Conv2d(c_hid, c_hid, 3, stride=1, padding=1, bias=False)
            self.b1_bn1 = torch.nn.BatchNorm2d(c_hid, eps=eps, momentum=mom)
            self.b1_c2 = torch.nn.Conv2d(c_hid, c_hid, 3, stride=1, padding=1, bias=False)
            self.b1_bn2 = torch.nn.BatchNorm2d(c_hid, eps=eps, momentum=mom)
            self.b2_c1 = torch.nn.Conv2d(c_hid, c_hid, 3, stride=1, padding=1, bias=False)
            self.b2_bn1 = torch.nn.BatchNorm2d(c_hid, eps=eps, momentum=mom)
            self.b2_c2 = torch.nn.Conv2d(c_hid, c_hid, 3, stride=1, padding=1, bias=False)
            self.b2_bn2 = torch.nn.BatchNorm2d(c_hid, eps=eps, momentum=mom)
            self.fc = torch.nn.Linear(c_hid, n_cls, bias=True)
            mapping = [
                ("stem_w", self.stem_c.weight), ("stem_bn_w", self.stem_bn.weight), ("stem_bn_b", self.stem_bn.bias),
                ("b1_c1_w", self.b1_c1.weight), ("b1_bn1_w", self.b1_bn1.weight), ("b1_bn1_b", self.b1_bn1.bias),
                ("b1_c2_w", self.b1_c2.weight), ("b1_bn2_w", self.b1_bn2.weight), ("b1_bn2_b", self.b1_bn2.bias),
                ("b2_c1_w", self.b2_c1.weight), ("b2_bn1_w", self.b2_bn1.weight), ("b2_bn1_b", self.b2_bn1.bias),
                ("b2_c2_w", self.b2_c2.weight), ("b2_bn2_w", self.b2_bn2.weight), ("b2_bn2_b", self.b2_bn2.bias),
                ("fc_w", self.fc.weight), ("fc_b", self.fc.bias),
            ]
            with torch.no_grad():
                for fname, param in mapping:
                    array = np.fromfile(data_dir / f"{fname}.bin", dtype=np.float32).reshape(param.shape).copy()
                    param.copy_(torch.from_numpy(array))

        def forward(self, img: torch.Tensor) -> torch.Tensor:
            stem = F.relu(self.stem_bn(self.stem_c(img)))
            r1 = F.relu(self.b1_bn1(self.b1_c1(stem)))
            b1 = F.relu(self.b1_bn2(self.b1_c2(r1)) + stem)
            r2 = F.relu(self.b2_bn1(self.b2_c1(b1)))
            b2 = F.relu(self.b2_bn2(self.b2_c2(r2)) + b1)
            return self.fc(b2.mean(dim=(2, 3)))

    model = FairMiniResNet().to(device)
    img = torch.from_numpy(np.fromfile(data_dir / "x.bin", dtype=np.float32).reshape(config["batch"], config["c_in"], config["h"], config["w"]).copy()).to(device)
    targets = torch.from_numpy(np.fromfile(data_dir / "targets.bin", dtype=np.uint32).astype(np.int64).copy()).to(device)
    return model, img, targets


def bench_torch_train(model_name: str, config: dict, data_dir: Path, device: str, precision: str, warmup: int, iters: int) -> dict:
    import torch
    import torch.nn.functional as F

    torch.backends.cuda.matmul.allow_tf32 = (precision == "tf32")
    torch.backends.cudnn.allow_tf32 = (precision == "tf32")
    if model_name == "llama_4l":
        model, inp, targets = make_fair_torch_llama(config, data_dir, device)
    else:
        model, inp, targets = make_fair_torch_resnet(config, data_dir, device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    use_amp = precision in ("fp16", "amp_fp16")
    scaler = None
    if precision == "amp_fp16":
        scaler = torch.amp.GradScaler(device, init_scale=128.0, growth_interval=warmup + iters + 1)
        if not scaler.is_enabled():
            return {"error": "AMP scaling unavailable"}
    use_events = (device == "cuda")

    def compute_loss() -> torch.Tensor:
        if use_amp:
            with torch.amp.autocast(device_type=device, dtype=torch.float16):
                logits = model(inp)
                if model_name == "llama_4l":
                    return F.cross_entropy(logits.view(-1, config["vocab"]), targets.view(-1))
                return F.cross_entropy(logits, targets)
        logits = model(inp)
        if model_name == "llama_4l":
            return F.cross_entropy(logits.view(-1, config["vocab"]), targets.view(-1))
        return F.cross_entropy(logits, targets)

    loss0 = float(compute_loss().item())
    for _ in range(warmup):
        optimizer.zero_grad(set_to_none=True)
        loss = compute_loss()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
    sync_torch_device(torch, device)

    ev_start = torch.cuda.Event(enable_timing=True) if use_events else None
    ev_end = torch.cuda.Event(enable_timing=True) if use_events else None
    host_samples: list[float] = []
    dev_samples: list[float] = []
    losses = []
    for _ in range(iters):
        t0 = time.perf_counter()
        if use_events:
            ev_start.record()
        optimizer.zero_grad(set_to_none=True)
        loss = compute_loss()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        if use_events:
            ev_end.record()
        sync_torch_device(torch, device)
        loss_value = float(loss.item())
        t1 = time.perf_counter()
        losses.append(loss_value)
        host_samples.append((t1 - t0) * 1000.0)
        if use_events:
            dev_samples.append(float(ev_start.elapsed_time(ev_end)))
    result = summarize_times(host_samples, dev_samples if use_events else None)
    update_counts = {int(state["step"].item()) for state in optimizer.state.values()}
    if len(update_counts) != 1 or (scaler is not None and scaler.get_scale() != 128.0):
        return {"error": "inconsistent optimizer steps or skipped AMP updates"}
    result.update({"tier": "eager", "precision": precision, "loss0": loss0,
                   "loss_samples": losses, "updates": update_counts.pop()})
    return result


def measure_mlx_training(params, loss_fn, running, precision: str, warmup: int, iters: int) -> dict:
    import mlx.core as mx
    import mlx.optimizers as mlx_opt

    initial_loss, running = loss_fn(params, running)
    loss0 = float(initial_loss.item())
    optimizer = mlx_opt.AdamW(learning_rate=1e-3, betas=[0.9, 0.999], eps=1e-8,
                              weight_decay=0.01, bias_correction=True)
    grad_fn = mx.value_and_grad(loss_fn, argnums=0)

    @mx.compile
    def train_step(cur_params, opt_state, buffers):
        optimizer.state = opt_state
        (loss_val, next_buffers), grads = grad_fn(cur_params, buffers)
        next_params = optimizer.apply_gradients(grads, cur_params)
        return loss_val, next_params, optimizer.state, next_buffers

    optimizer.init(params)
    opt_state = optimizer.state
    mx.eval(params, opt_state, running)
    host_samples = []
    losses = []
    for step in range(warmup + iters):
        start = time.perf_counter()
        loss, params, opt_state, running = train_step(params, opt_state, running)
        mx.eval(loss, params, opt_state, running)
        loss_value = float(loss.item())
        elapsed = (time.perf_counter() - start) * 1000.0
        if step >= warmup:
            host_samples.append(elapsed)
            losses.append(loss_value)
    result = summarize_times(host_samples)
    result.update({"tier": "compiled", "precision": precision, "loss0": loss0,
                   "loss_samples": losses, "updates": int(opt_state["step"].item())})
    return result


def bench_mlx_train_llama(config: dict, data_dir: Path, precision: str, warmup: int, iters: int) -> dict:
    import mlx.core as mx
    import mlx.nn as mlx_nn

    target_dt = mx.float16 if precision == "fp16" else mx.float32
    model_dim = config["dim"]
    q_dim = config["heads"] * config["head_dim"]
    kv_dim = config["kv_heads"] * config["head_dim"]
    hidden_dim = config["hidden_dim"]
    params = {"tok_emb": mx.array(np.fromfile(data_dir / "tok_emb.bin", dtype=np.float32).reshape(config["vocab"], model_dim))}
    for li in range(config["n_layers"]):
        params[f"l{li}_rms_att"] = mx.array(np.fromfile(data_dir / f"l{li}_rms_att.bin", dtype=np.float32))
        params[f"l{li}_wq"] = mx.array(np.fromfile(data_dir / f"l{li}_wq.bin", dtype=np.float32).reshape(q_dim, model_dim))
        params[f"l{li}_wk"] = mx.array(np.fromfile(data_dir / f"l{li}_wk.bin", dtype=np.float32).reshape(kv_dim, model_dim))
        params[f"l{li}_wv"] = mx.array(np.fromfile(data_dir / f"l{li}_wv.bin", dtype=np.float32).reshape(kv_dim, model_dim))
        params[f"l{li}_wo"] = mx.array(np.fromfile(data_dir / f"l{li}_wo.bin", dtype=np.float32).reshape(model_dim, q_dim))
        params[f"l{li}_rms_ffn"] = mx.array(np.fromfile(data_dir / f"l{li}_rms_ffn.bin", dtype=np.float32))
        params[f"l{li}_w_gate"] = mx.array(np.fromfile(data_dir / f"l{li}_w_gate.bin", dtype=np.float32).reshape(hidden_dim, model_dim))
        params[f"l{li}_w_up"] = mx.array(np.fromfile(data_dir / f"l{li}_w_up.bin", dtype=np.float32).reshape(hidden_dim, model_dim))
        params[f"l{li}_w_down"] = mx.array(np.fromfile(data_dir / f"l{li}_w_down.bin", dtype=np.float32).reshape(model_dim, hidden_dim))
    params["rms_final"] = mx.array(np.fromfile(data_dir / "rms_final.bin", dtype=np.float32))
    params["lm_head"] = mx.array(np.fromfile(data_dir / "lm_head.bin", dtype=np.float32).reshape(config["vocab"], model_dim))

    tokens = mx.array(np.fromfile(data_dir / "tokens.bin", dtype=np.uint32).astype(np.int32).reshape(config["batch"], config["seq_len"]))
    targets = mx.array(np.fromfile(data_dir / "targets.bin", dtype=np.uint32).astype(np.int32).reshape(config["batch"], config["seq_len"]))
    seq_len = config["seq_len"]
    head_dim = config["head_dim"]
    half = head_dim // 2
    pos = np.arange(seq_len, dtype=np.float32)[:, None]
    dim_idx = np.arange(half, dtype=np.float32)[None, :]
    freqs = pos * (config["rope_theta"] ** (-2.0 * dim_idx / float(head_dim)))
    cos = mx.array(np.cos(freqs)[None, None, :, :]).astype(target_dt)
    sin = mx.array(np.sin(freqs)[None, None, :, :]).astype(target_dt)
    scale = 1.0 / math.sqrt(float(head_dim))

    def loss_fn(model_params, running):
        if precision == "fp16":
            model_params = {key: value.astype(target_dt) for key, value in model_params.items()}
        hidden = model_params["tok_emb"][tokens]
        batch = config["batch"]
        for li in range(config["n_layers"]):
            norm1 = mx.fast.rms_norm(hidden, model_params[f"l{li}_rms_att"], config["eps"])
            queries = (norm1 @ model_params[f"l{li}_wq"].T).reshape(batch, seq_len, config["heads"], head_dim).transpose(0, 2, 1, 3)
            keys = (norm1 @ model_params[f"l{li}_wk"].T).reshape(batch, seq_len, config["kv_heads"], head_dim).transpose(0, 2, 1, 3)
            values = (norm1 @ model_params[f"l{li}_wv"].T).reshape(batch, seq_len, config["kv_heads"], head_dim).transpose(0, 2, 1, 3)
            qf, qs = queries[..., :half], queries[..., half:]
            kf, ks = keys[..., :half], keys[..., half:]
            queries = mx.concatenate([qf * cos - qs * sin, qf * sin + qs * cos], axis=-1)
            keys = mx.concatenate([kf * cos - ks * sin, kf * sin + ks * cos], axis=-1)
            attn = mx.fast.scaled_dot_product_attention(queries, keys, values, scale=scale, mask="causal")
            merged = attn.transpose(0, 2, 1, 3).reshape(batch, seq_len, config["heads"] * head_dim)
            mid = hidden + merged @ model_params[f"l{li}_wo"].T
            norm2 = mx.fast.rms_norm(mid, model_params[f"l{li}_rms_ffn"], config["eps"])
            swiglu = mlx_nn.silu(norm2 @ model_params[f"l{li}_w_gate"].T) * (norm2 @ model_params[f"l{li}_w_up"].T)
            hidden = mid + swiglu @ model_params[f"l{li}_w_down"].T
        logits = mx.fast.rms_norm(hidden, model_params["rms_final"], config["eps"]) @ model_params["lm_head"].T
        loss = mx.mean(mlx_nn.losses.cross_entropy(logits.reshape(-1, config["vocab"]).astype(mx.float32), targets.reshape(-1)))
        return loss, running

    return measure_mlx_training(params, loss_fn, (), precision, warmup, iters)


def bench_mlx_train_resnet(config: dict, data_dir: Path, precision: str, warmup: int, iters: int) -> dict:
    import mlx.core as mx
    import mlx.nn as mlx_nn

    target_dt = mx.float16 if precision == "fp16" else mx.float32
    c_in, c_hid, n_cls = config["c_in"], config["c_hid"], config["num_classes"]
    eps = config["eps"]

    def load_conv_nhwc(name: str, out_c: int, in_c: int):
        weights_arr = np.fromfile(data_dir / f"{name}.bin", dtype=np.float32).reshape(out_c, in_c, 3, 3)
        return mx.array(np.transpose(weights_arr, (0, 2, 3, 1)).copy())

    params = {
        "stem_w": load_conv_nhwc("stem_w", c_hid, c_in),
        "stem_bn_w": mx.array(np.fromfile(data_dir / "stem_bn_w.bin", dtype=np.float32)),
        "stem_bn_b": mx.array(np.fromfile(data_dir / "stem_bn_b.bin", dtype=np.float32)),
        "b1_c1_w": load_conv_nhwc("b1_c1_w", c_hid, c_hid),
        "b1_bn1_w": mx.array(np.fromfile(data_dir / "b1_bn1_w.bin", dtype=np.float32)),
        "b1_bn1_b": mx.array(np.fromfile(data_dir / "b1_bn1_b.bin", dtype=np.float32)),
        "b1_c2_w": load_conv_nhwc("b1_c2_w", c_hid, c_hid),
        "b1_bn2_w": mx.array(np.fromfile(data_dir / "b1_bn2_w.bin", dtype=np.float32)),
        "b1_bn2_b": mx.array(np.fromfile(data_dir / "b1_bn2_b.bin", dtype=np.float32)),
        "b2_c1_w": load_conv_nhwc("b2_c1_w", c_hid, c_hid),
        "b2_bn1_w": mx.array(np.fromfile(data_dir / "b2_bn1_w.bin", dtype=np.float32)),
        "b2_bn1_b": mx.array(np.fromfile(data_dir / "b2_bn1_b.bin", dtype=np.float32)),
        "b2_c2_w": load_conv_nhwc("b2_c2_w", c_hid, c_hid),
        "b2_bn2_w": mx.array(np.fromfile(data_dir / "b2_bn2_w.bin", dtype=np.float32)),
        "b2_bn2_b": mx.array(np.fromfile(data_dir / "b2_bn2_b.bin", dtype=np.float32)),
        "fc_w": mx.array(np.fromfile(data_dir / "fc_w.bin", dtype=np.float32).reshape(n_cls, c_hid)),
        "fc_b": mx.array(np.fromfile(data_dir / "fc_b.bin", dtype=np.float32)),
    }
    x_nchw = np.fromfile(data_dir / "x.bin", dtype=np.float32).reshape(config["batch"], c_in, config["h"], config["w"])
    img = mx.array(np.transpose(x_nchw, (0, 2, 3, 1)).copy()).astype(target_dt)
    targets = mx.array(np.fromfile(data_dir / "targets.bin", dtype=np.uint32).astype(np.int32))

    count = config["batch"] * config["h"] * config["w"]
    momentum = config["momentum"]

    def loss_fn(model_params, running):
        if precision == "fp16":
            model_params = {key: value.astype(target_dt) if "bn" not in key else value
                            for key, value in model_params.items()}
        observations = []

        def bn_nhwc(tensor, gamma, beta):
            work = tensor.astype(mx.float32)
            mean = mx.mean(work, axis=(0, 1, 2), keepdims=True)
            var = mx.mean((work - mean) * (work - mean), axis=(0, 1, 2), keepdims=True)
            observations.extend((mean.reshape(-1), var.reshape(-1) * (count / (count - 1))))
            normed = (work - mean) * mx.rsqrt(var + eps)
            return (normed * gamma.astype(mx.float32).reshape(1, 1, 1, -1) + beta.astype(mx.float32).reshape(1, 1, 1, -1)).astype(target_dt)

        stem = mlx_nn.relu(bn_nhwc(mx.conv2d(img, model_params["stem_w"], stride=1, padding=1), model_params["stem_bn_w"], model_params["stem_bn_b"]))
        r1 = mlx_nn.relu(bn_nhwc(mx.conv2d(stem, model_params["b1_c1_w"], stride=1, padding=1), model_params["b1_bn1_w"], model_params["b1_bn1_b"]))
        b1 = mlx_nn.relu(bn_nhwc(mx.conv2d(r1, model_params["b1_c2_w"], stride=1, padding=1), model_params["b1_bn2_w"], model_params["b1_bn2_b"]) + stem)
        r2 = mlx_nn.relu(bn_nhwc(mx.conv2d(b1, model_params["b2_c1_w"], stride=1, padding=1), model_params["b2_bn1_w"], model_params["b2_bn1_b"]))
        b2 = mlx_nn.relu(bn_nhwc(mx.conv2d(r2, model_params["b2_c2_w"], stride=1, padding=1), model_params["b2_bn2_w"], model_params["b2_bn2_b"]) + b1)
        gap = mx.mean(b2, axis=(1, 2))
        logits = gap @ model_params["fc_w"].T + model_params["fc_b"]
        loss = mx.mean(mlx_nn.losses.cross_entropy(logits.astype(mx.float32), targets))
        return loss, (1.0 - momentum) * running + momentum * mx.stack(observations)

    running = mx.stack([mx.zeros((c_hid,)), mx.ones((c_hid,))] * 5)
    return measure_mlx_training(params, loss_fn, running, precision, warmup, iters)


def bench_marrow_train(
    runner_exe: Path,
    model_tag: str,
    data_dir: Path,
    config_vals: list[float],
    prec_code: int,
    warmup: int,
    iters: int,
    loss_scale: float = 1.0,
    check_inf_nan: bool = False,
) -> dict:
    is_win = os.name == "nt"
    extra = [loss_scale, 1.0 if check_inf_nan else 0.0] if model_tag == "llama" else []
    cfg_arr = np.array(config_vals + [1e-3, 0.01, prec_code, warmup, iters] + extra, dtype=np.float32)
    cfg_arr.tofile(data_dir / "cfg.bin")
    cubin_arg = str(REPO_ROOT / "build" / "marrow_cuda_train_ops.cubin") if is_win else "none"
    proc = subprocess.run([str(runner_exe), model_tag, cubin_arg, str(data_dir)], cwd=str(REPO_ROOT), env=blood_env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        return {"error": f"rc={proc.returncode} {proc.stderr.strip()[-300:]}"}
    loss0 = None
    updates = None
    losses = []
    f16_hits = 0
    f32_hits = 0
    mpp_hits = None
    host_samples: list[float] = []
    dev_samples: list[float] = []
    for line in proc.stdout.splitlines():
        if line.startswith("LOSS0="):
            loss0 = float(line.split("=", 1)[1])
        elif line.startswith("UPDATES="):
            updates = int(line.split("=", 1)[1])
        elif line.startswith("MPP_HITS="):
            mpp_hits = int(line.split("=", 1)[1])
        elif line.startswith("PREC_HITS "):
            parts = line.split()
            for part in parts[1:]:
                if part.startswith("f16="):
                    f16_hits = int(part.split("=", 1)[1])
                elif part.startswith("f32="):
                    f32_hits = int(part.split("=", 1)[1])
        elif line.startswith("SAMPLE "):
            parts = line.split()
            host_samples.append(float(parts[1]))
            dev_samples.append(float(parts[2]))
            losses.append(float(parts[3]))
    result = summarize_times(host_samples, dev_samples if os.name == "nt" else None)
    eff_prec = "f32" if prec_code == 0 else ("tf32" if prec_code == 1 else ("fp16" if f16_hits > 0 else "f32_routed"))
    result.update({
        "tier": "native_binary",
        "loss0": loss0,
        "updates": updates,
        "loss_samples": losses,
        "f16_hits": f16_hits,
        "f32_hits": f32_hits,
        **({"mpp_hits": mpp_hits} if mpp_hits is not None else {}),
        "effective_precision": eff_prec,
    })
    return result


def gate_training(entries: dict, reference_name: str, warmup: int, iters: int) -> None:
    """Validate the same saved batch before updates and at every measured step."""
    def complete(row):
        values = row.get("loss_samples", [])
        return (
            "error" not in row and row.get("updates") == warmup + iters and len(values) == iters
            and row.get("loss0") is not None and math.isfinite(row["loss0"])
            and all(math.isfinite(value) for value in values)
        )

    reference = entries.get(reference_name, {})
    valid_reference = complete(reference)
    for row in entries.values():
        row.update({"parity_pass": False, "reference": reference_name, "warmup": warmup, "iters": iters})
        if not complete(row):
            row["parity_error"] = "missing or nonfinite loss, incomplete updates or samples"
            continue
        if not valid_reference:
            row["parity_error"] = "no valid PyTorch F32 reference"
            continue
        scale = max(1.0, abs(reference["loss0"]))
        initial_error = abs(row["loss0"] - reference["loss0"])
        trajectory_error = max(abs(x - y) for x, y in zip(row["loss_samples"], reference["loss_samples"]))
        initial_limit = 1e-4 if row["precision"] == "f32" else 1e-3 * scale
        row.update({
            "loss0_abs_error": initial_error,
            "max_loss_abs_error": trajectory_error,
            "parity_pass": initial_error <= initial_limit and trajectory_error <= 0.01 * scale,
        })


def cuda_convolution(mode):
    if mode in (1, 2) and os.environ.get("MARROW_CUDNN") == "1":
        return "cudnn9"
    return "im2col"


def training_cases():
    lbcfg = {"n_layers": 4, "batch": 4, "seq_len": 64, "dim": 256, "heads": 4, "kv_heads": 2, "head_dim": 64, "hidden_dim": 688, "vocab": 1024, "eps": 1e-5, "rope_theta": 10000.0}
    rbcfg = {"batch": 16, "c_in": 3, "c_hid": 32, "h": 32, "w": 32, "num_classes": 10, "eps": 1e-5, "momentum": 0.1}
    lbdir = P10_DIR / "llama_bench_in"
    rbdir = P10_DIR / "resnet_bench_in"
    llama_meta = [lbcfg["n_layers"], lbcfg["batch"], lbcfg["seq_len"], lbcfg["dim"], lbcfg["heads"], lbcfg["kv_heads"], lbcfg["head_dim"], lbcfg["hidden_dim"], lbcfg["vocab"], lbcfg["eps"], lbcfg["rope_theta"]]
    resnet_meta = [rbcfg["batch"], rbcfg["c_in"], rbcfg["c_hid"], rbcfg["h"], rbcfg["w"], rbcfg["num_classes"], rbcfg["eps"], rbcfg["momentum"]]
    return (
        ("llama_4l", "llama", lbdir, lbcfg, llama_meta, bench_mlx_train_llama),
        ("resnet_mini", "resnet", rbdir, rbcfg, resnet_meta, bench_mlx_train_resnet),
    )


def run_track2(warmup: int, iters: int) -> dict:
    is_win = os.name == "nt"
    runner_exe = build_marrow_train_dual_runner()

    results: dict[str, dict] = {"llama_4l": {}, "resnet_mini": {}}
    print(f"\n=== Track 2: Training (warmup={warmup}, iters={iters}) ===")
    backend = "cuda" if is_win else "metal"
    device = "cuda" if is_win else "mps"
    modes = {"f32": 0, "tf32": 1, "fp16": 2, "amp_fp16": 2}
    for model_name, tag, data_dir, config, meta, mlx_runner in training_cases():
        entries = results[model_name]
        for precision, mode in modes.items():
            if precision == "tf32" and not is_win:
                continue
            amp = precision == "amp_fp16"
            jobs = [(f"pytorch_{device}", bench_torch_train, (model_name, config, data_dir, device, precision, warmup, iters))]
            if tag == "llama" or not amp:
                native_args = (runner_exe, tag, data_dir, meta, mode, warmup, iters, 128.0 if amp else 1.0, amp)
                jobs.append((f"marrow_{backend}", bench_marrow_train, native_args))
            if not is_win and not amp:
                jobs.append(("mlx_metal", mlx_runner, (config, data_dir, precision, warmup, iters)))
            for label, benchmark, args in jobs:
                name = f"{label}_train_{precision}"
                try:
                    row = run_with_cv_guard(lambda: benchmark(*args))
                except Exception as exc:
                    row = {"error": str(exc)[:240]}
                row.update({"precision": precision, "master_dtype": "f32", "adamw_bias_correction": True})
                if label == "marrow_cuda" and tag == "resnet":
                    row["convolution"] = cuda_convolution(mode)
                entries[name] = row
                print(f"  {model_name} {name}: {json.dumps(row)}", flush=True)
                cooldown(0.5 if is_win else 1.5)
        gate_training(entries, f"pytorch_{device}_train_f32", warmup, iters)
    return results


# ---------------------------------------------------------------------------
# Track 3: Fair Cold-Start, Peak RSS, and Disk Footprint
# ---------------------------------------------------------------------------

def measure_cmd_cold(cmd: list[str], is_python_win: bool = False) -> tuple[float, float]:
    if os.name == "nt":
        from ctypes import wintypes

        # A venv's python.exe is a launcher. Probe the actual interpreter handle
        # and preserve its venv exactly as CPython's Windows launcher does.
        env = None
        interpreter = getattr(sys, "_base_executable", sys.executable)
        if is_python_win and cmd[0] == sys.executable and interpreter != sys.executable:
            env = {**os.environ, "__PYVENV_LAUNCHER__": sys.executable}
            cmd = [interpreter, *cmd[1:]]

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        _, stderr = proc.communicate()
        rc = proc.returncode
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(int(proc._handle)), ctypes.byref(counters), counters.cb)
        if not ok:
            ok = ctypes.windll.kernel32.K32GetProcessMemoryInfo(ctypes.c_void_p(int(proc._handle)), ctypes.byref(counters), counters.cb)
        if rc != 0:
            raise RuntimeError(f"Cold cmd failed rc={rc}: {stderr.decode('utf-8', errors='replace')}")
        if not ok or not counters.PeakWorkingSetSize:
            raise RuntimeError("missing peak working set")
        return elapsed_ms, int(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)

    t0 = time.perf_counter()
    proc = subprocess.run(["/usr/bin/time", "-l", *cmd], capture_output=True, text=True, encoding="utf-8", errors="replace")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(f"Cold cmd failed rc={proc.returncode}: {proc.stderr[-300:]}")
    peak_bytes = 0
    for line in proc.stderr.splitlines():
        if "maximum resident set size" in line:
            parts = line.strip().split()
            if parts and parts[0].isdigit():
                peak_bytes = int(parts[0])
                break
    if not peak_bytes:
        raise RuntimeError("missing peak resident set")
    return elapsed_ms, peak_bytes / (1024.0 * 1024.0)


def measure_dir_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    if path.is_file():
        return round(path.stat().st_size / (1024.0 * 1024.0), 2)
    total = 0
    for root_dir, _dirs, files in os.walk(path):
        for fname in files:
            try:
                total += (Path(root_dir) / fname).stat().st_size
            except OSError:
                pass
    return round(total / (1024.0 * 1024.0), 2)


def run_track3(cold_runs: int, include_accelerate: bool = False) -> dict:
    is_win = os.name == "nt"
    marrow_exe = REPO_ROOT / "build" / ("marrow_run.exe" if is_win else "marrow_run")
    accelerated = REPO_ROOT / "build" / "marrow_run_accelerate"
    if include_accelerate and (sys.platform != "darwin" or not accelerated.is_file()):
        raise RuntimeError("Build the optional macOS runner with tools/build_accelerate.py first")
    py_exe = sys.executable
    tmp_dir = Path(tempfile.mkdtemp(prefix="marrow_p12_cold_"))
    print(f"\n=== Track 3: Fair Cold-Start, Peak RSS, Footprint (runs={cold_runs}) ===")
    try:
        footprint_mb = {"marrow_run": measure_dir_mb(marrow_exe)}
        if include_accelerate:
            footprint_mb["marrow_run_accelerate"] = measure_dir_mb(accelerated)
        for mod_name in ("torch", "onnxruntime", "mlx"):
            try:
                mod = __import__(mod_name)
                footprint_mb[mod_name] = measure_dir_mb(Path(mod.__file__).resolve().parent)
            except Exception:
                pass
        candle_bin = REPO_ROOT / "tools" / "candle_bench" / "target" / "release" / "candle_bench"
        if candle_bin.exists():
            footprint_mb["candle_bench"] = measure_dir_mb(candle_bin)
        print(f"  footprint_mb: {json.dumps(footprint_mb)}")

        cases: dict[str, dict] = {}
        for model_name in ("resnet18_224", "bge_small_en_v1_5"):
            pt2_path = COMP_DIR / f"{model_name}.pt2"
            in_path = COMP_DIR / f"{model_name}_input.npy"
            onnx_path = COMP_DIR / f"{model_name}_f32.onnx"
            st_path = COMP_DIR / f"{model_name}.safetensors"
            ref_path = COMP_DIR / f"{model_name}_ref_out.npy"
            out_path = tmp_dir / f"{model_name}_out.npy"
            reference = np.load(ref_path, allow_pickle=False)
            entry: dict = {}

            commands: list[tuple[str, list[str]]] = [
                ("marrow_run_cpu", [str(marrow_exe), str(pt2_path), "--in", str(in_path), "--out", str(out_path)]),
                ("ort_cpu", [py_exe, "-c",
                    f"import numpy as np, onnxruntime as ort; "
                    f"s = ort.InferenceSession(r'{onnx_path}', providers=['CPUExecutionProvider']); "
                    f"x = np.load(r'{in_path}'); "
                    f"y = s.run([s.get_outputs()[0].name], {{'input': x}})[0]; "
                    f"np.save(r'{out_path}', y)"]),
                ("pytorch_cpu", [py_exe, "-c",
                    f"import sys, numpy as np, torch; from safetensors.torch import load_file; "
                    f"sys.path.insert(0, r'{REPO_ROOT / 'tools'}'); import bench_real_models as real_models; "
                    f"m = real_models.{'ResNet18' if model_name == 'resnet18_224' else 'BgeSmallEncoder'}().eval(); "
                    f"m.load_state_dict(load_file(r'{st_path}'), strict=True); "
                    f"x = torch.from_numpy(np.load(r'{in_path}')); "
                    f"y = torch.inference_mode()(m)(x).numpy(); "
                    f"np.save(r'{out_path}', y)"]),
            ]
            if not is_win:
                if candle_bin.exists():
                    commands.append(("candle_metal", [str(candle_bin), model_name, str(st_path), str(in_path), str(ref_path), "f32", "metal", "0", "1", str(out_path)]))
                    commands.append(("candle_cpu", [str(candle_bin), model_name, str(st_path), str(in_path), str(ref_path), "f32", "cpu", "0", "1", str(out_path)]))
                commands.append(("mlx_metal", [py_exe, "-c",
                    f"import sys, numpy as np; sys.path.insert(0, r'{REPO_ROOT / 'tools'}'); import bench_competitors as bc; "
                    f"mx, bench_fn, x = bc.mlx_load_and_build('{model_name}', 'f32'); "
                    f"y = bench_fn(x); mx.eval(y); np.save(r'{out_path}', np.array(y, copy=False))"]))

            if include_accelerate:
                commands.append(("marrow_accelerate_cpu", [str(accelerated), *commands[0][1][1:]]))
            samples = {label: [] for label, _ in commands}
            for index in range(cold_runs):
                offset = index % len(commands)
                for label, cmd in commands[offset:] + commands[:offset]:
                    if label in entry:
                        continue
                    try:
                        out_path.unlink(missing_ok=True)
                        ms_val, rss_val = measure_cmd_cold(cmd, is_python_win=cmd[0] == py_exe)
                        # Only accept the output from this process. Verify outside its timer.
                        actual = np.load(out_path, allow_pickle=False)
                        quality = inference_quality(actual, reference, "f32")
                        if not quality["parity_pass"]:
                            raise ValueError(f"cold F32 output mismatch: {quality}")
                        samples[label].append((ms_val, rss_val, quality["cosine_sim"], quality["relative_l2"]))
                    except Exception as exc:
                        entry[label] = {"error": str(exc)[:240], "parity_pass": False}
            for label, values in samples.items():
                if label not in entry:
                    ms_list, rss_list, similarities, distances = zip(*values)
                    stats = summarize_times(list(ms_list))
                    entry[label] = {
                        "min_cosine_sim": min(similarities),
                        "max_relative_l2": max(distances),
                        "parity_pass": True,
                        "samples_ms": list(ms_list),
                        "samples_rss_mb": list(rss_list),
                        "host_cv_pct": stats["host_cv_pct"],
                        "cold_med_ms": stats["host_med_ms"],
                        "cold_min_ms": stats["host_min_ms"],
                        "cold_p95_ms": stats["host_p95_ms"],
                        "peak_rss_mb_med": round(float(np.median(rss_list)), 2),
                    }
                print(f"  [{model_name}] {label:16s}: {json.dumps(entry[label])}")
            cases[model_name] = entry
        return {"cold_runs": cold_runs, "footprint_mb": footprint_mb, "cases": cases}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def json_safe(value):
    """Keep failed/nonfinite observations in the receipt as JSON null."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=["all", "1", "2", "3", "cuda-compile"], default="all")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--cold-runs", type=int, default=5)
    parser.add_argument("--include-accelerate", action="store_true",
                        help="Add the optional Accelerate runner to the macOS cold-start comparison")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()
    if args.warmup < 1 or args.iters < 2 or args.cold_runs < 1:
        parser.error("use at least one warmup, two timed samples and one cold launch")

    os_tag = "pc" if os.name == "nt" else "macos"
    out_path = Path(args.out) if args.out else (RESULTS_DIR / f"competitor-benchmarks-{os_tag}.json")
    # MLX reads this once during initialization. On M5, the default may use
    # reduced mantissas for GEMM even when both buffers have dtype float32.
    if "mlx.core" in sys.modules and os.environ.get("MLX_ENABLE_TF32") != "0":
        parser.error("launch a fresh process with MLX_ENABLE_TF32=0")
    os.environ["MLX_ENABLE_TF32"] = "0"
    payload = {"protocol": 2}
    payload["platform"] = platform.platform()
    payload["machine"] = platform.machine()
    payload["methodology"] = "docs/benchmark-methodology.md"
    payload["warmup"] = args.warmup
    payload["iters"] = args.iters
    try:
        import torch
        payload["torch_version"] = torch.__version__
        payload["cuda_device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        payload["mps_available"] = bool(torch.backends.mps.is_available())
    except Exception:
        pass
    try:
        import onnxruntime as ort
        payload["ort_version"] = ort.__version__
        payload["ort_providers"] = ort.get_available_providers()
    except Exception:
        pass
    try:
        import mlx.core as mx
        payload["mlx_version"] = getattr(mx, "__version__", "installed")
        payload["mlx_enable_tf32"] = False
    except Exception:
        pass

    if args.track == "cuda-compile":
        if os.name != "nt" or not args.out or not payload.get("cuda_device"):
            parser.error("cuda-compile requires Windows CUDA and a distinct --out file")
        import triton
        from importlib.metadata import version

        payload["scope"] = "CUDA graphs and torch.compile repeat"
        payload["triton"] = triton.__version__
        payload["triton_windows"] = version("triton-windows")
        payload["compile_threads"] = os.environ.get("TORCHINDUCTOR_COMPILE_THREADS")

    if args.track != "all" and out_path.exists():
        previous = json.loads(out_path.read_text(encoding="utf-8"))
        metadata = {key: value for key, value in previous.items() if not key.startswith("track")}
        if metadata != payload:
            parser.error("existing receipt metadata differs, choose a new --out file")
        payload = previous

    if args.track in ("all", "1", "cuda-compile"):
        payload["track1_inference"] = run_track1(args.warmup, args.iters, args.track == "cuda-compile")
    if args.track in ("all", "2"):
        payload["track2_training"] = run_track2(args.warmup, args.iters)
    if args.track in ("all", "3"):
        payload["track3_cold_start"] = run_track3(args.cold_runs, args.include_accelerate)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(json_safe(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nSAVED -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
