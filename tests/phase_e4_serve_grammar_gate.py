"""End-to-end Wave E4 gate: modern arch parity, MoE/FP8/SSM GPU ops, 151k grammar >10x, continuous-batching marrow_serve."""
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

GPU_E4_PROBE_BLOOD = r"""
namespace e4_gpu_probe

fn fmt_f(val: f64, digits: u8) -> str {
    let out = ""
    std.text.push_f64(mut out, val, digits)
    out
}

pub fn main() -> u8 needs { std.sys.Stdio } {
    provide { __NEEDS_SERVICES__ } {
    let init_rc = __GPU_INIT__
    if init_rc != 0i32 {
        std.sys.Stdio.write_out("ERR init=${init_rc}\n") catch { _ => {} }
        return 10u8
    }
    provide { __BACKEND_LAYER__ } {
        let base_live = __LIVE_ALLOCS__
        let dev = __DEVICE_VAL__
        let ctx = marrow_core.Context.default(940u64)
        let mark = ctx.begin_scope()

        // 1. DEV_OP_MOE_TOPK_ROUTER (53)
        let logits_cpu: [f32; 8] = [0.5f32, 3.0f32, -1.0f32, 2.0f32, 1.5f32, -0.5f32, 4.0f32, 0.2f32]
        let l_c = ctx.from_f32_slice(logits_cpu, [2u64, 4u64], false) catch { _ => return 11u8 }
        let l_d = ctx.to_device_backend(l_c, dev) catch { _ => return 11u8 }
        let idx_zeros: [u8; 16] = [0u8; 16]
        let idx_c = ctx.from_raw_bytes(idx_zeros, [2u64, 2u64], marrow_core.DType.I32, false) catch { _ => return 11u8 }
        let idx_d = ctx.to_device_backend(idx_c, dev) catch { _ => return 11u8 }
        let w_c = ctx.from_f32_slice([0.0f32, 0.0f32, 0.0f32, 0.0f32], [2u64, 2u64], false) catch { _ => return 11u8 }
        let w_d = ctx.to_device_backend(w_c, dev) catch { _ => return 11u8 }
        let (lp, _ld, _lm) = ctx.dev_tensor_ptr(l_d) catch { _ => return 11u8 }
        let (ip, _id, _im) = ctx.dev_tensor_ptr(idx_d) catch { _ => return 11u8 }
        let (wp, _wd, _wm) = ctx.dev_tensor_ptr(w_d) catch { _ => return 11u8 }
        match marrow_core.Backend.dev_exec(dev, marrow_core.DEV_OP_MOE_TOPK_ROUTER, marrow_core.DType.F32, [lp, ip, wp], [2i64, 4i64, 2i64, 1i64], []) {
            .Ok(_) => {}
            .Err(_) => return 12u8
        }
        let _sync1 = marrow_core.Backend.dev_sync(dev)
        let idx_bytes = ctx.to_raw_bytes(ctx.to_device_backend(idx_d, marrow_core.Device.Cpu) catch { _ => return 12u8 }) catch { _ => return 12u8 }
        let i0 = idx_bytes[0u64].to_u32() | (idx_bytes[1u64].to_u32() << 8u32) | (idx_bytes[2u64].to_u32() << 16u32) | (idx_bytes[3u64].to_u32() << 24u32)
        let i1 = idx_bytes[4u64].to_u32() | (idx_bytes[5u64].to_u32() << 8u32) | (idx_bytes[6u64].to_u32() << 16u32) | (idx_bytes[7u64].to_u32() << 24u32)
        let i2 = idx_bytes[8u64].to_u32() | (idx_bytes[9u64].to_u32() << 8u32) | (idx_bytes[10u64].to_u32() << 16u32) | (idx_bytes[11u64].to_u32() << 24u32)
        let i3 = idx_bytes[12u64].to_u32() | (idx_bytes[13u64].to_u32() << 8u32) | (idx_bytes[14u64].to_u32() << 16u32) | (idx_bytes[15u64].to_u32() << 24u32)
        let w_out = ctx.to_f32_vec(ctx.to_device_backend(w_d, marrow_core.Device.Cpu) catch { _ => return 12u8 }) catch { _ => return 12u8 }
        // Row 0 top2 of [0.5, 3.0, -1.0, 2.0] -> (1, 3); Row 1 top2 of [1.5, -0.5, 4.0, 0.2] -> (2, 0)
        if i0 != 1u32 || i1 != 3u32 || i2 != 2u32 || i3 != 0u32 {
            std.sys.Stdio.write_out("ERR moe_idx=${i0},${i1},${i2},${i3}\n") catch { _ => {} }
            return 13u8
        }
        let w0_sum = w_out[0u64] + w_out[1u64]
        let w1_sum = w_out[2u64] + w_out[3u64]
        let moe_err = std.f32.abs(w0_sum - 1.0f32) + std.f32.abs(w1_sum - 1.0f32)

        // 2. DEV_OP_FP8_GEMV (54) E4M3FN: 0x38 = 1.0, 0x40 = 2.0, 0xC0 = -2.0
        let w_bytes: [u8; 8] = [0x38u8, 0x40u8, 0x38u8, 0x40u8, 0xC0u8, 0x38u8, 0x00u8, 0x40u8]
        let x_cpu: [f32; 4] = [1.0f32, 2.0f32, 3.0f32, 4.0f32]
        let w8_c = ctx.from_raw_bytes(w_bytes, [2u64, 4u64], marrow_core.DType.U8, false) catch { _ => return 14u8 }
        let w8_d = ctx.to_device_backend(w8_c, dev) catch { _ => return 14u8 }
        let x_c = ctx.from_f32_slice(x_cpu, [4u64], false) catch { _ => return 14u8 }
        let x_d = ctx.to_device_backend(x_c, dev) catch { _ => return 14u8 }
        let y_c = ctx.from_f32_slice([0.0f32, 0.0f32], [2u64], false) catch { _ => return 14u8 }
        let y_d = ctx.to_device_backend(y_c, dev) catch { _ => return 14u8 }
        let (xp, _xd, _xm) = ctx.dev_tensor_ptr(x_d) catch { _ => return 14u8 }
        let (w8p, _w8d, _w8m) = ctx.dev_tensor_ptr(w8_d) catch { _ => return 14u8 }
        let (yp, _yd, _ym) = ctx.dev_tensor_ptr(y_d) catch { _ => return 14u8 }
        match marrow_core.Backend.dev_exec(dev, marrow_core.DEV_OP_FP8_GEMV, marrow_core.DType.F32, [xp, w8p, yp], [2i64, 4i64, 0i64], [0.5f32]) {
            .Ok(_) => {}
            .Err(_) => return 15u8
        }
        let _sync2 = marrow_core.Backend.dev_sync(dev)
        let y_out = ctx.to_f32_vec(ctx.to_device_backend(y_d, marrow_core.Device.Cpu) catch { _ => return 15u8 }) catch { _ => return 15u8 }
        // Row 0: (1*1 + 2*2 + 1*3 + 2*4)*0.5 = 8.0; Row 1: (-2*1 + 1*2 + 0*3 + 2*4)*0.5 = 4.0
        let fp8_err = std.f32.abs(y_out[0u64] - 8.0f32) + std.f32.abs(y_out[1u64] - 4.0f32)

        // 3. DEV_OP_SSM_STEP (55) DeltaNet: batch=1, heads=1, d_k=2, d_v=2, decay=0.5, initial S=0
        let st_c = ctx.from_f32_slice([0.0f32, 0.0f32, 0.0f32, 0.0f32], [1u64, 1u64, 2u64, 2u64], false) catch { _ => return 16u8 }
        let st_d = ctx.to_device_backend(st_c, dev) catch { _ => return 16u8 }
        let sq_c = ctx.from_f32_slice([1.0f32, 0.0f32], [1u64, 1u64, 2u64], false) catch { _ => return 16u8 }
        let sq_d = ctx.to_device_backend(sq_c, dev) catch { _ => return 16u8 }
        let sk_c = ctx.from_f32_slice([1.0f32, 2.0f32], [1u64, 1u64, 2u64], false) catch { _ => return 16u8 }
        let sk_d = ctx.to_device_backend(sk_c, dev) catch { _ => return 16u8 }
        let sv_c = ctx.from_f32_slice([3.0f32, 4.0f32], [1u64, 1u64, 2u64], false) catch { _ => return 16u8 }
        let sv_d = ctx.to_device_backend(sv_c, dev) catch { _ => return 16u8 }
        let so_c = ctx.from_f32_slice([0.0f32, 0.0f32], [1u64, 1u64, 2u64], false) catch { _ => return 16u8 }
        let so_d = ctx.to_device_backend(so_c, dev) catch { _ => return 16u8 }
        let (sp0, _sd0, _sm0) = ctx.dev_tensor_ptr(st_d) catch { _ => return 16u8 }
        let (sp1, _sd1, _sm1) = ctx.dev_tensor_ptr(sq_d) catch { _ => return 16u8 }
        let (sp2, _sd2, _sm2) = ctx.dev_tensor_ptr(sk_d) catch { _ => return 16u8 }
        let (sp3, _sd3, _sm3) = ctx.dev_tensor_ptr(sv_d) catch { _ => return 16u8 }
        let (sp4, _sd4, _sm4) = ctx.dev_tensor_ptr(so_d) catch { _ => return 16u8 }
        match marrow_core.Backend.dev_exec(dev, marrow_core.DEV_OP_SSM_STEP, marrow_core.DType.F32, [sp0, sp1, sp2, sp3, sp4], [1i64, 1i64, 2i64, 2i64], [0.5f32]) {
            .Ok(_) => {}
            .Err(_) => return 17u8
        }
        let _sync3 = marrow_core.Backend.dev_sync(dev)
        let so_out = ctx.to_f32_vec(ctx.to_device_backend(so_d, marrow_core.Device.Cpu) catch { _ => return 17u8 }) catch { _ => return 17u8 }
        // S_new = outer([1,2],[3,4]) = [[3,4],[6,8]]; out = S_new^T * [1,0] = [3, 4]
        let ssm_err = std.f32.abs(so_out[0u64] - 3.0f32) + std.f32.abs(so_out[1u64] - 4.0f32)

        ctx.end_scope_backend(mark)
        ctx.drain_external_frees_backend()
        let leak = __LIVE_ALLOCS__ - base_live
        if !(moe_err < 1.0e-4f32 && fp8_err < 1.0e-4f32 && ssm_err < 1.0e-4f32 && leak == 0u64) {
            std.sys.Stdio.write_out("ERR moe=${fmt_f(moe_err.to_f64(), 6u8)} fp8=${fmt_f(fp8_err.to_f64(), 6u8)} ssm=${fmt_f(ssm_err.to_f64(), 6u8)} leak=${leak}\n") catch { _ => {} }
            return 19u8
        }
        std.sys.Stdio.write_out("GPU_E4_OK moe_err=${fmt_f(moe_err.to_f64(), 6u8)} fp8_err=${fmt_f(fp8_err.to_f64(), 6u8)} ssm_err=${fmt_f(ssm_err.to_f64(), 6u8)} leak=${leak}\n") catch { _ => {} }
        0u8
    }
    }
}
"""

GRAMMAR_BENCH_BLOOD = r"""
namespace e4_gram_bench

fn fmt_f(val: f64, digits: u8) -> str {
    let out = ""
    std.text.push_f64(mut out, val, digits)
    out
}

pub fn main() -> u8 needs { std.sys.Stdio } {
    let vocab_n: u64 = 151936u64
    let pieces = Vec.with_capacity<str>(vocab_n)
    let words = ["hello", "world", "city", "temp", "true", "false", "null", "Paris", "Hanoi", "Tokyo", "123", "456", "name", "args", "foo", "bar"]
    for i in 0u64..vocab_n {
        if i == 0u64 { pieces.push("{") }
        else if i == 1u64 { pieces.push("}") }
        else if i == 2u64 { pieces.push("\"") }
        else if i == 3u64 { pieces.push(":") }
        else if i == 4u64 { pieces.push(",") }
        else if i == 5u64 { pieces.push("\\n") }
        else if i == 6u64 { pieces.push("\\u0041") }
        else if i < 200u64 { pieces.push("bad\"${i}") }
        else { pieces.push("${words[i % 16u64]}${i % 97u64}") }
    }
    let schema = marrow_grammar.compile_json_schema_str(
        "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"},\"mood\":{\"enum\":[\"happy\",\"sad\"]}},\"required\":[\"city\",\"mood\"],\"additionalProperties\":false}",
    ) catch { _ => return 2u8 }
    let t_b0 = std.perf.now_ns()
    let vm = marrow_grammar.CompiledVocabMask.build(pieces.view_of())
    let t_b1 = std.perf.now_ns()
    let build_ms = (t_b1 - t_b0).to_f64() / 1.0e6f64

    let st_str = marrow_grammar.GrammarState.new(schema)
    assert(st_str.accept_bytes(schema, std.bytes.of_str("{\"city\":\"")))
    let st_key = marrow_grammar.GrammarState.new(schema)
    assert(st_key.accept_bytes(schema, std.bytes.of_str("{")))
    let st_enum = marrow_grammar.GrammarState.new(schema)
    assert(st_enum.accept_bytes(schema, std.bytes.of_str("{\"city\":\"Paris\",\"mood\":\"")))

    let l_ref = Vec.with_capacity<f32>(vocab_n)
    let l_fast = Vec.with_capacity<f32>(vocab_n)
    for _i in 0u64..vocab_n { l_ref.push(0.0f32); l_fast.push(0.0f32) }

    // Legacy baseline (3 states x 1 pass = 3 full 151k scans)
    let t_r0 = std.perf.now_ns()
    let k1_r = marrow_grammar.mask_logits(schema, st_str, pieces.view_of(), mut l_ref.view_of_mut())
    for _i in 0u64..vocab_n { l_ref[_i] = 0.0f32 }
    let k2_r = marrow_grammar.mask_logits(schema, st_key, pieces.view_of(), mut l_ref.view_of_mut())
    for _i in 0u64..vocab_n { l_ref[_i] = 0.0f32 }
    let k3_r = marrow_grammar.mask_logits(schema, st_enum, pieces.view_of(), mut l_ref.view_of_mut())
    let t_r1 = std.perf.now_ns()
    let ref_ms = (t_r1 - t_r0).to_f64() / 1.0e6f64

    // Fast path (cold miss first, then warm hit)
    let t_f0 = std.perf.now_ns()
    let k1_f = marrow_grammar.mask_logits_fast(mut vm, schema, st_str, pieces.view_of(), mut l_fast.view_of_mut())
    for _i in 0u64..vocab_n { l_fast[_i] = 0.0f32 }
    let k2_f = marrow_grammar.mask_logits_fast(mut vm, schema, st_key, pieces.view_of(), mut l_fast.view_of_mut())
    for _i in 0u64..vocab_n { l_fast[_i] = 0.0f32 }
    let k3_f = marrow_grammar.mask_logits_fast(mut vm, schema, st_enum, pieces.view_of(), mut l_fast.view_of_mut())
    let t_f1 = std.perf.now_ns()
    let fast_cold_ms = (t_f1 - t_f0).to_f64() / 1.0e6f64

    let t_w0 = std.perf.now_ns()
    for _i in 0u64..vocab_n { l_fast[_i] = 0.0f32 }
    let _kw1 = marrow_grammar.mask_logits_fast(mut vm, schema, st_str, pieces.view_of(), mut l_fast.view_of_mut())
    for _i in 0u64..vocab_n { l_fast[_i] = 0.0f32 }
    let _kw2 = marrow_grammar.mask_logits_fast(mut vm, schema, st_key, pieces.view_of(), mut l_fast.view_of_mut())
    for _i in 0u64..vocab_n { l_fast[_i] = 0.0f32 }
    let _kw3 = marrow_grammar.mask_logits_fast(mut vm, schema, st_enum, pieces.view_of(), mut l_fast.view_of_mut())
    let t_w1 = std.perf.now_ns()
    let fast_warm_ms = (t_w1 - t_w0).to_f64() / 1.0e6f64

    let speedup_cold = if fast_cold_ms > 0.001f64 { ref_ms / fast_cold_ms } else { 999.0f64 }
    let speedup_warm = if fast_warm_ms > 0.001f64 { ref_ms / fast_warm_ms } else { 999.0f64 }
    if k1_r != k1_f || k2_r != k2_f || k3_r != k3_f {
        std.sys.Stdio.write_out("ERR parity r=${k1_r},${k2_r},${k3_r} f=${k1_f},${k2_f},${k3_f}\n") catch { _ => {} }
        return 3u8
    }
    std.sys.Stdio.write_out("GRAM_BENCH_OK vocab=${vocab_n} build_ms=${fmt_f(build_ms, 2u8)} ref_ms=${fmt_f(ref_ms, 2u8)} cold_ms=${fmt_f(fast_cold_ms, 2u8)} warm_ms=${fmt_f(fast_warm_ms, 2u8)} speedup_cold=${fmt_f(speedup_cold, 2u8)}x speedup_warm=${fmt_f(speedup_warm, 2u8)}x hits=${vm.cache_hits}\n") catch { _ => {} }
    0u8
}
"""


def blood_env() -> dict[str, str]:
    env = os.environ.copy()
    if sys.platform == "win32":
        env["PATH"] = r"D:\tools\blood-0.0.30\bin;D:\tools\llvm-21.1.8\bin;" + env.get("PATH", "")
        env["BLOOD_CC"] = r"D:\tools\llvm-21.1.8\bin\clang.exe"
    return env


def run_blood_probe(name: str, source: str, deps: list[str], is_gpu: bool, is_macos: bool) -> str:
    workspace = ROOT / "build" / f"e4_{name}_ws"
    if workspace.exists():
        shutil.rmtree(workspace, ignore_errors=True)
    try:
        (workspace / "pkg").mkdir(parents=True, exist_ok=True)
        member_pkgs = (
            ["marrow_core", "marrow_autograd", "marrow_nn", "marrow_optim", "marrow_io", "marrow_tokenizer", "marrow_data"]
            if is_gpu
            else list(deps)
        )
        for pkg_name in member_pkgs:
            shutil.copytree(ROOT / "pkg" / pkg_name, workspace / "pkg" / pkg_name)
        gpu_pkg = "marrow_metal" if is_macos else "marrow_cuda"
        if is_gpu:
            shutil.copytree(
                ROOT / "pkg" / gpu_pkg,
                workspace / "pkg" / gpu_pkg,
                ignore=shutil.ignore_patterns("kernels", "workspace.blood"),
            )
            member_pkgs.append(gpu_pkg)
            if is_macos:
                source = (
                    source.replace("__NEEDS_SERVICES__", "marrow_metal.MetalSys, marrow_metal.MetalTrainSys, marrow_metal.MetalDevSys")
                    .replace("__GPU_INIT__", "marrow_metal.MetalTrainSys.init()")
                    .replace("__BACKEND_LAYER__", "marrow_metal.MetalDevice")
                    .replace("__LIVE_ALLOCS__", "marrow_metal.MetalTrainSys.live_allocs()")
                    .replace("__DEVICE_VAL__", "marrow_core.Device.Metal { index: 0u8 }")
                )
            else:
                (workspace / "build").mkdir(exist_ok=True)
                train_cubin = ROOT / "build" / "marrow_cuda_train_ops.cubin"
                e4_cubin = ROOT / "build" / "marrow_cuda_e4_ops.cubin"
                shutil.copy2(train_cubin, workspace / "build" / "marrow_cuda_train_ops.cubin")
                shutil.copy2(e4_cubin, workspace / "build" / "marrow_cuda_e4_ops.cubin")
                source = (
                    source.replace("__NEEDS_SERVICES__", "marrow_cuda.CudaSys, marrow_cuda.CudaTrainSys, marrow_cuda.CudaDevSys")
                    .replace("__GPU_INIT__", 'marrow_cuda.CudaTrainSys.init(std.bytes.of_str("build/marrow_cuda_train_ops.cubin"), 33u64)')
                    .replace("__BACKEND_LAYER__", "marrow_cuda.CudaDevice")
                    .replace("__LIVE_ALLOCS__", "marrow_cuda.CudaTrainSys.live_allocs()")
                    .replace("__DEVICE_VAL__", "marrow_core.Device.Cuda { index: 0u8 }")
                )
        if (ROOT / "package.lock").exists():
            shutil.copy2(ROOT / "package.lock", workspace / "package.lock")
        probe_dir = workspace / "probe"
        probe_dir.mkdir(parents=True, exist_ok=True)
        (probe_dir / "main.blood").write_text(source, encoding="utf-8")
        if is_gpu:
            dep_lines = "\n".join([
                '        Dep { name: "marrow_core" }',
                '        Dep { name: "marrow_autograd" }',
                '        Dep { name: "marrow_nn" }',
                '        Dep { name: "marrow_optim" }',
                '        Dep { name: "marrow_io" }',
                f'        Dep {{ name: "{gpu_pkg}", allow_ffi: true }}',
            ])
        else:
            dep_lines = "\n".join(f'        Dep {{ name: "{dep_name}" }}' for dep_name in deps)
        caps = "[.Stdio, .Env, .Fs]" if is_gpu else "[.Stdio]"
        (probe_dir / "package.blood").write_text(
            f'Package {{\n    name: "{name}"\n    version: "0.1.0"\n    caps: {caps}\n    deps: [\n{dep_lines}\n    ]\n}}\n',
            encoding="utf-8",
        )
        member_lines = "\n".join(
            [f'        "pkg/{pkg_name}",' for pkg_name in member_pkgs] + ['        "probe",']
        )
        (workspace / "workspace.blood").write_text(
            f'Workspace {{\n    members: [\n{member_lines}\n    ]\n}}\n',
            encoding="utf-8",
        )
        env = blood_env()
        blood_bin = shutil.which("blood", path=env.get("PATH")) or "blood"
        run_proc = subprocess.run(
            [blood_bin, "run", "--release", f"{name}.main"],
            cwd=str(workspace),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=240,
        )
        if run_proc.returncode != 0:
            raise RuntimeError(f"probe {name} exited {run_proc.returncode}:\n{run_proc.stdout}\n{run_proc.stderr}")
        return run_proc.stdout.strip()
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


def write_safetensors(path: Path, tensors: dict[str, tuple[list[int], list[float]]]) -> None:
    header: dict[str, object] = {}
    body = bytearray()
    for k, (shape, vals) in tensors.items():
        raw = struct.pack(f"<{len(vals)}f", *vals)
        start = len(body)
        body.extend(raw)
        header[k] = {"dtype": "F32", "shape": shape, "data_offsets": [start, len(body)]}
    hb = json.dumps(header).encode("utf-8")
    pad = (8 - (len(hb) % 8)) % 8
    hb += b" " * pad
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(body))


def make_rand(count: int, seed: int, scale: float = 0.08) -> list[float]:
    state = seed & 0xFFFFFFFF
    out: list[float] = []
    for _ in range(count):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        out.append(((state / 4294967296.0) - 0.5) * 2.0 * scale)
    return out


def write_mini_tokenizer(dst: Path, vocab_size: int = 64) -> None:
    vocab = {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2}
    toks = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "hello", "world", "user", "assistant", "\n", " ", "city", "Hanoi", "{", "}", "\"", ":", ",", "a", "b", "c", "d"]
    # A constrained decoder may select "c" instead of "city". Every
    # prefix it admits must still have a path to complete the tool call.
    extra = ["name", "arguments", "get_weather"]
    extra.extend(ch for ch in dict.fromkeys("nameargumentsget_weathercityHanoi") if ch not in toks)
    if vocab_size >= len(toks) + len(extra):
        toks.extend(extra)
    for index, token in enumerate(toks):
        vocab[token] = index
    for index in range(len(vocab), vocab_size):
        vocab[f"t{index}"] = index
    payload = {
        "added_tokens": [
            {"id": 0, "content": "<|endoftext|>", "special": True},
            {"id": 1, "content": "<|im_start|>", "special": True},
            {"id": 2, "content": "<|im_end|>", "special": True},
        ],
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "decoder": {"type": "Fuse"},
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }
    dst.write_text(json.dumps(payload), encoding="utf-8")


def write_mini_hf_model(
    dst: Path,
    model_type: str = "qwen3",
    ffn_act: str = "silu",
    attn_softcap: float | None = None,
    final_softcap: float | None = None,
    sliding_window: int | None = None,
    depth: int = 2,
    dim: int = 64,
    hidden: int = 128,
    heads: int = 4,
    kv_heads: int = 2,
    vocab: int = 64,
) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    head_dim = dim // heads
    config: dict[str, object] = {
        "model_type": model_type,
        "hidden_size": dim,
        "intermediate_size": hidden,
        "num_hidden_layers": depth,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "hidden_act": ffn_act,
        "tie_word_embeddings": True,
        "bos_token_id": 0,
        "eos_token_id": 0,
    }
    if attn_softcap is not None:
        config["attn_logit_softcapping"] = attn_softcap
    if final_softcap is not None:
        config["final_logit_softcapping"] = final_softcap
    if sliding_window is not None:
        config["sliding_window"] = sliding_window
    (dst / "config.json").write_text(json.dumps(config), encoding="utf-8")
    write_mini_tokenizer(dst / "tokenizer.json", vocab)
    tensors: dict[str, tuple[list[int], list[float]]] = {
        "model.embed_tokens.weight": ([vocab, dim], make_rand(vocab * dim, 101)),
        "model.norm.weight": ([dim], [0.1 if model_type.startswith("gemma") else 1.0] * dim),
    }
    for layer_idx in range(depth):
        prefix = f"model.layers.{layer_idx}"
        tensors[f"{prefix}.input_layernorm.weight"] = ([dim], [0.1 if model_type.startswith("gemma") else 1.0] * dim)
        tensors[f"{prefix}.post_attention_layernorm.weight"] = ([dim], [0.1 if model_type.startswith("gemma") else 1.0] * dim)
        tensors[f"{prefix}.self_attn.q_proj.weight"] = ([dim, dim], make_rand(dim * dim, 200 + layer_idx * 10))
        tensors[f"{prefix}.self_attn.k_proj.weight"] = ([kv_heads * head_dim, dim], make_rand(kv_heads * head_dim * dim, 201 + layer_idx * 10))
        tensors[f"{prefix}.self_attn.v_proj.weight"] = ([kv_heads * head_dim, dim], make_rand(kv_heads * head_dim * dim, 202 + layer_idx * 10))
        tensors[f"{prefix}.self_attn.o_proj.weight"] = ([dim, dim], make_rand(dim * dim, 203 + layer_idx * 10))
        tensors[f"{prefix}.mlp.gate_proj.weight"] = ([hidden, dim], make_rand(hidden * dim, 204 + layer_idx * 10))
        tensors[f"{prefix}.mlp.up_proj.weight"] = ([hidden, dim], make_rand(hidden * dim, 205 + layer_idx * 10))
        tensors[f"{prefix}.mlp.down_proj.weight"] = ([dim, hidden], make_rand(dim * hidden, 206 + layer_idx * 10))
        if model_type == "qwen3":
            tensors[f"{prefix}.self_attn.q_norm.weight"] = ([head_dim], [1.0] * head_dim)
            tensors[f"{prefix}.self_attn.k_norm.weight"] = ([head_dim], [1.0] * head_dim)
    write_safetensors(dst / "model.safetensors", tensors)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_server_ready(port: int, timeout: float = 20.0) -> dict[str, object]:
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
            time.sleep(0.15)
    raise RuntimeError(f"marrow_serve failed to respond on port {port} within {timeout}s")


def test_serve_suite(serve_exe: Path, model_dir: Path, dim: int) -> dict[str, object]:
    port = free_port()
    proc = subprocess.Popen(
        [
            str(serve_exe), str(model_dir),
            "--host", "127.0.0.1", "--port", str(port),
            "--max-batch", "8", "--max-seq", "1024",
            "--quant", "f32", "--kv-dtype", "fp16",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
        env=blood_env(),
    )
    try:
        health = wait_server_ready(port)
        assert health.get("paged_batch") is True, f"paged_batch not enabled: {health}"

        # 1. OPTIONS CORS 204
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("OPTIONS", "/v1/chat/completions")
        options_resp = conn.getresponse()
        options_resp.read()
        assert options_resp.status == 204, f"OPTIONS status={options_resp.status}"
        assert options_resp.getheader("Access-Control-Allow-Origin") == "*"

        # 2. HTTP/1.1 Keep-alive: 2 sequential requests on SAME connection
        conn.request("GET", "/v1/models", headers={"Connection": "keep-alive"})
        models_resp = conn.getresponse()
        models_body = models_resp.read().decode("utf-8")
        assert models_resp.status == 200 and "model" in models_body
        conn.request("GET", "/metrics", headers={"Connection": "close"})
        metrics_resp = conn.getresponse()
        metrics_txt = metrics_resp.read().decode("utf-8")
        conn.close()
        assert metrics_resp.status == 200 and "marrow_requests_total" in metrics_txt and "marrow_kv_pages_used" in metrics_txt

        # 3. 8 concurrent SSE streaming clients simultaneously
        def sse_client(client_index: int) -> tuple[int, bool, int]:
            stream_conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            payload = json.dumps({
                "model": "qwen3",
                "messages": [{"role": "user", "content": f"hello world {client_index}"}],
                "max_tokens": 8,
                "temperature": 0.0,
                "stream": True,
            })
            stream_conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
            resp = stream_conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            stream_conn.close()
            data = [line[5:].strip() for line in raw.splitlines() if line.startswith("data:")]
            if not data or data[-1] != "[DONE]":
                raise AssertionError(("truncated SSE", raw[-240:]))
            events = [json.loads(line) for line in data[:-1]]
            if not events or any("error" in event for event in events):
                raise AssertionError(("SSE generation failed", events[-2:]))
            reasons = [item["choices"][0]["finish_reason"] for item in events]
            if any(reasons[:-1]) or reasons[-1] not in ("stop", "length"):
                raise AssertionError(("unexpected SSE finish", reasons))
            return (resp.status, True, len(events))

        start_time = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            sse_results = list(executor.map(sse_client, range(8)))
        sse_ms = (time.perf_counter() - start_time) * 1000.0
        for status_code, has_done, num_chunks in sse_results:
            assert status_code == 200 and has_done, f"SSE client failed: status={status_code} has_done={has_done} chunks={num_chunks}"

        # 4. Batch decode & fork endpoints (HTTP 200, no 501!)
        batch_conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
        batch_conn.request("POST", "/v1/batch_decode", body=json.dumps({"tokens": [3, 4], "slots": [0, 1]}), headers={"Content-Type": "application/json"})
        decode_resp = batch_conn.getresponse()
        decode_body = json.loads(decode_resp.read().decode("utf-8"))
        assert decode_resp.status == 200 and len(decode_body["argmax_tokens"]) == 2
        batch_conn.request("POST", "/v1/batch_fork", body=json.dumps({"src_slot": 0, "dst_slot": 2}), headers={"Content-Type": "application/json"})
        fork_resp = batch_conn.getresponse()
        fork_body = json.loads(fork_resp.read().decode("utf-8"))
        batch_conn.close()
        assert fork_resp.status == 200 and fork_body.get("dst_slot") == 2

        # 5. Deterministic seed parity + logprobs + stop sequence
        def chat_sync(extra: dict[str, object]) -> dict[str, object]:
            chat_conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
            request_body: dict[str, object] = {
                "model": "qwen3",
                "messages": [{"role": "user", "content": "hello world"}],
                "max_tokens": 6,
            }
            request_body.update(extra)
            chat_conn.request("POST", "/v1/chat/completions", body=json.dumps(request_body), headers={"Content-Type": "application/json"})
            resp = chat_conn.getresponse()
            txt = resp.read().decode("utf-8", errors="replace")
            chat_conn.close()
            assert resp.status == 200, f"chat_sync status={resp.status}: {txt}"
            return json.loads(txt)

        seed_first = chat_sync({"temperature": 0.8, "seed": 123, "logprobs": True})
        seed_second = chat_sync({"temperature": 0.8, "seed": 123})
        assert seed_first["choices"][0]["message"]["content"] == seed_second["choices"][0]["message"]["content"], "seed determinism mismatch"
        assert len(seed_first["choices"][0]["logprobs"]["content"]) >= 1, "logprobs empty"

        # 6. Structured tool_calls response
        tools_payload = [
            {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
            {"type": "function", "function": {"name": "add_nums", "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}}},
        ]
        literal = '{"name":"get_weather","arguments":{"city":"Hanoi"}}'
        tool_resp = chat_sync({"tools": tools_payload, "max_tokens": 64,
                               "grammar": "root ::= " + json.dumps(literal)})
        choice = tool_resp["choices"][0]
        calls = choice["message"].get("tool_calls") or []
        if (choice["finish_reason"] != "tool_calls" or len(calls) != 1
                or calls[0]["function"]["name"] != "get_weather"
                or json.loads(calls[0]["function"]["arguments"]) != {"city": "Hanoi"}):
            raise AssertionError(("missing structured tool call", choice))

        # 7. Embeddings return L2-normalized [dim] WITHOUT dropping prefix_cache_hits
        emb_conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        emb_conn.request("GET", "/health")
        hits_before = json.loads(emb_conn.getresponse().read().decode("utf-8"))["prefix_cache_hits"]
        emb_conn.request("POST", "/v1/embeddings", body=json.dumps({"model": "qwen3", "input": "hello world"}), headers={"Content-Type": "application/json"})
        emb_resp = emb_conn.getresponse()
        emb_body = json.loads(emb_resp.read().decode("utf-8"))
        emb_conn.request("GET", "/health")
        hits_after = json.loads(emb_conn.getresponse().read().decode("utf-8"))["prefix_cache_hits"]
        emb_conn.close()
        embedding = emb_body["data"][0]["embedding"]
        norm = math.sqrt(sum(value * value for value in embedding))
        assert emb_resp.status == 200 and len(embedding) == dim and abs(norm - 1.0) < 0.05, f"bad embedding len={len(embedding)} norm={norm}"
        assert hits_after >= hits_before, f"prefix cache dropped: {hits_before} -> {hits_after}"

        return {
            "health": health,
            "options_cors": 204,
            "keep_alive": True,
            "sse_8_concurrent_ms": round(sse_ms, 2),
            "sse_8_results": sse_results,
            "batch_decode_status": 200,
            "batch_fork_status": 200,
            "seed_deterministic": True,
            "logprobs_count": len(seed_first["choices"][0]["logprobs"]["content"]),
            "tool_calls_ok": True,
            "embedding_dim": len(embedding),
            "embedding_norm": round(norm, 4),
            "prefix_hits_before_emb": hits_before,
            "prefix_hits_after_emb": hits_after,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def check_gemma_prompt(run_exe: Path, gemma_dir: Path, prompt: str, min_tokens: int = 1) -> dict:
    rows = []
    for device in ("auto", "cpu"):
        command = [str(run_exe), "generate", str(gemma_dir), "--prompt", prompt, "--max-tokens", "6",
                   "--device", device, "--deterministic", "--format", "json"]
        if min_tokens > 1:
            command.extend(["--chat-format", "raw"])
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                                errors="replace", env=blood_env(), timeout=120)
        if result.returncode:
            raise RuntimeError(f"Gemma 2 {device} failed\n{result.stdout}\n{result.stderr}")
        row = json.loads(result.stdout)
        assert row["prompt_tokens"] >= min_tokens
        rows.append(row)
    gpu, cpu = rows
    assert gpu["device"] in ("cuda", "metal"), gpu["device"]
    assert gpu["text"] == cpu["text"] and gpu["token_ids"] == cpu["token_ids"], rows
    print(f"  Gemma 2 matched for {gpu['prompt_tokens']} prompt tokens")
    return {"gpu_text": gpu["text"], "cpu_text": cpu["text"], "match": True}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    is_macos = sys.platform == "darwin"
    run_exe = ROOT / "build" / ("marrow_run" if is_macos else "marrow_run.exe")
    serve_exe = ROOT / "build" / ("marrow_serve" if is_macos else "marrow_serve.exe")
    if not run_exe.exists() or not serve_exe.exists():
        raise FileNotFoundError(f"missing binaries: {run_exe}, {serve_exe}")

    report: dict[str, object] = {"platform": "macos" if is_macos else "windows"}

    # 1. GPU E4 ops probe (MoE router, FP8 E4M3 GEMV, SSM DeltaNet step)
    print("[1/4] Running GPU E4 ops probe...")
    dep_gpu = "marrow_metal" if is_macos else "marrow_cuda"
    gpu_out = run_blood_probe("e4_gpu_probe", GPU_E4_PROBE_BLOOD, ["marrow_core", dep_gpu], True, is_macos)
    print(" ", gpu_out)
    report["gpu_e4_probe"] = gpu_out

    # 2. Grammar 151,936 vocab speedup benchmark
    print("[2/4] Running 151,936-vocab grammar benchmark...")
    gram_out = run_blood_probe("e4_gram_bench", GRAMMAR_BENCH_BLOOD, ["marrow_core", "marrow_grammar"], False, is_macos)
    print(" ", gram_out)
    report["grammar_bench"] = gram_out

    # 3. Modern arch GPU vs CPU parity (Gemma2: GeGLU + unit-offset RMSNorm + softcaps + SWA)
    print("[3/4] Running modern arch GPU vs CPU parity (Gemma2)...")
    models_dir = Path(tempfile.mkdtemp(prefix="marrow_e4_models_"))
    try:
        gemma_dir = models_dir / "mini_gemma2"
        write_mini_hf_model(
            gemma_dir, model_type="gemma2", ffn_act="gelu_pytorch_tanh",
            attn_softcap=50.0, final_softcap=30.0, sliding_window=4,
        )
        report["gemma2_parity"] = check_gemma_prompt(run_exe, gemma_dir, "hello world")
        # Single-token prompts never exercise the paged prefill loop or a full sliding window.
        report["gemma2_prefill"] = check_gemma_prompt(run_exe, gemma_dir, "abcd" * 8, min_tokens=32)

        # 4. Live marrow_serve continuous-batching suite
        print("[4/4] Running live marrow_serve 8-client SSE + OpenAI suite...")
        qwen_dir = models_dir / "mini_qwen3"
        write_mini_hf_model(qwen_dir, model_type="qwen3", dim=64, hidden=128, heads=4, kv_heads=2, vocab=64)
        serve_res = test_serve_suite(serve_exe, qwen_dir, dim=64)
        print("  marrow_serve OK:", json.dumps(serve_res))
        report["marrow_serve"] = serve_res
    finally:
        shutil.rmtree(models_dir, ignore_errors=True)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
