"""Verify INT8 per-channel & INT4 group-wise GEMM + end-to-end quantized decode parity and benchmarks."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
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
    sync_call = f"if {SYS}.sync() != 0i32 {{ return 11u8 }}" if BACKEND == "cuda" else ""
    return f"""namespace gpu_quant_verify

fn parse_u64_arg(text: str) -> u64 {{
    let bytes = std.bytes.of_str(text)
    let value = 0u64
    for i in 0u64..bytes.len() {{
        let ch = bytes[i]
        if ch >= 48u8 && ch <= 57u8 {{
            value = value * 10u64 + (ch - 48u8).to_u64()
        }}
    }}
    value
}}

fn verify_standalone_gpu_gemm() -> u8 needs {{ std.sys.Stdio, {SYS} }} {{
    let shapes_m = [1u64, 4u64, 16u64]
    let shapes_n = [64u64, 131u64, 256u64]
    let shapes_k = [64u64, 128u64, 256u64]
    let group_sizes = [32u64, 64u64, 128u64]
    let worst_i8 = 0.0f32
    let worst_i4 = 0.0f32
    for case_i in 0u64..3u64 {{
        let m = shapes_m[case_i]
        let n = shapes_n[case_i]
        let k = shapes_k[case_i]
        let gs = group_sizes[case_i]
        let x = Vec.with_capacity<f32>(m * k)
        for i in 0u64..(m * k) {{
            x.push(((i * 19u64 + 7u64) % 67u64).to_f32() / 33.5f32 - 1.0f32)
        }}
        let w = Vec.with_capacity<f32>(n * k)
        for i in 0u64..(n * k) {{
            w.push((((i * 29u64 + 13u64) % 97u64).to_f32() / 48.5f32 - 1.0f32) * 0.4f32)
        }}
        let q8 = marrow_core.quantize_int8_per_channel(w.view_of(), n, k) catch {{ _ => {{ return 21u8 }} }}
        let q4 = marrow_core.quantize_int4_groupwise(w.view_of(), n, k, gs) catch {{ _ => {{ return 22u8 }} }}
        let cpu_i8 = Vec.with_capacity<f32>(m * n)
        let cpu_i4 = Vec.with_capacity<f32>(m * n)
        let gpu_i8 = Vec.with_capacity<f32>(m * n)
        let gpu_i4 = Vec.with_capacity<f32>(m * n)
        for _i in 0u64..(m * n) {{
            cpu_i8.push(0.0f32)
            cpu_i4.push(0.0f32)
            gpu_i8.push(0.0f32)
            gpu_i4.push(0.0f32)
        }}
        marrow_core.quant_gemm_i8_simd_f32(x.view_of(), q8.qdata.view_of(), q8.scales.view_of(), m, n, k, mut cpu_i8.view_of_mut()) catch {{ _ => {{ return 23u8 }} }}
        marrow_core.quant_gemm_i4_simd_f32(x.view_of(), q4.packed.view_of(), q4.scales.view_of(), q4.zeros.view_of(), m, n, k, gs, mut cpu_i4.view_of_mut()) catch {{ _ => {{ return 24u8 }} }}

        let d_x = 0u64
        let d_y = 0u64
        let d_q8 = 0u64
        let d_s8 = 0u64
        let d_q4 = 0u64
        let d_s4 = 0u64
        let d_z4 = 0u64
        if {SYS}.alloc(m * k * 4u64, mut d_x) != 0i32 {{ return 25u8 }}
        if {SYS}.alloc(m * n * 4u64, mut d_y) != 0i32 {{ return 25u8 }}
        if {SYS}.alloc(q8.qdata.len(), mut d_q8) != 0i32 {{ return 25u8 }}
        if {SYS}.alloc(q8.scales.len() * 4u64, mut d_s8) != 0i32 {{ return 25u8 }}
        if {SYS}.alloc(q4.packed.len(), mut d_q4) != 0i32 {{ return 25u8 }}
        if {SYS}.alloc(q4.scales.len() * 4u64, mut d_s4) != 0i32 {{ return 25u8 }}
        if {SYS}.alloc(q4.zeros.len() * 4u64, mut d_z4) != 0i32 {{ return 25u8 }}

        if {SYS}.h2d_f32(d_x, x.view_of(), m * k) != 0i32 {{ return 26u8 }}
        if {SYS}.h2d_bytes(d_q8, q8.qdata.view_of(), q8.qdata.len()) != 0i32 {{ return 26u8 }}
        if {SYS}.h2d_f32(d_s8, q8.scales.view_of(), q8.scales.len()) != 0i32 {{ return 26u8 }}
        if {SYS}.h2d_bytes(d_q4, q4.packed.view_of(), q4.packed.len()) != 0i32 {{ return 26u8 }}
        if {SYS}.h2d_f32(d_s4, q4.scales.view_of(), q4.scales.len()) != 0i32 {{ return 26u8 }}
        if {SYS}.h2d_f32(d_z4, q4.zeros.view_of(), q4.zeros.len()) != 0i32 {{ return 26u8 }}

        if {SYS}.q8_gemm_f32(d_x, d_q8, d_s8, d_y, m, n, k, 0i32) != 0i32 {{ return 27u8 }}
        {sync_call}
        if {SYS}.d2h_f32(mut gpu_i8.view_of_mut(), d_y, m * n) != 0i32 {{ return 28u8 }}

        if {SYS}.q4_gemm_f32(d_x, d_q4, d_s4, d_z4, d_y, m, n, k, gs, 0i32) != 0i32 {{ return 29u8 }}
        {sync_call}
        if {SYS}.d2h_f32(mut gpu_i4.view_of_mut(), d_y, m * n) != 0i32 {{ return 30u8 }}

        {SYS}.free(d_x)
        {SYS}.free(d_y)
        {SYS}.free(d_q8)
        {SYS}.free(d_s8)
        {SYS}.free(d_q4)
        {SYS}.free(d_s4)
        {SYS}.free(d_z4)

        let diff8 = max_abs_diff(cpu_i8.view_of(), gpu_i8.view_of())
        let diff4 = max_abs_diff(cpu_i4.view_of(), gpu_i4.view_of())
        if diff8 > worst_i8 {{ worst_i8 = diff8 }}
        if diff4 > worst_i4 {{ worst_i4 = diff4 }}
        if !(diff8 < 1e-4f32) || !(diff4 < 1e-4f32) {{
            std.sys.Stdio.eprintln("GEMM parity failed case=${{case_i}} diff8=${{diff8}} diff4=${{diff4}}")
            return 31u8
        }}
    }}
    let msg = "GEMM_PARITY_OK backend={BACKEND} max_diff_i8="
    std.text.push_f64(mut msg, worst_i8.to_f64(), 7u8)
    msg.push(" max_diff_i4=")
    std.text.push_f64(mut msg, worst_i4.to_f64(), 7u8)
    msg.push("\n")
    std.sys.Stdio.write_out(msg) catch {{ _ => {{}} }}
    0u8
}}

pub fn main() -> u8 needs {{ std.sys.Stdio, std.sys.Env }} {{
    provide {{ marrow_core.Backend.CpuSimd, {SYS}, {GPU}_nn.DecoderInfer }} {{
        {init}
        let args = std.os.args()
        let cmd = args[{arg_off}]
        let before = {SYS}.live_allocs()
        if cmd == "verify" {{
            let gemm_rc = verify_standalone_gpu_gemm()
            if gemm_rc != 0u8 {{ return gemm_rc }}
            if {SYS}.live_allocs() != before {{
                std.sys.Stdio.eprintln("LEAK after standalone GEMM")
                return 32u8
            }}
            verify_end_to_end_quant_decode() catch {{
                err => {{
                    std.sys.Stdio.eprintln(std.text.show(err))
                    return 33u8
                }}
            }}
            if {SYS}.live_allocs() != before {{
                std.sys.Stdio.eprintln("LEAK after quant decode verify")
                return 34u8
            }}
            std.sys.Stdio.write_out("QUANT_VERIFY_OK live_allocs=0\n") catch {{ _ => {{}} }}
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
            let gs = parse_u64_arg(args[{arg_off} + 10u64])
            bench_quant_mode(depth, dim, hidden, heads, kv_heads, vocab, prompt_len, gen_len, mode, gs, 2u64, 8u64) catch {{
                err => {{
                    std.sys.Stdio.eprintln(std.text.show(err))
                    return 35u8
                }}
            }}
            if {SYS}.live_allocs() != before {{
                std.sys.Stdio.eprintln("LEAK after quant bench")
                return 36u8
            }}
            return 0u8
        }}
        return 39u8
    }}
}}
"""


def build_runner(workspace: Path) -> Path:
    packages = ["marrow_core", "marrow_autograd", "marrow_optim", "marrow_nn", "marrow_io", GPU, GPU + "_nn"]
    for package in packages:
        shutil.copytree(
            ROOT / "pkg" / package,
            workspace / "pkg" / package,
            ignore=shutil.ignore_patterns("workspace.blood", "kernels", "*.metal", "nax_bench.m"),
        )
    shutil.copy2(ROOT / "package.lock", workspace / "package.lock")
    members = ",\n".join(f'        "pkg/{package}"' for package in packages)
    (workspace / "workspace.blood").write_text(
        "Workspace {\n    members: [\n" + members + ',\n        "app",\n    ]\n}\n',
        encoding="utf-8",
    )
    app = workspace / "app"
    app.mkdir()
    (app / "package.blood").write_text(
        f"""Package {{
    name: "gpu_quant_verify"
    version: "0.3.11"
    entry: "gpu_quant_verify.main"
    caps: [.Stdio, .Env]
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
    shutil.copy2(ROOT / "tests" / "gpu_quant_verify.blood", app / "gpu_quant_verify.blood")
    (app / "main.blood").write_text(driver_source(), encoding="utf-8")
    executable = workspace / ("gpu_quant_verify.exe" if os.name == "nt" else "gpu_quant_verify")
    subprocess.run(
        [os.environ.get("BLOOD_BIN", "blood"), "build", "gpu_quant_verify.main", "--release", "-o", str(executable)],
        cwd=workspace,
        check=True,
    )
    return executable


def run_exe(executable: Path, cli_args: list[str]) -> str:
    command = [str(executable)]
    if BACKEND == "cuda":
        command.append(str(CUBIN))
    command.extend(cli_args)
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"Command failed ({completed.returncode}): {command}\nSTDERR:\n{completed.stderr}\nSTDOUT:\n{completed.stdout}"
        )
    return completed.stdout


def parse_kv_line(output: str, prefix: str) -> dict[str, str]:
    for line in output.splitlines():
        if line.startswith(prefix + " "):
            return dict(item.split("=", 1) for item in line.split()[1:])
    raise RuntimeError(f"Missing {prefix} line in output:\n{output}")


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

    with tempfile.TemporaryDirectory(dir=BUILD, prefix="quant-bench-") as work:
        executable = build_runner(Path(work))

        verify_output = run_exe(executable, ["verify"])
        print(verify_output.strip())
        receipt["gemm_parity"] = parse_kv_line(verify_output, "GEMM_PARITY_OK")
        receipt["decode_parity"] = parse_kv_line(verify_output, "DECODE_PARITY_OK")

        if not args.skip_bench:
            workloads = [
                ("llama_8l_d768", 8, 768, 2048, 12, 4, 8192, 64, 128),
                ("llama_12l_d1024", 12, 1024, 2816, 16, 4, 8192, 64, 128),
            ]
            modes = [
                ("f32", 0),
                ("fp16", 0),
                ("int8", 0),
                ("int4_g64", 64),
            ]
            bench_table: dict = {}
            for workload_name, depth, dim, hidden, heads, kv_heads, vocab, prompt_len, gen_len in workloads:
                workload_rows: dict = {}
                for mode_label, group_size in modes:
                    mode_arg = "int4" if mode_label.startswith("int4") else mode_label
                    bench_output = run_exe(
                        executable,
                        [
                            "bench",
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
                    )
                    parsed = parse_kv_line(bench_output, "QBENCH")
                    entry = {
                        "weight_bytes": int(parsed["weight_bytes"]),
                        "kv_bytes": int(parsed["kv_bytes"]),
                        "prefill_ms": float(parsed["prefill_ms"]),
                        "decode_ms": float(parsed["decode_ms"]),
                        "decode_tok_s": float(parsed["decode_tok_s"]),
                        "hash": int(parsed["hash"]),
                    }
                    workload_rows[mode_label] = entry
                fp16_bytes = workload_rows["fp16"]["weight_bytes"]
                fp16_tok_s = workload_rows["fp16"]["decode_tok_s"]
                for mode_label, entry in workload_rows.items():
                    mem_ratio = entry["weight_bytes"] / fp16_bytes
                    speed_ratio = entry["decode_tok_s"] / fp16_tok_s
                    entry["mem_vs_fp16"] = round(mem_ratio, 3)
                    entry["speed_vs_fp16"] = round(speed_ratio, 3)
                    print(
                        f"[{workload_name} {mode_label:8s}] {entry['decode_tok_s']:7.2f} tok/s "
                        f"({speed_ratio:.2f}x FP16) | wt={entry['weight_bytes']/1e6:6.2f} MB ({mem_ratio:.2f}x FP16) | "
                        f"prefill={entry['prefill_ms']:.2f} ms"
                    )
                bench_table[workload_name] = workload_rows
            receipt["benchmarks"] = bench_table

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"Saved receipt to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
