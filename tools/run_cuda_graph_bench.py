"""Build and run live RTX 3060 device-resident CUDAGraph benchmarks (F32 / TF32 / FP16) on real models."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = REPO_ROOT / "build" / "real_models"
CG_WS = REPO_ROOT / "build" / "cuda_graph_ws"
GRAPH_CUBIN = REPO_ROOT / "build" / "marrow_cuda_graph_ops.cubin"
PC_RECEIPT = REPO_ROOT / "results" / "real-model-benchmarks-pc.json"


def build_cg_runner() -> Path:
    blood_exe = shutil.which("blood.exe") or r"D:\tools\blood-0.0.22\bin\blood.exe"
    if CG_WS.exists():
        shutil.rmtree(CG_WS)
    (CG_WS / "pkg").mkdir(parents=True, exist_ok=True)
    for pkg_name in ("marrow_core", "marrow_io"):
        shutil.copytree(REPO_ROOT / "pkg" / pkg_name, CG_WS / "pkg" / pkg_name)
    shutil.copytree(
        REPO_ROOT / "pkg" / "marrow_cuda",
        CG_WS / "pkg" / "marrow_cuda",
        ignore=shutil.ignore_patterns("kernels", "workspace.blood"),
    )
    if (REPO_ROOT / "package.lock").exists():
        shutil.copy2(REPO_ROOT / "package.lock", CG_WS / "package.lock")

    app_dir = CG_WS / "app"
    app_dir.mkdir(parents=True, exist_ok=True)
    (app_dir / "package.blood").write_text(
        '/// Device-resident CUDAGraph benchmark runner.\n'
        'Package {\n'
        '    name: "cg_bench"\n'
        '    version: "0.1.0"\n'
        '    entry: "cg_bench.main"\n'
        '    caps: [.Fs, .Stdio, .Env]\n'
        '    deps: [\n'
        '        Dep { name: "marrow_core" }\n'
        '        Dep { name: "marrow_io" }\n'
        '        Dep { name: "marrow_cuda", allow_ffi: true }\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    (app_dir / "main.blood").write_text(
        '/// CLI: cg_bench <model.pt2> <input.npy> <out.npy> <cubin> <dtype_mode> <warmup> <iters>\n'
        'namespace cg_bench\n\n'
        'fn parse_i32_arg(text: str, fallback: i32) -> i32 {\n'
        '    let bytes = std.bytes.of_str(text)\n'
        '    if bytes.is_empty() { return fallback }\n'
        '    let acc: i32 = 0i32\n'
        '    for i in 0u64..bytes.len() {\n'
        '        let ch = bytes[i]\n'
        '        if ch < 48u8 || ch > 57u8 { return fallback }\n'
        '        acc = acc * 10i32 + (ch - 48u8).to_i32()\n'
        '    }\n'
        '    acc\n'
        '}\n\n'
        'pub fn main() -> u8 needs { std.sys.Fs, std.sys.Stdio, std.sys.Env } {\n'
        '    let args = std.os.args()\n'
        '    if args.len() < 7u64 {\n'
        '        std.sys.Stdio.eprintln("usage: cg_bench <model.pt2> <in.npy> <out.npy> <cubin> <dtype_mode> <warmup> <iters>")\n'
        '        return 2u8\n'
        '    }\n'
        '    let model_path = args[0u64].clone()\n'
        '    let in_path = args[1u64].clone()\n'
        '    let out_path = args[2u64].clone()\n'
        '    let cubin_path = args[3u64].clone()\n'
        '    let dtype_mode = parse_i32_arg(args[4u64].clone(), 0i32)\n'
        '    let warmup = parse_i32_arg(args[5u64].clone(), 3i32)\n'
        '    let iters = parse_i32_arg(args[6u64].clone(), 10i32)\n'
        '    let archive_bytes = std.sys.Fs.read(model_path) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 3u8 } }\n'
        '    let in_bytes = std.sys.Fs.read(in_path) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 4u8 } }\n'
        '    let ctx = marrow_core.Context.default(0u64)\n'
        '    let prog = marrow_io.Pt2Program.load(mut ctx, archive_bytes.view_of(), true) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 5u8 } }\n'
        '    let inp = marrow_io.read_npy_tensor(mut ctx, in_bytes.view_of(), true) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 6u8 } }\n'
        '    let res = provide { marrow_core.Backend.CpuSimd, marrow_cuda.CudaGraphSys } {\n'
        '        marrow_cuda.run_pt2_cuda_graph(prog, mut ctx, [inp], cubin_path, dtype_mode, warmup, iters) catch {\n'
        '            err => { std.sys.Stdio.eprintln(std.text.show(err)); return 7u8 }\n'
        '        }\n'
        '    }\n'
        '    let out_shape = [res.output.len()]\n'
        '    let out_t = ctx.from_f32_slice(res.output.view_of(), out_shape, false) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 8u8 } }\n'
        '    let npy_out = marrow_io.write_npy_tensor(ctx, out_t) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 9u8 } }\n'
        '    std.sys.Fs.write_atomic(out_path, npy_out.view_of()) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 10u8 } }\n'
        '    let med_s = ""\n'
        '    let min_s = ""\n'
        '    std.text.push_f64(mut med_s, res.median_ms, 4u8)\n'
        '    std.text.push_f64(mut min_s, res.min_ms, 4u8)\n'
        '    let used_i: i32 = if res.used_cuda_graph { 1i32 } else { 0i32 }\n'
        '    std.sys.Stdio.write_out("{\\"median_ms\\":${med_s},\\"min_ms\\":${min_s},\\"used_cuda_graph\\":${used_i},\\"arena_bytes\\":${res.arena_bytes}}\\n") catch { err => { std.sys.Stdio.eprintln(std.text.show(err)) } }\n'
        '    0u8\n'
        '}\n',
        encoding="utf-8",
    )
    (CG_WS / "workspace.blood").write_text(
        'Workspace {\n'
        '    members: [\n'
        '        "pkg/marrow_core",\n'
        '        "pkg/marrow_io",\n'
        '        "pkg/marrow_cuda",\n'
        '        "app",\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    out_exe = CG_WS / "cg_bench.exe"
    proc = subprocess.run([blood_exe, "build", "cg_bench.main", "--release", "-o", str(out_exe)], cwd=str(CG_WS), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"Failed building cg_bench:\n{proc.stdout}\n{proc.stderr}")
    return out_exe


def compare(actual_path: Path, ref_path: Path) -> dict:
    actual = np.load(actual_path).astype(np.float32).reshape(-1)
    ref = np.load(ref_path).astype(np.float32).reshape(-1)
    diff = np.abs(actual - ref)
    a64 = actual.astype(np.float64)
    r64 = ref.astype(np.float64)
    denom = float(np.linalg.norm(a64) * np.linalg.norm(r64))
    cos = float(np.dot(a64, r64) / denom) if denom > 0.0 else 0.0
    return {"max_abs_diff": float(diff.max()), "cosine_sim": cos}


def main() -> int:
    if not GRAPH_CUBIN.exists():
        print("Missing build/marrow_cuda_graph_ops.cubin")
        return 2
    exe = build_cg_runner()
    models = [
        ("bge_small_en_v1_5", "bge_small_en_v1_5.pt2", "bge_input_ids.npy", "bge_ref_out.npy", 128, "tok/s", 1e-4),
        ("llama_85m_prefill", "llama_85m_prefill.pt2", "llama_input_ids.npy", "llama_ref_out.npy", 128, "tok/s", 1e-3),
        ("resnet18_224", "resnet18_224.pt2", "resnet_input.npy", "resnet_ref_out.npy", 1, "img/s", 1e-3),
    ]
    modes = [(0, "f32"), (1, "tf32"), (2, "fp16")]
    receipt = json.loads(PC_RECEIPT.read_text(encoding="utf-8")) if PC_RECEIPT.exists() else {"benchmarks": {}}
    for model_name, pt2_f, in_f, ref_f, units, unit_label, f32_tol in models:
        receipt["benchmarks"].setdefault(model_name, {})
        for mode_id, mode_label in modes:
            out_npy = WORK_DIR / f"{model_name}_cg_{mode_label}.npy"
            cmd = [
                str(exe),
                str(WORK_DIR / pt2_f),
                str(WORK_DIR / in_f),
                str(out_npy),
                str(GRAPH_CUBIN),
                str(mode_id),
                "5",
                "20",
            ]
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
            if proc.returncode != 0:
                print(f"[FAIL] {model_name} cg_{mode_label}: rc={proc.returncode} {proc.stderr.strip()}")
                receipt["benchmarks"][model_name][f"marrow_cudagraph_{mode_label}"] = {"error": proc.stderr.strip()}
                continue
            stats = json.loads(proc.stdout.strip().splitlines()[-1])
            par = compare(out_npy, WORK_DIR / ref_f)
            tol_ok = (par["max_abs_diff"] < f32_tol and par["cosine_sim"] >= 0.99999) if mode_id == 0 else (par["cosine_sim"] >= 0.999)
            stats["throughput"] = round(units / (stats["median_ms"] / 1000.0), 2)
            stats["unit"] = unit_label
            stats["max_abs_diff"] = par["max_abs_diff"]
            stats["cosine_sim"] = par["cosine_sim"]
            stats["parity_pass"] = tol_ok
            receipt["benchmarks"][model_name][f"marrow_cudagraph_{mode_label}"] = stats
            print(f"[cudagraph:{mode_label}] {model_name}: median={stats['median_ms']:.4f} ms (min={stats['min_ms']:.4f}) ({stats['throughput']} {unit_label}) graph={stats['used_cuda_graph']} arena={stats['arena_bytes']/1024/1024:.2f}MB max_diff={par['max_abs_diff']:.2e} cos={par['cosine_sim']:.7f} pass={tol_ok}")
    PC_RECEIPT.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"Updated {PC_RECEIPT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
