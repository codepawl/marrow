"""Build and run live Apple M5 single-command-buffer Metal executor + Metal 4 NAX benchmarks."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = REPO_ROOT / "build" / "real_models"
MG_WS = REPO_ROOT / "build" / "metal_graph_ws"
MAC_RECEIPT = REPO_ROOT / "results" / "real-model-benchmarks-macos.json"
NAX_RECEIPT = REPO_ROOT / "results" / "phase6-metal4-nax-bench.json"


def find_blood() -> str:
    env_bin = os.environ.get("BLOOD_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    found = shutil.which("blood")
    if found:
        return found
    return str(Path.home() / ".local" / "bin" / "blood")


def build_mg_runner() -> Path:
    blood_exe = find_blood()
    if MG_WS.exists():
        shutil.rmtree(MG_WS)
    (MG_WS / "pkg").mkdir(parents=True, exist_ok=True)
    for pkg_name in ("marrow_core", "marrow_io"):
        shutil.copytree(REPO_ROOT / "pkg" / pkg_name, MG_WS / "pkg" / pkg_name)
    shutil.copytree(
        REPO_ROOT / "pkg" / "marrow_metal",
        MG_WS / "pkg" / "marrow_metal",
        ignore=shutil.ignore_patterns("workspace.blood", "*.metal", "nax_bench.m"),
    )

    app_dir = MG_WS / "app"
    app_dir.mkdir(parents=True, exist_ok=True)
    (app_dir / "package.blood").write_text(
        '/// Device-resident single-command-buffer Metal benchmark runner.\n'
        'Package {\n'
        '    name: "mg_bench"\n'
        '    version: "0.1.0"\n'
        '    entry: "mg_bench.main"\n'
        '    caps: [.Fs, .Stdio, .Env]\n'
        '    deps: [\n'
        '        Dep { name: "marrow_core" }\n'
        '        Dep { name: "marrow_io" }\n'
        '        Dep { name: "marrow_metal", allow_ffi: true }\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    (app_dir / "main.blood").write_text(
        '/// CLI: mg_bench <model.pt2> <input.npy> <out.npy> <dtype_mode> <warmup> <iters>\n'
        'namespace mg_bench\n\n'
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
        '    if args.len() < 6u64 {\n'
        '        std.sys.Stdio.eprintln("usage: mg_bench <model.pt2> <in.npy> <out.npy> <dtype_mode> <warmup> <iters>")\n'
        '        return 2u8\n'
        '    }\n'
        '    let model_path = args[0u64].clone()\n'
        '    let in_path = args[1u64].clone()\n'
        '    let out_path = args[2u64].clone()\n'
        '    let dtype_mode = parse_i32_arg(args[3u64].clone(), 0i32)\n'
        '    let warmup = parse_i32_arg(args[4u64].clone(), 5i32)\n'
        '    let iters = parse_i32_arg(args[5u64].clone(), 20i32)\n'
        '    let archive_bytes = std.sys.Fs.read(model_path) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 3u8 } }\n'
        '    let in_bytes = std.sys.Fs.read(in_path) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 4u8 } }\n'
        '    let ctx = marrow_core.Context.default(0u64)\n'
        '    let prog = marrow_io.Pt2Program.load(mut ctx, archive_bytes.view_of(), true) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 5u8 } }\n'
        '    let inp = marrow_io.read_npy_tensor(mut ctx, in_bytes.view_of(), true) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 6u8 } }\n'
        '    let res = provide { marrow_core.Backend.CpuSimd, marrow_metal.MetalGraphSys } {\n'
        '        marrow_metal.run_pt2_metal_graph(prog, mut ctx, [inp], dtype_mode, warmup, iters) catch {\n'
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
        '    std.sys.Stdio.write_out("{\\"median_ms\\":${med_s},\\"min_ms\\":${min_s},\\"arena_bytes\\":${res.arena_bytes}}\\n") catch { err => { std.sys.Stdio.eprintln(std.text.show(err)) } }\n'
        '    0u8\n'
        '}\n',
        encoding="utf-8",
    )
    (MG_WS / "workspace.blood").write_text(
        'Workspace {\n'
        '    members: [\n'
        '        "pkg/marrow_core",\n'
        '        "pkg/marrow_io",\n'
        '        "pkg/marrow_metal",\n'
        '        "app",\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    lock_proc = subprocess.run([blood_exe, "pkg", "lock"], cwd=str(MG_WS), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if lock_proc.returncode != 0:
        raise RuntimeError(f"Failed locking mg_ws:\n{lock_proc.stdout}\n{lock_proc.stderr}")
    out_exe = MG_WS / "mg_bench"
    proc = subprocess.run([blood_exe, "build", "mg_bench.main", "--release", "-o", str(out_exe)], cwd=str(MG_WS), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"Failed building mg_bench:\n{proc.stdout}\n{proc.stderr}")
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


def run_nax_bench() -> dict:
    nax_dir = REPO_ROOT / "build" / "nax_bench"
    nax_dir.mkdir(parents=True, exist_ok=True)
    metal_src = REPO_ROOT / "pkg" / "marrow_metal" / "marrow_metal4_nax.metal"
    air_out = nax_dir / "nax.air"
    lib_out = nax_dir / "marrow_metal4_nax.metallib"
    bin_out = nax_dir / "nax_bench"
    objc_src = REPO_ROOT / "pkg" / "marrow_metal" / "nax_bench.m"

    c1 = ["xcrun", "-sdk", "macosx", "metal", "-std=metal4.0", "-O3", "-c", str(metal_src), "-o", str(air_out)]
    p1 = subprocess.run(c1, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p1.returncode != 0:
        return {"error": f"metal compile failed: {p1.stderr.strip()}"}
    c2 = ["xcrun", "-sdk", "macosx", "metallib", str(air_out), "-o", str(lib_out)]
    p2 = subprocess.run(c2, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p2.returncode != 0:
        return {"error": f"metallib failed: {p2.stderr.strip()}"}
    c3 = [
        "clang", "-fobjc-arc", "-O3",
        "-framework", "Foundation",
        "-framework", "Metal",
        "-framework", "MetalPerformanceShaders",
        str(objc_src), "-o", str(bin_out),
    ]
    p3 = subprocess.run(c3, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p3.returncode != 0:
        return {"error": f"clang nax_bench failed: {p3.stderr.strip()}"}
    p4 = subprocess.run([str(bin_out), str(lib_out)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p4.returncode != 0:
        return {"error": f"nax_bench run failed: {p4.stderr.strip()}"}
    if p4.stderr.strip():
        print(f"[nax_bench stderr] {p4.stderr.strip()}")
    return json.loads(p4.stdout)


def bench_pytorch_mps_fp16() -> dict:
    try:
        import torch
        import torchvision.models as tv_models
    except Exception as exc:
        return {"error": str(exc)}
    if not torch.backends.mps.is_available():
        return {"error": "mps unavailable"}
    results: dict = {}

    try:
        from transformers import AutoModel
        bge_model = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5").eval().to("mps", dtype=torch.float16)
        ids = torch.from_numpy(np.load(WORK_DIR / "bge_input_ids.npy")).to("mps")
        with torch.no_grad():
            for _ in range(5):
                _ = bge_model(ids)
            torch.mps.synchronize()
            times = []
            for _ in range(20):
                t0 = time.perf_counter()
                _ = bge_model(ids)
                torch.mps.synchronize()
                times.append((time.perf_counter() - t0) * 1000.0)
        times.sort()
        results["bge_small_en_v1_5"] = {"median_ms": round(times[len(times) // 2], 4), "min_ms": round(times[0], 4)}
    except Exception as exc:
        results["bge_small_en_v1_5"] = {"error": str(exc)}

    try:
        resnet_model = tv_models.resnet18(weights=None).eval().to("mps", dtype=torch.float16)
        x = torch.from_numpy(np.load(WORK_DIR / "resnet_input.npy")).to("mps", dtype=torch.float16)
        with torch.no_grad():
            for _ in range(5):
                _ = resnet_model(x)
            torch.mps.synchronize()
            times = []
            for _ in range(20):
                t0 = time.perf_counter()
                _ = resnet_model(x)
                torch.mps.synchronize()
                times.append((time.perf_counter() - t0) * 1000.0)
        times.sort()
        results["resnet18_224"] = {"median_ms": round(times[len(times) // 2], 4), "min_ms": round(times[0], 4)}
    except Exception as exc:
        results["resnet18_224"] = {"error": str(exc)}

    return results


def main() -> int:
    exe = build_mg_runner()
    models = [
        ("bge_small_en_v1_5", "bge_small_en_v1_5.pt2", "bge_input_ids.npy", "bge_ref_out.npy", 128, "tok/s", 1e-4),
        ("llama_85m_prefill", "llama_85m_prefill.pt2", "llama_input_ids.npy", "llama_ref_out.npy", 128, "tok/s", 1e-3),
        ("resnet18_224", "resnet18_224.pt2", "resnet_input.npy", "resnet_ref_out.npy", 1, "img/s", 1e-3),
    ]
    modes = [(0, "f32"), (1, "fp16")]
    receipt = json.loads(MAC_RECEIPT.read_text(encoding="utf-8")) if MAC_RECEIPT.exists() else {"benchmarks": {}}
    for model_name, pt2_f, in_f, ref_f, units, unit_label, f32_tol in models:
        receipt["benchmarks"].setdefault(model_name, {})
        for mode_id, mode_label in modes:
            out_npy = WORK_DIR / f"{model_name}_mg_{mode_label}.npy"
            cmd = [
                str(exe),
                str(WORK_DIR / pt2_f),
                str(WORK_DIR / in_f),
                str(out_npy),
                str(mode_id),
                "5",
                "20",
            ]
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
            if proc.returncode != 0:
                print(f"[FAIL] {model_name} mg_{mode_label}: rc={proc.returncode} {proc.stderr.strip()}")
                receipt["benchmarks"][model_name][f"marrow_metalgraph_{mode_label}"] = {"error": proc.stderr.strip()}
                continue
            stats = json.loads(proc.stdout.strip().splitlines()[-1])
            par = compare(out_npy, WORK_DIR / ref_f)
            tol_ok = (par["max_abs_diff"] < f32_tol and par["cosine_sim"] >= 0.99999) if mode_id == 0 else (par["cosine_sim"] >= 0.999)
            stats["throughput"] = round(units / (stats["median_ms"] / 1000.0), 2)
            stats["unit"] = unit_label
            stats["max_abs_diff"] = par["max_abs_diff"]
            stats["cosine_sim"] = par["cosine_sim"]
            stats["parity_pass"] = tol_ok
            receipt["benchmarks"][model_name][f"marrow_metalgraph_{mode_label}"] = stats
            print(f"[metalgraph:{mode_label}] {model_name}: median={stats['median_ms']:.4f} ms (min={stats['min_ms']:.4f}) ({stats['throughput']} {unit_label}) arena={stats['arena_bytes']/1024/1024:.2f}MB max_diff={par['max_abs_diff']:.2e} cos={par['cosine_sim']:.7f} pass={tol_ok}")

    mps_fp16 = bench_pytorch_mps_fp16()
    print(f"[pytorch_mps_fp16] {json.dumps(mps_fp16)}")
    receipt["pytorch_mps_fp16"] = mps_fp16

    MAC_RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    MAC_RECEIPT.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"Updated {MAC_RECEIPT}")

    nax_res = run_nax_bench()
    NAX_RECEIPT.write_text(json.dumps(nax_res, indent=2), encoding="utf-8")
    print(f"[nax_bench] {json.dumps(nax_res, indent=2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
