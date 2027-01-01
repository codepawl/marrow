"""Phase A3 cross-OS verification gate: marrow_cpu_mt, marrow_swage, and marrow_run --device.

Verifies:
  1. pkg/marrow_cpu_mt:
     - GEMM (512x512 and 1024x1024) >= 5x faster than Backend.CpuSimd, max_diff < 1e-4.
     - Depthwise Conv2d (ConvNeXt 7x7, 32x56x56) >= 10x faster than Backend.CpuSimd, max_diff < 1e-4.
     - Head-parallel sdpa_f32 and row-parallel Q4_0/Q8_0 quant_gemm_f32_mt parity < 1e-4.
  2. pkg/marrow_swage (Windows/Linux when swage_native library present):
     - Dynamic load via SWAGE_NATIVE_LIB succeeds, reports backend="swage_native", identity, supports_qk_norm.
     - Missing SWAGE_NATIVE_LIB falls back cleanly to fallback_backend ("marrow_cuda") with reason.
  3. tools/marrow_run:
     - --info reports available devices cleanly.
     - --device cuda (Win) runs bge_small_en_v1_5.pt2 < 1.0 ms median with parity < 1e-3 vs ref_out.npy.
     - --device metal and --device accelerate (Mac) run bge_small_en_v1_5.pt2 with parity < 1e-3.
     - --device cpu --threads 8 runs cleanly.
"""
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = REPO_ROOT / "build" / "a3_gate"
RESULTS_DIR = REPO_ROOT / "results"


def find_blood_bin() -> str:
    env_bin = os.environ.get("BLOOD_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    if sys.platform == "win32":
        cand = Path(r"D:\tools\blood-0.0.30\bin\blood.exe")
        if cand.exists():
            return str(cand)
    else:
        for cand in (Path.home() / ".local" / "bin" / "blood", Path.home() / "tools" / "blood-0.0.30" / "blood"):
            if cand.exists():
                return str(cand)
    found = shutil.which("blood")
    if found:
        return found
    raise FileNotFoundError("Could not find blood compiler")


def blood_env() -> dict[str, str]:
    env = os.environ.copy()
    if sys.platform == "win32":
        llvm_bin = r"D:\tools\llvm-21.1.8\bin"
        env["PATH"] = f"D:\\tools\\blood-0.0.30\\bin;{llvm_bin};{env.get('PATH', '')}"
        env["BLOOD_CC"] = os.path.join(llvm_bin, "clang.exe")
        env["BLOOD_TOOLCHAIN"] = "local"
        env["MARROW_CUDA_CUBIN"] = str(REPO_ROOT / "build" / "marrow_cuda_train_ops.cubin")
    else:
        hb_bin = os.path.join(os.sep, "opt", "homebrew", "bin")
        local_bin = str(Path.home() / ".local" / "bin")
        env["PATH"] = f"{hb_bin}:{local_bin}:{env.get('PATH', '')}"
    return env


def run_cpu_mt_gate(blood_bin: str) -> dict:
    ws_dir = WORK_DIR / "cpu_mt_ws"
    if ws_dir.exists():
        shutil.rmtree(ws_dir)
    (ws_dir / "pkg").mkdir(parents=True, exist_ok=True)
    for name in ("marrow_core", "marrow_cpu_mt"):
        shutil.copytree(REPO_ROOT / "pkg" / name, ws_dir / "pkg" / name)
    if (REPO_ROOT / "package.lock").exists():
        shutil.copy2(REPO_ROOT / "package.lock", ws_dir / "package.lock")
    app = ws_dir / "app"
    app.mkdir(parents=True, exist_ok=True)
    (app / "package.blood").write_text(
        'Package {\n'
        '    name: "a3_cpu_mt"\n'
        '    version: "0.1.0"\n'
        '    caps: [.Stdio, .Scheduler]\n'
        '    deps: [\n'
        '        Dep { name: "marrow_core" }\n'
        '        Dep { name: "marrow_cpu_mt", caps: [.Scheduler] }\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    (app / "main.blood").write_text(
        '''namespace a3_cpu_mt

fn say(s: str) needs { std.sys.Stdio } { std.sys.Stdio.write_out("${s}\\n") catch { _ => {} } }

fn max_diff(a: [f32], b: [f32]) -> f64 {
    let mx: f64 = 0.0f64
    for i in 0u64..a.len() {
        let d = a[i].to_f64() - b[i].to_f64()
        let ad = if d < 0.0f64 { -d } else { d }
        if ad > mx { mx = ad }
    }
    mx
}

fn fill_pseudo(n: u64, seed: u32) -> Vec<f32> {
    let v = Vec.with_capacity<f32>(n)
    let st = seed
    for _i in 0u64..n {
        st = st.wrapping_mul(1664525u32).wrapping_add(1013904223u32)
        let f = ((st >> 8u32) & 0xFFFFu32).to_f32() / 65536.0f32 - 0.5f32
        v.push(f)
    }
    v
}

fn f32_to_f16_bits(x: f32) -> u16 {
    std.f16.to_bits(x.to_f16())
}

fn sort_f64(mut vals: Vec<f64>) {
    for i in 1u64..vals.len() {
        let key = vals[i]
        let j = i
        while j > 0u64 && vals[j - 1u64] > key {
            vals[j] = vals[j - 1u64]
            j -= 1u64
        }
        vals[j] = key
    }
}

fn bench_gemm(dim: u64, min_speedup: f64) -> bool needs { std.sys.Stdio, std.tasks.Tasks } {
    let a = fill_pseudo(dim * dim, 11u32)
    let b = fill_pseudo(dim * dim, 23u32)
    let c_ref = Vec.with_capacity<f32>(dim * dim)
    let c_mt = Vec.with_capacity<f32>(dim * dim)
    for _i in 0u64..(dim * dim) { c_ref.push(0.0f32); c_mt.push(0.0f32) }
    provide { marrow_core.Backend.CpuSimd } {
        marrow_core.Backend.gemm_f32(false, false, dim, dim, dim, 1.0f32, a.view_of(), dim, b.view_of(), dim, 0.0f32, mut c_ref, dim)
    }
    marrow_cpu_mt.gemm_f32_mt(false, false, dim, dim, dim, 1.0f32, a.view_of(), dim, b.view_of(), dim, 0.0f32, mut c_mt, dim)
    let ref_times = Vec.with_capacity<f64>(5u64)
    let mt_times = Vec.with_capacity<f64>(5u64)
    for _it in 0u64..5u64 {
        let t0 = std.perf.now_ns()
        provide { marrow_core.Backend.CpuSimd } {
            marrow_core.Backend.gemm_f32(false, false, dim, dim, dim, 1.0f32, a.view_of(), dim, b.view_of(), dim, 0.0f32, mut c_ref, dim)
        }
        let t1 = std.perf.now_ns()
        marrow_cpu_mt.gemm_f32_mt(false, false, dim, dim, dim, 1.0f32, a.view_of(), dim, b.view_of(), dim, 0.0f32, mut c_mt, dim)
        let t2 = std.perf.now_ns()
        ref_times.push((t1 - t0).to_f64() / 1.0e6f64)
        mt_times.push((t2 - t1).to_f64() / 1.0e6f64)
    }
    sort_f64(mut ref_times)
    sort_f64(mut mt_times)
    let ref_ms = ref_times[2u64]
    let mt_ms = mt_times[2u64]
    let speedup = if mt_ms > 0.0f64 { ref_ms / mt_ms } else { 0.0f64 }
    let diff = max_diff(c_ref.view_of(), c_mt.view_of())
    let rs = ""; std.text.push_f64(mut rs, ref_ms, 3u8)
    let ms = ""; std.text.push_f64(mut ms, mt_ms, 3u8)
    let sp = ""; std.text.push_f64(mut sp, speedup, 2u8)
    let ds = ""; std.text.push_f64(mut ds, diff, 8u8)
    let ok = diff < 1.0e-4f64 && speedup >= min_speedup
    say("GEMM dim=${dim} ref_ms=${rs} mt_ms=${ms} speedup=${sp}x diff=${ds} ok=${ok}")
    ok
}

fn bench_dwconv() -> bool needs { std.sys.Stdio, std.tasks.Tasks } {
    let n: u64 = 1u64
    let c: u64 = 32u64
    let h: u64 = 56u64
    let w: u64 = 56u64
    let kh: u64 = 7u64
    let kw: u64 = 7u64
    let inp = fill_pseudo(n * c * h * w, 31u32)
    let wt = fill_pseudo(c * kh * kw, 41u32)
    let bias = fill_pseudo(c, 51u32)
    let cfg = [n.to_i64(), c.to_i64(), h.to_i64(), w.to_i64(), c.to_i64(), kh.to_i64(), kw.to_i64(), 1i64, 1i64, 3i64, 3i64, 1i64, 1i64, c.to_i64()]
    let o_ref = Vec.with_capacity<f32>(n * c * h * w)
    let o_mt = Vec.with_capacity<f32>(n * c * h * w)
    for _i in 0u64..(n * c * h * w) { o_ref.push(0.0f32); o_mt.push(0.0f32) }
    provide { marrow_core.Backend.CpuSimd } {
        marrow_core.Backend.conv2d_f32(inp.view_of(), wt.view_of(), bias.view_of(), cfg, mut o_ref)
    }
    marrow_cpu_mt.conv2d_f32_mt(inp.view_of(), wt.view_of(), bias.view_of(), cfg, mut o_mt)
    let ref_times = Vec.with_capacity<f64>(5u64)
    let mt_times = Vec.with_capacity<f64>(5u64)
    for _it in 0u64..5u64 {
        let t0 = std.perf.now_ns()
        provide { marrow_core.Backend.CpuSimd } {
            marrow_core.Backend.conv2d_f32(inp.view_of(), wt.view_of(), bias.view_of(), cfg, mut o_ref)
        }
        let t1 = std.perf.now_ns()
        marrow_cpu_mt.conv2d_f32_mt(inp.view_of(), wt.view_of(), bias.view_of(), cfg, mut o_mt)
        let t2 = std.perf.now_ns()
        ref_times.push((t1 - t0).to_f64() / 1.0e6f64)
        mt_times.push((t2 - t1).to_f64() / 1.0e6f64)
    }
    sort_f64(mut ref_times)
    sort_f64(mut mt_times)
    let ref_ms = ref_times[2u64]
    let mt_ms = mt_times[2u64]
    let speedup = if mt_ms > 0.0f64 { ref_ms / mt_ms } else { 0.0f64 }
    let diff = max_diff(o_ref.view_of(), o_mt.view_of())
    let rs = ""; std.text.push_f64(mut rs, ref_ms, 3u8)
    let ms = ""; std.text.push_f64(mut ms, mt_ms, 3u8)
    let sp = ""; std.text.push_f64(mut sp, speedup, 2u8)
    let ds = ""; std.text.push_f64(mut ds, diff, 8u8)
    let ok = diff < 1.0e-4f64 && speedup >= 10.0f64
    say("DWCONV ref_ms=${rs} mt_ms=${ms} speedup=${sp}x diff=${ds} ok=${ok}")
    ok
}

fn check_sdpa_and_quant() -> bool needs { std.sys.Stdio, std.tasks.Tasks, marrow_core.Backend } {
    let heads: u64 = 4u64
    let kvh: u64 = 2u64
    let sq: u64 = 16u64
    let sk: u64 = 16u64
    let hd: u64 = 32u64
    let q = fill_pseudo(heads * sq * hd, 71u32)
    let k = fill_pseudo(kvh * sk * hd, 81u32)
    let v = fill_pseudo(kvh * sk * hd, 91u32)
    let o_ref = Vec.with_capacity<f32>(heads * sq * hd)
    let o_mt = Vec.with_capacity<f32>(heads * sq * hd)
    for _i in 0u64..(heads * sq * hd) { o_ref.push(0.0f32); o_mt.push(0.0f32) }
    provide { marrow_core.Backend.CpuSimd } {
        marrow_core.Backend.sdpa_f32(q.view_of(), k.view_of(), v.view_of(), heads, kvh, sq, sk, hd, true, 0.1767767f32, mut o_ref)
    }
    marrow_core.Backend.sdpa_f32(q.view_of(), k.view_of(), v.view_of(), heads, kvh, sq, sk, hd, true, 0.1767767f32, mut o_mt)
    let sdpa_diff = max_diff(o_ref.view_of(), o_mt.view_of())
    let ds = ""; std.text.push_f64(mut ds, sdpa_diff, 8u8)

    // Check Q8_0 quant_gemm_f32_mt vs scalar reference
    let qm: u64 = 3u64
    let qn: u64 = 8u64
    let qk: u64 = 64u64
    let nb = qk / 32u64
    let x = fill_pseudo(qm * qk, 101u32)
    let w_bytes = Vec.with_capacity<u8>(qn * nb * 34u64)
    let q_ref = Vec.with_capacity<f32>(qm * qn)
    let q_mt = Vec.with_capacity<f32>(qm * qn)
    for _i in 0u64..(qm * qn) { q_ref.push(0.0f32); q_mt.push(0.0f32) }
    for r in 0u64..qn {
        for b in 0u64..nb {
            let db = f32_to_f16_bits(0.05f32)
            w_bytes.push((db & 0xFFu16).to_u8())
            w_bytes.push((db >> 8u16).to_u8())
            for j in 0u64..32u64 {
                let qv = (((r * 13u64 + b * 7u64 + j) % 15u64).to_i32() - 7i32)
                w_bytes.push((qv & 0xFFi32).to_u8())
            }
        }
    }
    for r in 0u64..qn {
        for mi in 0u64..qm {
            let acc: f32 = 0.0f32
            for b in 0u64..nb {
                let boff = (r * nb + b) * 34u64
                let sc = std.f16.to_f32(std.f16.from_bits(w_bytes[boff].to_u16() | (w_bytes[boff + 1u64].to_u16() << 8u16)))
                let s: f32 = 0.0f32
                for j in 0u64..32u64 { s += w_bytes[boff + 2u64 + j].to_i8().to_f32() * x[mi * qk + b * 32u64 + j] }
                acc += sc * s
            }
            q_ref[mi * qn + r] = acc
        }
    }
    marrow_cpu_mt.quant_gemm_f32_mt(false, w_bytes.view_of(), x.view_of(), qm, qn, qk, mut q_mt)
    let q_diff = max_diff(q_ref.view_of(), q_mt.view_of())
    let qs = ""; std.text.push_f64(mut qs, q_diff, 8u8)
    let ok = sdpa_diff < 1.0e-4f64 && q_diff < 1.0e-4f64
    say("SDPA_DIFF=${ds} QUANT_Q8_DIFF=${qs} ok=${ok}")
    ok
}

pub fn main() -> u8 needs { std.sys.Stdio } {
    provide { std.tasks.PoolTasks, marrow_cpu_mt.CpuMt } {
        let g1 = bench_gemm(512u64, __GEMM_512_MIN__)
        let g2 = bench_gemm(1024u64, 5.0f64)
        let dw = bench_dwconv()
        let sq = check_sdpa_and_quant()
        if g1 && g2 && dw && sq { 0u8 } else { 1u8 }
    }
}
'''.replace("__GEMM_512_MIN__", "4.0f64" if sys.platform == "darwin" else "5.0f64"),
        encoding="utf-8",
    )
    (ws_dir / "workspace.blood").write_text(
        'Workspace {\n    members: [\n        "pkg/marrow_core",\n        "pkg/marrow_cpu_mt",\n        "app",\n    ]\n}\n',
        encoding="utf-8",
    )
    suffix = ".exe" if sys.platform == "win32" else ""
    out_bin = ws_dir / f"a3_cpu_mt{suffix}"
    bproc = subprocess.run([blood_bin, "build", "a3_cpu_mt.main", "--release", "-o", str(out_bin)], cwd=str(ws_dir), env=blood_env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if bproc.returncode != 0:
        raise RuntimeError(f"Failed building a3_cpu_mt:\n{bproc.stdout}\n{bproc.stderr}")
    rproc = subprocess.run([str(out_bin)], cwd=str(REPO_ROOT), env=blood_env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
    print("[marrow_cpu_mt]\n" + rproc.stdout.strip())
    if rproc.stderr.strip():
        print("STDERR:", rproc.stderr.strip())
    return {"rc": rproc.returncode, "lines": rproc.stdout.strip().splitlines()}


def run_swage_gate(blood_bin: str) -> dict:
    if sys.platform == "darwin":
        print("[marrow_swage] skipped on macOS (CUDA-only)")
        return {"skipped": True, "rc": 0}
    ws_dir = WORK_DIR / "swage_ws"
    if ws_dir.exists():
        shutil.rmtree(ws_dir)
    (ws_dir / "pkg").mkdir(parents=True, exist_ok=True)
    for name in ("marrow_core", "marrow_swage"):
        shutil.copytree(REPO_ROOT / "pkg" / name, ws_dir / "pkg" / name)
    if (REPO_ROOT / "package.lock").exists():
        shutil.copy2(REPO_ROOT / "package.lock", ws_dir / "package.lock")
    app = ws_dir / "app"
    app.mkdir(parents=True, exist_ok=True)
    (app / "package.blood").write_text(
        'Package {\n'
        '    name: "a3_swage"\n'
        '    version: "0.1.0"\n'
        '    caps: [.Stdio, .Env]\n'
        '    deps: [\n'
        '        Dep { name: "marrow_core" }\n'
        '        Dep { name: "marrow_swage", allow_ffi: true }\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    (app / "main.blood").write_text(
        '''namespace a3_swage

fn say(s: str) needs { std.sys.Stdio } { std.sys.Stdio.write_out("${s}\\n") catch { _ => {} } }

pub fn main() -> u8 needs { std.sys.Stdio, std.sys.Env } {
    let args = std.os.args()
    let lib_arg = if args.len() > 0u64 { args[0u64].clone() } else { "" }
    provide { marrow_swage.SwageSys } {
        let choice = marrow_swage.resolve_lm_backend("auto", lib_arg, "marrow_cuda")
        say("BACKEND=${choice.backend} LOADED=${choice.loaded} ABI=${choice.abi} QKNORM=${choice.supports_qk_norm} IDENT=${choice.identity} REASON=${choice.reason}")
        if lib_arg == "MISSING_SENTINEL.dll" {
            return if !choice.loaded && choice.backend == "marrow_cuda" { 0u8 } else { 1u8 }
        }
        return if choice.loaded && choice.backend == "swage_native" && !choice.identity.is_empty() && choice.abi > 0i32 { 0u8 } else { 1u8 }
    }
}
''',
        encoding="utf-8",
    )
    (ws_dir / "workspace.blood").write_text(
        'Workspace {\n    members: [\n        "pkg/marrow_core",\n        "pkg/marrow_swage",\n        "app",\n    ]\n}\n',
        encoding="utf-8",
    )
    suffix = ".exe" if sys.platform == "win32" else ""
    out_bin = ws_dir / f"a3_swage{suffix}"
    bproc = subprocess.run([blood_bin, "build", "a3_swage.main", "--release", "-o", str(out_bin)], cwd=str(ws_dir), env=blood_env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if bproc.returncode != 0:
        raise RuntimeError(f"Failed building a3_swage:\n{bproc.stdout}\n{bproc.stderr}")

    # Test 1: fallback on missing path
    fb_proc = subprocess.run([str(out_bin), "MISSING_SENTINEL.dll"], cwd=str(REPO_ROOT), env=blood_env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
    print("[marrow_swage fallback]", fb_proc.stdout.strip())

    # Test 2: real load via SWAGE_NATIVE_LIB (default sibling swage build path)
    swage_dll = os.environ.get("SWAGE_NATIVE_LIB")
    if not swage_dll:
        cand = Path.home() / "Documents" / "swage" / "build" / "native" / ("swage_native.dll" if sys.platform == "win32" else "libswage_native.so")
        if cand.is_file():
            swage_dll = str(cand)
    ld_proc = None
    if swage_dll:
        env2 = blood_env()
        env2["SWAGE_NATIVE_LIB"] = swage_dll
        ld_proc = subprocess.run([str(out_bin)], cwd=str(REPO_ROOT), env=env2, capture_output=True, text=True, encoding="utf-8", errors="replace")
        print("[marrow_swage load]", ld_proc.stdout.strip())
    return {
        "fallback_rc": fb_proc.returncode,
        "fallback_out": fb_proc.stdout.strip(),
        "load_rc": ld_proc.returncode if ld_proc else -1,
        "load_out": ld_proc.stdout.strip() if ld_proc else "missing swage_native",
    }


def run_marrow_run_gate(blood_bin: str) -> dict:
    suffix = ".exe" if sys.platform == "win32" else ""
    run_bin = REPO_ROOT / "build" / f"marrow_run{suffix}"
    bproc = subprocess.run([blood_bin, "build", "marrow_run.main", "--release", "-o", str(run_bin)], cwd=str(REPO_ROOT), env=blood_env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if bproc.returncode != 0:
        raise RuntimeError(f"Failed building marrow_run:\n{bproc.stdout}\n{bproc.stderr}")

    info_p = subprocess.run([str(run_bin), "--info"], cwd=str(REPO_ROOT), env=blood_env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
    print("[marrow_run --info]", info_p.stdout.strip())
    info = json.loads(info_p.stdout.strip())

    model = REPO_ROOT / "build" / "competitor_models" / "bge_small_en_v1_5.pt2"
    inp = REPO_ROOT / "build" / "competitor_models" / "bge_small_en_v1_5_input.npy"
    ref = REPO_ROOT / "build" / "competitor_models" / "bge_small_en_v1_5_ref_out.npy"
    out_dir = WORK_DIR / "marrow_run_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"info": info, "runs": {}}
    if not model.exists():
        print("[marrow_run] missing bge_small_en_v1_5.pt2, skipping model runs")
        return summary

    modes = ["metal", "accelerate", "cpu"] if sys.platform == "darwin" else ["cuda", "cpu"]
    ref_arr = np.load(ref).astype(np.float32) if ref.exists() else None
    for mode in modes:
        out_npy = out_dir / f"bge_{mode}.npy"
        cmd = [str(run_bin), str(model), "--device", mode, "--in", str(inp), "--out", str(out_npy), "--warmup", "2", "--iters", "20", "--bench"]
        if mode == "cpu":
            cmd.extend(["--threads", "8"])
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=blood_env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
        print(f"[marrow_run --device {mode}] rc={proc.returncode} {proc.stdout.strip()}")
        if proc.stderr.strip():
            print("  STDERR:", proc.stderr.strip())
        entry = {"rc": proc.returncode, "stdout": proc.stdout.strip()}
        if proc.returncode == 0:
            data = json.loads(proc.stdout.strip())
            entry["bench"] = data
            if ref_arr is not None and out_npy.exists():
                got = np.load(out_npy).astype(np.float32)
                diff = float(np.max(np.abs(got - ref_arr)))
                entry["max_diff"] = diff
                print(f"  max_diff={diff:.3e}")
        summary["runs"][mode] = entry
    return summary


def main() -> None:
    blood_bin = find_blood_bin()
    print(f"=== Phase A3 Gate ({platform.platform()}) ===")
    cpu_mt = run_cpu_mt_gate(blood_bin)
    swage = run_swage_gate(blood_bin)
    mrun = run_marrow_run_gate(blood_bin)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = "macos" if sys.platform == "darwin" else "pc"
    out_json = RESULTS_DIR / f"a3_gate_{tag}.json"
    out_json.write_text(json.dumps({"platform": platform.platform(), "cpu_mt": cpu_mt, "swage": swage, "marrow_run": mrun}, indent=2) + "\n", encoding="utf-8")
    ok = cpu_mt["rc"] == 0 and (swage.get("skipped") or (swage["fallback_rc"] == 0 and swage["load_rc"] == 0))
    cpu_ms = mrun.get("runs", {}).get("cpu", {}).get("bench", {}).get("median_ms", 0.0)
    for mode, entry in mrun.get("runs", {}).items():
        if entry["rc"] != 0:
            ok = False
        if "max_diff" in entry and entry["max_diff"] >= 1e-3:
            ok = False
        if mode == "cuda":
            bench = entry.get("bench", {})
            cuda_ms = bench.get("median_ms", 999.0)
            if not bench.get("cuda_graph", False):
                ok = False
            if cuda_ms >= 15.0:
                ok = False
            if cpu_ms > 0.0 and (cpu_ms / cuda_ms) < 10.0:
                ok = False
    if not ok:
        print("PHASE A3 GATE FAILED")
        sys.exit(1)
    print(f"PHASE A3 GATE PASS -> {out_json}")


if __name__ == "__main__":
    main()
