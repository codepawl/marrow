"""Build and run live RTX 3060 tests for `pkg/marrow_cuda` and record `cublasLt` benchmarks."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
CUDA_WS = REPO_ROOT / "build" / "cuda_ws"
CUBIN_PATH = REPO_ROOT / "build" / "marrow_cuda_kernels.cubin"
TRAIN_CUBIN_PATH = REPO_ROOT / "build" / "marrow_cuda_train_ops.cubin"
RECEIPT_PATH = REPO_ROOT / "results" / "phase4-cuda-bench.json"


def run_step(command: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    process = subprocess.run(command, cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if process.stdout:
        print(process.stdout.rstrip())
    if process.stderr:
        print(process.stderr.rstrip())
    return process


def prepare_workspace() -> None:
    if CUDA_WS.exists():
        shutil.rmtree(CUDA_WS)
    (CUDA_WS / "pkg").mkdir(parents=True, exist_ok=True)
    shutil.copytree(REPO_ROOT / "pkg" / "marrow_core", CUDA_WS / "pkg" / "marrow_core")
    shutil.copytree(REPO_ROOT / "pkg" / "marrow_io", CUDA_WS / "pkg" / "marrow_io")
    shutil.copytree(
        REPO_ROOT / "pkg" / "marrow_cuda",
        CUDA_WS / "pkg" / "marrow_cuda",
        ignore=shutil.ignore_patterns("kernels", "workspace.blood"),
    )
    if (REPO_ROOT / "package.lock").exists():
        shutil.copy2(REPO_ROOT / "package.lock", CUDA_WS / "package.lock")
    shutil.copy2(CUBIN_PATH, CUDA_WS / "pkg" / "marrow_cuda" / "marrow_cuda_kernels.cubin")
    shutil.copy2(CUBIN_PATH, CUDA_WS / "marrow_cuda_kernels.cubin")
    if TRAIN_CUBIN_PATH.exists():
        (CUDA_WS / "build").mkdir(parents=True, exist_ok=True)
        shutil.copy2(TRAIN_CUBIN_PATH, CUDA_WS / "build" / "marrow_cuda_train_ops.cubin")
        shutil.copy2(TRAIN_CUBIN_PATH, CUDA_WS / "marrow_cuda_train_ops.cubin")
        shutil.copy2(TRAIN_CUBIN_PATH, CUDA_WS / "pkg" / "marrow_cuda" / "marrow_cuda_train_ops.cubin")

    bench_dir = CUDA_WS / "cuda_bench"
    bench_dir.mkdir(parents=True, exist_ok=True)
    (bench_dir / "package.blood").write_text(
        '/// Live RTX 3060 cublasLt benchmark runner.\n'
        'Package {\n'
        '    name: "cuda_bench"\n'
        '    version: "0.1.0"\n'
        '    entry: "cuda_bench.main"\n'
        '    caps: [.Stdio]\n'
        '    deps: [\n'
        '        Dep { name: "marrow_core" }\n'
        '        Dep { name: "marrow_cuda", allow_ffi: true }\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    (bench_dir / "main.blood").write_text(
        '/// Device-resident cublasLt F32/F16/BF16 GEMM benchmark using CUDA events.\n'
        'namespace cuda_bench\n\n'
        'fn run_one(dtype_code: i32, label: str, dim: i64, iters: i32) -> str needs { marrow_cuda.CudaSys } {\n'
        '    let avg_ms: f64 = 0.0f64\n'
        '    let rc = marrow_cuda.CudaSys.bench_gemm(dtype_code, dim, dim, dim, iters, mut avg_ms)\n'
        '    if rc != 0i32 {\n'
        '        return "{\\"dtype\\":\\"${label}\\",\\"dim\\":${dim},\\"error\\":${rc}}"\n'
        '    }\n'
        '    let flops = 2.0f64 * dim.to_f64() * dim.to_f64() * dim.to_f64()\n'
        '    let tflops = flops / (avg_ms * 1.0e9f64)\n'
        '    let ms_text = ""\n'
        '    let tf_text = ""\n'
        '    std.text.push_f64(mut ms_text, avg_ms, 4u8)\n'
        '    std.text.push_f64(mut tf_text, tflops, 2u8)\n'
        '    "{\\"dtype\\":\\"${label}\\",\\"dim\\":${dim},\\"avg_ms\\":${ms_text},\\"tflops\\":${tf_text}}"\n'
        '}\n\n'
        'pub fn main() -> u8 needs { std.sys.Stdio } {\n'
        '    provide { marrow_cuda.CudaSys } {\n'
        '        let major: i32 = 0i32\n'
        '        let minor: i32 = 0i32\n'
        '        let vram_mb: u64 = 0u64\n'
        '        if marrow_cuda.CudaSys.device_info(mut major, mut minor, mut vram_mb) != 0i32 {\n'
        '            return 2u8\n'
        '        }\n'
        '        let e0 = run_one(2i32, "F32", 1024i64, 50i32)\n'
        '        let e1 = run_one(0i32, "F16", 1024i64, 100i32)\n'
        '        let e2 = run_one(1i32, "BF16", 1024i64, 100i32)\n'
        '        let e3 = run_one(2i32, "F32", 2048i64, 25i32)\n'
        '        let e4 = run_one(0i32, "F16", 2048i64, 50i32)\n'
        '        let e5 = run_one(1i32, "BF16", 2048i64, 50i32)\n'
        '        let json = "{\\"sm\\":\\"${major}.${minor}\\",\\"vram_mb\\":${vram_mb},\\"results\\":[${e0},${e1},${e2},${e3},${e4},${e5}]}"\n'
        '        std.sys.Stdio.write_out("${json}\\n") catch { _ => {} }\n'
        '    }\n'
        '    0u8\n'
        '}\n',
        encoding="utf-8",
    )

    (CUDA_WS / "workspace.blood").write_text(
        'Workspace {\n'
        '    members: [\n'
        '        "pkg/marrow_core",\n'
        '        "pkg/marrow_io",\n'
        '        "pkg/marrow_cuda",\n'
        '        "cuda_bench",\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )


def main() -> int:
    blood_exe = shutil.which("blood.exe") or r"D:\tools\blood-0.0.22\bin\blood.exe"
    if not CUBIN_PATH.exists():
        print("Missing cubin, run tools/marrow_nvptx.py first")
        return 2
    prepare_workspace()
    print("=== CUDA TEST (LIVE RTX 3060) ===")
    test_proc = run_step([blood_exe, "test", "marrow_cuda"], CUDA_WS)
    if test_proc.returncode != 0:
        return test_proc.returncode
    print("=== CUDA BENCH (cublasLt CUDA Events) ===")
    bench_exe = CUDA_WS / "cuda_bench.exe"
    build_proc = run_step([blood_exe, "build", "cuda_bench.main", "--release", "-o", str(bench_exe)], CUDA_WS)
    if build_proc.returncode != 0:
        return build_proc.returncode
    exec_proc = subprocess.run([str(bench_exe)], cwd=str(CUDA_WS), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if exec_proc.returncode != 0:
        print(exec_proc.stderr)
        return exec_proc.returncode
    payload = json.loads(exec_proc.stdout.strip())
    payload["backend"] = "cublasLt + Blood->NVPTX (SM 8.6)"
    payload["cuda_version"] = os.environ.get("MARROW_CUDA_VER", "13.5")
    payload["tests_passed"] = True
    RECEIPT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
