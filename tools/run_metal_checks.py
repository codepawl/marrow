"""Build and run live Apple Silicon Metal tests for `pkg/marrow_metal` and record MPS benchmarks."""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
METAL_WS = REPO_ROOT / "build" / "metal_ws"
RECEIPT_PATH = REPO_ROOT / "results" / "phase4-metal-bench.json"


def run_step(command: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    process = subprocess.run(command, cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if process.stdout:
        print(process.stdout.rstrip())
    if process.stderr:
        print(process.stderr.rstrip())
    return process


def prepare_workspace() -> None:
    if METAL_WS.exists():
        shutil.rmtree(METAL_WS)
    (METAL_WS / "pkg").mkdir(parents=True, exist_ok=True)
    shutil.copytree(REPO_ROOT / "pkg" / "marrow_core", METAL_WS / "pkg" / "marrow_core")
    shutil.copytree(
        REPO_ROOT / "pkg" / "marrow_metal",
        METAL_WS / "pkg" / "marrow_metal",
        ignore=shutil.ignore_patterns("workspace.blood"),
    )

    bench_dir = METAL_WS / "metal_bench"
    bench_dir.mkdir(parents=True, exist_ok=True)
    (bench_dir / "package.blood").write_text(
        '/// Live Apple Silicon MPS benchmark runner.\n'
        'Package {\n'
        '    name: "metal_bench"\n'
        '    version: "0.1.0"\n'
        '    entry: "metal_bench.main"\n'
        '    caps: [.Stdio]\n'
        '    deps: [\n'
        '        Dep { name: "marrow_core" }\n'
        '        Dep { name: "marrow_metal", allow_ffi: true }\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    (bench_dir / "main.blood").write_text(
        '/// Device-resident MPS F32/F16/BF16 GEMM benchmark using Metal GPU timestamps.\n'
        'namespace metal_bench\n\n'
        'fn run_one(dtype_code: i32, label: str, dim: i64, iters: i32) -> str needs { marrow_metal.MetalSys } {\n'
        '    let avg_ms: f64 = 0.0f64\n'
        '    let rc = marrow_metal.MetalSys.bench_gemm(dtype_code, dim, dim, dim, iters, mut avg_ms)\n'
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
        '    provide { marrow_metal.MetalSys } {\n'
        '        let max_mem_mb: u64 = 0u64\n'
        '        let unified: i32 = 0i32\n'
        '        if marrow_metal.MetalSys.device_info(mut max_mem_mb, mut unified) != 0i32 {\n'
        '            return 2u8\n'
        '        }\n'
        '        let e0 = run_one(2i32, "F32", 1024i64, 50i32)\n'
        '        let e1 = run_one(0i32, "F16", 1024i64, 100i32)\n'
        '        let e2 = run_one(1i32, "BF16", 1024i64, 100i32)\n'
        '        let e3 = run_one(2i32, "F32", 2048i64, 25i32)\n'
        '        let e4 = run_one(0i32, "F16", 2048i64, 50i32)\n'
        '        let e5 = run_one(1i32, "BF16", 2048i64, 50i32)\n'
        '        let json = "{\\"max_working_set_mb\\":${max_mem_mb},\\"unified_memory\\":${unified},\\"results\\":[${e0},${e1},${e2},${e3},${e4},${e5}]}"\n'
        '        std.sys.Stdio.write_out("${json}\\n") catch { _ => {} }\n'
        '    }\n'
        '    0u8\n'
        '}\n',
        encoding="utf-8",
    )

    (METAL_WS / "workspace.blood").write_text(
        'Workspace {\n'
        '    members: [\n'
        '        "pkg/marrow_core",\n'
        '        "pkg/marrow_metal",\n'
        '        "metal_bench",\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )


def main() -> int:
    if platform.system() != "Darwin":
        print("run_metal_checks.py requires macOS with Metal.")
        return 2
    blood_exe = shutil.which("blood") or str(Path.home() / ".local" / "bin" / "blood")
    prepare_workspace()
    print("=== METAL TEST (LIVE APPLE SILICON) ===")
    test_proc = run_step([blood_exe, "test", "marrow_metal"], METAL_WS)
    if test_proc.returncode != 0:
        return test_proc.returncode
    print("=== METAL BENCH (MPS GPU Timestamps) ===")
    bench_exe = METAL_WS / "metal_bench_bin"
    build_proc = run_step([blood_exe, "build", "metal_bench.main", "--release", "-o", str(bench_exe)], METAL_WS)
    if build_proc.returncode != 0:
        return build_proc.returncode
    exec_proc = subprocess.run([str(bench_exe)], cwd=str(METAL_WS), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if exec_proc.returncode != 0:
        print(exec_proc.stderr)
        return exec_proc.returncode
    payload = json.loads(exec_proc.stdout.strip())
    sysctl_brand = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
    macos_ver = subprocess.run(["sw_vers", "-productVersion"], capture_output=True, text=True)
    payload["device"] = sysctl_brand.stdout.strip() or "Apple Silicon"
    payload["macos_version"] = macos_ver.stdout.strip() or platform.mac_ver()[0]
    payload["backend"] = "MPSMatrixMultiplication + runtime MSL compute"
    payload["tests_passed"] = True
    RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
