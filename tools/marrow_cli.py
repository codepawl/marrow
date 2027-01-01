"""Unified human + AI-agent CLI for marrow (auto hardware detection, JSON mode, .pt2 run/inspect, GPU decode & quant)."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = REPO_ROOT / "build"


def detect_blood_bin() -> str | None:
    env_bin = os.environ.get("BLOOD_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    if sys.platform == "win32":
        default_win = Path(r"D:\tools\blood-0.0.30\bin\blood.exe")
        if default_win.exists():
            return str(default_win)
    return shutil.which("blood.exe") if sys.platform == "win32" else shutil.which("blood")


def blood_env() -> dict[str, str]:
    env = dict(os.environ)
    if sys.platform == "win32":
        extra = []
        for candidate in (r"D:\tools\blood-0.0.30\bin", r"D:\tools\llvm-21.1.8\bin"):
            if Path(candidate).exists():
                extra.append(candidate)
        if extra:
            env["PATH"] = ";".join(extra) + ";" + env.get("PATH", "")
        clang_path = Path(r"D:\tools\llvm-21.1.8\bin\clang.exe")
        if clang_path.exists():
            env["BLOOD_CC"] = str(clang_path)
    else:
        local_bin = Path.home() / ".local" / "bin"
        if local_bin.exists():
            env["PATH"] = f"{local_bin}:{env.get('PATH', '')}"
    return env


def run_capture(cmd: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env or blood_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def detect_hardware() -> dict:
    blood_bin = detect_blood_bin()
    blood_ver = None
    if blood_bin:
        ver_proc = run_capture([blood_bin, "--version"])
        if ver_proc.returncode == 0:
            blood_ver = ver_proc.stdout.strip().splitlines()[0] if ver_proc.stdout.strip() else None

    cuda_gpu = None
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        smi_proc = run_capture([nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader"])
        if smi_proc.returncode == 0 and smi_proc.stdout.strip():
            cuda_gpu = smi_proc.stdout.strip().splitlines()[0]

    metal_gpu = None
    if sys.platform == "darwin":
        sp_proc = run_capture(["sysctl", "-n", "machdep.cpu.brand_string"])
        if sp_proc.returncode == 0 and sp_proc.stdout.strip():
            metal_gpu = sp_proc.stdout.strip()

    cubin_path = BUILD_DIR / "marrow_cuda_train_ops.cubin"
    runner_name = "marrow_run.exe" if sys.platform == "win32" else "marrow_run"
    runner_path = BUILD_DIR / runner_name

    if sys.platform == "darwin" and metal_gpu:
        recommended = "metal"
    elif cuda_gpu:
        recommended = "cuda"
    else:
        recommended = "cpu_simd"

    bench_py = None
    for candidate in (
        BUILD_DIR / "bench_venv_cuda" / "Scripts" / "python.exe",
        BUILD_DIR / "bench_venv_mac" / "bin" / "python",
    ):
        if candidate.exists():
            bench_py = str(candidate)
            break

    return {
        "os": platform.system(),
        "platform": platform.platform(),
        "arch": platform.machine(),
        "cpu_count": os.cpu_count(),
        "blood_bin": blood_bin,
        "blood_version": blood_ver,
        "cuda_gpu": cuda_gpu,
        "cuda_cubin_ready": cubin_path.exists(),
        "metal_gpu": metal_gpu,
        "marrow_run_ready": runner_path.exists(),
        "marrow_run_path": str(runner_path),
        "bench_python": bench_py,
        "recommended_backend": recommended,
        "core_caps": [],
        "core_unsafe": 0,
    }


def ensure_marrow_run(info: dict) -> Path:
    runner_path = Path(info["marrow_run_path"])
    if runner_path.exists():
        return runner_path
    blood_bin = info["blood_bin"]
    if not blood_bin:
        raise RuntimeError("blood compiler not found on PATH or BLOOD_BIN")
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    proc = run_capture([blood_bin, "build", "marrow_run.main", "--release", "-o", str(runner_path)])
    if proc.returncode != 0:
        raise RuntimeError(f"failed to build marrow_run: {proc.stderr.strip()}")
    return runner_path


def emit(payload: dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
        return
    for key, value in payload.items():
        if isinstance(value, (dict, list)):
            print(f"{key}: {json.dumps(value)}")
        else:
            print(f"{key}: {value}")


def cmd_doctor(args: argparse.Namespace) -> int:
    info = detect_hardware()
    emit(info, args.json)
    return 0 if info["blood_bin"] else 1


def cmd_inspect(args: argparse.Namespace) -> int:
    info = detect_hardware()
    runner = ensure_marrow_run(info)
    proc = run_capture([str(runner), "--inspect", args.model])
    if proc.returncode != 0:
        if args.json:
            print(json.dumps({"status": "error", "code": proc.returncode, "message": proc.stderr.strip()}))
        else:
            sys.stderr.write(proc.stderr)
        return proc.returncode
    if args.json:
        print(proc.stdout.strip())
    else:
        data = json.loads(proc.stdout)
        print(f"model: {args.model}")
        if data.get("format") == "mrw1":
            print(f"MRW1 {data['arch']} | {data['layers']} layers | {data['n_tensors']} tensors")
            print(f"GPU weights: {data['gpu_weight_bytes']} B | host weights: {data['host_weight_bytes']} B")
            return 0
        print(f"weights: {data['weights']} | nodes: {data['nodes']}")
        for input_index, item in enumerate(data["inputs"]):
            print(f"  input[{input_index}] {item['name']}: {item['dtype']} {item['shape']}")
        print(f"  outputs: {', '.join(data['outputs'])}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    info = detect_hardware()
    runner = ensure_marrow_run(info)
    cmd = [str(runner), args.model]
    for path in args.inputs or []:
        cmd.extend(["--in", path])
    for path in args.outputs or []:
        cmd.extend(["--out", path])
    if args.trace:
        cmd.extend(["--trace", args.trace])
    if args.warmup is not None:
        cmd.extend(["--warmup", str(args.warmup)])
    if args.iters is not None:
        cmd.extend(["--iters", str(args.iters)])
    if args.bench:
        cmd.append("--bench")
    if args.json:
        cmd.extend(["--format", "json"])
    proc = run_capture(cmd)
    if proc.stdout:
        sys.stdout.write(proc.stdout)
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    return proc.returncode


def cmd_gpu_script(script_name: str, extra_args: list[str], as_json: bool) -> int:
    info = detect_hardware()
    py_exe = info["bench_python"] or sys.executable
    cmd = [py_exe, str(REPO_ROOT / "tools" / script_name), *extra_args]
    proc = run_capture(cmd)
    if as_json:
        print(json.dumps({
            "status": "ok" if proc.returncode == 0 else "error",
            "backend": info["recommended_backend"],
            "script": script_name,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip().splitlines(),
            "stderr": proc.stderr.strip().splitlines(),
        }, indent=2))
    else:
        if proc.stdout:
            sys.stdout.write(proc.stdout)
        if proc.stderr:
            sys.stderr.write(proc.stderr)
    return proc.returncode


def cmd_check(args: argparse.Namespace) -> int:
    info = detect_hardware()
    blood_bin = info["blood_bin"]
    if not blood_bin:
        emit({"status": "error", "message": "blood compiler not found"}, args.json)
        return 1
    steps = [
        ("blood_check", [blood_bin, "check"]),
        ("blood_test", [blood_bin, "test"]),
        ("regression_guard", [sys.executable, str(REPO_ROOT / "tests" / "regression_guard.py")]),
    ]
    results = []
    overall = 0
    for name, cmd in steps:
        proc = run_capture(cmd)
        results.append({
            "step": name,
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "tail": (proc.stdout.strip() or proc.stderr.strip()).splitlines()[-3:],
        })
        if proc.returncode != 0:
            overall = proc.returncode
            break
    emit({"status": "ok" if overall == 0 else "error", "backend": info["recommended_backend"], "steps": results}, args.json)
    return overall


def main() -> int:
    parser = argparse.ArgumentParser(prog="marrow", description="Unified human and AI-agent CLI for marrow")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Detect hardware, Blood toolchain, GPU backend, and binaries")
    p_doc.add_argument("--json", action="store_true")
    p_doc.set_defaults(func=cmd_doctor)

    p_ins = sub.add_parser("inspect", help="Fast metadata-only .pt2 inspection (zero weight load)")
    p_ins.add_argument("model")
    p_ins.add_argument("--json", action="store_true")
    p_ins.set_defaults(func=cmd_inspect)

    p_run = sub.add_parser("run", help="Run a .pt2 model on native zero-CPython CPU runner")
    p_run.add_argument("model")
    p_run.add_argument("--in", dest="inputs", action="append")
    p_run.add_argument("--out", dest="outputs", action="append")
    p_run.add_argument("--trace", default=None)
    p_run.add_argument("--warmup", type=int, default=None)
    p_run.add_argument("--iters", type=int, default=None)
    p_run.add_argument("--bench", action="store_true")
    p_run.add_argument("--json", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_dec = sub.add_parser("decode", help="Verify or benchmark GPU-resident KV-cache decode (auto CUDA/Metal)")
    p_dec.add_argument("--verify", action="store_true", help="Skip long benchmarks, run parity + leak checks only")
    p_dec.add_argument("--out", default=None)
    p_dec.add_argument("--json", action="store_true")
    p_dec.set_defaults(func=lambda a: cmd_gpu_script(
        "bench_gpu_kv_decode.py",
        (["--skip-bench"] if a.verify else []) + (["--out", a.out] if a.out else []),
        a.json,
    ))

    p_qnt = sub.add_parser("quant", help="Verify or benchmark INT8/INT4 quantized GPU decode (auto CUDA/Metal)")
    p_qnt.add_argument("--verify", action="store_true", help="Run parity + leak checks only")
    p_qnt.add_argument("--out", default=None)
    p_qnt.add_argument("--json", action="store_true")
    p_qnt.set_defaults(func=lambda a: cmd_gpu_script(
        "bench_quant.py",
        (["--skip-bench"] if a.verify else []) + (["--out", a.out] if a.out else []),
        a.json,
    ))

    p_chk = sub.add_parser("check", help="Run blood check, blood test, and regression guard")
    p_chk.add_argument("--json", action="store_true")
    p_chk.set_defaults(func=cmd_check)

    parsed = parser.parse_args()
    return int(parsed.func(parsed))


if __name__ == "__main__":
    raise SystemExit(main())
