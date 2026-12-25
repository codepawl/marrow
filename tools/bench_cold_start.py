"""Measure fresh-process cold-start latency and peak RSS: native marrow_run vs cold PyTorch."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = REPO_ROOT / "build" / "real_models"


def find_marrow_run() -> Path:
    exe_name = "marrow_run.exe" if os.name == "nt" else "marrow_run"
    candidate = REPO_ROOT / "build" / exe_name
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Missing {candidate}")


def measure_cmd_rss_ms(cmd: list[str]) -> tuple[float, float]:
    """Run cmd in a fresh process, return (elapsed_ms, peak_rss_mb)."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        start_time = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        exit_code = proc.wait()
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        peak_bytes = 0
        # Read PeakWorkingSetSize from the still-valid Popen process handle after exit.
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(int(proc._handle)),
            ctypes.byref(counters),
            counters.cb,
        )
        if not ok:
            ok = ctypes.windll.kernel32.K32GetProcessMemoryInfo(
                ctypes.c_void_p(int(proc._handle)),
                ctypes.byref(counters),
                counters.cb,
            )
        if ok:
            peak_bytes = int(counters.PeakWorkingSetSize)
        stderr_data = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.stderr:
            proc.stderr.close()
        if exit_code != 0:
            raise RuntimeError(f"Failed running {cmd}: rc={exit_code} {stderr_data.strip()}")
        return elapsed_ms, peak_bytes / (1024.0 * 1024.0)

    # macOS / POSIX: /usr/bin/time -l prints "maximum resident set size" in bytes on Darwin
    t0 = time.perf_counter()
    proc = subprocess.run(["/usr/bin/time", "-l", *cmd], capture_output=True, text=True, encoding="utf-8", errors="replace")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(f"Failed running {cmd}: {proc.stderr.strip()}")
    peak_bytes = 0
    for line in proc.stderr.splitlines():
        if "maximum resident set size" in line:
            parts = line.strip().split()
            if parts and parts[0].isdigit():
                peak_bytes = int(parts[0])
                break
    return elapsed_ms, peak_bytes / (1024.0 * 1024.0)


def measure_python_cmd_win(py_exe: str, py_code: str) -> tuple[float, float]:
    """Run Python snippet and report its own PeakWorkingSetSize (avoids uv launcher shim RSS)."""
    wrapped = (
        py_code
        + "\nimport ctypes, ctypes.wintypes as wt\n"
        "class PMC(ctypes.Structure):\n"
        "    _fields_=[('cb',wt.DWORD),('pf',wt.DWORD),('pws',ctypes.c_size_t),('ws',ctypes.c_size_t),"
        "('qppp',ctypes.c_size_t),('qpp',ctypes.c_size_t),('qpnp',ctypes.c_size_t),('qnp',ctypes.c_size_t),"
        "('pfu',ctypes.c_size_t),('ppfu',ctypes.c_size_t)]\n"
        "c=PMC(); c.cb=ctypes.sizeof(c)\n"
        "k=ctypes.windll.kernel32; k.GetCurrentProcess.restype=ctypes.c_void_p\n"
        "k.K32GetProcessMemoryInfo.argtypes=[ctypes.c_void_p,ctypes.c_void_p,wt.DWORD]\n"
        "k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb)\n"
        "print(f'__PEAK_RSS_BYTES__={c.pws}')\n"
    )
    start_time = time.perf_counter()
    proc = subprocess.run([py_exe, "-c", wrapped], capture_output=True, text=True, encoding="utf-8", errors="replace")
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(f"Failed running python snippet: rc={proc.returncode} {proc.stderr.strip()}")
    peak_bytes = 0
    for line in proc.stdout.splitlines():
        if line.startswith("__PEAK_RSS_BYTES__="):
            peak_bytes = int(line.split("=", 1)[1].strip())
    return elapsed_ms, peak_bytes / (1024.0 * 1024.0)


def median(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def run_benchmark(runs: int = 5) -> dict:
    marrow_exe = find_marrow_run()
    py_exe = sys.executable
    tmp_dir = Path(tempfile.mkdtemp(prefix="marrow_cold_"))
    try:
        cases = [
            (
                "resnet18_224",
                WORK_DIR / "resnet18_224.pt2",
                WORK_DIR / "resnet_input.npy",
                "import numpy as np, torch, torchvision.models as tv; "
                "m = tv.resnet18(weights=None).eval(); "
                f"x = torch.from_numpy(np.load(r'{WORK_DIR / 'resnet_input.npy'}')); "
                "y = m(x); assert y.numel() == 1000",
            ),
            (
                "bge_small_en_v1_5",
                WORK_DIR / "bge_small_en_v1_5.pt2",
                WORK_DIR / "bge_input_ids.npy",
                "import numpy as np, torch; from transformers import AutoModel; "
                "m = AutoModel.from_pretrained('BAAI/bge-small-en-v1.5').eval(); "
                f"x = torch.from_numpy(np.load(r'{WORK_DIR / 'bge_input_ids.npy'}')); "
                "y = m(x).last_hidden_state; assert y.numel() > 0",
            ),
        ]
        results = {}
        for label, pt2_path, in_path, py_code in cases:
            if not pt2_path.exists() or not in_path.exists():
                results[label] = {"error": f"missing {pt2_path.name} or {in_path.name}"}
                continue
            out_path = tmp_dir / f"{label}_out.npy"
            m_ms_list, m_rss_list = [], []
            for _ in range(runs):
                ms, rss = measure_cmd_rss_ms([str(marrow_exe), str(pt2_path), "--in", str(in_path), "--out", str(out_path)])
                m_ms_list.append(ms)
                m_rss_list.append(rss)

            p_ms_list, p_rss_list = [], []
            py_ok = True
            py_err = ""
            for _ in range(runs):
                try:
                    if os.name == "nt":
                        ms, rss = measure_python_cmd_win(py_exe, py_code)
                    else:
                        ms, rss = measure_cmd_rss_ms([py_exe, "-c", py_code])
                    p_ms_list.append(ms)
                    p_rss_list.append(rss)
                except Exception as exc:
                    py_ok = False
                    py_err = str(exc)
                    break

            entry = {
                "marrow_cold_ms_median": round(median(m_ms_list), 2),
                "marrow_cold_ms_min": round(min(m_ms_list), 2),
                "marrow_peak_rss_mb_median": round(median(m_rss_list), 2),
            }
            if py_ok and p_ms_list:
                entry["pytorch_cold_ms_median"] = round(median(p_ms_list), 2)
                entry["pytorch_cold_ms_min"] = round(min(p_ms_list), 2)
                entry["pytorch_peak_rss_mb_median"] = round(median(p_rss_list), 2)
                entry["cold_start_speedup"] = round(entry["pytorch_cold_ms_median"] / entry["marrow_cold_ms_median"], 2)
                entry["rss_ratio_pytorch_over_marrow"] = round(entry["pytorch_peak_rss_mb_median"] / max(entry["marrow_peak_rss_mb_median"], 0.1), 2)
            else:
                entry["pytorch_error"] = py_err
            results[label] = entry
            print(f"[cold:{label}] {json.dumps(entry)}")
        return {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "runs": runs,
            "binary": str(marrow_exe.name),
            "binary_size_mb": round(marrow_exe.stat().st_size / (1024.0 * 1024.0), 2),
            "cases": results,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    os_tag = "pc" if os.name == "nt" else "macos"
    out_path = REPO_ROOT / "results" / f"phase6-cold-start-{os_tag}.json"
    data = run_benchmark(runs=5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
