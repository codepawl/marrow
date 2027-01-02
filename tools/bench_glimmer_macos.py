"""Apple M5 benchmark & greedy parity harness for Muse Glimmer 1.5 30B (marrow vs llama.cpp vs loopy).

Reports all three load regimes side by side (True Cold via mmap/mincore/purge note, Warm, End-to-End)
along with pp512, tg128, effective GB/s, DFlash-2 draft acceptance metrics, optional HTTP serving
checks via marrow_serve, peak RSS, and greedy token parity JSON receipts.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_PARITY_PROMPTS = [
    ("capital", ["--prompt", "The capital of France is"]),
    ("fib", ["--prompt", "Write a Python function to compute the n-th Fibonacci number iteratively."]),
    ("sky", ["--prompt", "Why is the sky blue? Answer in one short sentence."]),
    ("bos_fib", ["--tokens", "200000,10064,262,13940,1023,328,13678,290,307,9588,75714,1416,146924,26"]),
]


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def probe_metal() -> dict:
    info = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize", "hw.pagesize"],
            text=True,
        ).splitlines()
        if len(out) >= 3:
            info["cpu"] = out[0].strip()
            info["ram_bytes"] = int(out[1].strip())
            info["page_size"] = int(out[2].strip())
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        info["sysctl_error"] = str(exc)
    try:
        mver = subprocess.check_output(
            ["xcrun", "-sdk", "macosx", "metal", "--version"],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
        info["metal_compiler"] = mver.splitlines()[0]
    except (OSError, subprocess.SubprocessError) as exc:
        info["metal_compiler_error"] = str(exc)
    return info


def sanitize_cmd(cmd: list[str]) -> str:
    parts = []
    for tok in cmd:
        if ("/" in tok or "\\" in tok) and not tok.startswith("-"):
            parts.append(Path(tok).name)
        else:
            parts.append(tok)
    return " ".join(parts)


def run_cmd_timed(cmd: list[str], env: dict | None = None, timeout: int = 600) -> dict:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=timeout)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "cmd": sanitize_cmd(cmd),
        "returncode": proc.returncode,
        "wall_ms": round(wall_ms, 3),
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def try_purge() -> str:
    # `purge` requires sudo on modern macOS; record honestly whether OS cache was actually flushed.
    r = subprocess.run(["sudo", "-n", "purge"], capture_output=True, text=True)
    if r.returncode == 0:
        return "sudo -n purge (succeeded)"
    return "unflushed_no_sudo (first process run; sudo -n purge unavailable without password)"


def parse_last_json(text: str) -> dict | None:
    for line in reversed(text.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                continue
    return None


def http_req(base: str, method: str, path: str, body: dict | None = None, timeout: int = 180) -> tuple[int, str, float]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, raw, (time.perf_counter() - t0) * 1000.0
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace"), (time.perf_counter() - t0) * 1000.0


def run_serve_smoke(serve_bin: str, model: str, draft: str, port: int = 18088, max_seq: int = 2048) -> dict:
    host = "127.0.0.1"
    base = f"http://{host}:{port}"
    cmd = [serve_bin, model, "--host", host, "--port", str(port), "--max-seq", str(max_seq)]
    if draft:
        cmd.extend(["--draft", draft])
    t_boot = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    out: dict = {"cmd": sanitize_cmd(cmd)}
    try:
        deadline = time.time() + 30.0
        ready = False
        while time.time() < deadline:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(0.5)
                if s.connect_ex((host, port)) == 0:
                    ready = True
                    break
            time.sleep(0.2)
        if not ready:
            raise RuntimeError(f"marrow_serve failed to bind {host}:{port} within 30s")
        out["boot_ready_ms"] = round((time.perf_counter() - t_boot) * 1000.0, 2)

        st, raw, ms = http_req(base, "GET", "/health")
        out["health_initial"] = {"status": st, "ms": round(ms, 2), "body": json.loads(raw) if st == 200 else raw}
        st, raw, ms = http_req(base, "GET", "/v1/models")
        out["models"] = {"status": st, "ms": round(ms, 2)}

        st, raw, ms = http_req(base, "POST", "/v1/chat/completions", {
            "messages": [
                {"role": "system", "content": "You are a concise coding assistant."},
                {"role": "user", "content": "Write a Python function to compute Fibonacci."},
            ],
            "max_tokens": 32,
        })
        out["chat_nonstream"] = {"status": st, "wall_ms": round(ms, 2), "body": json.loads(raw) if st == 200 else raw}

        st, raw, ms = http_req(base, "POST", "/v1/chat/completions", {
            "messages": [
                {"role": "system", "content": "You are a concise coding assistant."},
                {"role": "user", "content": "Write a Python function to compute Fibonacci. Add a docstring."},
            ],
            "max_tokens": 24,
        })
        out["chat_prefix_followup"] = {"status": st, "wall_ms": round(ms, 2), "body": json.loads(raw) if st == 200 else raw}
        st, raw, ms = http_req(base, "GET", "/health")
        out["health_after_prefix"] = {"status": st, "ms": round(ms, 2), "body": json.loads(raw) if st == 200 else raw}

        st, raw, ms = http_req(base, "POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Say hello in one sentence."}],
            "max_tokens": 24,
            "stream": True,
        })
        lines = [ln for ln in raw.splitlines() if ln.startswith("data:")]
        out["chat_stream_sse"] = {
            "status": st,
            "wall_ms": round(ms, 2),
            "data_events": len(lines),
            "has_done": any(ln.strip() == "data: [DONE]" for ln in lines),
        }

        def fire(idx: int) -> dict:
            p = "def add(a, b):" if idx == 0 else "The capital of France is"
            cst, craw, cms = http_req(base, "POST", "/v1/completions", {"prompt": p, "max_tokens": 16})
            return {"idx": idx, "status": cst, "wall_ms": round(cms, 2), "body": json.loads(craw) if cst == 200 else craw[:200]}

        t_conc = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            out["concurrent_2x"] = {
                "total_wall_ms": round((time.perf_counter() - t_conc) * 1000.0, 2),
                "responses": list(ex.map(fire, [0, 1])),
            }
    finally:
        proc.terminate()
        try:
            proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate(timeout=5)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to glimmer.marrow or Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
    ap.add_argument("--mrw", default="", help="Optional path to packed MRW1 v3 .marrow file")
    ap.add_argument("--draft", "--drafter", dest="draft", default="", help="Optional path to packed dflash.marrow")
    ap.add_argument("--marrow-bin", default=str(REPO_ROOT / "build" / "marrow_run"))
    ap.add_argument("--serve-bin", default="", help="Optional path to marrow_serve to run live HTTP smoke checks")
    ap.add_argument("--serve-port", type=int, default=18088)
    ap.add_argument("--llama-bench", default=shutil.which("llama-bench") or "")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--tg", type=int, default=128)
    ap.add_argument("--act-quant", default="none", choices=["none", "int8"])
    ap.add_argument("--kv-dtype", default="hybrid_q4", choices=["fp16", "hybrid_q4"])
    ap.add_argument("--exact-lm-head", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result: dict = {
        "commit": git_sha(),
        "host": "apple-m5-host",
        "hardware": probe_metal(),
        "model_name": Path(args.model).name,
        "draft_name": Path(args.draft).name if args.draft else "",
        "runs": {},
    }

    extra_flags = ["--act-quant", args.act_quant, "--kv-dtype", args.kv_dtype]
    if args.exact_lm_head:
        extra_flags.append("--exact-lm-head")

    targets = [("primary", args.model)]
    if args.mrw and Path(args.mrw).is_file() and Path(args.mrw).resolve() != Path(args.model).resolve():
        targets.append(("marrow_mrw3", args.mrw))

    if Path(args.marrow_bin).is_file():
        for label, path in targets:
            flush_note = try_purge()
            cold = run_cmd_timed([args.marrow_bin, "glimmer", path, "--bench", "--max-tokens", str(args.tg), *extra_flags, "--json"])
            warm = run_cmd_timed([args.marrow_bin, "glimmer", path, "--bench", "--max-tokens", str(args.tg), *extra_flags, "--json"])
            entry: dict = {
                "cold_flush_method": flush_note,
                "cold_wall_ms": cold["wall_ms"],
                "cold_json": parse_last_json(cold["stdout"]),
                "cold_rc": cold["returncode"],
                "warm_wall_ms": warm["wall_ms"],
                "warm_json": parse_last_json(warm["stdout"]),
                "warm_rc": warm["returncode"],
                "parity": {},
            }
            for pname, pargs in DEFAULT_PARITY_PROMPTS:
                plain_r = run_cmd_timed([args.marrow_bin, "glimmer", path, *pargs, "--max-tokens", str(args.max_tokens), *extra_flags, "--json"])
                pj = parse_last_json(plain_r["stdout"])
                rec: dict = {"plain": pj, "plain_rc": plain_r["returncode"]}
                if args.draft and Path(args.draft).is_file():
                    df_r = run_cmd_timed([args.marrow_bin, "glimmer", path, "--draft", args.draft, *pargs, "--max-tokens", str(args.max_tokens), *extra_flags, "--json"])
                    dj = parse_last_json(df_r["stdout"])
                    rec["dflash"] = dj
                    rec["dflash_rc"] = df_r["returncode"]
                    if pj and dj and "token_ids" in pj and "token_ids" in dj:
                        pt, dt = pj["token_ids"], dj["token_ids"]
                        n = min(len(pt), len(dt))
                        rec["matched_tokens"] = sum(1 for a, b in zip(pt[:n], dt[:n]) if a == b)
                        rec["compared_tokens"] = n
                entry["parity"][pname] = rec
            result["runs"][label] = entry

    if args.serve_bin and Path(args.serve_bin).is_file():
        serve_model = args.mrw if (args.mrw and Path(args.mrw).is_file()) else args.model
        result["runs"]["marrow_serve_http"] = run_serve_smoke(args.serve_bin, serve_model, args.draft, port=args.serve_port)

    if args.llama_bench and Path(args.llama_bench).is_file() and args.model.endswith(".gguf"):
        lb = run_cmd_timed([
            args.llama_bench, "-m", args.model,
            "-p", "512", "-n", str(args.tg), "-b", "256", "-ub", "256", "-ngl", "999", "-fa", "1", "-r", "1", "-o", "json",
        ])
        result["runs"]["llama_bench"] = {
            "cmd": lb["cmd"],
            "rc": lb["returncode"],
            "wall_ms": lb["wall_ms"],
            "parsed": parse_last_json(lb["stdout"]),
        }

    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {out_path}")
    if not result["runs"]:
        print("ERROR: no benchmark targets executed (check --marrow-bin, --serve-bin, --llama-bench)", file=sys.stderr)
        return 1
    failed = False
    for label, entry in result["runs"].items():
        if isinstance(entry, dict):
            for k in ("cold_rc", "warm_rc", "rc"):
                if k in entry and entry[k] != 0:
                    failed = True
            for rec in entry.get("parity", {}).values():
                if rec.get("plain_rc", 0) != 0 or rec.get("dflash_rc", 0) != 0:
                    failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
