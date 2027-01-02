"""Measure consecutive long and short requests on one resident CUDA runner."""
from __future__ import annotations

import argparse
import ctypes as c
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import queue
from statistics import median
import subprocess
import sys
import threading
from time import perf_counter_ns

if __package__:
    from .bench_prefill import digest, inputs, validate_independent
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bench_prefill import digest, inputs, validate_independent


@contextmanager
def monitor():
    """Record snapshots at the request boundary without a polling thread."""
    lib = c.WinDLL("nvml.dll") if os.name == "nt" else c.CDLL("libnvidia-ml.so.1")
    device = c.c_void_p()
    count = c.c_uint()
    if lib.nvmlInit_v2():
        raise RuntimeError("NVML could not initialize.")
    try:
        if lib.nvmlDeviceGetCount_v2(c.byref(count)) or count.value != 1:
            raise RuntimeError("Use a runtime with one physical GPU to match NVML to the runner.")
        if lib.nvmlDeviceGetHandleByIndex_v2(0, c.byref(device)):
            raise RuntimeError("NVML could not open the GPU.")

        def value(name, *args, kind=c.c_uint):
            fun = getattr(lib, "nvmlDeviceGet" + name, None)
            data = kind()
            if fun and fun(device, *args, c.byref(data)) == 0:
                return data.value
            return None

        def health():
            return dict(power_mw=value("PowerUsage"), temp_c=value("Temperature", 0))

        def sample(reasons):
            mask = None
            if reasons:
                mask = value("CurrentClocksEventReasons", kind=c.c_ulonglong)
                if mask is None:
                    mask = value("CurrentClocksThrottleReasons", kind=c.c_ulonglong)
            clock = value("ClockInfo", 1)
            if not clock:
                raise RuntimeError("NVML did not report the SM clock.")
            return dict(sm_mhz=clock, reasons=mask, power_cap=None if mask is None else bool(mask & 4))

        yield value("EnforcedPowerLimit"), sample, health
    finally:
        lib.nvmlShutdown()


@contextmanager
def session(args):
    cmd = [args.runner.resolve(), "chat", args.model, "--device", "cuda", "--quant", "f16",
           "--kv-dtype", "fp16", "--max-seq", str(args.context), "--max-tokens", str(args.tokens),
           "--deterministic", "--chat-format", "raw", "--json"]
    env = os.environ.copy()
    env["MARROW_CUDA_CUBIN"] = str(args.cubin)
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as proc:
        lines = queue.Queue()

        def receive():
            for line in proc.stdout:
                lines.put(line)
            lines.put(None)

        reader = threading.Thread(target=receive, daemon=True)
        reader.start()

        def request(payload):
            proc.stdin.write(payload)
            proc.stdin.flush()
            try:
                line = lines.get(timeout=180)
            except queue.Empty as exc:
                raise TimeoutError("No response from the CUDA runner within 180 seconds.") from exc
            if not line:
                raise RuntimeError("The runner exited before returning a result.")
            return json.loads(line)

        try:
            yield request
        finally:
            try:
                proc.stdin.write(b"/quit\n")
                proc.stdin.close()
                proc.wait(timeout=5)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                proc.kill()
                proc.wait()
            reader.join(timeout=5)


def validate(data, args):
    validate_independent(data, args.tokens, args.context)
    if (data["device"] != "cuda" or data.get("cpu_layers", 0) or data.get("gpu_layers") is not None
            or not data["weight_bytes"] or not data["kv_bytes"] or data["kv_dtype"] != "fp16"):
        raise ValueError("Expected resident CUDA weights and an FP16 KV cache.")
    if (len(data["token_ids"]) != args.tokens or data["prompt_tokens"] + args.tokens > args.context
            or not all(0 < data[k] < math.inf for k in ("prefill_ms", "decode_tok_s"))):
        raise ValueError("Check context capacity, output count and early stops.")
    return hashlib.sha256(json.dumps(data["token_ids"]).encode()).hexdigest()


def run(args, prompts):
    rows = []
    expected = {}
    payloads = [s.encode("utf8") + b"\n" for s in prompts]
    with monitor() as (limit, sample, health), session(args) as send:
        # Power queries can block the host for milliseconds on a T4.
        # Keep them outside the loop and record any gap between requests.
        initial = health()
        end = None
        for turn in range(1 - args.warmups, args.passes + 1):
            for i, payload in enumerate(payloads):
                packet = (b"/reset\n" if rows else b"") + payload
                probe_start = perf_counter_ns()
                snapshot = sample(args.reasons)
                start = perf_counter_ns()
                snapshot["probe_ms"] = (start - probe_start) / 1e6
                gap_ms = (start - end) / 1e6 if end is not None else None
                data = send(packet)
                end = perf_counter_ns()
                token_hash = validate(data, args)
                key = (data["prompt_tokens"], token_hash, data["weight_bytes"], data["kv_bytes"], data["prompt_digest"])
                if expected.setdefault(i, key) != key:
                    raise ValueError(f"Prompt {i + 1} changed output, length or memory allocation.")
                rows.append(dict(turn=turn, index=i, **snapshot, gap_ms=gap_ms, wall_ms=(end - start) / 1e6,
                                 prompt_tokens=key[0], prompt_digest=key[4], output_sha256=token_hash,
                                 prefill_tokens=data["prefill_tokens"], reused_prefix_tokens=data["reused_prefix_tokens"],
                                 prefill_ms=data["prefill_ms"], decode_tok_s=data["decode_tok_s"]))
            if expected[0][0] <= expected[1][0]:
                raise ValueError("Put the longer prompt first.")
        final = health()
    metrics = ("sm_mhz", "probe_ms", "gap_ms", "prefill_ms", "decode_tok_s", "wall_ms")
    summary = []
    for i in range(2):
        samples = [r for r in rows if r["index"] == i and r["turn"] > 0]
        med = {k: median(r[k] for r in samples) for k in metrics if all(r[k] is not None for r in samples)}
        capped = [r["power_cap"] for r in samples if r["power_cap"] is not None]
        summary.append(dict(prompt_tokens=expected[i][0], medians=med, snapshots=len(samples),
                            power_cap_count=sum(capped) if len(capped) == len(samples) else None))
    return dict(runner_sha256=digest(args.runner), cubin_sha256=digest(args.cubin),
                prompts_sha256=digest(args.prompts),
                weight_bytes=expected[0][2], kv_bytes=expected[0][3], power_limit_mw=limit,
                before=initial, after=final,
                context=args.context, output_tokens=args.tokens, warmups=args.warmups,
                passes=args.passes, reasons=args.reasons, summary=summary, rows=rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("runner", "model", "prompts", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--context", type=int, default=4112)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--passes", type=int, default=24)
    parser.add_argument("--reasons", action="store_true", help="Also query clock limit flags. This can increase the gap.")
    args = parser.parse_args()
    prompts = inputs(args)
    if len(prompts) != 2 or any(not p.strip() or p.lstrip().startswith("/") for p in prompts):
        parser.error("Provide exactly two raw prompts, long then short.")
    if args.warmups < 3 or args.passes < 1 or not 2 <= args.tokens < args.context:
        parser.error("Use at least three warmups, a positive pass count and at least two output tokens.")
    if args.output.exists():
        parser.error("Choose a new output path.")
    args.cubin = args.runner.resolve().with_name("marrow_cuda_train_ops.cubin")
    if not args.cubin.is_file():
        parser.error("Place marrow_cuda_train_ops.cubin beside the runner.")
    result = run(args, prompts)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
