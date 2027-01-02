"""Measure the first text delta on a fresh Metal server with issue 25's Qwen3 GGUF."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
import urllib.request

from phase_c3_serve_gate import find_free_port, wait_for_ready


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def one(server, args):
    port = find_free_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [server, args.model, "--device", "metal", "--host", "127.0.0.1",
           "--port", str(port), "--max-seq", str(args.max_seq),
           "--max-batch", str(args.max_batch), "--kv-dtype", "fp16"]
    proc = subprocess.Popen(cmd, stdout=sys.stderr)
    try:
        health = wait_for_ready(base, proc, timeout=120)
        if not health["paged_batch"] or health["prefix_cache_hits"] != 0:
            raise RuntimeError(health)
        payload = {"messages": [{"role": "user", "content": "hello " * args.repetitions + "Say ok."}],
                   "max_tokens": 16, "temperature": 0, "stream": True,
                   "stream_options": {"include_usage": True}}
        request = urllib.request.Request(base + "/v1/chat/completions", json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
        output, first, usage, finish = "", None, None, None
        start = time.perf_counter()
        with urllib.request.urlopen(request, timeout=420) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                if line[5:].strip() == b"[DONE]":
                    break
                data = json.loads(line[5:])
                if "error" in data:
                    raise RuntimeError(data["error"])
                usage = data.get("usage") or usage
                for choice in data.get("choices", []):
                    delta = choice["delta"]
                    text = delta.get("content") or delta.get("reasoning_content") or ""
                    if text and first is None:
                        first = time.perf_counter() - start
                    output += text
                    finish = choice.get("finish_reason") or finish
            else:
                raise RuntimeError("Stream ended without [DONE]")
        if not first or finish not in ("length", "stop") or not usage or usage["cached_tokens"] != 0:
            raise RuntimeError((first, finish, usage))
        if usage["prompt_tokens"] != args.repetitions + 11 or usage["completion_tokens"] != args.expected_tokens:
            raise RuntimeError(f"Unexpected token counts for Qwen3-4B-Instruct-2507: {usage}")
        if usage["completion_tokens"] < 16 and finish != "stop":
            raise RuntimeError("Short response without a stop token")
        return dict(first_text_s=first, total_s=time.perf_counter() - start, usage=usage,
                    finish=finish, text_sha256=hashlib.sha256(output.encode()).hexdigest())
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--max-seq", type=int, default=32768)
    parser.add_argument("--max-batch", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=6000)
    parser.add_argument("--expected-tokens", type=int, default=16, choices=range(1, 17),
                        help="Require an exact completion length for prompts that stop early")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if min(args.rounds, args.repetitions, args.max_batch) < 1 or args.repetitions + 27 > args.max_seq:
        parser.error("Use positive counts and enough room for the prompt and completion")
    servers = {"candidate": args.server}
    if args.baseline:
        servers["baseline"] = args.baseline
    samples = {key: [] for key in servers}
    print(json.dumps(dict(model_sha256=digest(args.model), max_batch=args.max_batch,
                          max_seq=args.max_seq, repetitions=args.repetitions, rounds=args.rounds,
                          expected_tokens=args.expected_tokens,
                          binaries={key: digest(path) for key, path in servers.items()})), flush=True)
    expected = None
    for run in range(args.rounds):
        for key in list(servers)[::1 if run % 2 else -1]:
            row = one(servers[key].resolve(), args)
            print(json.dumps(dict(run=run + 1, build=key, **row)), flush=True)
            result = row["text_sha256"], row["finish"], row["usage"]
            if expected is not None and result != expected:
                raise RuntimeError("Output or token usage changed between fresh processes")
            expected = result
            samples[key].append(row["first_text_s"])
    print(json.dumps({"median_first_text_s": {k: statistics.median(v) for k, v in samples.items()}}))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
