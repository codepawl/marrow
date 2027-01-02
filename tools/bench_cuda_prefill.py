"""Paired, warm Qwen3-0.6B prefill. Run once per Torch attention implementation.

Use tokenizers==0.22.2, safetensors and torch with CUDA.
Use the same runner, model and cubin for both peers. Each request starts at
position zero. Measure host IDs through the first host greedy token, excluding
tokenization, process startup and compilation. Never set or filter clocks.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

if __package__:
    from .bench_cuda_transition import monitor, session
    from .bench_prefill import digest, load_tokenizer, token_digest, validate_independent
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bench_cuda_transition import monitor, session
    from bench_prefill import digest, load_tokenizer, token_digest, validate_independent

MODEL_SHA = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
CONTEXT = 4112
# The checkpoint includes byte-identical embedding and output tensors.
# Both backends tie them. Marrow keeps RMSNorm scales in FP32.
PARAMETERS = 596_049_920
NORM_SCALES = 28 * 2 * (1024 + 128) + 1024
TORCH_WEIGHTS = 2 * PARAMETERS
WEIGHTS = TORCH_WEIGHTS + 2 * NORM_SCALES
CACHE = 28 * 2 * 8 * CONTEXT * 128 * 2
WARMUPS = 4


def workloads(model):
    tokenizer = load_tokenizer(model / "tokenizer.json")
    cases = []

    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    def add(name, n, body, suffix, expected=None):
        prefix = encode(body)[:n - len(encode(suffix))]
        prompt = tokenizer.decode(prefix, skip_special_tokens=False) + suffix
        ids = encode(prompt)
        if len(ids) != n or not prompt.isprintable() or prompt.strip() != prompt:
            raise ValueError(f"Tokenizer did not reproduce {name} with {n} tokens.")
        cases.append(dict(id=f"{name}-{n}", prompt=prompt, ids=ids,
                          digest=token_digest(ids), expected=expected))

    # Reproduce the four legacy English inputs and known 16-token continuations.
    teams = "copper orange ivory iron violet red pine cedar yellow oak".split()
    tasks = ("moved the crate to the warehouse", "asked for another truck", "unpacked the new materials",
             "verified the label before departure", "returned the entire shipment", "delivered the order on schedule")
    for j, n in enumerate((512, 1024, 2048, 4096)):
        body = " ".join(f"On day {i+1}, the {teams[(i+3*j) % 10]} team {tasks[(i+5*j) % 6]}. "
                        f"The manifest listed {31+i*17 % 111} items from building {i % 9+1}." for i in range(180))
        end = 30 + j * 20
        seq = "".join(f" {k}," for k in range(end - 29, end + 1))
        expected = encode("".join(f" {k}," for k in range(end + 1, end + 5)))
        add("sequence", n, body, " Continue this sequence of numbers separated by commas." + seq, expected)

    # Include tail tiles, different languages, numbers, code and a nearly identical pair.
    logs = " ".join(f'{{"key":"r{i:04d}","value":{(7919*i) % 1031},"priority":{i % 5}}}' for i in range(300))
    text = " ".join(f"Chuyến tàu {i} đến ga lúc {i%24:02d}:{i%60:02d}. 駅番号は{i%11}です。" for i in range(250))
    code = " ".join(f"def f{i}(x): return (x * {i+1} + {i % 37}) % 257" for i in range(250))
    add("code", 127, code, " def identity(x): return")
    add("multilingual", 511, text, " Hãy dịch sang tiếng Anh. Hà Nội là")
    for country in ("France", "Italy"):
        add(country, 512, logs, f" Answer in English. The capital of {country} is")
    add("multilingual", 512, text, " Dịch sang tiếng Nhật. Nhà ga")
    add("code", 513, code, " def double(x): return x *")
    add("json", 1024, logs, ' Return a JSON array of the keys in order. ["')
    add("multilingual", 2048, text, " What is the meaning of 駅 in English?")
    add("code", 4096, code, " def square(x): return x")
    if len({c["digest"] for c in cases}) != len(cases):
        raise ValueError("Duplicate prompt.")
    return cases


def schedule(cases, passes, seed):
    """Shuffle case order. Within each two rounds each case runs AB then BA or BA then AB."""
    if type(passes) is not int or passes < 2 or passes % 2:
        raise ValueError("Use a positive even pass count.")
    rng = random.Random(seed)
    for k in range(-WARMUPS, passes):
        if k % 2 == 0:
            flips = {c["id"]: bool(rng.getrandbits(1)) for c in cases}
        for c in rng.sample(cases, len(cases)):
            yield k, c, flips[c["id"]] != bool(k % 2)


def check_native(row, case, tokens):
    validate_independent(row, tokens, CONTEXT)
    if (row["prompt_tokens"], row["prompt_digest"]) != (len(case["ids"]), case["digest"]):
        raise ValueError(f"Input token mismatch on {case['id']}.")
    if (row.get("device") != "cuda" or row.get("kv_dtype") != "fp16" or
            row.get("weight_bytes") != WEIGHTS or row.get("kv_bytes") != CACHE or
            row.get("cpu_layers", 0) or row.get("gpu_layers") is not None):
        raise ValueError("Unexpected device, precision, offload or allocation.")


def audit(rows, cases, tokens, passes, seed, *, warmup_only=False, by_case=False):
    """Rebuild the exact schedule before scoring, including all warmup results."""
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Missing or duplicate case names.")
    for c in cases:
        if c["digest"] != token_digest(c["ids"]):
            raise ValueError("Corrupt reference prompt.")
    expected = {}
    mismatches = {}
    groups = {c["id"]: [] for c in cases}
    plan = schedule(cases, passes, seed)
    if warmup_only:
        plan = (p for p in plan if p[0] < 0)
    for row, (turn, case, first) in zip(rows, plan, strict=True):
        key = case["id"]
        if row["turn"] != turn or row["id"] != key or row["marrow_first"] is not first:
            raise ValueError("Missing, duplicated or reordered pair.")
        for name in ("marrow", "torch"):
            if type(row[name + "_clock"]["sm_mhz"]) is not int or row[name + "_clock"]["sm_mhz"] <= 0:
                raise ValueError("Missing clock observation.")
        m, t = row["marrow"], row["torch"]
        check_native(m, case, tokens)
        if (type(t["prefill_ms"]) not in (int, float) or not 0 < t["prefill_ms"] < math.inf or
                t["prompt_digest"] != case["digest"] or t["prompt_tokens"] != len(case["ids"])):
            raise ValueError("Wrong Torch input or timing.")
        a, b = m["token_ids"], t["token_ids"]
        if (not isinstance(b, list) or len(b) != tokens or any(type(i) is not int or i < 0 for i in b)
                or expected.setdefault(key, (a, b)) != (a, b)):
            raise ValueError(f"Missing or unstable output on {key}, round {turn}.")
        # Cases with a known answer must always reproduce the whole sequence.
        if case["expected"] and (a != case["expected"][:tokens] or b != a):
            raise ValueError(f"Reference mismatch on {key}, round {turn}.")
        if a != b:
            if not by_case:
                raise ValueError(f"Token discrepancy on {key}, round {turn}.")
            mismatches[key] = dict(parity_pass=False, marrow_ids=a, torch_ids=b)
        if turn >= 0:
            groups[key].append(row)
    if warmup_only:
        return
    return {k: mismatches[k] if k in mismatches else summarize(v) for k, v in groups.items()}


def summarize(rows):
    def diff(r):
        return r["marrow"]["prefill_ms"] - r["torch"]["prefill_ms"]

    deltas = sorted(map(diff, rows))
    n = len(rows)
    by_order = [median(diff(r) for r in rows if r["marrow_first"] is first) for first in (True, False)]
    # Exact two-sided sign interval, conservative in the presence of ties.
    # Descriptive only. Repeated requests on a single device can be correlated.
    tail = 0
    k = 0
    while (tail + math.comb(n, k)) * 40 <= 2**n:
        tail += math.comb(n, k)
        k += 1
    bounds = [deltas[k-1], deltas[-k]] if k else None
    return dict(pairs=n, wins=sum(x < 0 for x in deltas), ties=deltas.count(0),
                marrow_ms=median(r["marrow"]["prefill_ms"] for r in rows),
                torch_ms=median(r["torch"]["prefill_ms"] for r in rows),
                median_delta_ms=median(deltas), order_deltas_ms=by_order, sign_interval_ms=bounds,
                stable_win=bool(bounds and bounds[1] < 0 and max(by_order) < 0))


def save(path, result):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def measure(args, cases, request, rows, stats):
    # Build payloads up front. No token hashing, writing files, forced sleeps
    # or blocking NVML power queries between the members of a pair.
    packets = {c["id"]: ("/reset\n" + c["prompt"] + "\n").encode() for c in cases}
    with monitor() as (limit, sample, health), session(args) as send:
        stats.update(power_limit_mw=limit, before=health())
        for turn, case, first in schedule(cases, args.passes, args.seed):
            packet = packets[case["id"]]
            if not rows:
                packet = packet[len(b"/reset\n"):]
            row = dict(id=case["id"], turn=turn, marrow_first=first)
            for native in (first, not first):
                name = "marrow" if native else "torch"
                snapshot = sample(True)
                start = perf_counter_ns()
                value = send(packet) if native else request(case, args.tokens)
                row[name + "_wall_ms"] = (perf_counter_ns() - start) / 1e6
                row[name + "_clock"] = snapshot
                row[name] = value
            rows.append(row)
            check_native(row["marrow"], case, args.tokens)
            if turn == -1 and len(rows) == WARMUPS * len(cases):
                # Require all warmups to agree before collecting any measured pair.
                audit(rows, cases, args.tokens, args.passes, args.seed, warmup_only=True, by_case=args.by_case)
        stats["after"] = health()


def run(args):
    import torch
    import tokenizers
    if __package__:
        from .qwen_prefill_torch import prepare
    else:
        from qwen_prefill_torch import prepare

    if args.out.exists():
        raise ValueError("Choose a fresh output path.")
    if digest(args.model / "model.safetensors") != MODEL_SHA:
        raise ValueError("Weights differ from Qwen3-0.6B.")
    if args.passes < 2 or args.passes % 2:
        raise ValueError("Use a positive even pass count.")
    source = Path(__file__).resolve()
    files = ("config.json", "tokenizer_config.json", "tokenizer.json", "generation_config.json")
    cases = workloads(args.model)
    rev = args.revision or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if len(rev) != 40 or any(c not in "0123456789abcdef" for c in rev):
        raise ValueError("Provide a full commit SHA for an archived source tree.")
    report = dict(complete=False, git=rev, command=sys.orig_argv, os=platform.platform(), python=sys.version,
                  model_sha256=MODEL_SHA, files={k: digest(args.model / k) for k in files},
                  sources={k: digest(source.with_name(k)) for k in
                           (source.name, "qwen_prefill_torch.py", "bench_prefill.py", "bench_cuda_transition.py")},
                  runner=digest(args.runner), cubin=digest(args.cubin), tokenizer=tokenizers.__version__,
                  gpu=subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,power.limit",
                                               "--format=csv,noheader"], text=True).strip(),
                  seed=args.seed, passes=args.passes, warmups=WARMUPS, context=CONTEXT, cases=cases, batches=[],
                  metric="warm host IDs to first host greedy token in ms, full prefill, no tokenization")
    save(args.out, report)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.context = CONTEXT
    with torch.cuda.stream(torch.cuda.Stream()):
        info, request = prepare(args.model, cases, args.context, args.peer)
        if (info["weight_bytes"], info["kv_bytes"]) != (TORCH_WEIGHTS, CACHE):
            raise ValueError(f"Unexpected Torch weight or KV storage: {info!r}")
        report["peer"] = info
        print("Compiled", args.peer, info, flush=True)
        summaries = {}
        for tokens in (1, 16):
            args.tokens = tokens
            batch = dict(tokens=tokens, rows=[], telemetry={})
            group = cases if tokens == 1 else [c for c in cases if c["expected"]]
            report["batches"].append(batch)
            try:
                measure(args, group, request, batch["rows"], batch["telemetry"])
                summaries[tokens] = audit(batch["rows"], group, tokens, args.passes, args.seed,
                                          by_case=args.by_case)
            finally:
                save(args.out, report)
            print("Verified", args.peer, tokens, len(batch["rows"]), flush=True)
    failed = [name for batch in summaries.values() for name, row in batch.items() if row.get("parity_pass") is False]
    report.update(complete=True, summary=summaries, parity_pass=not failed, failed_cases=failed)
    if failed:
        print("OUTPUT MISMATCH, no suite ranking:", failed, file=sys.stderr)
    save(args.out, report)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8", errors="replace")
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "runner", "cubin", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--peer", choices=("gqa", "sdpa"), required=True)
    p.add_argument("--passes", type=int, default=24)
    p.add_argument("--seed", type=int, default=38179)
    p.add_argument("--by-case", action="store_true",
                   help="Preserve mismatched challenge cases without scoring them. Never produce a suite ranking.")
    p.add_argument("--revision", help="Source SHA when running from a git archive")
    run(p.parse_args())
