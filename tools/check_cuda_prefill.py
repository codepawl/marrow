"""Recompute two prefill reports from raw pairs. Output JSON only if both agree."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import median

if __package__:
    from . import bench_cuda_prefill as bench
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import bench_cuda_prefill as bench


def check_peer(data, name, cases, by_case):
    info = data["peer"]
    if (data["complete"] is not True or data["warmups"] != bench.WARMUPS
            or data["context"] != bench.CONTEXT or data["model_sha256"] != bench.MODEL_SHA
            or data["cases"] != cases or info["attention"] != name or info["backend"] != "inductor"
            or info["weight_bytes"] != bench.TORCH_WEIGHTS or info["kv_bytes"] != bench.CACHE
            or info["dtype"] != "float16" or info["device"] != "cuda" or info["context"] != bench.CONTEXT
            or info["fullgraph"] is not True or info["cuda_graph_replay"] is not True
            or [b["tokens"] for b in data["batches"]] != [1, 16]):
        raise ValueError(f"{name} metadata or workload discrepancy.")
    verified, outputs = {}, {}
    for batch in data["batches"]:
        count = batch["tokens"]
        group = cases if count == 1 else [c for c in cases if c["expected"]]
        rows = batch["rows"]
        summary = bench.audit(rows, group, count, data["passes"], data["seed"], by_case=by_case)
        if summary != data["summary"][str(count)]:
            raise ValueError(f"{name} summary does not match the raw samples.")
        for r in rows:
            ids = r["marrow"]["token_ids"]
            if outputs.setdefault(r["id"], ids[:1]) != ids[:1]:
                raise ValueError("First token changed with output budget.")
            for runtime in ("marrow", "torch"):
                wall = r[runtime + "_wall_ms"]
                # The CLI reports time rounded to 0.01 ms.
                if not math.isfinite(wall) or r[runtime]["prefill_ms"] > wall + 0.01:
                    raise ValueError(f"Model time exceeds request time for {r['id']}.")
        for key, stats in summary.items():
            if stats.get("parity_pass") is False:
                continue
            samples = [r for r in rows if r["id"] == key and r["turn"] >= 0]
            stats["paired_change_pct"] = median(100 * (r["marrow"]["prefill_ms"] /
                                                        r["torch"]["prefill_ms"] - 1) for r in samples)
            for runtime in ("marrow", "torch"):
                stats[runtime + "_mhz"] = median(r[runtime + "_clock"]["sm_mhz"] for r in samples)
                latencies = sorted(r[runtime]["prefill_ms"] for r in samples)
                stats[runtime + "_p95_ms"] = latencies[math.ceil(0.95 * len(samples)) - 1]
        verified[str(count)] = summary
    failed = [k for group in verified.values() for k, v in group.items() if v.get("parity_pass") is False]
    if data.get("parity_pass", True) is not (not failed) or data.get("failed_cases", []) != failed:
        raise ValueError("Parity status disagrees with raw outputs.")
    return verified, outputs


def compare(gqa, sdpa, cases, *, by_case=False):
    for field in ("runner", "cubin", "git", "gpu", "os", "files", "sources", "tokenizer", "model_sha256",
                  "metric", "seed", "passes", "warmups", "context"):
        if gqa[field] != sdpa[field]:
            raise ValueError(f"Different {field} across reports.")
    for field in ("cuda", "torch", "gpu", "decode_attended_limits"):
        if gqa["peer"][field] != sdpa["peer"][field]:
            raise ValueError(f"Different Torch {field} across reports.")
    g, ids = check_peer(gqa, "gqa", cases, by_case)
    s, ids2 = check_peer(sdpa, "sdpa", cases, by_case)
    if ids != ids2:
        raise ValueError("Different outputs across attention implementations.")
    failed = {key: data.get("failed_cases", []) for key, data in (("gqa", gqa), ("sdpa", sdpa))}
    return dict(parity_pass=not any(failed.values()), failed_cases=failed, git=gqa["git"], gpu=gqa["gpu"], pairs_per_case=gqa["passes"], gqa=g, sdpa=s)


def check_repeat(current, prior, report, *, by_case=False):
    """A failed earlier warmup is evidence of drift even when this run passed."""
    for name, now, old in zip(("gqa", "sdpa"), current, prior, strict=True):
        for field in ("runner", "cubin", "gpu", "files", "model_sha256", "cases", "seed",
                      "warmups", "passes", "context", "tokenizer"):
            if now[field] != old[field]:
                raise ValueError(f"Prior comparison changed {field}.")
        for field in ("torch", "cuda", "gpu", "attention", "backend", "weight_bytes", "kv_bytes"):
            if now["peer"][field] != old["peer"][field]:
                raise ValueError(f"Prior Torch configuration changed {field}.")
        key = "qwen_prefill_torch.py"
        if now["sources"][key] != old["sources"][key]:
            raise ValueError("Prior Torch implementation changed.")
        cases = now["cases"]
        earlier = old["batches"][0]
        if earlier["tokens"] != 1:
            raise ValueError("Expected the original one-token batch.")
        count = bench.WARMUPS * len(cases)
        # A strict run may have ended after warmup with no timed samples.
        rows = earlier["rows"]
        warming = len(rows) == count
        bench.audit(rows, cases, 1, old["passes"], old["seed"], by_case=True, warmup_only=warming)
        prior_ids = {r["id"]: [r[k]["token_ids"][0] for k in ("marrow", "torch")] for r in rows}
        for row in now["batches"][0]["rows"][:count]:
            case = row["id"]
            ids = [row[k]["token_ids"][0] for k in ("marrow", "torch")]
            if len(set(prior_ids[case] + ids)) == 1:
                continue
            if not by_case:
                raise ValueError(f"Cross-session token discrepancy on {name} {case}.")
            report["parity_pass"] = False
            if case not in report["failed_cases"][name]:
                report["failed_cases"][name].append(case)
            report[name]["1"][case] = dict(parity_pass=False, prior_ids=prior_ids[case], current_ids=ids)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("gqa", "sdpa", "model"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--by-case", action="store_true",
                   help="Show failures alongside scoreable cases. The default requires full output parity.")
    p.add_argument("--prior", nargs=2, type=Path, metavar=("GQA", "SDPA"),
                   help="Check the same inputs against an earlier session, including rejected warmups.")
    args = p.parse_args()
    data = [json.loads(path.read_bytes()) for path in (args.gqa, args.sdpa)]
    if bench.digest(args.model / "model.safetensors") != bench.MODEL_SHA:
        raise ValueError("Unexpected model weights.")
    for name in ("tokenizer.json", "config.json", "generation_config.json", "tokenizer_config.json"):
        if bench.digest(args.model / name) != data[0]["files"][name]:
            raise ValueError(f"Different model file {name}.")
    verified = compare(*data, bench.workloads(args.model), by_case=args.by_case)
    if args.prior:
        prior = [json.loads(path.read_bytes()) for path in args.prior]
        check_repeat(data, prior, verified, by_case=args.by_case)
    print(json.dumps(verified, indent=2, allow_nan=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8", errors="replace")
    main()
