"""Compare real, isolated CLI invocations on one prompt without network access."""
import json
from pathlib import Path
import statistics
import subprocess
import time
from marrow_projects import Parser
import marrow_ui as ui


def trial(runner, model, args):
    command = [runner, "generate", model, "--device", args.device, "--prompt", args.prompt,
               "--max-tokens", str(args.max_tokens), "--temp", "0", "--chat-format", "raw",
               "--deterministic", "--json"]
    start = time.perf_counter()
    proc = subprocess.run(command, capture_output=True, timeout=300)
    elapsed = time.perf_counter() - start
    if proc.returncode:
        raise ValueError(proc.stderr.decode("utf8", "replace").strip() or f"{model}: generation failed")
    row = json.loads(proc.stdout)
    tokens = row["token_ids"]
    if not tokens or len(tokens) != row["generated_tokens"]:
        raise ValueError(f"Inconsistent generation count for {model}.")
    size = len(row["text"].encode("utf8"))
    return dict(device=row["device"], generated_tokens=len(tokens), output_bytes=size,
                wall_ms=elapsed * 1000, bytes_s=size / elapsed,
                prompt_tokens=row.get("prompt_tokens"), prefill_ms=row.get("prefill_ms"),
                decode_tok_s=row.get("decode_tok_s"), token_ids=tokens, text=row["text"])


def benchmark(argv, runner, resolve, default):
    parser = Parser(prog="marrow benchmark", description=__doc__)
    parser.add_argument("model", nargs="?")
    parser.add_argument("--against", action="append", default=[], help="Second local model, repeatable")
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--device", choices=["cpu", "cuda", "metal"], default="cpu")
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--runs", type=int, default=3, help="Measured runs per model after one warmup")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.runs < 1 or args.max_tokens < 1:
        parser.error("Use positive --runs and --max-tokens.")
    names = [args.model or default(), *args.against]
    paths = [resolve(name) for name in names]
    if len(paths) != len({Path(path).resolve() for path in paths}):
        parser.error("Each model must be distinct.")
    results = []
    for name, path in zip(names, paths):
        first = trial(runner, path, args)
        if first["device"] != args.device:
            raise ValueError(f"{name}: requested {args.device}, got {first['device']}.")
        results.append(dict(model=name, path=path, warmup=first, samples=[]))
    for index in range(args.runs):
        offset = index % len(results)
        for result in results[offset:] + results[:offset]:
            row = trial(runner, result["path"], args)
            if row["device"] != args.device or row["token_ids"] != result["warmup"]["token_ids"]:
                raise ValueError(f"{result['model']}: generation changed between runs.")
            result["samples"].append(row)
    for result in results:
        rows = result["samples"]
        result["median_ms"] = statistics.median(r["wall_ms"] for r in rows)
        result["median_bytes_s"] = statistics.median(r["bytes_s"] for r in rows)
        result["total_bytes_s"] = 1000 * sum(r["output_bytes"] for r in rows) / sum(r["wall_ms"] for r in rows)
        for key in ("prefill_ms", "decode_tok_s"):
            values = [r[key] for r in rows]
            result[key] = statistics.median(values) if None not in values else None
    if args.json:
        print(json.dumps(dict(status="ok", prompt=args.prompt, device=args.device, runs=args.runs,
                              max_tokens=args.max_tokens, results=results), allow_nan=False))
    elif ui.TTY:
        ui.comparison(results, args.device, args.runs)
    else:
        print(f"{args.device.upper()}   {args.runs} measured runs per model after one warmup")
        print("   Total ms   Prefill ms     Bytes/s    Decode tok/s   Tokens   Model")
        for index, r in enumerate(results):
            label = Path(r["path"]).name if not args.model and index == 0 else r["model"]
            rate = "-" if r["decode_tok_s"] is None else f"{r['decode_tok_s']:.1f}"
            prefill = "-" if r["prefill_ms"] is None else f"{r['prefill_ms']:.3f}"
            print(f"{r['median_ms']:11.2f}{prefill:>13}{r['median_bytes_s']:12.1f}{rate:>16}"
                  f"{r['warmup']['generated_tokens']:9d}   {label}")
        print("Medians. Total ms and bytes/s include startup and loading. Prefill measures prompt processing.")
        print("Decode tok/s excludes prefill. Token counts can differ across tokenizers.")
    return 0
