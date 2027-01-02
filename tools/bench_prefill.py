"""Compare resident causal generation on identical local HF weights and raw prompts."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from time import perf_counter_ns


def digest(file):
    with file.open("rb") as stream:
        sha = hashlib.sha256()
        for chunk in iter(lambda: stream.read(2**20), b""):
            sha.update(chunk)
        return sha.hexdigest()


def inputs(args):
    prompts = json.loads(args.prompts.read_bytes())
    if not prompts or not isinstance(prompts, list) or not all(
            isinstance(p, str) and p and p == p.strip() and p[0] != "/" and p.isprintable() for p in prompts):
        raise ValueError("Provide a JSON list of single-line prompts without chat commands.")
    return prompts


def load_tokenizer(path):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(path))
    return tokenizer if hasattr(tokenizer, "encode") else tokenizer.compile()


def token_digest(ids):
    """Match the little-endian uint64 FNV-1a digest from marrow_run."""
    h = 14695981039346656037
    for token in ids:
        for byte in token.to_bytes(8, "little"):
            h = ((h ^ byte) * 1099511628211) & 0xffffffffffffffff
    return f"{h:016x}"


def validate_independent(row, tokens, context, *, single=False):
    n = row.get("prompt_tokens")
    ids = row.get("token_ids")
    signature = row.get("prompt_digest")
    if (type(n) is not int or n <= 0 or n + tokens > context or
            not isinstance(signature, str) or len(signature) != 16 or
            any(c not in "0123456789abcdef" for c in signature)):
        raise ValueError("Invalid prompt identity or context overflow.")
    if not single and (type(row.get("prefill_tokens")) is not int or row["prefill_tokens"] != n
                       or type(row.get("reused_prefix_tokens")) is not int or row["reused_prefix_tokens"] != 0):
        raise ValueError("Missing full prefill evidence or contaminated prefix cache.")
    if (not isinstance(ids, list) or len(ids) != tokens or
            any(type(i) is not int or i < 0 for i in ids)):
        raise ValueError("Invalid output IDs or early stop.")
    if row.get("status") != "ok" or row.get("deterministic") is not True or row.get("chat_format") != "raw":
        raise ValueError("Expected deterministic raw generation.")
    if row.get("generated_tokens") != tokens or row.get("token_digest") != token_digest(ids):
        raise ValueError("Inconsistent output token accounting.")
    for k in ("prefill_ms", "decode_tok_s") if tokens > 1 else ("prefill_ms",):
        v = row.get(k)
        if type(v) not in (float, int) or not math.isfinite(v) or v <= 0:
            raise ValueError(f"Invalid timing for {k}.")


def schedule(count, passes, single=False):
    # The second visit can trigger graph capture. Keep all startup passes separate.
    return [(turn, (i + turn) % count) for turn in range(1 if single else -2, passes + 1)
            for i in range(count)]


def native(args, exe, prompts, order):
    cmd = [exe, "chat", args.model, "--device", args.device, "--max-seq", str(args.context),
           "--max-tokens", str(args.tokens), "--quant", args.dtype,
           "--kv-dtype", "fp16" if args.dtype == "f16" else "f32",
           "--deterministic", "--chat-format", "raw", "--json"]
    stream = "\n/reset\n".join(prompts[i] for _, i in order) + "\n/quit\n"
    env = os.environ.copy()
    if args.device == "cuda":
        env["MARROW_CUDA_CUBIN"] = str(exe.resolve().with_name("marrow_cuda_train_ops.cubin"))

    def execute(argv, data):
        start = perf_counter_ns()
        proc = subprocess.run(argv, input=data, capture_output=True, timeout=600, env=env)
        elapsed = (perf_counter_ns() - start) / 1e6
        if proc.returncode:
            raise RuntimeError((proc.stderr or proc.stdout).decode("utf8", "replace")[-800:])
        records = [json.loads(line) for line in proc.stdout.splitlines()]
        if args.single:
            records[0]["wall_ms"] = elapsed
        return records

    if args.single:
        cmd[1] = "generate"
        rows = []
        for _, i in order:
            rows.extend(execute([*cmd, "--prompt", prompts[i]], None))
    else:
        rows = execute(cmd, stream.encode("utf8"))
    if len(rows) != len(order):
        raise RuntimeError("Incomplete response stream.")
    for row in rows:
        validate_independent(row, args.tokens, args.context, single=args.single)
        if row.get("kv_dtype") != ("fp16" if args.dtype == "f16" else "f32"):
            raise RuntimeError("Unexpected KV precision.")
        if row["device"] != args.device or row.get("cpu_layers", 0) or row.get("gpu_layers") is not None:
            raise RuntimeError("Expected the whole model on the requested device.")
        if args.device == "cuda" and not (row["weight_bytes"] and row["kv_bytes"]):
            raise RuntimeError("Missing accelerator allocation statistics.")
    keys = ("device", "weight_bytes", "kv_bytes", "kv_dtype", "load_ms")
    return {k: rows[0].get(k) for k in keys}, rows


def run_torch(args):
    import inspect
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cuda = args.device == "cuda"
    dtype = torch.float16 if args.dtype == "f16" else torch.float32
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=dtype, attn_implementation="sdpa")
    model.to(args.device).eval()
    if not all(p.device.type == args.device and p.dtype == dtype for p in model.parameters()):
        raise RuntimeError("PyTorch parameter placement or precision mismatch.")
    tokenizer = load_tokenizer(args.model / "tokenizer.json")
    tokenized = [tokenizer.encode(p, add_special_tokens=False).ids for p in inputs(args)]
    prompts = [torch.tensor([ids], pin_memory=cuda) for ids in tokenized]
    params = inspect.signature(model.forward).parameters
    cache_key = "past_key_values" if "past_key_values" in params else "cache"
    keep = "logits_to_keep" if "logits_to_keep" in params else "num_logits_to_keep"
    extra = {keep: 1} if keep in params else {}
    if cuda:
        torch.cuda.synchronize()
    info = dict(torch=torch.__version__, transformers=transformers.__version__, device=args.device,
                dtype=str(dtype), cache=cache_key, logits=extra,
                weight_bytes=sum(p.numel()*p.element_size() for p in model.parameters()))
    if cuda:
        info.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    eos = model.config.eos_token_id
    stop = set(eos if isinstance(eos, list) else [eos])

    @torch.inference_mode()
    def trial(prompt):
        cache = None
        outputs = []
        start = perf_counter_ns()
        ids = prompt.to(args.device, non_blocking=cuda)
        for i in range(args.tokens):
            result = model(input_ids=ids, use_cache=True, **{cache_key:cache}, **extra)
            cache = getattr(result, cache_key)
            ids = result.logits[:, -1, :].argmax(-1, keepdim=True)
            outputs.append(ids)
            if i == 0:
                first = ids.item()
                boundary = perf_counter_ns()
                if first in stop:
                    break
        if cuda:
            torch.cuda.synchronize()
        end = perf_counter_ns()
        tokens = torch.cat(outputs, dim=1).tolist()[0]
        if any(t in stop for t in tokens[:-1]):
            raise RuntimeError("Prompt produced an early EOS. Choose a shorter generation budget.")
        if hasattr(cache, "get_seq_length") and int(cache.get_seq_length()) != prompt.size(1) + len(tokens) - 1:
            raise RuntimeError("Unexpected KV cache length.")
        return dict(prefill_ms=(boundary-start)/1e6, decode_tok_s=(len(tokens)-1)*1e9/(end-boundary),
                    prompt_tokens=prompt.size(1), prompt_digest=token_digest(prompt[0].tolist()), token_ids=tokens)

    rows = [trial(prompts[i]) for _, i in schedule(len(prompts), args.passes)]
    print(json.dumps([info, rows], allow_nan=False))


def torch_child():
    # Release all accelerator allocations before the next runner loads its model.
    cmd = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), *sys.argv[1:], "--torch-child"]
    p = subprocess.run(cmd, capture_output=True, timeout=600)
    if p.returncode:
        raise RuntimeError(p.stderr.decode("utf8", "replace")[-1800:])
    return json.loads(p.stdout.splitlines()[-1])


def summarize(rows):
    if not rows or not all(r["matches"] for r in rows):
        raise ValueError("Refusing to score missing or mismatched runs.")
    result = {}
    for engine in sorted({r["engine"] for r in rows}):
        group = [r for r in rows if r["engine"] == engine]
        warm = [r for r in group if r["pass"] > 0]
        first = [r["prefill_ms"] for r in group if r["first"]]
        latency = [r["prefill_ms"] for r in warm]
        rate = [r["decode_tok_s"] for r in warm]
        total = [r["prefill_ms"] + 1000 * (len(r["token_ids"])-1) / r["decode_tok_s"] for r in warm]
        result[engine] = dict(samples=len(warm), first_ms=median(first), prefill_ms=median(latency),
                              decode_tok_s=median(rate), generation_ms=median(total),
                              prefill_range=[min(latency),max(latency)], decode_range=[min(rate),max(rate)])
        if "wall_ms" in warm[0]:
            result[engine]["wall_ms"] = median(r["wall_ms"] for r in warm)
    return result


def compare(args):
    prompts = inputs(args)
    order = schedule(len(prompts), args.passes, args.single)
    runners = {"before":args.baseline, "marrow":args.runner}
    if not args.native_only:
        runners["torch"] = None
    if args.output.exists():
        raise ValueError("Choose a fresh output path.")
    report = dict(system=platform.platform(), device=args.device, dtype=args.dtype,
                  mode="fresh-process" if args.single else "resident", warmups=0 if args.single else 3, threads=args.threads,
                  context=args.context, tokens=args.tokens, passes=args.passes,
                  prompts=prompts, models={p.name:digest(p) for p in args.model.glob("*.safetensors")
                                         if p.name.startswith("model")},
                  binaries={name:digest(path) for name,path in runners.items() if path},
                  protocol=digest(Path(__file__)), launches=[], runs=[])
    if args.device == "cuda":
        report["cubins"] = {name:digest(path.resolve().parent / "marrow_cuda_train_ops.cubin")
                            for name,path in runners.items() if path}
    names = list(runners)
    expected = {}
    for rnd in range(args.rounds):
        shift = rnd % len(names)
        plan = names[shift:] + names[:shift]
        if (rnd // len(names)) % 2:
            plan.reverse()
        for engine in plan:
            exe = runners[engine]
            info, samples = native(args, exe, prompts, order) if exe else torch_child()
            if len(samples) != len(order):
                raise RuntimeError("Incomplete response stream.")
            report["launches"].append(dict(engine=engine, round=rnd, info=info))
            for j, ((turn, index), sample) in enumerate(zip(order, samples)):
                row = {k:sample[k] for k in ("prefill_ms","decode_tok_s","token_ids","prompt_tokens","prompt_digest")}
                if args.single:
                    row["wall_ms"] = sample["wall_ms"]
                if exe and not args.single:
                    row.update(prefill_tokens=sample["prefill_tokens"], reused_prefix_tokens=sample["reused_prefix_tokens"])
                if (len(row["token_ids"]) != args.tokens or row["prompt_tokens"] + args.tokens > args.context
                        or not all(0 < row[k] < math.inf for k in ("prefill_ms", "decode_tok_s"))):
                    raise RuntimeError(f"Expected {args.tokens} tokens and valid timings. Check EOS and context.")
                prediction = (row["prompt_tokens"], row["prompt_digest"], row["token_ids"])
                row["matches"] = expected.setdefault(index, prediction) == prediction
                row.update(engine=engine, index=index, round=rnd, first=args.single or j == 0)
                row["pass"] = turn
                report["runs"].append(row)
            report["mismatches"] = sum(not r["matches"] for r in report["runs"])
            report["complete"] = len(report["launches"]) == len(names) * args.rounds
            if report["complete"] and not report["mismatches"]:
                report["summary"] = summarize(report["runs"])
            args.output.write_text(json.dumps(report,allow_nan=False,indent=2),encoding="utf8")
            print(rnd, engine, len(samples), report["mismatches"], flush=True)
    if report["mismatches"]:
        raise RuntimeError("Token or length discrepancy. Inspect output before comparing timings.")


def main():
    sys.stdout.reconfigure(encoding="utf8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("runner","baseline","model","prompts","output"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--device",choices=["cpu","cuda"],required=True)
    p.add_argument("--dtype",choices=["f32","f16"],default="f32")
    p.add_argument("--tokens",type=int,default=48)
    p.add_argument("--context",type=int,default=128)
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--rounds",type=int,default=3)
    p.add_argument("--passes",type=int,default=2)
    p.add_argument("--native-only",action="store_true")
    p.add_argument("--single", action="store_true", help="Start a fresh native generate process per prompt")
    p.add_argument("--torch-child",action="store_true",help=argparse.SUPPRESS)
    args = p.parse_args()
    if min(args.threads,args.rounds,args.passes)<1 or not 2 <= args.tokens < args.context:
        p.error("Choose positive counts and at least two output tokens below the context limit.")
    if args.device=="cpu" and args.dtype!="f32":
        p.error("Use FP32 for CPU comparisons.")
    os.environ.update(USE_TF="0", USE_FLAX="0", BLOOD_THREADS=str(args.threads), OMP_NUM_THREADS=str(args.threads),
                      HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false")
    if args.single:
        args.native_only = True
    if args.torch_child:
        run_torch(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
