"""Capture real CLI stdout and time the last visible token of the 35B HDD comparison."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time

from benchmark_marrow_startup import new_copy, volume_counters

PROMPT = "The capital of France is"
IDS = [760, 6511, 314, 9338, 369]
# The original prompt produces a repeating sentence. Check every byte against
# that reference. This measures latency on this trace, not answer quality.
CYCLE = [" Paris", ".", "\n", "The", " capital", " of", " France", " is"]
MILESTONES = (1, 12, 32, 64, 128)


def pieces(count):
    return [CYCLE[i % len(CYCLE)] for i in range(count)]


def reference(args):
    if not args.reference:
        return PROMPT, IDS, pieces(args.count)
    ref = json.loads(args.reference.read_text(encoding="utf8"))
    expected = ref["pieces"][:args.count]
    if (not ref["prompt"] or not ref["prompt_ids"] or len(expected) != args.count
            or not all(isinstance(p, str) and p for p in expected)):
        raise ValueError("Expected a prompt, its token IDs and one nonempty string per output token")
    return ref["prompt"], ref["prompt_ids"], expected


def command(engine, model, args):
    prompt = args.prompt
    if engine == "llama.cpp":
        return [str(args.llama.resolve()), "-m", str(model), "--load-mode", "mmap", "--lazy-mode", "on",
                "--cpu-moe", "-ngl", "all", "-t", "8", "-c", "768", "--no-warmup", "--no-repack",
                "--no-conversation", "--no-display-prompt", "--simple-io", "--color", "off",
                "--temp", "0", "--ignore-eos", "--perf", "--verbose-prompt", "-lv", "4", "-n", str(args.count), "-p", prompt]
    return [str(args.marrow.resolve()), "hybrid", str(model), "--prompt", prompt,
            "--max-seq", "768", "--max-tokens", str(args.count), "--ignore-eos", "--deterministic"]


def check_stream(events, log, engine, expected, ids):
    count = len(expected)
    # A pipe can split or merge writes. Timestamp each piece when its last byte arrives.
    text = ""
    clean = ""
    times = []
    for ms, chunk in events:
        text += chunk
        clean = text.replace("\r\n", "\n")
        while len(times) < len(expected) and clean.startswith("".join(expected[:len(times) + 1])):
            times.append(ms)
    if len(times) != count or clean[len("".join(expected)):].strip("\n"):
        raise ValueError(f"Unexpected completion from {engine}: {text!r}")
    if engine == "llama.cpp":
        found = [int(n) for n in re.findall(r"(\d+) -> '", log)]
        if found != ids or f"number of tokens in prompt = {len(ids)}" not in log or not re.search(rf"/\s*{count - 1} runs\b", log):
            raise ValueError("Unexpected llama.cpp prompt IDs or decode count")
        if "load_mode = mmap" not in log or "CUDA0 model buffer" not in log:
            raise ValueError("Expected CUDA and mmap in the llama.cpp loader log")
    elif f"{count} toks" not in log or f"kv={count + len(ids) - 1}]" not in log:
        raise ValueError("Unexpected Marrow prompt or decode count")
    return times


def wait_quiet(folder):
    prev = volume_counters(folder)
    for _ in range(60):
        time.sleep(1)
        now = volume_counters(folder)
        if sum(now[k] - prev[k] for k in ("read_bytes", "write_bytes")) < 8 * 1024**2:
            return now
        prev = now
    raise RuntimeError("The benchmark volume is busy")


def capture(engine, model, args):
    cmd = command(engine, model, args)
    events = []
    trace = []
    done = threading.Event()
    if args.disk:
        import psutil

        def disk_read():
            return psutil.disk_io_counters(perdisk=True)[args.disk].read_bytes

        def sample():
            while not done.wait(0.25):
                count = disk_read()
                trace.append([elapsed(), count - initial])

    def elapsed():
        return round((time.perf_counter_ns() - start) / 1e6, 3)

    with tempfile.TemporaryFile() as err:
        before = wait_quiet(model.parent)
        if args.disk:
            initial = disk_read()
            sampler = threading.Thread(target=sample, daemon=True)
        start = time.perf_counter_ns()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, stdin=subprocess.DEVNULL, bufsize=0)
        timer = threading.Timer(900, proc.kill)
        timer.start()
        if args.disk:
            sampler.start()
        try:
            while chunk := proc.stdout.read(8192):
                events.append([elapsed(), chunk.decode("utf8", "replace")])
            rc = proc.wait(timeout=30)
            wall = elapsed()
        finally:
            done.set()
            timer.cancel()
            if args.disk:
                sampler.join()
        err.seek(0)
        log = err.read().decode("utf8", "replace")
    after = volume_counters(model.parent)
    if rc:
        raise RuntimeError(log[-1000:])
    times = check_stream(events, log, engine, args.expected, args.ids)
    cmd[0] = Path(cmd[0]).name
    cmd[cmd.index(str(model))] = model.name
    keys = ("loading model tensors", "offloaded ", "CUDA0 model buffer", "tensor overrides to CPU",
            "number of tokens in prompt", "n_threads = 8", "prompt eval time", "eval time =", f"{args.count} toks")
    evidence = [line.strip() for line in log.splitlines() if any(k in line for k in keys)
                and "system_info" not in line and not any(c in line for c in ("/" + "Users/", chr(92)))]
    return dict(engine=engine, command=cmd, stdout=events, diagnostic_lines=evidence, first_ms=times[0], final_ms=times[-1],
                piece_ms=times, exit_ms=wall, volume_io={k: after[k] - before[k] for k in before},
                disk_read_samples=trace, milestones_ms={str(k): times[k - 1] for k in MILESTONES if k <= len(times)})


def cases(args):
    pair = [("llama.cpp", args.gguf), ("Marrow", args.pack)]
    for number in range(args.pairs):
        for engine, source in (pair if number % 2 == 0 else reversed(pair)):
            yield number + 1, engine, source


def header(args):
    return dict(prompt=args.prompt, prompt_ids=args.ids, pieces=args.expected, count=args.count, pairs=args.pairs,
                repeats=args.repeats, runs=[], pieces_matched=False,
                llama_version=subprocess.run([args.llama.resolve(), "--version"], check=True,
                                             capture_output=True, text=True).stderr.strip(),
                method="Process launch to receipt of each output piece on stdout. CRLF normalized. "
                       "One fresh unbuffered copy per engine per pair. Order alternates. No cache flush. "
                       "Separate reopen processes. Copying and packing excluded. Drive counters include unrelated I/O.",
                samples="Elapsed milliseconds and cumulative physical disk read bytes, sampled every 250 ms."
                if args.disk else None)


def measure_file(args, pair, engine, path, report):
    for i in range(1 + args.repeats):
        row = capture(engine, path, args)
        if args.disk and not row["disk_read_samples"]:
            raise ValueError("Missing disk samples. Check --disk.")
        row.update(pair=pair, phase="first" if not i else "repeat", repeat=i)
        print(engine, pair, i, row["milestones_ms"], flush=True)
        report["runs"].append(row)
        report["pieces_matched"] = len(report["runs"]) == args.pairs * 2 * (1 + args.repeats)
        temp = args.output.with_suffix(args.output.suffix + ".tmp")
        temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        temp.replace(args.output)


def benchmark(args):
    report = header(args)
    for pair, engine, source in cases(args):
        print("Preparing", pair, engine, flush=True)
        with tempfile.TemporaryDirectory(dir=args.fresh_dir) as tmp:
            path = new_copy(source.resolve(), Path(tmp).resolve())
            measure_file(args, pair, engine, path, report)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("marrow", "llama", "gguf", "pack", "fresh-dir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--count", type=int, choices=MILESTONES[1:], default=12)
    parser.add_argument("--pairs", type=int, default=1, help="Fresh pairs with alternating launch order.")
    parser.add_argument("--repeats", type=int, default=3, help="Separate reopen launches per file.")
    parser.add_argument("--reference", type=Path, help="JSON with prompt, prompt_ids and expected pieces.")
    parser.add_argument("--disk", help="Physical disk identifier for the optional psutil trace.")
    opts = parser.parse_args()
    if opts.output.exists() or opts.repeats < 0 or opts.pairs < 1 or not opts.fresh_dir.is_dir():
        parser.error("Use a new output file, existing fresh directory with positive pairs and nonnegative repeats.")
    opts.prompt, opts.ids, opts.expected = reference(opts)
    benchmark(opts)
