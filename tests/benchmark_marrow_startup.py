"""Measure a fresh hybrid process through the final token, with optional fresh file copies."""

import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time


def volume_counters(path):
    """Read cumulative counters for the whole volume, including unrelated I/O."""
    drive = path.resolve().drive
    if os.name != "nt" or len(drive) != 2 or drive[0] not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz" or drive[1] != ":":
        raise ValueError("--volume-io requires a local Windows drive.")
    script = (f"Get-CimInstance Win32_PerfRawData_PerfDisk_LogicalDisk -Filter \"Name='{drive}'\" | "
              "Select-Object DiskReadBytesPersec,DiskWriteBytesPersec,DiskReadsPersec,DiskWritesPersec | "
              "ConvertTo-Json -Compress")
    result = subprocess.run([shutil.which("pwsh") or "powershell.exe", "-NoLogo", "-NonInteractive",
                             "-Command", script], capture_output=True, check=True, timeout=30)
    raw = json.loads(result.stdout)
    return dict(read_bytes=int(raw["DiskReadBytesPersec"]), write_bytes=int(raw["DiskWriteBytesPersec"]),
                reads=int(raw["DiskReadsPersec"]), writes=int(raw["DiskWritesPersec"]))


def measure(binary, model, args):
    command = [binary, "hybrid", model, "--tokens", args.tokens, "--max-tokens", str(args.count),
               "--max-seq", str(args.seq), "--deterministic", "--ignore-eos", "--json"]
    before = volume_counters(model) if args.volume_io else None
    start = time.perf_counter_ns()
    result = subprocess.run(command, capture_output=True, timeout=args.timeout)
    wall_ms = (time.perf_counter_ns() - start) / 1e6
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf8", "replace"))
    row = json.loads(result.stdout)
    if before:
        after = volume_counters(model)
        row["volume_io"] = {k: after[k] - v for k, v in before.items()}
        if min(row["volume_io"].values()) < 0:
            raise RuntimeError("Volume counters reset during measurement.")
    if row["status"] != "ok" or len(row["token_ids"]) != args.count:
        raise ValueError(row)
    row["wall_ms"] = round(wall_ms, 3)
    row["phase_sum_ms"] = round(sum(row[k] for k in ("load_ms", "prefill_ms", "decode_ms")), 3)
    if not 0 < row["phase_sum_ms"] <= wall_ms + 1:
        raise ValueError(f"Implausible phase sum {row}")
    if "first_token_ms" in row and not 0 < row["first_token_ms"] <= row["generation_ms"] <= wall_ms + 1:
        raise ValueError(f"Implausible generation times {row}")
    return row


def new_copy(model, target):
    # /J requests unbuffered I/O. This does not flush unrelated OS or device caches.
    if os.name != "nt":
        raise ValueError("--fresh-dir requires Windows robocopy /J.")
    # Only the destination drive is timed. A separate source drive avoids
    # competing reads and writes on the same disk while preparing a fresh file.
    result = subprocess.run(["robocopy", model.parent, target, model.name, "/J", "/R:0", "/W:0", "/NP"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    copy = target / model.name
    if result.returncode != 1 or copy.stat().st_size != model.stat().st_size:
        raise RuntimeError(result.stdout.decode(errors="replace"))
    return copy


def benchmark(args):
    cases = {"candidate": (args.runner.resolve(), args.model.resolve())}
    if args.baseline:
        cases["baseline"] = ((args.baseline_runner or args.runner).resolve(), args.baseline.resolve())
    if args.baseline_runner and not args.baseline:
        raise ValueError("--baseline-runner requires --baseline.")
    for binary, model in cases.values():
        if not binary.is_file() or not model.is_file():
            raise ValueError("Each case needs an existing runner and local model file.")
        if args.output.resolve() in (binary, model):
            raise ValueError("Choose a separate JSON output file.")
    if args.repeats <= 0 or args.count <= 0:
        raise ValueError("Use positive repeats and token count.")
    if args.fresh_dir:
        args.fresh_dir = args.fresh_dir.resolve(strict=True)
        if not args.fresh_dir.is_dir():
            raise ValueError("--fresh-dir needs an existing directory on the drive under test.")
    report = dict(model=args.model_name, platform=args.platform,
                  same_runner=len({runner for runner, _ in cases.values()}) == 1,
                  tokens=args.tokens, max_tokens=args.count, max_seq=args.seq, repeats=args.repeats,
                  prefetch=os.environ.get("MARROW_MMAP_PREFETCH", "default"),
                  input_bytes={key: model.stat().st_size for key, (_, model) in cases.items()},
                  method="new process per run through exit, deterministic, ignore EOS, paired order alternates, file preparation excluded",
                  cache="robocopy /J new file then immediate repeat, no system cache flush" if args.fresh_dir else "uncontrolled then repeat",
                  runs=[])
    if args.volume_io:
        report["volume_io_scope"] = "Raw logical disk counters around each process, all users of the drive included."
    reference = None
    for pair in range(args.repeats):
        order = list(cases) if pair % 2 else list(reversed(cases))
        for label in order:
            binary, source = cases[label]
            with tempfile.TemporaryDirectory(dir=args.fresh_dir) as temp:
                path = new_copy(source, Path(temp).resolve()) if args.fresh_dir else source
                for phase in ("first", "repeat"):
                    row = measure(binary, path, args)
                    if reference is None:
                        reference = row["token_ids"]
                    row.update(case=label, pair=pair, phase=phase, exact_match=reference == row["token_ids"])
                    report["runs"].append(row)
                    print(label, pair, phase, row["wall_ms"], "ms", "match", row["exact_match"], flush=True)
                    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    medians = {}
    for label in cases:
        for phase in ("first", "repeat"):
            rows = [r for r in report["runs"] if r["case"] == label and r["phase"] == phase]
            times = ("wall_ms", "load_ms", "prefill_ms", "decode_ms", "first_token_ms", "generation_ms",
                     "phase_sum_ms")
            medians[f"{label}_{phase}"] = {
                k: round(statistics.median(r[k] for r in rows), 3) for k in times if k in rows[0]}
    report["median_ms"] = medians
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(medians, indent=2))
    if not all(r["exact_match"] for r in report["runs"]):
        raise SystemExit("Generated tokens differ. See the saved token IDs.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--model-name", help="Public model and quantization label for the report.")
    parser.add_argument("--platform", help="Public hardware and storage description.")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--baseline-runner", type=Path)
    parser.add_argument("--fresh-dir", type=Path, help="Use a new unbuffered file copy per pair on Windows.")
    parser.add_argument("--volume-io", action="store_true", help="Measure Windows volume I/O around each run.")
    parser.add_argument("--tokens", default="760,6511,314,9338,369")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seq", type=int, default=768)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--output", type=Path, required=True)
    benchmark(parser.parse_args())
