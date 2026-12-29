"""Build the Hybrid 25M DDP benchmark in a fresh directory without editing the example."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]


def build(work):
    template = ROOT / "examples" / "hybrid25"
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError("Use a fresh build directory.")
    shutil.copy2(ROOT / "package.lock", work)
    workspace = (template / "workspace.blood").read_text(encoding="utf-8")
    workspace = workspace.replace('"app",', '"pkg/marrow_dist",\n        "app",')
    (work / "workspace.blood").write_text(workspace, encoding="utf-8")
    for name in ("core", "autograd", "io", "optim", "nn", "cuda", "dist"):
        package = f"marrow_{name}"
        shutil.copytree(ROOT / "pkg" / package, work / "pkg" / package,
                        ignore=shutil.ignore_patterns("workspace.blood", "kernels", ".blood", "__pycache__"))
    app = work / "app"
    shutil.copytree(template / "app", app)
    shutil.copy2(ROOT / "tests" / "hybrid_ddp.blood", app / "benchmark.blood")
    manifest = app / "package.blood"
    package = manifest.read_text(encoding="utf-8")
    # Keep the example's input, metric and gradient helpers. Only main can wire CUDA.
    main = app / "main.blood"
    helpers, split, _ = main.read_text(encoding="utf-8").partition("\nfn run(")
    if not split:
        raise ValueError("Expected the Hybrid 25M runner in app/main.blood.")
    main.write_text(helpers, encoding="utf-8")
    package = package.replace("caps: [", "caps: [.Clock, ")
    package = package.replace("deps: [", 'deps: [\n        Dep { name: "marrow_dist", caps: [.Clock, .Fs] }')
    manifest.write_text(package, encoding="utf-8")
    blood = os.environ.get("BLOOD_BIN", "blood")
    subprocess.run([blood, "pkg", "fetch"], cwd=work, check=True)
    binary = work / ("hybrid_ddp.exe" if os.name == "nt" else "hybrid_ddp")
    subprocess.run([blood, "build", "hybrid25.main", "--release", "--frozen",
                    "-o", str(binary)], cwd=work, check=True)
    return binary


def check_pipe(processes, roots):
    from ddp_relay import exchange

    left, right = socket.socketpair()
    with left, right:
        left.settimeout(20)
        right.settimeout(20)
        with left.makefile("rwb") as a, right.makefile("rwb") as b, ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(exchange, processes[i], roots[i], i, pipe, pipe, 20)
                    for i, pipe in enumerate((a, b))]
            rounds = [[(r["op"], r["bytes"]) for r in task.result()] for task in jobs]
            assert rounds[0] == rounds[1] and len(rounds[0]) == 12


def cpu_workers(exe, work, mode):
    directory = work / mode
    directory.mkdir()
    processes = []
    ranks = 1 if mode == "solo" else 2
    roots = [directory] * ranks
    if mode == "bucket":
        roots[1] = work / "mirror"
        roots[1].mkdir()
    try:
        for rank in range(ranks):
            output = work / f"{mode}-{rank}.safetensors"
            cmd = [exe, "cpu", work / "train.bin", work / "val.bin", mode, str(rank),
                   roots[rank], "4", "16", "1", "3", "tiny", output]
            processes.append(subprocess.Popen(cmd, stderr=subprocess.PIPE, text=True))
        if mode == "bucket":
            check_pipe(processes, roots)
        logs = [child.communicate(timeout=30)[1] for child in processes]
    finally:
        for child in processes:
            if child.poll() is None:
                child.kill()
            child.wait()
    for child, log in zip(processes, logs):
        assert child.returncode == 0, log
        rows = [dict(word.split("=") for word in line.split()) for line in log.splitlines()
                if line.startswith("step=")]
        assert len(rows) == 4, log
        for step, row in enumerate(rows, 1):
            assert int(row["step"]) == step and (row["warmup"] == "true") == (step == 1), log
            assert int(row["gradients"]) == 19616 and int(row["tokens"]) == 64, log
            assert 0 <= int(row["sync_ns"]) <= int(row["total_ns"]), log
            assert (int(row["sync_ns"]) > 0) == (ranks > 1), log
    if ranks == 2:
        # Join, two rendezvous, then (plan + 20 tensors or 1 bucket) per update.
        final = 3 + 4 * (21 if mode == "legacy" else 2)
        assert (directory / "rank-0" / str(final)).is_file()
    return [float(log.split("val_loss=")[1].split()[0]) for log in logs]


def weights(path):
    data = path.read_bytes()
    offset = 8 + int.from_bytes(data[:8], "little")
    header = json.loads(data[8:offset])
    header.pop("__metadata__", None)
    assert len(header) == 20 and len(data) - offset == 19616 * 4
    assert all(meta["dtype"] == "F32" for meta in header.values())
    values = struct.unpack("<19616f", data[offset:])
    assert all(map(math.isfinite, values))
    return values


def check_cpu(exe):
    work = exe.parent / "cpu-check"
    work.mkdir()
    for name, count, scale in (("train", 257, 13), ("val", 65, 7)):
        ids = [(i * scale) % 31 for i in range(count)]
        (work / f"{name}.bin").write_bytes(struct.pack(f"<{count}H", *ids))
    solo, = cpu_workers(exe, work, "solo")
    legacy = cpu_workers(exe, work, "legacy")
    bucket = cpu_workers(exe, work, "bucket")
    assert legacy == bucket and all(math.isclose(v, solo, abs_tol=1e-5) for v in legacy)
    reference = work / "legacy-0.safetensors"
    for name in ("legacy-1", "bucket-0", "bucket-1"):
        assert (work / f"{name}.safetensors").read_bytes() == reference.read_bytes()
    pairs = zip(weights(reference), weights(work / "solo-0.safetensors"))
    peak = max(abs(x - y) for x, y in pairs)
    assert peak < 1e-5, peak
    print(f"PASS tiny Hybrid CPU. Legacy and bucket weights match exactly. Solo max delta {peak:.4g}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--check-cpu", action="store_true", help="Check two CPU ranks against the tiny solo model.")
    args = parser.parse_args()
    binary = build(args.build_dir.resolve())
    print(binary)
    if args.check_cpu:
        check_cpu(binary)
