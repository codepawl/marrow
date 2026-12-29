"""Run the Blood DDP example as two independent workers and a full-batch control."""

import contextlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]


def wait_for_packet(path, *, acquire=False):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            if acquire:
                return path.open("rb")
            if path.is_file():
                return
        except (FileNotFoundError, PermissionError):
            # The publisher can still hold the packet while reading its own copy.
            pass
        time.sleep(0.005)
    raise AssertionError(f"packet unavailable {path}")


@contextlib.contextmanager
def hold_windows_packet(directory, operation):
    import msvcrt

    packet = directory / "rank-0" / "0"
    with wait_for_packet(packet, acquire=True) as stream:
        if operation == "read":
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        yield
        # Keep the handle open until the second process enters the affected round.
        wait_for_packet(directory / "rank-1" / ("0" if operation == "read" else "1"))
        time.sleep(0.05)


def workers(binary, directory, mode, ranks=(0, 1), expected=None, hold=None):
    processes = []
    try:
        for rank in ranks:
            cmd = [binary, directory, str(rank), mode]
            env = os.environ.copy()
            if env.get("MARROW_DDP_CUBIN"):
                env["CUDA_VISIBLE_DEVICES"] = env["MARROW_DDP_DEVICES"].split(",")[rank]
            guard = hold_windows_packet(directory, hold) if hold and rank == 1 else contextlib.nullcontext()
            with guard:
                processes.append(subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
        outputs = [process.communicate(timeout=15) for process in processes]
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
            process.wait()
    errors = "\n".join(stderr for _, stderr in outputs)
    codes = [process.returncode for process in processes]
    if codes != [int(expected is not None)] * len(ranks) or (expected and expected not in errors):
        raise AssertionError(f"{mode} ranks={ranks} exits={codes}\n{errors}")
    if expected and mode != "timeout" and "timed out" in errors:
        raise AssertionError(f"{mode} should reject the mismatch before timeout\n{errors}")
    return [stdout for stdout, _ in outputs]


def trajectory(output, rank, adam=False):
    values = []
    for step, line in enumerate(output.splitlines()):
        who, index, w0, w1, bias = line.split()
        if (int(who), int(index)) != (rank, step):
            raise AssertionError(f"unexpected step {line}")
        weights = tuple(map(float, (w0, w1, bias)))
        if not all(map(math.isfinite, weights)) or (values and weights == values[-1]):
            raise AssertionError(f"invalid update {line}")
        values.append(weights)
    if len(values) != 8:
        raise AssertionError(f"wrong number of updates {values}")
    if adam:
        # First decoupled AdamW update with nonzero initial weights and lr=0.025.
        first = (0.124975, 0.174950, 0.324925)
        if max(abs(a - b) for a, b in zip(first, values[0])) > 1e-6:
            raise AssertionError(f"unexpected AdamW trajectory {values}")
    elif values[0] != (0.5, 0.0625, 0.3125):
        raise AssertionError(f"unexpected SGD trajectory {values}")
    return values


def check_training(binary, tmp):
    control = subprocess.run([binary, "reference"], capture_output=True, text=True, timeout=15, check=True)
    reference = trajectory(control.stdout, 0)
    legacy = check_updates(binary, tmp, "train", reference, rounds=3)
    packed = check_updates(binary, tmp, "bucket", reference, rounds=2)
    if legacy != packed:
        raise AssertionError("bucketing changed an SGD update")
    if not os.environ.get("MARROW_DDP_CUBIN"):
        workers(binary, tmp / "train", "train", expected="cannot claim rank")


def check_updates(binary, tmp, mode, reference, rounds):
    directory = tmp / mode
    directory.mkdir()
    outputs = workers(binary, directory, mode)
    updates = []
    for rank, output in enumerate(outputs):
        rows = trajectory(output, rank)
        updates.append(rows)
        diff = max(abs(a - b) for row, ref in zip(rows, reference) for a, b in zip(row, ref))
        if diff > 1e-6:
            raise AssertionError(f"rank {rank} diverged from full batch by {diff}")
        print(f"mode={mode} rank={rank} steps={len(rows)} max_abs_diff={diff:.8g} last={rows[-1]}")
    leftovers = [p for p in directory.rglob("*") if p.is_file()]
    # Join is round zero. Each update sends the plan then one or two means.
    barrier = str(1 + len(reference) * rounds)
    expected = {directory / f"rank-{rank}" / barrier for rank in range(2)}
    if set(leftovers) != expected or any(p.stat().st_size > 128 for p in leftovers):
        raise AssertionError(f"expected only the final barrier packets, found {leftovers}")
    return updates


def check_sharding(binary, tmp):
    def local(mode):
        result = subprocess.run([binary, mode], check=True, capture_output=True, text=True, timeout=15)
        return trajectory(result.stdout, 0, adam=True)

    reference = local("adam")
    if local("shard-local") != reference:
        raise AssertionError("local sharding changed the AdamW trajectory")
    directory = tmp / "sharded"
    directory.mkdir()
    for rank, output in enumerate(workers(binary, directory, "shard")):
        rows = trajectory(output, rank, adam=True)
        diff = max(abs(a - b) for row, ref in zip(rows, reference) for a, b in zip(row, ref))
        if diff > 1e-6:
            raise AssertionError(f"sharded rank {rank} diverged from AdamW by {diff}")
        print(f"sharded rank={rank} steps={len(rows)} max_abs_diff={diff:.8g} last={rows[-1]}")


def check_scaling(binary, tmp):
    from ddp_scaling import compare

    solo = tmp / "solo"
    pair = tmp / "pair"
    solo.mkdir()
    pair.mkdir()
    single = workers(binary, solo, "solo", ranks=(0,))[0]
    result = compare(single, workers(binary, pair, "scale"))
    result["cuda_indices"] = os.environ["MARROW_DDP_DEVICES"].split(",") if os.environ.get("MARROW_DDP_CUBIN") else []
    print(json.dumps(result, allow_nan=False))


def check_protocol(binary, tmp):
    cases = {
        "check": None,
        "world": "ShapeMismatch",
        "op": "ShapeMismatch",
        "shape": "ShapeMismatch",
        "params": "DDP parameter",
        "count": "ShapeMismatch",
        "source": "ShapeMismatch",
        "dtype": "DTypeMismatch",
        "stale": "stale",
        "stale-grad": "stale",
        "bucket-mixed": "different gradient operation",
        "shard-shape": "shape or dtype",
        "shard-dtype": "F32",
        "shard-owner": "materialized parameter",
        "shard-reuse": "materialized parameter",
        "shard-wrong": "materialized parameter",
        "shard-mixed": "different gradient operation",
        "shard-prev": "accumulated shard gradient",
        "shard-prev-stale": "accumulated shard gradient",
    }
    for mode, expected in cases.items():
        directory = tmp / mode
        directory.mkdir()
        workers(binary, directory, mode, expected=expected)
    if sys.platform == "win32":
        for operation in ("read", "retire"):
            directory = tmp / f"shared packet {operation}"
            directory.mkdir()
            workers(binary, directory, "check", hold=operation)
    directory = tmp / "three workers"
    directory.mkdir()
    workers(binary, directory, "trio", (2, 1, 0))
    directory = tmp / "dirty"
    directory.mkdir()
    (directory / "stale").write_bytes(b"previous run")
    workers(binary, directory, "check", (0,), "empty directory")
    directory = tmp / "missing"
    directory.mkdir()
    workers(binary, directory, "timeout", (0,), "timed out waiting for rank 1")
    workers(binary, directory, "check", (2,), "invalid rank")
    print("PASS two and three ranks, collectives, sharded accumulation, ownership, stale handles, rank errors")


def main():
    with tempfile.TemporaryDirectory(prefix="marrow-ddp-") as tmp:
        tmp = Path(tmp)
        binary = tmp / ("ddp.exe" if sys.platform == "win32" else "ddp")
        compiler = os.environ.get("BLOOD_BIN", "blood")
        command = [compiler, "build", "marrow_ddp.main", "--release", "--frozen", "-o", binary]
        subprocess.run(command, cwd=ROOT, check=True, timeout=600)
        check_training(binary, tmp)
        check_sharding(binary, tmp)
        check_scaling(binary, tmp)
        check_protocol(binary, tmp)


if __name__ == "__main__":
    main()
