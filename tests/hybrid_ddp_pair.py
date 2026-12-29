"""Time native Marrow workers over an existing authenticated, binary-clean pipe."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

from ddp_relay import exchange, write_all

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def packet(stream, msg):
    write_all(stream, json.dumps(msg).encode() + b"\n")
    stream.flush()


def message(stream):
    raw = stream.readline(1 << 20)
    if not raw.endswith(b"\n"):
        raise RuntimeError("incomplete control message")
    return json.loads(raw)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


@contextmanager
def child(cmd, **kwargs):
    p = subprocess.Popen(cmd, **kwargs)
    try:
        yield p
        if p.wait(timeout=60) != 0:
            raise RuntimeError(f"{cmd[0]} exited with {p.returncode}")
    finally:
        if p.poll() is None:
            p.kill()
        p.wait()


def launch(args, root, peer):
    rank = int(peer and args.mode != "solo")
    suffix = ".exe" if os.name == "nt" else ""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.device)
    if args.linear:
        exe = args.dir / "build" / ("gpu_ddp" + suffix)
        env["MARROW_DDP_CUBIN"] = str(args.dir / "train.cubin")
        return [exe, root, str(rank), args.mode], env
    exe = args.dir / "build" / ("hybrid_ddp" + suffix)
    cmd = [exe, args.dir / "train.cubin", args.dir / "train.bin", args.dir / "val.bin",
           args.mode, str(rank), root, *map(str, args.schedule), "full"]
    if args.save:
        cmd.append(args.save)
    return cmd, env


def run_one(args, root, reader, writer):
    cmd, env = launch(args, root, args.peer)
    lines = []

    def collect(pipe):
        for line in pipe:
            lines.append(line)
            if not args.peer:
                print(line.rstrip(), file=sys.stderr, flush=True)

    with child(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p:
        log = threading.Thread(target=collect, args=(p.stdout,), daemon=True)
        log.start()
        try:
            rounds = [] if args.mode == "solo" else exchange(p, root, int(args.peer), reader, writer)
            log.join(90)
            if log.is_alive() or p.wait(timeout=15):
                raise RuntimeError("native worker failed")
        except Exception as exc:
            raise RuntimeError("".join(lines)[-1200:]) from exc
    result = dict(log="".join(lines), rounds=rounds)
    if args.save:
        result["weights_sha256"] = digest(args.save)
    return result


def run(args, reader, writer):
    config = dict(mode=args.mode, linear=args.linear, schedule=args.schedule)
    if not args.linear:
        config["data"] = [digest(args.dir / name) for name in ("train.bin", "val.bin")]
    gpu = subprocess.check_output(["nvidia-smi", "-i", args.device, "--query-gpu=name",
                                   "--format=csv,noheader"], text=True).strip()
    packet(writer, config)
    if message(reader) != config:
        raise ValueError("different input, mode or batch schedule on peer")
    with tempfile.TemporaryDirectory(prefix="marrow-rank-") as tmp:
        local = run_one(args, Path(tmp), reader, writer)
    local["gpu"] = gpu
    if args.peer:
        packet(writer, local)
    else:
        other = message(reader)
        if [(r["op"], r["bytes"]) for r in local["rounds"]] != [
                (r["op"], r["bytes"]) for r in other["rounds"]]:
            raise ValueError("rank exchange mismatch")
        print(json.dumps(dict(config=config, ranks=[local, other])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True, help="Contains build/, train.cubin and token streams.")
    parser.add_argument("--device", default="0")
    parser.add_argument("--peer", action="store_true")
    parser.add_argument("--linear", action="store_true", help="Use the small regression control.")
    parser.add_argument("--mode", choices=["solo", "legacy", "bucket", "scale"], required=True)
    parser.add_argument("--schedule", nargs=4, type=int, default=[4, 128, 1, 3],
                        metavar=("BATCH", "SEQ", "WARMUP", "STEPS"))
    parser.add_argument("--save", type=Path)
    parser.add_argument("peer_command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    args.dir = args.dir.resolve()
    if args.mode != "solo" and args.linear != (args.mode == "scale"):
        parser.error("Use scale for the linear control and legacy or bucket for Hybrid.")
    if args.peer:
        return run(args, sys.stdin.buffer, sys.stdout.buffer)
    cmd = args.peer_command
    if cmd[:1] == ["--"]:
        cmd = cmd[1:]
    if not cmd:
        parser.error("Provide a command after -- to run the other rank with --peer.")
    env = os.environ.copy()
    if os.name == "nt":
        # Keep native OpenSSH even when launched through an MSYS GPU wrapper.
        ssh = Path(os.environ["SystemRoot"]) / "System32" / "OpenSSH"
        env["PATH"] = str(ssh) + os.pathsep + env["PATH"]
        env.pop("SHELL", None)
    with child(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as proc:
        run(args, proc.stdout, proc.stdin)
        proc.stdin.close()


if __name__ == "__main__":
    main()
