"""Check real TensorBoard, W&B offline and SQLite MLflow records against trainer JSONL."""
import argparse
import json
import math
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from marrow_run_log import RunLog
from marrow_tracking import METRICS, PACKAGES, Tracking, isolate_sdk_home, offline_env, sdk_command


def wandb_history(path):
    # W&B 0.32 stores fragmented protobuf records in 32 KiB blocks.
    from wandb.proto import wandb_internal_pb2

    data = path.read_bytes()
    assert data[:4] == b":W&B" and data[6] == 0
    offset, block = 7, bytearray()
    while offset < len(data):
        left = 32768 - offset % 32768
        if left < 7:
            offset += left
            continue
        crc, size, kind = struct.unpack_from("<IHB", data, offset)
        offset += 7
        chunk = data[offset:offset + size]
        assert kind in (1, 2, 3, 4) and crc == zlib.crc32(bytes([kind]) + chunk)
        block.extend(chunk)
        offset += size
        if kind in (1, 4):
            record = wandb_internal_pb2.Record.FromString(bytes(block))
            block.clear()
            if record.HasField("history"):
                yield {it.key or "/".join(it.nested_key): json.loads(it.value_json)
                       for it in record.history.item}
    assert not block


def records(folder):
    return [json.loads(line) for line in folder.with_suffix(".jsonl").read_bytes().splitlines()]


def readback(project):
    isolate_sdk_home()
    from mlflow.tracking import MlflowClient
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    runs = project / "runs"
    for path in sorted(runs.glob("run-*/tracking.json")):
        info = json.loads(path.read_bytes())
        rows = records(path.parent)
        assert rows and info["status"] == "ok" and info["logged"] == len(rows), info
        assert info["dropped"] == 0 and set(info["ids"]) == set(PACKAGES), info
        paths = {k: project / rel for k, rel in info["paths"].items()}
        tb = EventAccumulator(str(paths["tensorboard"]), size_guidance={"scalars": 0}).Reload()
        wandb_file, = paths["wandb"].rglob("*.wandb")
        assert wandb_file.parent.name.startswith("offline-run-")
        assert wandb_file.name == "run-" + info["ids"]["wandb"] + ".wandb"
        history = list(wandb_history(wandb_file))
        assert len(history) == len(rows)
        assert paths["mlflow"].is_file()
        client = MlflowClient(tracking_uri="sqlite:///" + paths["mlflow"].as_posix())
        run_id = info["ids"]["mlflow"]
        run = client.get_run(run_id)
        assert run.info.status == "FINISHED" and run.data.params["run"] == path.parent.name
        assert int(run.data.params["start_step"]) == rows[0]["step"]
        for key in METRICS:
            tag = "train/" + key
            expected = [(row["step"] + 1, row[key]) for row in rows if row.get(key) is not None]
            if not expected:
                continue
            points = [tb.Scalars(tag), client.get_metric_history(run_id, tag)]
            actual = [[(p.step, p.value) for p in series] for series in points]
            actual.append([(r["_step"], r[tag]) for r in history if tag in r])
            for series in actual:
                assert len(series) == len(expected), (tag, series)
                for (step, value), (want_step, want_value) in zip(series, expected):
                    assert step == want_step and math.isclose(value, want_value, rel_tol=1e-6), (tag, step, value)
        print(f"PASS TensorBoard, W&B offline, MLflow SQLite for {path.parent.name} at steps "
              f"{rows[0]['step'] + 1} to {rows[-1]['step'] + 1}")
    assert any(runs.glob("run-*/tracking.json"))


def verify_forward(project):
    folder = project / "runs" / "run-history"
    folder.mkdir(parents=True)
    run = RunLog(folder, dict(arch="tiny", trackers=["tensorboard"]), {},
                 SimpleNamespace(steps=2, name=None))
    run.path.write_bytes(b'{"step":0,"loss":1}\n{\nnull\n\xff\n'
                         + json.dumps({"step": 1, "loss": 10**400}).encode() + b"\n"
                         + json.dumps({"step": 10**100, "loss": 0.1}).encode() + b"\n"
                         + b'{"step":1,"loss":0.5}\n{"step":2')
    with run:
        run.completed = True
    assert run.tracking.sent == 7, "count bad records and ignore the partial tail"
    status = json.loads((folder / "tracking.json").read_bytes())
    assert status["logged"] == 2 and status["dropped"] == 5, status
    assert json.loads((folder / "run.json").read_bytes())["status"] == "completed"
    print("PASS two valid metrics after five bad rows, incomplete tail ignored")


def verify_failure(project):
    folder = project / "runs" / "check"
    folder.mkdir(parents=True)
    with Tracking([], folder, {}) as idle:
        idle.log({"step": 0, "loss": 1.0})
    assert not idle.status and not any(folder.iterdir())
    # A real filesystem conflict must not interrupt the calling training loop.
    blocked = folder.parent / "tracking"
    blocked.write_bytes(b"occupied")
    with Tracking(["tensorboard"], folder, {}) as failed:
        failed.log({"step": 0, "loss": 1.0})
    assert failed.status["status"] == "error" and failed.status["dropped"] == 1
    assert failed.status == json.loads((folder / "tracking.json").read_bytes())
    assert blocked.read_bytes() == b"occupied"


def train(runner, project):
    runs = project / "runs"
    runs.mkdir(parents=True)
    data = project / "train.jsonl"
    data.write_text('{"text":"A red bird sings."}\n{"text":"A green bird flies."}\n', encoding="utf8")
    parent = None
    for name, start, steps in (("run-first", 0, 5), ("run-resume", 5, 3)):
        folder = runs / name
        folder.mkdir()
        meta = dict(run=name, arch="tiny", device="cpu", seq_len=32, start_step=start, steps=steps,
                    parent=parent.name if parent else None, label="Birds")
        command = [runner, "train", "--arch", "tiny", "--data", data, "--seq-len", "32",
                   "--save-ckpt", folder, "--telemetry", folder.with_suffix(".jsonl"),
                   "--steps", str(steps), "--device", "cpu", "--json"]
        if parent:
            command.extend(["--resume", parent])
        with Tracking(PACKAGES, folder, meta) as tracking:
            subprocess.run(command, check=True, timeout=60, stdout=subprocess.DEVNULL)
            rows = records(folder)
            assert [r["step"] for r in rows] == list(range(start, start + steps))
            for row in rows:
                tracking.log(row)
        assert tracking.status["status"] == "ok", tracking.status
        assert json.loads((folder / "meta.json").read_bytes())["step"] == start + steps
        parent = folder


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8", errors="replace")
    if not __debug__:
        sys.exit("Run tests with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--runner", type=Path)
    mode.add_argument("--project", type=Path, help="Read an existing project with all three trackers enabled.")
    mode.add_argument("--readback", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.readback:
        readback(args.readback)
    else:
        with tempfile.TemporaryDirectory(prefix="marrow tracking ") as temp:
            verify_forward(Path(temp) / "forward")
            verify_failure(Path(temp) / "failed")
            project = args.project.resolve() if args.project else Path(temp) / "new project"
            if args.runner:
                train(args.runner.resolve(), project)
            cmd = sdk_command(PACKAGES, Path(__file__).resolve()) + ["--readback", project]
            subprocess.run(cmd, cwd=temp, env=offline_env(), check=True, timeout=120)
