"""Local-only writers for explicit Marrow tracking targets."""
import contextlib
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from marrow_tracking import METRICS, isolate_sdk_home, save_status, valid_metric, valid_step


@contextlib.contextmanager
def tensorboard(folder, meta, ids):
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary
    from tensorboard.summary.writer.event_file_writer import EventFileWriter

    writer = EventFileWriter(str(Path("tensorboard") / folder.name))
    ids["tensorboard"] = folder.name

    def write(batch):
        for step, wall_time, values in batch:
            scalars = [Summary.Value(tag=key, simple_value=value) for key, value in values.items()]
            writer.add_event(Event(wall_time=wall_time, step=step, summary=Summary(value=scalars)))
        writer.flush()

    try:
        yield write
    finally:
        writer.close()


@contextlib.contextmanager
def weights_and_biases(folder, meta, ids):
    local = Path.cwd() / "wandb" / folder.name
    local.mkdir(parents=True, exist_ok=True)
    os.environ.update(WANDB_DIR=str(local), WANDB_CONFIG_DIR=str(local / "settings"),
                      WANDB_CACHE_DIR=str(local / "cache"), WANDB_DATA_DIR=str(local / "data"))
    import wandb

    settings = wandb.Settings(disable_git=True, disable_code=True, x_disable_stats=True, console="off")
    with wandb.init(project="marrow-local", name=meta.get("label") or folder.name,
                    mode="offline", settings=settings, config=meta) as run:
        if not run.offline:
            raise RuntimeError("Expected an offline W&B run")
        ids["wandb"] = run.id

        def write(batch):
            for step, _, values in batch:
                run.log(values, step=step)

        yield write


@contextlib.contextmanager
def mlflow(folder, meta, ids):
    from mlflow.entities import Metric, Param
    from mlflow.tracking import MlflowClient

    with contextlib.closing(sqlite3.connect("mlflow.db")) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
    client = MlflowClient(tracking_uri="sqlite:///mlflow.db")
    experiment = client.get_experiment_by_name("Marrow")
    if experiment:
        experiment_id = experiment.experiment_id
    else:
        experiment_id = client.create_experiment("Marrow", artifact_location=Path("artifacts").resolve().as_uri())
    run = client.create_run(experiment_id, run_name=meta.get("label") or folder.name)
    run_id = run.info.run_id
    ids["mlflow"] = run_id

    def write(batch):
        metrics = [Metric(k, value, int(t * 1000), step)
                   for step, t, values in batch for k, value in values.items()]
        client.log_batch(run_id, metrics=metrics)

    try:
        client.log_batch(run_id, params=[Param(key, str(value)) for key, value in meta.items()])
        yield write
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    else:
        client.set_terminated(run_id)


ADAPTERS = {"tensorboard": tensorboard, "mlflow": mlflow, "wandb": weights_and_biases}


def prepare(rows):
    for row in rows:
        step = row.get("step")
        if not valid_step(step):
            continue
        values = {"train/" + key: float(row[key]) for key in METRICS
                  if valid_metric(row.get(key)) or (key == "skipped" and isinstance(row.get(key), bool))}
        if values:
            yield step + 1, time.time(), values


def track(folder, status, meta):
    status["pid"] = os.getpid()
    errors = []
    writers = {}
    stacks = {}

    def error(key, exc):
        errors.append(f"{key} ({type(exc).__name__})")
        status.update(status="error", message=f"Could not write {', '.join(errors)}. Check local tracking storage.")

    try:
        for key in status["targets"]:
            stack = stacks[key] = contextlib.ExitStack()
            try:
                writers[key] = stack.enter_context(ADAPTERS[key](folder, meta, status["ids"]))
            except Exception as exc:
                error(key, exc)
        if not errors:
            status.update(status="running")
        save_status(folder, status)
        for line in sys.stdin.buffer:
            batch = list(prepare(json.loads(line)))
            if not batch:
                continue
            for key, write in list(writers.items()):
                try:
                    write(batch)
                except Exception as exc:
                    error(key, exc)
                    del writers[key]
                    with contextlib.suppress(Exception):
                        stacks[key].__exit__(*sys.exc_info())
            if writers:
                status["logged"] += len(batch)
            save_status(folder, status)
    finally:
        for key, stack in stacks.items():
            try:
                stack.close()
            except Exception as exc:
                error(key, exc)
    if not errors:
        status.update(status="ok")
    save_status(folder, status)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    isolate_sdk_home()
    options = json.loads(sys.stdin.buffer.readline())
    track(Path(options["folder"]), options["status"], options["meta"])
