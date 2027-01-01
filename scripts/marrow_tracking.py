"""Bounded, opt-in metric export. The training interpreter imports no SDKs."""
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path


PACKAGES = {
    "tensorboard": ("tensorboard==2.22.0",),
    "wandb": ("wandb==0.32.0",),
    "mlflow": ("mlflow-skinny==3.19.0", "sqlalchemy==2.1.10", "alembic==1.20.1"),
}
METRICS = ("loss", "tok_s", "lr", "grad_norm", "skipped", "vram_bytes", "elapsed_ms", "gradients")
PARAMS = ("run", "arch", "device", "seq_len", "batch", "start_step", "steps", "parent", "label")


def valid_step(value):
    # Trackers and the browser display a one-based, exactly representable step.
    return type(value) is int and 0 <= value < (1 << 53) - 1


def valid_metric(value):
    # JSON integers can exceed the range accepted by float() and math.isfinite().
    return type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max


def save_status(folder, status, filename="tracking.json"):
    temp = folder / (filename + ".tmp")
    temp.write_text(json.dumps(status, allow_nan=False) + "\n", encoding="utf8")
    # A simultaneous dashboard poll can briefly deny replacement on Windows.
    for attempt in range(4):
        try:
            os.replace(temp, folder / filename)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 3:
                raise
            time.sleep(0.01)


def sdk_command(targets, script):
    cmd = ["uv", "run", "--no-project", "--no-config"]
    for target in targets:
        for package in PACKAGES[target]:
            cmd.extend(["--with", package])
    return cmd + ["python", "-I", "-B", script]


def offline_env():
    env = {k: v for k, v in os.environ.items()
           if k.upper() != "NETRC" and not k.upper().startswith(("WANDB_", "MLFLOW_", "DATABRICKS_", "SENTRY_"))}
    env.update(WANDB_MODE="offline", WANDB_DISABLE_GIT="true", WANDB_DISABLE_CODE="true",
               WANDB_SILENT="true", WANDB_CONSOLE="off", DO_NOT_TRACK="1",
               MLFLOW_DISABLE_TELEMETRY="true", MLFLOW_DISABLE_AGENT_HINT="1",
               MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING="false")
    return env


def isolate_sdk_home():
    # Called in the worker after uv has resolved packages using its normal cache.
    location = str(Path.cwd())
    os.environ.update(HOME=location, USERPROFILE=location, XDG_CONFIG_HOME=location)


class Tracking:
    """One worker per run. Never block an optimizer step on a pipe or an SDK."""

    def __init__(self, targets, folder, meta):
        self.folder = Path(folder).resolve()
        self.meta = {k: meta[k] for k in PARAMS if meta.get(k) is not None}
        self.targets = list(dict.fromkeys(targets))
        self.status = {}
        self.process = None
        self.sent = 0

    def _error(self, message):
        self.status.update(status="error", message=message, dropped=self.sent - self.status["logged"])
        try:
            save_status(self.folder, self.status)
        except OSError:
            pass

    def __enter__(self):
        if not self.targets:
            return self
        root = Path("runs/tracking")
        paths = {key: (root / ("mlflow.db" if key == "mlflow" else key + "/" + self.folder.name)).as_posix()
                 for key in self.targets}
        self.status = dict(status="starting", pid=os.getpid(), targets=self.targets, logged=0, dropped=0,
                           paths=paths, ids={}, message="")
        self.rows = queue.Queue(maxsize=4096)
        self.done = threading.Event()
        try:
            cmd = sdk_command(self.targets, Path(__file__).resolve().with_name("marrow_tracker_worker.py"))
            save_status(self.folder, self.status)
            work = self.folder.parent / "tracking"
            work.mkdir(exist_ok=True)
            self.process = subprocess.Popen(
                cmd, cwd=work, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                env=offline_env(), start_new_session=os.name != "nt",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.sender = threading.Thread(target=self._feed, daemon=True)
            self.sender.start()
        except KeyError:
            self._error("Choose a supported tracker from tensorboard, wandb or mlflow.")
        except (OSError, RuntimeError):
            if self.process is not None:
                self.process.stdin.close()
            self._error("Cannot start local tracking. Check uv on PATH and write access to runs/tracking.")
        return self

    def log(self, row):
        if not self.targets:
            return
        self.sent += 1
        if not isinstance(row, dict):
            return
        if self.process is not None and not self.done.is_set():
            try:
                self.rows.put_nowait({k: row[k] for k in ("step", *METRICS) if k in row})
            except queue.Full:
                pass  # The final status reports all missing rows.

    def _feed(self):
        try:
            with self.process.stdin as pipe:
                def emit(data):
                    pipe.write(json.dumps(data, default=str).encode("utf8") + b"\n")
                    pipe.flush()

                emit(dict(folder=str(self.folder), meta=self.meta, status=self.status))
                while not self.done.is_set() or not self.rows.empty():
                    batch = []
                    until = time.monotonic() + 0.2
                    while len(batch) < 100:
                        try:
                            timeout = 0 if self.done.is_set() else max(0, until - time.monotonic())
                            batch.append(self.rows.get(timeout=timeout))
                        except queue.Empty:
                            break
                    if batch:
                        emit(batch)
        except (OSError, ValueError):
            pass  # Worker exit code and confirmed row count are checked on shutdown.
        finally:
            self.done.set()

    def _stop(self):
        if os.name == "nt":
            subprocess.run(["taskkill.exe", "/PID", str(self.process.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
        else:
            os.killpg(self.process.pid, signal.SIGKILL)
        self.process.wait(timeout=5)

    def __exit__(self, *_):
        if not self.targets:
            return
        self.done.set()
        if self.process is None:
            self._error(self.status["message"])
            return
        try:
            code = self.process.wait(timeout=120)
            self.sender.join(timeout=2)
            final = json.loads((self.folder / "tracking.json").read_bytes())
            if not isinstance(final, dict) or not isinstance(final.get("logged"), int):
                raise ValueError("Unreadable tracker status")
            self.status = final
            if self.status["status"] == "error":
                self._error(self.status["message"])
            elif code or self.status["status"] != "ok":
                self._error("Tracker worker failed. Check that uv can install the requested tracking packages.")
            elif self.sent != self.status["logged"]:
                self._error("Some rows were skipped. Check the metric values or use fewer trackers.")
        except subprocess.TimeoutExpired:
            try:
                self._stop()
            except (OSError, subprocess.SubprocessError):
                self.process.kill()
            self._error("Local tracker timed out while flushing. Check uv and disk access.")
        except (OSError, ValueError, KeyError, RuntimeError):
            self._error("Cannot verify tracker output. Check write access to the run folder.")
