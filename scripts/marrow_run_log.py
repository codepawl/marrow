"""Publish a project run's lifetime and forward the same metrics to optional local writers."""

import json
import os
import threading
from datetime import datetime, timezone

from marrow_tracking import Tracking, save_status

TARGETS = ("tensorboard", "wandb", "mlflow")


def options(parser, opt, prior):
    if opt.name is not None:
        opt.name = opt.name.strip()
        if not opt.name.isprintable() or not 1 <= len(opt.name) <= 80:
            parser.error("Use a run name with 1 to 80 printable characters.")
    if opt.track is None:
        targets = prior.get("trackers", [])
    elif opt.track == ["none"]:
        return []
    elif opt.track == ["all"]:
        return list(TARGETS)
    else:
        targets = [t.strip().lower() for arg in opt.track for t in arg.split(",")]
    if not isinstance(targets, list) or any(t not in TARGETS for t in targets):
        parser.error("Use --track tensorboard,wandb,mlflow or choose all or none.")
    return list(dict.fromkeys(targets))


def now():
    return datetime.now(timezone.utc).isoformat()


class RunLog:
    def __init__(self, folder, info, prior, opt):
        self.folder = folder
        self.path = folder.with_suffix(".jsonl")
        self.meta = {k: info[k] for k in ("arch", "seq_len", "device", "batch", "precision",
                                          "grad_accum", "lr", "trackers") if k in info}
        title = {"tiny": "Tiny", "small": "Small", "hybrid25": "Hybrid 25M"}[info["arch"]]
        self.meta.update(run=folder.name, label=opt.name or f"{title} {folder.name[4:10]}",
                         parent=prior.get("run"), start_step=prior.get("step", 0), steps=opt.steps,
                         status="running", pid=os.getpid(), started_at=now(), ended_at=None)
        self.tracking = Tracking(info["trackers"], folder, self.meta)
        self.tail = None
        self.completed = False

    def publish(self):
        save_status(self.folder, self.meta, "run.json")

    def __enter__(self):
        self.publish()
        self.tracking.__enter__()
        if self.tracking.targets and self.meta["arch"] != "hybrid25":
            self.stop = threading.Event()
            self.tail = threading.Thread(target=self.forward, daemon=True)
            self.tail.start()
        return self

    def forward(self):
        # Blood flushes a complete JSONL row per step. Re-read unfinished rows.
        offset = 0
        while True:
            final = self.stop.wait(0.05)
            try:
                with self.path.open("rb") as stream:
                    stream.seek(offset)
                    for line in stream:
                        if not line.endswith(b"\n"):
                            break
                        offset += len(line)
                        try:
                            row = json.loads(line)
                        except (ValueError, RecursionError):
                            row = None
                        # Count rejected rows in the final dropped total and keep tailing.
                        self.tracking.log(row)
            except FileNotFoundError:
                pass
            if final:
                return

    def __exit__(self, kind, error, tb):
        status = "interrupted" if kind is KeyboardInterrupt else "failed"
        self.meta.update(status="completed" if self.completed else status, ended_at=now())
        try:
            self.publish()
        finally:
            if self.tail:
                self.stop.set()
                self.tail.join()
            self.tracking.__exit__(kind, error, tb)
