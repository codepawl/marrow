"""Read project runs and incrementally sample their append-only training logs."""

import json
import math
import os
import re
import stat
import threading
import zipfile
from collections import OrderedDict
from datetime import datetime, timezone
from functools import lru_cache

from marrow_tracking import valid_metric, valid_step

RUN_ID = re.compile(r"run-[A-Za-z0-9_-]{1,128}")
MAX_LINE = 64 * 1024
FIELDS = ("loss", "lr", "tok_s", "vram_bytes", "grad_norm", "gradients", "elapsed_ms")
META = ("label", "arch", "device", "seq_len", "batch", "start_step", "steps", "parent",
        "started_at", "ended_at", "status", "pid", "trackers", "grad_accum", "precision", "lr")


def plain(path, directory=False):
    """Do not follow symlinks, junctions or hard-linked downloads."""
    try:
        info = path.lstat()
    except OSError:
        return None
    if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        return None
    if directory:
        return info if stat.S_ISDIR(info.st_mode) else None
    return info if stat.S_ISREG(info.st_mode) and info.st_nlink == 1 else None


def open_file(path):
    info = plain(path)
    if not info:
        raise FileNotFoundError
    stream = path.open("rb")
    if not os.path.samestat(info, os.fstat(stream.fileno())):
        stream.close()
        raise FileNotFoundError
    return stream


def finite(value):
    n = float(value)
    return n if math.isfinite(n) else None


def obj(raw):
    try:
        data = json.loads(raw, parse_constant=lambda _: None, parse_float=finite)
        return data if isinstance(data, dict) else {}
    except (ValueError, RecursionError):
        return {}


def metadata(path):
    try:
        with open_file(path) as stream:
            return obj(stream.read(MAX_LINE))
    except OSError:
        return {}


def metric(raw):
    data = obj(raw)
    step = data.get("step")
    if not valid_step(step):
        return None
    row = {k: data[k] for k in FIELDS if valid_metric(data.get(k))}
    row["step"] = step + 1
    if isinstance(data.get("skipped"), bool):
        row["skipped"] = data["skipped"]
    return row


def last_metric(path, size):
    """Listing old runs needs only a bounded tail, even on first use."""
    with open_file(path) as stream:
        for limit in (1024, 2 * MAX_LINE):
            offset = max(0, size - limit)
            stream.seek(offset)
            lines = stream.read(size - offset).splitlines()
            for raw in reversed(lines[1:] if offset else lines):
                if row := metric(raw):
                    return row
            if not offset:
                break
    return None


class History:
    """Keep the endpoints and loss extrema in progressively wider step buckets."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.offset = 0
        self.stamp = None
        self.anchor = b""
        self.pending = None
        self.count = 0
        self.points = []
        self.stride = 1

    def compact(self):
        self.stride *= 2
        buckets = {}
        for p in self.points:
            group = p["step"] // self.stride
            lo, hi = buckets.get(group, (p, p))
            if p.get("loss", 0) < lo.get("loss", 0):
                lo = p
            if p.get("loss", 0) > hi.get("loss", 0):
                hi = p
            buckets[group] = lo, hi
        kept = {p["step"]: p for pair in buckets.values() for p in pair}
        for p in (self.points[0], self.points[-1]):
            kept[p["step"]] = p
        self.points = [kept[i] for i in sorted(kept)]

    def read(self, path, info):
        stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
        if self.stamp == stamp:
            return
        with open_file(path) as stream:
            if self.stamp:
                stream.seek(self.offset - len(self.anchor))
                if (stamp[:2] != self.stamp[:2] or info.st_size <= self.stamp[2]
                        or stream.read(len(self.anchor)) != self.anchor):
                    self.reset()
            stream.seek(self.offset)
            self.pending = None
            while stream.tell() < info.st_size:
                pos = stream.tell()
                raw = stream.readline(min(MAX_LINE + 1, info.st_size - pos))
                if not raw:
                    break
                if len(raw) > MAX_LINE:
                    while raw and not raw.endswith(b"\n") and stream.tell() < info.st_size:
                        raw = stream.readline(min(MAX_LINE, info.st_size - stream.tell()))
                    continue
                row = metric(raw)
                if not raw.endswith(b"\n"):
                    self.pending = row
                    stream.seek(pos)
                    break
                if row:
                    self.points.append(row)
                    self.count += 1
                    if len(self.points) >= 2048:
                        self.compact()
            self.offset = stream.tell()
            stream.seek(max(0, self.offset - 64))
            self.anchor = stream.read(min(64, self.offset))
            self.stamp = stamp

    def response(self, run):
        points = list(self.points)
        if self.pending:
            points.append(self.pending)
        count = self.count + int(self.pending is not None)
        return dict(run=run, points=points, count=count, sampled=count > len(points))


def alive(pid):
    if type(pid) is not int or not 0 < pid <= 2147483647:
        return False
    if os.name == "nt":
        # os.kill(pid, 0) terminates a process on Windows.
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = ctypes.c_void_p
        handle = kernel.OpenProcess(0x100000, False, pid)  # SYNCHRONIZE
        if not handle:
            return ctypes.get_last_error() == 5
        try:
            return kernel.WaitForSingleObject(ctypes.c_void_p(handle), 0) == 258
        finally:
            kernel.CloseHandle(ctypes.c_void_p(handle))
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except ProcessLookupError:
        return False


def checkpoint(folder):
    if os.path.lexists(folder / ".marrow-saving"):
        return {}, None
    meta = metadata(folder / "meta.json")
    if meta:
        weights = folder / "model-1-of-1.safetensors"
    elif plain(folder / "state.mckpt"):
        meta = {"arch": "hybrid25"}
        weights = folder / "model.safetensors"
    else:
        return {}, None
    info = plain(weights)
    return meta, weights if info and info.st_size else None


@lru_cache(maxsize=256)
def legacy_step(path, stamp):
    """Older Hybrid runs only store the update number inside state.mckpt."""
    try:
        with open_file(path) as stream, zipfile.ZipFile(stream) as archive:
            member = archive.getinfo("meta.json")
            if member.file_size <= MAX_LINE:
                return obj(archive.read(member)).get("step")
    except (KeyError, OSError, RuntimeError, ValueError, zipfile.BadZipFile):
        pass
    return None


class RunIndex:
    def __init__(self, project):
        self.project = project.resolve()
        self.root = self.project / "runs"
        self.history = OrderedDict()
        self.latest = {}
        self.lock = threading.Lock()

    def folder(self, run):
        if not RUN_ID.fullmatch(run) or not plain(self.root, directory=True):
            raise FileNotFoundError
        folder = self.root / run
        if not plain(folder, directory=True):
            raise FileNotFoundError
        return folder

    def detail(self, run):
        with self.lock:
            log = self.folder(run).with_suffix(".jsonl")
            data = self.history.pop(run, None) or History()
            if not plain(log):
                return History().response(run)
            self.history[run] = data
            if len(self.history) > 8:
                self.history.popitem(last=False)
        # Loading one large historical run must not delay live updates for other runs.
        with data.lock:
            if info := plain(log):
                data.read(log, info)
            else:
                data.reset()
            return data.response(run)

    def download(self, run, name):
        folder = self.folder(run)
        if name == "metrics.jsonl":
            return open_file(folder.with_suffix(".jsonl"))
        if name == "weights.safetensors":
            _, path = checkpoint(folder)
            if path and metadata(folder / "run.json").get("status", "completed") == "completed":
                return open_file(path)
        raise FileNotFoundError

    def entry(self, folder, current, defaults):
        run = folder.name
        record = metadata(folder / "run.json")
        log = folder.with_suffix(".jsonl")
        info = plain(log)
        meta, weights = checkpoint(folder)
        if not record and not info and not meta:
            return None
        version = None
        latest = None
        if info:
            version = f"{info.st_ino}-{info.st_size}-{info.st_mtime_ns}"
            if self.latest.get(run, (None,))[0] != version:
                self.latest[run] = version, last_metric(log, info.st_size)
            latest = self.latest[run][1]
        base = current if run == current.get("run") else {}
        source = {**defaults, **meta, **base, **record}
        row = {k: source[k] for k in META if k in source}
        row.setdefault("label", run)
        row.setdefault("started_at", datetime.fromtimestamp(folder.stat().st_mtime, timezone.utc).isoformat())
        status = record.get("status", "completed" if weights else "interrupted")
        if status == "running" and not alive(record.get("pid")):
            status = "interrupted"
        tracker = metadata(folder / "tracking.json")
        keys = ("status", "targets", "paths", "logged", "dropped", "message", "ids", "pid")
        tracking = {k: tracker[k] for k in keys if k in tracker}
        if tracking.get("status") in ("starting", "running"):
            adapter = tracking.get("pid", record.get("tracking_pid"))
            if (adapter or status != "running") and not alive(adapter):
                tracking["status"] = "interrupted"
        steps = (source.get("start_step"), source.get("step"), (latest or {}).get("step"))
        step = max((s for s in steps if type(s) is int and s >= 0), default=0)
        if not step and meta.get("arch") == "hybrid25" and not record:
            state = folder / "state.mckpt"
            if info_zip := plain(state):
                value = legacy_step(state, (info_zip.st_ino, info_zip.st_size, info_zip.st_mtime_ns))
                if type(value) is int and value >= 0:
                    step = value
        ready = status == "completed" and weights is not None
        row.update(run=run, status=status, step=step, latest=latest, checkpoint=ready, tracking=tracking,
                   metrics=info is not None, weights=ready, version=version)
        return row

    def summary(self):
        with self.lock:
            result = dict(project=self.project.name, current=None, runs=[])
            if not plain(self.root, directory=True):
                return result
            current = metadata(self.root / "current.json")
            cfg = metadata(self.project / "marrow.json")
            defaults = {k: cfg[k] for k in ("arch", "seq_len", "batch") if k in cfg}
            names = set()
            for path in self.root.iterdir():
                if not RUN_ID.fullmatch(path.name) or not plain(path, directory=True):
                    continue
                try:
                    row = self.entry(path, current, defaults)
                except OSError:
                    continue
                if row:
                    result["runs"].append(row)
                    names.add(path.name)
                    if current.get("run") == path.name and row["checkpoint"]:
                        result["current"] = path.name
            for name in self.latest.keys() - names:
                del self.latest[name]
            result["runs"].sort(key=lambda r: str(r["started_at"]), reverse=True)
            return result
