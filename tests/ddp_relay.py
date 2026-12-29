"""Move Marrow Files packets between two private directories over a trusted byte stream."""
from pathlib import Path
import os
import struct
import threading
import time


# Covers the benchmark's 128 MiB gradient bucket and its MRD1 header.
MAX_FRAME = 129 << 20
CHUNK = 256 << 10


def write_all(stream, data):
    view = memoryview(data)
    while view:
        count = stream.write(view)
        if not count:
            raise EOFError("peer stopped reading")
        view = view[count:]


def read_exact(stream, size):
    data = bytearray(size)
    view = memoryview(data)
    while view:
        count = stream.readinto(view)
        if not count:
            raise EOFError("peer disconnected during transfer")
        view = view[count:]
    return data


def check_header(header, rank, seq):
    prefix = f"MRD1 2 {seq} {rank} ".encode()
    if not header.startswith(prefix) or b"\n" not in header:
        raise ValueError(f"expected collective {seq} from rank {rank}")
    return header.split(b"\n", 1)[0].endswith(b" barrier")


def receive(stream, root, rank, seq):
    length = struct.unpack(">I", read_exact(stream, 4))[0]
    if not 1 <= length <= MAX_FRAME:
        raise ValueError(f"invalid frame length {length}")
    first = read_exact(stream, min(length, 128))
    done = check_header(first, rank, seq)
    folder = root / f"rank-{rank}"
    folder.mkdir(exist_ok=True)
    stage = folder / "incoming"
    with stage.open("wb") as f:
        f.write(first)
        remaining = length - len(first)
        while remaining:
            chunk = read_exact(stream, min(remaining, CHUNK))
            f.write(chunk)
            remaining -= len(chunk)
    # A native rank can only observe the complete packet.
    stage.replace(folder / str(seq))
    # Native workers remove their own previous packet. Retire the mirror once
    # this worker has published its next round, proving it read the previous one.
    if seq >= 2:
        (folder / str(seq - 2)).unlink()
    return done


def transmit(stream, src, rank, seq):
    with src.open("rb") as f:
        length = os.fstat(f.fileno()).st_size
        if not 1 <= length <= MAX_FRAME:
            raise ValueError(f"invalid frame length {length}")
        first = f.read(128)
        done = check_header(first, rank, seq)
        write_all(stream, struct.pack(">I", length) + first)
        while chunk := f.read(CHUNK):
            write_all(stream, chunk)
        stream.flush()
    return done, length, first.split(b"\n", 1)[0].split()[-1].decode()


def exchange(worker, root: Path, rank, reader, writer, timeout=240):
    """Use an independent receiver so neither sender waits for an entire peer packet."""
    errors = []
    records = []
    last = []

    def incoming():
        try:
            seq = 0
            while not receive(reader, root, 1 - rank, seq):
                seq += 1
            last.append(seq)
        except Exception as exc:
            errors.append(exc)
            (root / "abort").touch()

    receiver = threading.Thread(target=incoming, daemon=True)
    receiver.start()
    seq = 0
    while True:
        started = time.monotonic()
        src = root / f"rank-{rank}" / str(seq)
        while True:
            if errors:
                raise errors[0]
            try:
                if src.exists():
                    ready = time.monotonic()
                    done, size, op = transmit(writer, src, rank, seq)
                    break
            except PermissionError:
                if os.name != "nt":
                    raise
            if worker.poll() is not None or time.monotonic() - started > timeout:
                raise RuntimeError(f"worker {rank} stalled or exited at round {seq}")
            time.sleep(0.0005)
        records.append(dict(op=op, bytes=size, send_s=time.monotonic() - ready))
        if done:
            break
        seq += 1
    receiver.join(timeout)
    if errors:
        raise errors[0]
    if last != [seq]:
        raise RuntimeError("missing or mismatched final barrier")
    return records
