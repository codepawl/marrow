"""Build the Hybrid example outside the checkout and reject any source mutation."""
from pathlib import Path
import hashlib
import json
import math
import re
import runpy
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
import zlib

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]


def snapshot(app):
    sources = [ROOT / "package.lock", *app.rglob("*.blood"), app / "run.py"]
    for name in ["core", "autograd", "nn", "io", "optim", "cuda"]:
        package = ROOT / "pkg" / f"marrow_{name}"
        sources.extend(p for p in package.rglob("*") if p.suffix in {".blood", ".cu", ".h", ".c"})
    return {file: hashlib.sha256(file.read_bytes()).digest() for file in sources}


def verify_checkpoint(path):
    data = path.read_bytes()
    start = 8 + struct.unpack_from("<Q", data)[0]
    tensors = json.loads(data[8:start])
    tensors.pop("__metadata__", None)
    assert len(tensors) == 20
    assert len(data) - start == 19616 * 4
    assert all(m["dtype"] == "F32" for m in tensors.values())
    assert all(math.isfinite(x) for x, in struct.iter_unpack("<f", data[start:]))


def reject_inputs(work, cmd, tokens):
    short = work / "short.bin"
    short.write_bytes(tokens.read_bytes()[:-2])
    odd = work / "odd.bin"
    odd.write_bytes(tokens.read_bytes() + b"\0")
    for flag, value in [
        ("--steps", "0"), ("--batch", "129"), ("--seq", "0"),
        ("--marrow", "absent"), ("--weights", "absent"), ("--tokens", "absent"), ("--resume", "absent"),
        ("--tokens", short), ("--tokens", odd), ("--output", tokens),
    ]:
        p = subprocess.run([*cmd, flag, str(value)], cwd=work, capture_output=True,
                           text=True, timeout=15)
        assert p.returncode == 2 and "Traceback" not in p.stderr, p.stderr
        assert "error:" in p.stderr, p.stderr


def check_resume(work, cmd, invoke):
    ids = work / "resume ids.bin"
    # Distinct windows expose an accidental restart at token zero.
    stream = struct.pack("<129H", *((i + i // 3 + i // 23) % 32 for i in range(129)))
    ids.write_bytes(stream)
    first = work / "step two.mckpt"
    resumed = work / "step four.mckpt"
    full = work / "continuous.mckpt"
    invoke("-", first, ids=ids, steps=2).check_returncode()
    original = first.read_bytes()
    baseline = invoke("-", full, ids=ids)
    baseline.check_returncode()
    result = subprocess.run([*cmd, "--resume", str(first), "--steps", "2", "--tokens", str(ids),
                             "--output", str(resumed)], cwd=work, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr
    losses = r"step=\d+ loss=[0-9.]+ gradients=19616 "
    reference = re.findall(losses, baseline.stderr)
    assert len(reference) == 4 and re.findall(losses, result.stderr) == reference[2:]
    assert resumed.read_bytes() == full.read_bytes()
    final = work / "export.safetensors"
    invoke(first, final, ids=ids, steps=2, resume=True).check_returncode()
    with zipfile.ZipFile(full) as archive:
        assert final.read_bytes() == archive.read("weights.safetensors")
        meta = json.loads(archive.read("meta.json"))
        assert meta["step"] == 4 and meta["scheduler_state"] == {"name": "constant", "last_step": 4}
        assert meta["philox_seed"] == 2911 and meta["philox_offset"] > 0
        state = archive.read("optim.safetensors")
        start = 8 + struct.unpack_from("<Q", state)[0]
        header = json.loads(state[8:start])
        for suffix in (".m", ".v", ".step"):
            assert sum(k.endswith(suffix) for k in header) == 20
        cursor = start + header["__hybrid25_v1__"]["data_offsets"][0]
        assert struct.unpack_from("<6q", state, cursor) == (2, 16, 129, zlib.crc32(stream), 128, meta["philox_offset"])

    rejected = work / "invalid.mckpt"

    def reject(path, seq=16, steps=2):
        failed = invoke(path, rejected, seq=seq, ids=ids, steps=steps, resume=True)
        assert failed.returncode == 3 and not rejected.exists(), failed.stderr

    reject(final)
    reject(first, seq=8)
    reject(first, steps=3)
    ids.write_bytes(bytes([stream[0] ^ 1]) + stream[1:])
    reject(first)
    ids.write_bytes(stream)
    bad = work / "bad.mckpt"
    bad.write_bytes(original[:-1])
    reject(bad)
    with zipfile.ZipFile(first) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}

    def corrupt(key, value):
        with zipfile.ZipFile(bad, "w") as archive:
            for name, data in members.items():
                archive.writestr(name, value if name == key else data)
        reject(bad)

    fields = json.loads(members["meta.json"])
    for change in ({"version": 2}, {"step": 1}, {"lr": 0.01}, {"philox_offset": 0}):
        corrupt("meta.json", json.dumps({**fields, **change}))
    state = members["optim.safetensors"]
    start = 8 + struct.unpack_from("<Q", state)[0]
    header = json.loads(state[8:start])
    for key, value in (("__step__", 1), ("tok_emb.weight.step", 1), ("tok_emb.weight.v", -1)):
        damaged = bytearray(state)
        struct.pack_into("<f", damaged, start + header[key]["data_offsets"][0], value)
        corrupt("optim.safetensors", damaged)
    corrupt("optim.safetensors", state.replace(b"__hybrid25_v1__", b"__hybrid25_v0__"))
    assert first.read_bytes() == original
    print("PASS exact 2+2 vs 4 steps, weight export, stream identity and corrupt training state")


def check_native(work, app, tokens, output, cmd):
    # Keep one native build for reload and all negative cases.
    build = runpy.run_path(str(app / "run.py"))["build"]
    exe, backend = build(ROOT, work / "native build", False)
    installed = work / "installed tools"
    installed.mkdir()
    shutil.copy2(exe, installed / ("marrow_" + exe.name))
    from_install = work / "installed.safetensors"
    result = subprocess.run([*cmd[:-1], from_install, "--bin-dir", installed],
                            cwd=work, capture_output=True, timeout=60)
    assert result.returncode == 0 and from_install.read_bytes() == output.read_bytes(), result
    print("PASS prebuilt Hybrid trainer matches the standalone build")

    def invoke(weights, dest, seq=16, ids=tokens, steps=4, resume=False):
        args = [str(exe), backend, str(ids), str(steps), str(weights), str(dest), "2", str(seq), "tiny"]
        if resume:
            args.append("--resume")
        return subprocess.run(args, cwd=work, capture_output=True, text=True, timeout=60)

    original = output.read_bytes()
    start = 8 + struct.unpack_from("<Q", original)[0]
    header = json.loads(original[8:start])
    data = original[start:]
    weights = work / "custom.safetensors"
    header["__metadata__"] = {"format": "marrow"}

    def rewrite(payload):
        raw = json.dumps(header).encode()
        raw += b" " * (-len(raw) % 8)
        weights.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)

    rewrite(data)
    resumed = work / "resumed.safetensors"
    result = invoke(weights, resumed, seq=1)
    assert result.returncode == 0 and "step=4 " in result.stderr, result.stderr
    verify_checkpoint(resumed)
    assert resumed.read_bytes() != original
    assert invoke("-", output).returncode == 3
    assert output.read_bytes() == original
    rejected = work / "rejected.safetensors"
    header["extra.weight"] = {"shape": [1], "dtype": "F32", "data_offsets": [len(data), len(data) + 4]}
    rewrite(data + bytes(4))
    assert invoke(weights, rejected).returncode == 3 and not rejected.exists()
    weights.write_bytes(original[:-1])
    assert invoke(weights, rejected).returncode == 3 and not rejected.exists()
    bad_id = work / "bad-id.bin"
    bad_id.write_bytes(tokens.read_bytes()[:-2] + struct.pack("<H", 32))
    assert invoke("-", rejected, ids=bad_id).returncode == 3 and not rejected.exists()
    check_resume(work, cmd, invoke)


def main():
    with tempfile.TemporaryDirectory(prefix="marrow external ") as tmp:
        work = Path(tmp)
        app = work / "hybrid25"
        shutil.copytree(ROOT / "examples" / "hybrid25", app)
        before = snapshot(app)
        tokens = work / "token ids.bin"
        stream = struct.pack("<129H", *(i % 32 for i in range(129)))
        tokens.write_bytes(stream)
        output = work / "new folder" / "model.safetensors"
        cmd = [sys.executable, "-B", str(app / "run.py"), "--marrow", str(ROOT), "--tiny",
               "--steps", "4", "--device", "cpu", "--batch", "2", "--seq", "16",
               "--tokens", str(tokens), "--output", str(output)]
        reject_inputs(work, cmd, tokens)
        assert tokens.read_bytes() == stream and not output.exists()
        result = subprocess.run(cmd, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=600)
        print(result.stdout)
        result.check_returncode()
        losses = re.findall(r"step=\d+ loss=([0-9.]+) gradients=19616 ", result.stdout)
        assert len(losses) == 4 and float(losses[-1]) < float(losses[0])
        verify_checkpoint(output)
        check_native(work, app, tokens, output, cmd)
        assert snapshot(app) == before
        print("PASS standalone hybrid training, reload, invalid inputs, output preservation and unchanged sources")


if __name__ == "__main__":
    main()
