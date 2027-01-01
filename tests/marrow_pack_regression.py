"""Exercise native MRW1 packing and offline inspection. No weights or GPU required."""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from phase_hybrid_backlog_gate import build_synthetic_qwen35_gguf


def expert_index(raw):
    """Read logical projection lengths and the byte offsets of expert zero."""
    pos, _, count = struct.unpack_from("<3Q", raw, 48)
    entries = {}
    for _ in range(count):
        length, = struct.unpack_from("<I", raw, pos)
        pos += 4
        name = raw[pos:pos + length].decode()
        pos += length
        kind, rows, cols, host, start, size = struct.unpack_from("<4I2Q", raw, pos)
        if host:
            entries[name] = (start, size, pos + 16, kind, rows, cols)
        pos += 32
    return entries


def check_expert_records(grouped, planar, experts):
    """Stride the new file independently and compare every slice with version 1."""
    old, new = expert_index(planar), expert_index(grouped)
    assert new.keys() == old.keys() and len(new) == 6
    for layer in range(2):
        names = [f"model.language_model.layers.{layer}.mlp.experts.{p}_proj" for p in ("gate", "up", "down")]
        stride = sum(new[name][1] for name in names) // experts
        start = new[names[0]][0]
        assert start % 4096 == 0
        for name in names:
            first, length, _, *geometry = new[name]
            base, old_length, _, *original = old[name]
            assert geometry == original and length == old_length and first == start
            size = length // experts
            for e in range(experts):
                a, b = first + stride * e, base + size * e
                assert grouped[a:a + size] == planar[b:b + size]
            start += size
    return list(new.values())


def check(binary, work, gpu):
    env = dict(os.environ, MARROW_MODEL_DIR=str(work), MARROW_HOME=str(work / "registry"))

    def run(*args, error=False):
        proc = subprocess.run([binary, *args, "--json"], capture_output=True,
                              cwd=work, timeout=30, env=env)
        if error:
            assert proc.returncode > 0, (args, proc.stdout, proc.returncode)
            data = json.loads(proc.stderr)
            assert data["status"] == "error", data
        else:
            assert proc.returncode == 0, (args, proc.stderr)
            data = json.loads(proc.stdout)
            assert data["status"] == "ok", data
        return data

    for arch in ("qwen35", "qwen35moe"):
        source = work / f"{arch}.gguf"
        packed = work / f"{arch}.marrow"
        build_synthetic_qwen35_gguf(source, arch, True, arch == "qwen35moe")
        original = source.read_bytes()
        run("pack", source, "-o", source, error=True)
        assert source.read_bytes() == original, "pack overwrote its own input"
        packed.write_bytes(b"unrelated")
        run("pack", source, "-o", packed, error=True)
        assert packed.read_bytes() == b"unrelated"
        packed.unlink()
        temporary = packed.with_suffix(".marrow.tmp")
        temporary.write_bytes(b"busy")
        run("pack", source, "-o", packed, error=True)
        assert temporary.read_bytes() == b"busy" and not packed.exists()
        temporary.unlink()
        run("pack", source, "-o", error=True)
        assert not (work / "--json").exists()
        result = run("pack", source, "-o", packed)
        raw = packed.read_bytes()
        assert result["output_bytes"] == len(raw)
        assert result["version"] == (2 if arch == "qwen35moe" else 1)
        meta_off, meta_len, tok_off, tok_len, toc_off, toc_len, count = struct.unpack_from("<7Q", raw, 16)
        meta = json.loads(raw[meta_off:meta_off + meta_len])
        assert meta["f16_converted"] == result["f16_converted"]
        assert meta["n_tensors"] == count == result["n_tensors"]
        assert tok_len and tok_off + tok_len == toc_off
        summary = run("inspect", packed)
        assert summary == run(packed, "--inspect")
        assert summary["arch"] == arch and summary["format"] == "mrw1"
        assert summary["n_tensors"] == count and summary["has_tokenizer"]
        assert summary["n_host_moe"] == (6 if arch == "qwen35moe" else 0)
        assert (summary["host_weight_bytes"] > 0) == (arch == "qwen35moe")
        fit = run("fit", packed, "--vram-mb", "8192", "--max-seq", "128")
        assert fit["weight_bytes"] == summary["gpu_weight_bytes"] and fit["fits"]
        assert fit["generation"] == "hybrid" and fit["weight_layout"] == "mrw1"
        assert not run("fit", packed, "--vram-mb", "1")["fits"]
        models = run("models")["models"]
        model = next(m for m in models if Path(m["path"]) == packed)
        assert model["generation"] == "hybrid" and model["format"] == "mrw1"
        assert model["name"].endswith(".marrow")
        error = run("generate", packed, "--prompt", "Hello", "--device", "cpu", error=True)
        assert "cuda" in error["message"].lower(), error
        assert summary["version"] == result["version"]
        if arch == "qwen35moe":
            legacy = work / "legacy.marrow"
            assert run("pack", source, "-o", legacy, "--planar")["version"] == 1
            assert run("inspect", legacy)["version"] == 1
            entries = check_expert_records(raw, legacy.read_bytes(), meta["shape"][15])
            damaged = work / "broken-record.marrow"
            for pos, value in [(8, 3), (12, 1), (entries[1][2], entries[1][0] + 4)]:
                bad = bytearray(raw)
                struct.pack_into("<I", bad, pos, value)
                damaged.write_bytes(bad)
                assert "MRW1" in run("inspect", damaged, error=True)["message"]
                assert "MRW1" in run("hybrid", damaged, "--tokens", "1", error=True)["message"]
            damaged.write_bytes(raw[:entries[3][0] + sum(e[1] for e in entries[3:]) - 1])
            assert "MRW1" in run("inspect", damaged, error=True)["message"]
        if gpu:
            tokens = ["--tokens", "1,2,3", "--max-tokens", "8", "--max-seq", "64",
                      "--ignore-eos", "--deterministic"]
            reference = run("hybrid", source, *tokens)
            if arch == "qwen35moe":
                assert run("hybrid", legacy, *tokens)["token_ids"] == reference["token_ids"]
            for mode in ("off", "gpu", "routed", "all", ""):
                env["MARROW_MMAP_PREFETCH"] = mode
                sample = run("hybrid", packed, *tokens)
                assert len(sample["token_ids"]) == 8
                assert sample["token_ids"] == reference["token_ids"], (mode, sample)
                assert 0 < sample["first_token_ms"] <= sample["generation_ms"]
            env.pop("MARROW_MMAP_PREFETCH")
        run("pack", source, "-o", packed)
        assert packed.read_bytes() == raw
        # Fail after opening the output by changing a transformed SSM coefficient.
        bad = bytearray(original)
        start = bad.rfind(struct.pack("<2f", -0.5, -0.5))
        assert start > 0
        struct.pack_into("<f", bad, start, 1.0)
        source.write_bytes(bad)
        run("pack", source, "-o", packed, error=True)
        assert packed.read_bytes() == raw and not list(work.glob("*.marrow.tmp*"))
        damaged = work / "damaged.marrow"
        name_len = struct.unpack_from("<I", raw, toc_off)[0]
        offset_pos = toc_off + 4 + name_len + 16
        for pos, value in [(24, 1 << 48), (32, 0), (40, len(raw)), (56, toc_len - 1),
                           (64, count - 1), (offset_pos, 0), (offset_pos + 8, 1)]:
            bad = bytearray(raw)
            struct.pack_into("<Q", bad, pos, value)
            damaged.write_bytes(bad)
            assert "MRW1" in run("inspect", damaged, error=True)["message"]
            assert "MRW1" in run("hybrid", damaged, "--tokens", "1", error=True)["message"]
        for extra in (["other.marrow"], ["--prompt", "other"], ["--max-seq", "0"]):
            assert "message" in run("hybrid", packed, "--tokens", "1", *extra, error=True)
        if arch == "qwen35moe":
            # A consistent payload length can still disagree with the router dimensions.
            shape = meta["shape"]
            before = json.dumps(shape, separators=(",", ":")).encode()
            shape[15] += 1
            after = json.dumps(shape, separators=(",", ":")).encode()
            assert before in raw and len(after) == len(before)
            damaged.write_bytes(raw.replace(before, after, 1))
            assert "expert dimensions" in run("inspect", damaged, error=True)["message"]
        kind_len = struct.unpack_from("<I", raw, tok_off)[0]
        bad = bytearray(raw)
        struct.pack_into("<I", bad, tok_off + 12 + kind_len, 0xFFFFFFFF)
        damaged.write_bytes(bad)
        assert "token count" in run("hybrid", damaged, "--prompt", "Hello", error=True)["message"]
        damaged.write_bytes(raw[:toc_off + toc_len])
        run("inspect", damaged, error=True)
        damaged.write_bytes(raw.replace(b'"shape":[768', b'"shape":[ -1', 1))
        run("inspect", damaged, error=True)
        print(f"PASS {arch} pack, replacement, discovery, fit, inspect and corrupt input")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("--gpu", action="store_true", help="Check CUDA tokens across prefetch modes.")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        check(args.runner.resolve(), Path(folder), args.gpu)
