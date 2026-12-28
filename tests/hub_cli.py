"""Exercise the release Hub CLI with an isolated cache and no credentials."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MODEL = "hf://hf-internal-testing/tiny-random-bert"
COMMIT = "f171d7baecaf37b5da5a3616d8833b9969753535"
SHA256 = "965f02b6a7e5520fc12f710e4e3b6132f697f1c8f648819553c5ade86752d2de"


def call(exe, cache, *args, offline=False, error=None):
    env = os.environ.copy()
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_OFFLINE"):
        env.pop(name, None)
    env["MARROW_CACHE_DIR"] = str(cache)
    if offline:
        env["HF_HUB_OFFLINE"] = "YES"
    result = subprocess.run([exe, *args], env=env, text=True, encoding="utf-8", capture_output=True, timeout=90)
    if error is not None:
        assert result.returncode in (2, 5), (args, result.returncode, result.stderr)
        assert error in result.stderr and not result.stdout, (args, result.stdout, result.stderr)
        return None
    assert result.returncode == 0, (args, result.stderr)
    data = json.loads(result.stdout)
    assert data["status"] == "ok"
    return data


def archive(header, payload):
    prefix = json.dumps(header, separators=(",", ":")).encode("utf-8")
    prefix += b" " * (-len(prefix) % 8)
    return struct.pack("<Q", len(prefix)) + prefix + payload


def check_local(exe, cache):
    location = call(exe, cache, "resolve", MODEL)
    path = Path(location["cache_path"])
    assert path == cache / "hub/hf-internal-testing--tiny-random-bert/model.safetensors"
    assert location["url"].endswith("/resolve/main/model.safetensors")
    pin = call(exe, cache, "resolve", "--revision", COMMIT.upper(), MODEL)
    assert pin["revision"] == COMMIT and pin["cache_path"] != location["cache_path"]
    assert pin["url"].endswith(f"/resolve/{COMMIT}/model.safetensors")
    call(exe, cache, "pull", "--offline", MODEL, error="offline cache miss")
    call(exe, cache, "pull", MODEL, offline=True, error="offline cache miss")
    call(exe, cache, "inspect", MODEL, error="cannot stat")
    call(exe, cache, "resolve", MODEL, "--revision", "abc", error="40-digit")
    call(exe, cache, "resolve", MODEL + ".git", error="portable")
    call(exe, cache, "pull", MODEL + ":../file", error="portable")
    call(exe, cache, "pull", MODEL, "--bogus", error="invalid argument")
    nested = call(exe, cache, "resolve", MODEL + ":onnx/model.onnx")
    flat = call(exe, cache, "resolve", MODEL + ":onnx_model.onnx")
    assert nested["cache_path"] != flat["cache_path"]
    assert not cache.exists()
    path.parent.mkdir(parents=True)
    path.touch()
    call(exe, cache, "pull", MODEL, "--offline", error="nonempty regular file")
    tensor = {"shape": [2], "dtype": "F32", "data_offsets": [0, 8]}
    payload = struct.pack("<ff", 1.0, -2.0)
    good = archive({"a\"b": tensor, "__metadata__": {"format": "pt"}}, payload)
    path.write_bytes(good)
    hit = call(exe, cache, "pull", MODEL, offline=True)
    assert hit["cache_hit"] and hit["bytes"] == len(good)
    call(exe, cache, "pull", MODEL, "--revision", COMMIT, "--offline", error="offline cache miss")
    model = call(exe, cache, "inspect", MODEL)
    local = call(exe, cache, "inspect", str(path))
    assert Path(local.pop("path")) == Path(model.pop("path")) == path
    assert model == local
    assert model["elements"] == 2 and model["tensor_count"] == 1
    assert model["tensors"] == [{"name": 'a"b', "shape": [2], "dtype": "F32"}]
    if (path.parent / "MODEL.safetensors").exists():
        # Case-insensitive volumes must not silently substitute a different file.
        for action in ("pull", "inspect"):
            call(exe, cache, action, MODEL + ":MODEL.safetensors", offline=True, error="case")
    empty = {"shape": [0], "dtype": "F32", "data_offsets": [0, 0]}
    name = 'a\\\n"\u00e1\u4e2d\U0001f600'
    path.write_bytes(archive({name: tensor, "empty": empty}, payload))
    mixed = call(exe, cache, "inspect", MODEL)
    assert mixed["elements"] == 2 and {t["name"] for t in mixed["tensors"]} == {name, "empty"}
    for contents, message in (
        (archive({"a": dict(tensor, shape=None)}, payload), "shape"),
        (archive({"a": dict(tensor, data_offsets=[0, 8, 9])}, payload), "data_offsets"),
        (archive({"a": dict(tensor, shape=[2**62 + 2])}, payload), "shape"),
        (archive({"a": dict(tensor, shape=[2**32 + 1] * 2)}, payload), "shape"),
        (archive({"a": tensor, "__metadata__": {"count": 1}}, payload), "__metadata__"),
        (archive({"a": tensor, "__metadata__": []}, payload), "__metadata__"),
        (good[:-1], "out of bounds"),
        (good + b"x", "unclaimed bytes"),
        (archive({"a": tensor, "b": tensor}, payload), "overlapping"),
        (archive({}, b""), "no model tensors"),
    ):
        path.write_bytes(contents)
        call(exe, cache, "inspect", MODEL, error=message)
        assert path.read_bytes() == contents
    print("PASS offline lookup, revision isolation, nested names, local inspection and damaged files")


def check_public(exe, cache):
    flags = ["--revision", COMMIT]
    config = MODEL + ":config.json"
    fresh_config = call(exe, cache, "pull", config, *flags)
    again = call(exe, cache, "pull", config, *flags, "--offline")
    assert not fresh_config["cache_hit"] and again["cache_hit"]
    assert fresh_config["path"] == again["path"]
    assert json.loads(Path(again["path"]).read_bytes())["model_type"] == "bert"
    fresh = call(exe, cache, "pull", MODEL, *flags)
    path = Path(fresh["path"])
    assert not fresh["cache_hit"] and fresh["bytes"] == 520212
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == SHA256
    hit = call(exe, cache, "pull", MODEL, *flags, offline=True)
    assert hit["cache_hit"] and hit["path"] == str(fresh["path"])
    info = call(exe, cache, "inspect", MODEL, *flags, offline=True)
    n = int.from_bytes(data[:8], "little")
    expected = json.loads(data[8:8 + n])
    expected.pop("__metadata__", None)
    got = {t["name"]: (t["dtype"], t["shape"]) for t in info["tensors"]}
    assert got == {name: (t["dtype"], t["shape"]) for name, t in expected.items()}
    assert info["elements"] == 126851 and info["tensor_count"] == 100
    nested = call(exe, cache, "pull", MODEL + ":onnx/model.onnx", *flags)
    assert Path(nested["path"]) == path.parent / "onnx/model.onnx"
    assert nested["bytes"] == 449599
    assert not list(cache.rglob("*@tmp-*"))
    print("PASS pinned anonymous pull, SHA256, 100 header entries, 126851 elements, nested ONNX, offline reuse")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hub", type=Path, required=True)
    parser.add_argument("--online", action="store_true", help="Fetch three public files under 1 MB combined")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="hub cache ") as tmp:
        exe = args.hub.resolve()
        check_local(exe, Path(tmp) / "offline")
        if args.online:
            check_public(exe, Path(tmp) / "public")


if __name__ == "__main__":
    main()
