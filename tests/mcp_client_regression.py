"""Exercise MCP errors and recovery over a single stdio session. No model download required."""
import argparse
import json
import re
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def check_quantization(binary: Path, tools: list[dict]) -> None:
    tool = next(t for t in tools if t["name"] == "marrow_quantize")
    modes = set(tool["inputSchema"]["properties"]["mode"]["enum"])
    guide = (Path(__file__).resolve().parents[1] / "docs/agent-quickstart.md").read_text(encoding="utf-8")
    row = next(line for line in guide.splitlines() if line.startswith("| `marrow_quantize`"))
    documented = re.findall(r"`([^`]+)`", row.split("`mode`", 1)[1].split(")", 1)[0])
    assert set(documented) == modes, (documented, modes)
    assert modes == {"i4", "int4", "i8", "int8"}
    # Run each advertised spelling against a real, group-aligned FP32 matrix.
    with TemporaryDirectory() as td:
        root = Path(td)
        header = json.dumps({"proj": {"dtype": "F32", "shape": [2, 64], "data_offsets": [0, 512]}}).encode()
        header += b" " * (-len(header) % 8)
        source = root / "input.safetensors"
        source.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<128f", *range(128)))
        requests = []
        for i, mode in enumerate(sorted(modes)):
            args = {"model_path": source.name, "out_path": f"{mode}.safetensors", "mode": mode}
            requests.append(json.dumps({"jsonrpc": "2.0", "id": str(i), "method": "tools/call",
                                        "params": {"name": tool["name"], "arguments": args}}))
        proc = subprocess.run([str(binary)], cwd=td, text=True, input="\n".join(requests) + "\n",
                              encoding="utf-8", capture_output=True, check=True, timeout=20)
        replies = [json.loads(line) for line in proc.stdout.splitlines()]
        assert [r["id"] for r in replies] == [str(i) for i in range(len(modes))]
        for mode, reply in zip(sorted(modes), replies):
            result = reply["result"]
            assert not result["isError"], result
            data = json.loads(result["content"][0]["text"])
            assert data["mode"] == "i" + mode[-1] and data["quantized_tensors"] == 1, data
            raw = (root / f"{mode}.safetensors").read_bytes()
            n, = struct.unpack_from("<Q", raw)
            meta = json.loads(raw[8:8+n])["proj.qweight"]
            expected = ("U8", [2, 32]) if mode.endswith("4") else ("I8", [2, 64])
            assert (meta["dtype"], meta["shape"]) == expected, meta
    print("OK: documented MCP quantization modes and four safetensors outputs")


def check(binary: Path) -> None:
    requests = [
        ("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                        "clientInfo": {"name": "test", "version": "1"}}),
        ("tools/list", {}),
    ]
    cases = [
        ("marrow_inspect", {"model_path": "missing.gguf"}, "GGUF"),
        ("marrow_inspect", {"model_path": 2}, "model_path"),
        ("marrow_fit", {}, "model_path"),
        ("marrow_fit", {"model_path": "missing.gguf", "max_seq": "256"}, "max_seq"),
        ("marrow_fit", {"model_path": "missing.gguf", "max_seq": -1}, "max_seq"),
        ("marrow_fit", {"model_path": "missing.gguf", "max_seq": 0}, "max_seq"),
        ("marrow_generate", {}, "model_path"),
        ("marrow_generate", {"model_path": "x"}, "tokenizer_path"),
        ("marrow_generate", {"model_path": "x", "tokenizer_path": "y"}, "prompt"),
        ("marrow_quantize", {"model_path": "missing.gguf"}, "out_path"),
        ("marrow_quantize", {"model_path": "x", "out_path": "x", "mode": "i8"}, "distinct"),
        ("marrow_quantize", {"model_path": "x", "out_path": "y", "mode": "i4", "group_size": 3}, "even"),
        ("marrow_quantize", {"model_path": "x", "out_path": "y", "mode": "fp16"}, "mode"),
        ("marrow_quantize", {"model_path": "x", "out_path": "y", "group_size": 0}, "group_size"),
        ("marrow_inspect", [], "arguments"),
        ("marrow_inspect", None, "arguments"),
        ('unknown "name"', {}, "unknown"),
    ]
    base = {"model_path": "x", "tokenizer_path": "y", "prompt": "hello"}
    for invalid in (0, -1, "1", 4097, False):
        cases.append(("marrow_generate", {**base, "max_tokens": invalid}, "max_tokens"))
    cases.append(("marrow_generate", {**base, "max_seq": 128, "max_tokens": 129}, "max_tokens"))
    cases.append(("marrow_generate", {**base, "json_schema": []}, "json_schema"))
    cases.append(("marrow_generate", {**base, "json_schema": "{"}, "json_schema"))
    cases.append(("marrow_generate", base, "tokenizer"))
    for name, arguments, _ in cases:
        requests.append(("tools/call", {"name": name, "arguments": arguments}))
    requests.append(("tools/call", {"name": "marrow_info"}))
    requests.append(("tools/call", {"name": "marrow_info", "arguments": None}))
    requests.append(("tools/call", {"name": "marrow_doctor", "arguments": None}))
    requests.append(("tools/call", {"name": "marrow_models", "arguments": None}))
    ckpt_dir_name = "sample_ckpt"
    requests.append(("tools/call", {"name": "marrow_inspect", "arguments": {"model_path": ckpt_dir_name}}))
    requests.append(("ping", {}))
    filename = "Đường dẫn thử.bin"
    requests.append(("tools/call", {"name": "marrow_inspect", "arguments": {"model_path": filename}}))
    lines = [json.dumps({"jsonrpc": "2.0", "id": str(i), "method": method, "params": params},
                        ensure_ascii=False) for i, (method, params) in enumerate(requests)]
    lines.insert(1, '{"jsonrpc":"2.0","method":"notifications/initialized"}')
    with TemporaryDirectory() as temp:
        (Path(temp) / filename).write_bytes(b"test")
        ckpt_dir = Path(temp) / ckpt_dir_name
        ckpt_dir.mkdir()
        (ckpt_dir / "meta.json").write_text(
            json.dumps({"format": "mckpt", "version": 2, "arch": "tiny", "step": 7, "seq_len": 64, "demo": True}),
            encoding="utf-8",
        )
        proc = subprocess.run([str(binary)], input="\n".join(lines) + "\n", text=True, encoding="utf-8",
                              cwd=temp, capture_output=True, check=True, timeout=20)
    replies = [json.loads(line) for line in proc.stdout.splitlines()]
    assert [r["id"] for r in replies] == list(map(str, range(len(requests))))
    assert replies[0]["result"]["serverInfo"]["name"] == "marrow-mcp"
    tool_names = {t["name"] for t in replies[1]["result"]["tools"]}
    expected_tools = {
        "marrow_info", "marrow_doctor", "marrow_models",
        "marrow_fit", "marrow_inspect", "marrow_generate", "marrow_quantize",
    }
    assert expected_tools <= tool_names, tool_names
    check_quantization(binary, replies[1]["result"]["tools"])
    for response, (_, _, expected) in zip(replies[2:], cases):
        result = response["result"]
        assert result["isError"], response
        payload = json.loads(result["content"][0]["text"])
        assert payload["status"] == "error" and expected in payload["error"], response
    info_res = replies[-7]["result"]
    assert not info_res["isError"]
    info_json = json.loads(info_res["content"][0]["text"])
    assert "cuda_sm" in info_json and "recommended_backend" in info_json, info_json
    info_null_res = replies[-6]["result"]
    assert not info_null_res["isError"]
    doc_res = replies[-5]["result"]
    assert not doc_res["isError"]
    doc_json = json.loads(doc_res["content"][0]["text"])
    server_version = replies[0]["result"]["serverInfo"]["version"]
    assert info_json["version"] == doc_json["version"] == server_version
    runner = binary.with_name("marrow_run" + binary.suffix)
    if runner.is_file():
        version = subprocess.check_output([runner, "--version"], text=True, timeout=10).strip()
        assert version == "marrow_run " + server_version, (version, server_version)
    assert doc_json["status"] == "ok" and doc_json["pure_core_packages"] == 11 and doc_json["core_unsafe"] == 0 and "cuda_sm" in doc_json, doc_json
    mod_res = replies[-4]["result"]
    assert not mod_res["isError"]
    mod_json = json.loads(mod_res["content"][0]["text"])
    assert mod_json["status"] == "ok" and isinstance(mod_json["models"], list), mod_json
    ckpt_res = replies[-3]["result"]
    assert not ckpt_res["isError"]
    ckpt_json = json.loads(ckpt_res["content"][0]["text"])
    assert ckpt_json["status"] == "ok" and ckpt_json["format"] == "mckpt_v2" and ckpt_json["step"] == 7 and ckpt_json["can_generate"] is False, ckpt_json
    assert replies[-2]["result"] == {}
    ok = replies[-1]["result"]
    assert not ok["isError"] and json.loads(ok["content"][0]["text"]) == {"status": "ok", "bytes": 4}
    print(f"OK: {len(expected_tools)} tools, {len(cases)} error cases, mckpt_v2 inspect, ping and Unicode read in one MCP session")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    check(parser.parse_args().binary.resolve())
