"""Run with a server executable and local SmolLM2-135M-Instruct weights."""
from __future__ import annotations

import contextlib
import http.client
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path


HOST = "127.0.0.1"
QUESTION = "What is the capital of France? Answer with only the city name."
# The cancellation request must span more than one 512-token prefill chunk.
LONG_PROMPT = "Describe the different fruits. " + "There are a lot of fruits. " * 100
LONG_GRAMMAR = "root ::= " + json.dumps("red blue " * 96)
HEALTH = b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"


def chat(prompt: str, stream: bool = False, keep_alive: bool = False, **options) -> bytes:
    body = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 2,
        "stream": stream,
        **options,
    }).encode()
    headers = (
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
        f"Connection: {'keep-alive' if keep_alive else 'close'}\r\n\r\n"
    )
    return headers.encode() + body


def request(port: int, path: str) -> bytes:
    with contextlib.closing(http.client.HTTPConnection(HOST, port, timeout=10)) as conn:
        conn.request("GET", path, headers={"Connection": "close"})
        response = conn.getresponse()
        assert response.status == 200
        return response.read()


def generated(port: int) -> int:
    for line in request(port, "/metrics").splitlines():
        if line.startswith(b"marrow_tokens_generated_total "):
            return int(line.split()[-1])
    raise AssertionError("Missing token counter")


def reset(client: socket.socket) -> None:
    linger = "HH" if os.name == "nt" else "ii"
    client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack(linger, 1, 0))
    client.close()


def check_prefill_cancel(port: int) -> None:
    start = generated(port)
    with socket.create_connection((HOST, port), timeout=10) as client:
        client.sendall(chat(LONG_PROMPT, stream=True))
        with http.client.HTTPResponse(client) as response:
            response.begin()
            assert response.status == 200
        reset(client)
    deadline = time.monotonic() + 10
    while json.loads(request(port, "/health"))["active_slots"]:
        assert time.monotonic() < deadline, "Cancelled prefill still holds the slot"
    assert generated(port) == start
    assert b"marrow_kv_pages_used 0\n" in request(port, "/metrics")


def check_decode_cancel(port: int) -> None:
    # Hold the only slot well past the first content delta, independent of EOS.
    before = generated(port)
    with socket.create_connection((HOST, port), timeout=20) as client:
        client.sendall(chat("List colors.", stream=True, max_tokens=128, grammar=LONG_GRAMMAR))
        with http.client.HTTPResponse(client) as response:
            response.begin()
            if response.status != 200:
                raise AssertionError((response.status, response.read()))
            for line in response:
                if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
                    choice = json.loads(line[6:])["choices"][0]
                    if choice["delta"].get("content"):
                        break
            else:
                raise AssertionError("Expected an ongoing decode before disconnect")
        reset(client)
    deadline = time.monotonic() + 3
    while True:
        health = json.loads(request(port, "/health"))
        if time.monotonic() >= deadline:
            raise AssertionError("Cancelled decode stalled the server or retained its slot")
        if health["active_slots"] == 0:
            break
    count = generated(port) - before
    if not 0 < count < 128 or b"marrow_kv_pages_used 0\n" not in request(port, "/metrics"):
        raise AssertionError(("Decode continued or leaked KV pages after disconnect", count))


def check_queue(port: int) -> None:
    # Hold the only slot through queue admission, even with fast prefill.
    gate_tokens = 48
    start = generated(port)
    with contextlib.ExitStack() as stack:
        gate = stack.enter_context(socket.create_connection((HOST, port), timeout=10))
        gate.sendall(chat(LONG_PROMPT, stream=True, max_tokens=gate_tokens, grammar=LONG_GRAMMAR))
        stream = stack.enter_context(http.client.HTTPResponse(gate))
        stream.begin()
        assert stream.status == 200
        waiting = []
        for i in range(7):
            client = stack.enter_context(socket.create_connection((HOST, port), timeout=10))
            client.sendall(chat(QUESTION))
            assert json.loads(request(port, "/health"))["active_slots"] == 1
            if i == 3:
                reset(client)
            else:
                if i == 4:
                    client.shutdown(socket.SHUT_WR)
                waiting.append(client)
        assert stream.read().endswith(b"data: [DONE]\n\n")
        sequence = []
        for client in waiting:
            with http.client.HTTPResponse(client) as response:
                response.begin()
                assert response.status == 200
                reply = json.loads(response.read())
                assert reply["choices"][0]["message"]["content"] == "The capital"
                sequence.append(int(reply["id"].rsplit("-", 1)[1]))
        assert sequence == sorted(sequence), sequence
        # Two tokens per live waiter. The reset client gets none.
        assert generated(port) - start == gate_tokens + 2 * len(waiting)


def check_pipeline(port: int) -> None:
    with socket.create_connection((HOST, port), timeout=5) as client:
        client.sendall(chat(QUESTION, keep_alive=True) + HEALTH)
        with client.makefile("rb") as responses:
            data = responses.read()
        assert data.count(b"HTTP/1.1 200 OK") == 2, data
        chat_reply, health_reply = data.split(b"HTTP/1.1 200 OK")[1:]
        assert b'"content":"The capital"' in chat_reply
        assert json.loads(health_reply.split(b"\r\n\r\n", 1)[1])["active_slots"] == 0


def run_suite(exe: Path, model: Path) -> None:
    for flag, limit in [("--max-batch", 32), ("--max-seq", 32768)]:
        result = subprocess.run([exe, model, flag, str(limit + 1)], cwd=exe.parent,
                                text=True, capture_output=True, timeout=30)
        assert result.returncode == 2 and f"{flag} <= {limit}" in result.stderr, result
        assert "marrow_serve ready" not in result.stdout
    print("PASS out-of-range paged pools fail before listening")
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    command = [str(exe), str(model), "--host", HOST, "--port", str(port),
               "--max-batch", "1", "--max-seq", "1024", "--kv-dtype", "fp16"]
    proc = subprocess.Popen(command, cwd=exe.parent)
    try:
        deadline = time.monotonic() + 30
        while proc.poll() is None and time.monotonic() < deadline:
            try:
                assert json.loads(request(port, "/health"))["paged_batch"]
                break
            except OSError:
                threading.Event().wait(0.1)
        else:
            raise RuntimeError("Server failed to start")
        check_prefill_cancel(port)
        check_decode_cancel(port)
        check_queue(port)
        check_pipeline(port)
        print("PASS queued chat order, prefill and decode cancellation and pipelined keep-alive")
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)


    # A working CUDA host with no cubin should receive a module diagnostic.
    if sys.platform != "darwin":
        with tempfile.TemporaryDirectory(prefix="marrow isolated ") as tmp:
            isolated = Path(tmp) / "bin"
            isolated.mkdir()
            binary = shutil.copy2(exe, isolated)
            env = dict(os.environ)
            env.pop("MARROW_CUDA_CUBIN", None)
            missing = subprocess.run([str(binary), *command[1:]], cwd=isolated, env=env,
                                     timeout=20, text=True, capture_output=True)
            assert missing.returncode == 4, missing
            assert "MARROW_CUDA_CUBIN" in missing.stderr, missing.stderr
            print("PASS missing CUDA module diagnostic")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run_suite(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
