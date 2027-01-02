"""Check Qwen3-0.6B Q8_0 prefill on a local CUDA marrow_serve.

Use one slot, FP16 KV and a context of at least 2048 tokens.
Run python3 tests/cuda_gguf_workspace.py --port 8080 with the server running.
"""

import argparse
import http.client
import json


def complete(port: int, size: int, prefix: str, stream: bool) -> None:
    payload = {
        "prompt": prefix + " data" * (size - 1),
        "temperature": 0,
        "max_tokens": 1,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.request("POST", "/v1/completions", json.dumps(payload),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise AssertionError((response.status, response.read(256)))
        usage = None
        if stream:
            for line in response:
                if line.strip() == b"data: [DONE]":
                    break
                if line.startswith(b"data:"):
                    event = json.loads(line[5:])
                    if event.get("usage"):
                        usage = event["usage"]
            else:
                raise AssertionError("incomplete event stream")
        else:
            usage = json.load(response)["usage"]
        if not usage or usage["prompt_tokens"] != size or usage["completion_tokens"] != 1:
            raise AssertionError(usage)
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    port = parser.parse_args().port
    # Vary the first token so a warm prefix cannot conceal a failed projection.
    failures = []
    for i, size in enumerate((42, 128, 256, 410, 512, 523)):
        for stream in (False, True):
            try:
                complete(port, size, chr(65 + 2 * i + int(stream)), stream)
            except (AssertionError, OSError, ValueError, http.client.HTTPException) as error:
                failures.append(f"length={size} stream={stream} {error}")
    if failures:
        raise SystemExit("\n".join(failures))
    print("All 12 GGUF workspace checks passed.")


if __name__ == "__main__":
    main()
