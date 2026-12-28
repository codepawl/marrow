from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import argparse
import json
import math
import shutil
import sys
import struct
import tempfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("data", type=Path)
parser.add_argument("--extra", action="store_true", help="Require the full edge_deploy.py fixtures")
args = parser.parse_args()
data = args.data.resolve()


def extract(source, key, shape, dest):
    blob = source.read_bytes()
    end = struct.unpack_from("<Q", blob)[0] + 8
    meta = json.loads(blob[8:end])[key]
    a, b = meta["data_offsets"]
    if meta["dtype"] != "F32" or meta["shape"] != shape or not 0 <= a < b <= len(blob) - end:
        raise ValueError(f"Invalid {key} tensor in {source.name}")
    if b - a != 4 * math.prod(shape):
        raise ValueError(f"Invalid {key} length in {source.name}")
    dest.write_bytes(blob[end+a:end+b])


with tempfile.TemporaryDirectory(prefix="marrow-webgpu-") as tmp:
    site = Path(tmp)
    shutil.copy2(root / "examples/webgpu/marrow.mjs", site)
    shutil.copy2(root / "tests/webgpu_parity.html", site / "index.html")
    for name in ("model.json", "weights.bin", "model.wgsl", "test.bin"):
        shutil.copy2(data / name, site)
    extract(data / "after.safetensors", "logits", [357, 10], site / "logits.bin")
    extra = {}
    if args.extra:
        for name, shape, width in (("residual", [7, 2, 3, 5], 4), ("cancellation", [1, 2, 1, 1], 2)):
            folder = site / name
            folder.mkdir()
            for file in ("model.json", "weights.bin", "model.wgsl"):
                shutil.copy2(data / f"{name}.{file}", folder / file)
            source = data / f"{name}.safetensors"
            extract(source, "inputs", shape, folder / "inputs.bin")
            extract(source, "logits", [shape[0], width], folder / "logits.bin")
            extra[name] = [shape[0], shape[1] * shape[2] * shape[3], width]
    (site / "extra.json").write_text(json.dumps(extra), encoding="utf-8")

    class Handler(SimpleHTTPRequestHandler):
        extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript"}

        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=tmp, **kwargs)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        import threading
        timer = threading.Timer(120, server.shutdown)
        timer.daemon = True
        timer.start()
        server.serve_forever()
