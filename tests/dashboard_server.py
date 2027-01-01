"""Exercise the local dashboard over loopback HTTP."""

import argparse
import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import marrow_dashboard as dashboard


def save(path, **fields):
    path.write_text(json.dumps(fields), encoding="utf8")


def call(port, path, status=200, method="GET", **headers):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        client.request(method, path, headers=headers)
        res = client.getresponse()
        body = res.read()
        assert res.status == status, (path, res.status, body[:300])
        assert not res.getheader("Access-Control-Allow-Origin")
        if status == 200:
            assert res.getheader("Cache-Control") == "no-store"
            assert res.getheader("X-Content-Type-Options") == "nosniff"
            if path.endswith((".safetensors", ".jsonl")):
                assert res.getheader("Content-Disposition").startswith("attachment;")
        if res.getheader("Content-Type") == "application/json":
            return json.loads(body)
        return body
    finally:
        client.close()


@contextmanager
def serve(project, port=0):
    with dashboard.bind(project, port) as server:
        assert server.server_address[0] == "127.0.0.1"
        assert server.server_name == "127.0.0.1"
        assert server.server_port == server.socket.getsockname()[1] > 0
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join(5)


def check_server(project):
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        original = dashboard.PORT
        dashboard.PORT = busy.getsockname()[1]
        try:
            with serve(project, None) as port:
                assert port != dashboard.PORT
                assert call(port, "/api/runs") == dict(project=project.name, current=None, runs=[])
        finally:
            dashboard.PORT = original
    with serve(project) as port:
        assert call(port, "/logo.png").startswith(b"\x89PNG")
        for route, (file, _) in dashboard.ASSETS.items():
            source = ROOT / "scripts/dashboard" / file
            assert call(port, route) == source.read_bytes()
        call(port, "/api/runs", 403, Host="example.org")
        call(port, "/api/runs", 403, Origin="https://example.org")
        call(port, "/api/runs", 403, **{"Sec-Fetch-Site": "cross-site"})
        call(port, "/api/runs", 501, method="POST")
        for path in ["/marrow.json", "/../scripts/marrow.py", "/api/runs/..", "/api/runs/%2E%2E",
                     "/api/runs/run-a%2F..", "/api/runs/run-a\\..", "/api/runs/run-a/meta.json"]:
            call(port, path, 404)
    assert not list(project.iterdir())


def check_cli(project):
    script = ROOT / "scripts/marrow_dashboard.py"
    cmd = [sys.executable, "-B", "-I", script, "--no-open", "--port", "0"]
    with ThreadPoolExecutor(1) as pool, subprocess.Popen(cmd, cwd=project, stdout=subprocess.PIPE) as process:
        try:
            url = urlparse(pool.submit(process.stdout.readline).result(10).decode().strip())
            assert url.hostname == "127.0.0.1" and url.port
            assert call(url.port, "/api/runs")["project"] == project.name
        finally:
            process.terminate()
            process.wait(5)


def check_live(project, port):
    runs = project / "runs"
    folder = runs / "run-live"
    folder.mkdir(parents=True)
    (runs / "run-unused").mkdir()
    (runs / "run-malformed").mkdir()
    (runs / "run-malformed/run.json").write_text("{")
    save(runs / "current.json", run="../run-live")
    save(folder / "run.json", run="../../bad", pid=os.getpid(), label="Experiment 1", start_step=5,
         status="running", arch="tiny", steps=12, started_at="2025-01-02T15:04:05+00:00")
    save(folder / "tracking.json", status="running", logged=6, pid=os.getpid())
    log = runs / "run-live.jsonl"
    route = "/api/runs/run-live"
    initial = b'{"step":5,"loss":2.0,"grad_norm":0.5,"tok_s":500,"skipped":false}\n'
    log.write_bytes(initial + b'{"step":6,"los')
    result = call(port, "/api/runs")
    assert result["current"] is None
    row, = result["runs"]
    assert row["run"] == "run-live" and row["status"] == "running"
    assert row["step"] == 6 and row["latest"]["loss"] == 2 and not row["weights"]
    assert row["tracking"]["logged"] == 6
    assert call(port, route)["points"] == [row["latest"]]
    call(port, route + "/weights.safetensors", 404)
    with log.open("ab") as stream:
        stream.write(b's":1.8,"lr":1e-4,"vram_bytes":20,"gradients":45}')
    points = call(port, route)["points"]
    assert [p["step"] for p in points] == [6, 7]
    assert points[-1]["gradients"] == 45
    with log.open("ab") as stream:
        stream.write(b'\ninvalid\n{"step":"7"}\n{"step":7,"loss":NaN,"tok_s":1e500,"lr":'
                     + str(10**400).encode() + b'}\n')
    points = call(port, route)["points"]
    assert [p["step"] for p in points] == [6, 7, 8] and "loss" not in points[-1]
    assert "lr" not in points[-1] and "tok_s" not in points[-1]
    assert call(port, route + "/metrics.jsonl") == log.read_bytes()
    log.write_bytes(initial)
    assert call(port, route)["points"] == [row["latest"]]
    old = call(port, "/api/runs")["runs"][0]
    replacement = runs / "new.jsonl"
    replacement.write_bytes(initial.replace(b"2.0", b"3.0"))
    os.replace(replacement, log)
    now = call(port, "/api/runs")["runs"][0]
    assert now["version"] != old["version"] and now["latest"]["loss"] == 3
    assert call(port, route)["points"] == [now["latest"]]
    save(folder / "run.json", status="running", pid=2147483647, started_at="2025-01-02T15:04:05+00:00")
    interrupted = call(port, "/api/runs")["runs"][0]
    assert interrupted["status"] == "interrupted" and interrupted["tracking"]["status"] == "running"
    assert json.loads((folder / "run.json").read_bytes())["status"] == "running"


def check_checkpoints(project, port):
    runs = project / "runs"
    tiny = runs / "run-old"
    tiny.mkdir()
    save(tiny / "meta.json", step=12, arch="small")
    weights = tiny / "model-1-of-1.safetensors"
    weights.write_bytes(b"model weights")
    save(runs / "current.json", run=tiny.name, step=12)
    listing = call(port, "/api/runs")
    old = listing["runs"][0]
    assert listing["current"] == tiny.name and old["checkpoint"] and old["step"] == 12
    assert old["arch"] == "small" and not old["metrics"]
    route = "/api/runs/run-old/weights.safetensors"
    assert call(port, route) == weights.read_bytes()
    (tiny / ".marrow-saving").mkdir()
    call(port, route, 404)
    (tiny / ".marrow-saving").rmdir()
    link = runs / "run-live.jsonl"
    link.unlink()
    os.link(weights, link)
    call(port, route, 404)
    call(port, "/api/runs/run-live/metrics.jsonl", 404)
    link.unlink()
    try:
        (runs / "run-alias").symlink_to(tiny, target_is_directory=True)
        link.symlink_to(weights)
    except OSError:
        if os.name != "nt":
            raise
    else:
        call(port, "/api/runs/run-alias/weights.safetensors", 404)
        call(port, "/api/runs/run-live/metrics.jsonl", 404)
    hybrid = runs / "run-ssd"
    hybrid.mkdir()
    save(hybrid / "run.json", arch="hybrid25", step=41, status="failed")
    (hybrid / "model.safetensors").write_bytes(b"hybrid weights")
    (hybrid / "state.mckpt").write_bytes(b"checkpoint")
    route = "/api/runs/run-ssd/weights.safetensors"
    call(port, route, 404)
    save(hybrid / "run.json", arch="hybrid25", step=41, status="completed")
    assert call(port, route) == b"hybrid weights"
    (hybrid / "run.json").unlink()
    with zipfile.ZipFile(hybrid / "state.mckpt", "w") as archive:
        archive.writestr("meta.json", '{"step":41}')
    legacy = next(r for r in call(port, "/api/runs")["runs"] if r["run"] == hybrid.name)
    assert legacy["step"] == 41 and legacy["arch"] == "hybrid25"


def check_long(project, port):
    folder = project / "runs/run-long"
    folder.mkdir()
    log = folder.with_suffix(".jsonl")
    route = "/api/runs/run-long"
    with log.open("w", encoding="ascii") as stream:
        for step in range(25000):
            value = 100 if step == 311 else 1
            stream.write(f'{{"step":{step},"loss":{value}}}\n')
    trace = call(port, route)
    assert trace["sampled"] and trace["count"] == 25000 and len(trace["points"]) <= 2048
    assert trace["points"][0]["step"] == 1 and trace["points"][-1]["step"] == 25000
    assert max(p["loss"] for p in trace["points"]) == 100
    with log.open("ab") as stream:
        stream.write(b'{"step":25000,"loss":0.5}\n')
    with ThreadPoolExecutor(4) as pool:
        for result in pool.map(lambda _: call(port, route), range(8)):
            assert result["count"] == 25001 and result["points"][-1]["step"] == 25001


def check_native(project, runner):
    save(project / "marrow.json", arch="tiny", steps=3, seq_len=8, data="train.jsonl")
    save(project / "train.jsonl", text="A red bird built a small nest.")
    cmd = [sys.executable, "-I", "-B", ROOT / "scripts/marrow.py"]
    # Release archives use a platform suffix. Install the supplied binary
    # under the same name the project CLI expects in the bin directory.
    tools = project / "cli tools"
    tools.mkdir()
    binary = tools / ("marrow_run.exe" if os.name == "nt" else "marrow_run")
    shutil.copy2(runner, binary)
    binary.chmod(0o755)
    env = dict(os.environ, MARROW_BIN_DIR=str(tools.resolve()), BLOOD_THREADS="2")
    with serve(project) as port:
        parent = None
        for action, step in (("train", 3), ("resume", 6)):
            subprocess.run([*cmd, action, "--name", "Trial " + action, "--track", "none",
                            "--device", "cpu", "--json"], cwd=project,
                           env=env, check=True, capture_output=True, timeout=60)
            listing = call(port, "/api/runs")
            run = listing["current"]
            path = "/api/runs/" + run
            row = next(r for r in listing["runs"] if r["run"] == run)
            assert row["step"] == step and row["checkpoint"] and row["status"] == "completed"
            assert row["label"] == "Trial " + action and row["parent"] == parent
            assert row["start_step"] == step - 3 and row["steps"] == 3
            assert row["ended_at"] >= row["started_at"] and row["tracking"] == {}
            assert [p["step"] for p in call(port, path)["points"]] == list(range(step - 2, step + 1))
            parent = run
            raw = call(port, path + "/weights.safetensors")
            assert raw == (project / "runs" / run / "model-1-of-1.safetensors").read_bytes()
        for option in (["--track", "other"], ["--name", " "], ["--lr", "-1"]):
            bad = subprocess.run([*cmd, "train", "--json", *option], cwd=project,
                                 env=env, capture_output=True, timeout=30)
            assert bad.returncode and call(port, "/api/runs")["current"] == parent
        failed = call(port, "/api/runs")["runs"][0]
        assert failed["status"] == "failed" and not failed["checkpoint"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, help="Also run a native CPU project")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="marrow dashboard ") as temp:
        project = Path(temp)
        check_server(project)
        check_cli(project)
        with serve(project) as port:
            check_live(project, port)
            check_checkpoints(project, port)
            check_long(project, port)
        if args.runner:
            check_native(project, args.runner)
    print("Dashboard HTTP checks passed.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8", errors="replace")
    main()
