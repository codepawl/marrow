"""Serve training history on this computer."""

import argparse
import errno
import json
import os
import socket
import socketserver
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE))

from marrow_dashboard_data import RunIndex, open_file, plain

HOST = "127.0.0.1"
PORT = 7331
ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/ui.js": ("ui.js", "text/javascript"),
    "/charts.js": ("charts.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
    "/charts.css": ("charts.css", "text/css"),
}


class Handler(BaseHTTPRequestHandler):
    timeout = 10

    def log_message(self, *args):
        pass

    def headers_for(self, status, mime, length, filename=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()

    def send_json(self, data, status=200):
        body = json.dumps(data, separators=(",", ":"), allow_nan=False).encode("ascii")
        self.headers_for(status, "application/json", len(body))
        self.wfile.write(body)

    def send_stream(self, stream, mime, filename=None):
        with stream:
            remaining = os.fstat(stream.fileno()).st_size
            self.headers_for(200, mime, remaining, filename)
            # Training can append to a log during a download. Stop at its original size.
            while remaining:
                chunk = stream.read(min(remaining, 256 * 1024))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def do_GET(self):
        host = f"{HOST}:{self.server.server_port}"
        if (self.headers.get_all("Host") != [host]
                or self.headers.get_all("Origin", ["http://" + host]) != ["http://" + host]
                or self.headers.get("Sec-Fetch-Site", "none") not in ("none", "same-origin")):
            self.send_json({"error": "Open the local address printed by marrow dashboard."}, 403)
            return
        try:
            self.route(self.path.partition("?")[0])
        except (ConnectionError, TimeoutError):
            return
        except OSError:
            self.send_json({"error": "No such run or file."}, 404)

    def route(self, path):
        if path in ASSETS or path == "/logo.png":
            if path == "/logo.png":
                base = HERE.parent / "assets"
                name, mime = "marrow-logo-dark.png", "image/png"
            else:
                base = HERE / "dashboard"
                name, mime = ASSETS[path]
            if not plain(base, directory=True):
                raise FileNotFoundError
            self.send_stream(open_file(base / name), mime)
            return
        index = self.server.index
        if path == "/api/runs":
            self.send_json(index.summary())
            return
        parts = path.split("/")
        if parts[:3] == ["", "api", "runs"]:
            if len(parts) == 4:
                self.send_json(index.detail(parts[3]))
                return
            if len(parts) == 5:
                run, name = parts[3:]
                stream = index.download(run, name)
                mime = "application/x-ndjson" if name == "metrics.jsonl" else "application/octet-stream"
                self.send_stream(stream, mime, f"{run}-{name}")
                return
        raise FileNotFoundError


class Dashboard(ThreadingHTTPServer):
    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        # HTTPServer resolves the hostname after binding. The dashboard only
        # serves a numeric loopback address, even when DNS is unavailable.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def bind(project, port=None):
    if not project.is_dir():
        raise ValueError(f"Cannot open {project}. Choose a project directory.")
    try:
        server = Dashboard((HOST, PORT if port is None else port), Handler)
    except OSError as exc:
        if port is not None or exc.errno not in (errno.EADDRINUSE, errno.EACCES):
            raise
        server = Dashboard((HOST, 0), Handler)
    server.index = RunIndex(project)
    return server


def main(argv):
    parser = argparse.ArgumentParser(prog="marrow dashboard", description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path.cwd(), help="Project directory")
    parser.add_argument("--port", type=int, help=f"Local port (default {PORT}, 0 picks a free port)")
    parser.add_argument("--no-open", action="store_true", help="Print the address without opening a browser")
    args = parser.parse_args(argv)
    if args.port is not None and not 0 <= args.port <= 65535:
        parser.error("Choose a port between 0 and 65535.")
    with bind(args.directory.expanduser(), args.port) as server:
        url = f"http://{HOST}:{server.server_port}/"
        print(url, flush=True)
        try:
            if not args.no_open:
                webbrowser.open(url)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8", errors="replace")
    sys.exit(main(sys.argv[1:]))
