"""Release checks for the marrow launcher. Normal commands never wait for a network request."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

DAY = 86400
COMPONENT = r"(?:0|[1-9][0-9]{0,8})"
OFF = ("CI", "MARROW_OFFLINE", "MARROW_NO_UPDATE_CHECK")
QUIET = {"update", "bench", "benchmark", "mcp", "serve", "dashboard"}
TARGETS = {"windows-x86_64", "linux-x86_64", "macos-arm64"}


def version(value):
    if not isinstance(value, str) or not re.fullmatch(rf"{COMPONENT}\.{COMPONENT}\.{COMPONENT}", value):
        raise ValueError("Expected a stable release version such as 0.3.9.")
    return tuple(map(int, value.split(".")))


def latest_version():
    from marrow_bundle import RELEASES, request

    with request(RELEASES + "/latest", head=True, timeout=6) as response:
        url = response.geturl()
    prefix = RELEASES + "/tag/v"
    if not url.startswith(prefix):
        raise ValueError("GitHub did not return a stable marrow release.")
    value = url[len(prefix):]
    version(value)
    return value


def manifest(root, binary):
    marker = binary / "marrow-release.json"
    if binary != root / "build" or (root / ".git").exists() or not marker.is_file():
        return None
    data = json.loads(marker.read_bytes())
    if not isinstance(data, dict) or not isinstance(data.get("target"), str) or data["target"] not in TARGETS:
        raise ValueError("Invalid portable installation metadata.")
    version(data.get("version"))
    return data


def cache_path():
    home = Path(os.environ.get("MARROW_HOME", Path.home() / ".marrow")).expanduser()
    return home.absolute() / "updates.json"


def save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
        tmp.write(json.dumps(record).encode())
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def read_cache(path):
    try:
        data = json.loads(path.read_bytes())
        version(data["latest"])
        if 0 <= time.time() - data["checked"] < DAY:
            return data
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def refresh():
    latest = latest_version()
    try:
        save(cache_path(), {"latest": latest, "checked": time.time()})
    except OSError:
        pass
    return latest


def schedule(path):
    # Reserve the next check before spawning. A failed probe can retry in one hour.
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = path.with_suffix(".probe")
    try:
        if 0 <= time.time() - stamp.stat().st_mtime < 3600:
            return
        stamp.unlink()
    except FileNotFoundError:
        pass
    try:
        stamp.touch(exist_ok=False)
    except FileExistsError:
        return
    opts = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
    subprocess.Popen([sys.executable, "-I", "-B", str(Path(__file__).resolve())],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, close_fds=True, cwd=path.parent,
                     env=dict(os.environ, MARROW_HOME=str(path.parent)), **opts)


def notify(root, binary, args):
    if (not sys.stderr.isatty() or not sys.stdout.isatty() or
            any(os.environ.get(name) for name in OFF) or
            (args and args[0] in QUIET) or
            any(a in ("--json", "--format", "--bench") or a.startswith("--format=") for a in args)):
        return
    try:
        installed = manifest(root, binary)
        if not installed:
            return
        path = cache_path()
        cached = read_cache(path)
        if not cached:
            schedule(path)
            return
        current = installed["version"]
        latest = cached["latest"]
        if version(latest) > version(current) and cached.get("shown") != current:
            save(path, dict(cached, shown=current))
            print(f"marrow {latest} is available (installed {current}). Run marrow update.", file=sys.stderr)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        # A broken cache or an unavailable subprocess must not block the CLI.
        return


def command(root, binary, args):
    from http.client import HTTPException
    from tarfile import TarError
    try:
        return run_update(root, binary, args)
    except (HTTPException, TarError, EOFError) as exc:
        raise ValueError(f"Cannot retrieve a complete release: {exc}") from exc


def run_update(root, binary, args):
    from marrow_projects import Parser
    from marrow_bundle import install

    parser = Parser(prog="marrow update", description="Install the latest stable GitHub release.")
    parser.add_argument("--check", action="store_true", help="Check for a release without installing it")
    parser.add_argument("--json", action="store_true", help="Write machine-readable output")
    options = parser.parse_args(args)
    if os.environ.get("MARROW_OFFLINE"):
        raise ValueError("Updates are disabled by MARROW_OFFLINE.")
    installed = manifest(root, binary)
    exe = binary / ("marrow_run.exe" if os.name == "nt" else "marrow_run")
    local = subprocess.run([exe, "--version"], capture_output=True, timeout=15)
    current = local.stdout.decode().strip().removeprefix("marrow_run ")
    version(current)
    if local.returncode or (installed and installed["version"] != current):
        raise ValueError("The runner does not match this installation. Reinstall the full bundle.")
    latest = refresh()
    available = version(latest) > version(current)
    result = dict(status="ok", current=current, latest=latest, update_available=available,
                  updated=False, portable=bool(installed))
    message = f"marrow {current} is up to date."
    if version(current) > version(latest):
        message = f"Installed marrow {current} is newer than the latest stable release ({latest})."
    if available:
        message = f"marrow {latest} is available (installed {current}). "
        if options.check:
            message += "Run marrow update." if installed else "Upgrade your source build or install the full bundle."
        else:
            if not installed:
                raise ValueError("Automatic installation requires a portable release bundle. "
                                 "Upgrade source builds through the original checkout.")
            if not options.json:
                print(f"Downloading marrow {latest} for {installed['target']}...", file=sys.stderr)
            backup = install(root, current, latest, installed["target"])
            result.update(current=latest, previous=current, updated=True, update_available=False, backup=str(backup))
            message = f"Updated marrow {current} to {latest}.\nPrevious installation: {backup}"
    print(json.dumps(result) if options.json else message)
    return 0


if __name__ == "__main__":
    # Executed by the isolated background Python interpreter.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    refresh()
