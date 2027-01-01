"""Download and replace a complete portable marrow installation."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import zipfile

RELEASES = "https://github.com/codepawl/marrow/releases"
MAX_ARCHIVE = 512 * 1024**2
MAX_EXPANDED = 2 * 1024**3


@contextmanager
def request(url, *, head=False, timeout=30):
    from urllib.request import HTTPRedirectHandler, Request, build_opener

    class HTTPSOnly(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            if not newurl.startswith("https://"):
                raise ValueError("Expected an HTTPS redirect from GitHub.")
            return super().redirect_request(req, fp, code, msg, headers, newurl)

    req = Request(url, method="HEAD" if head else "GET", headers={"User-Agent": "marrow-updater"})
    with build_opener(HTTPSOnly).open(req, timeout=timeout) as response:
        if response.status != 200:
            raise ValueError(f"Unexpected GitHub response ({response.status}).")
        yield response


def checksum(file, line):
    match = re.fullmatch(r"([a-fA-F0-9]{64}) [* ]" + re.escape(file.name) + r"\r?\n?", line)
    if not match:
        raise ValueError("Invalid SHA-256 file for the selected bundle.")
    return match[1].lower()


def download(work, version, target):
    suffix = ".zip" if target == "windows-x86_64" else ".tar.gz"
    file = work / f"marrow-{version}-{target}{suffix}"
    url = f"{RELEASES}/download/v{version}/{file.name}"
    with request(url + ".sha256") as response:
        line = response.read(1025).decode("ascii")
    expected = checksum(file, line)
    digest = hashlib.sha256()
    with request(url) as response, file.open("xb") as output:
        while block := response.read(1024 * 1024):
            if output.tell() + len(block) > MAX_ARCHIVE:
                raise ValueError("Release archive exceeds the size limit.")
            digest.update(block)
            output.write(block)
    if digest.hexdigest() != expected:
        raise ValueError("SHA-256 mismatch. The current installation has not changed.")
    return file


def destination(root, name):
    parts = name.removesuffix("/").split("/")
    if parts[0] != root.name or "\\" in name or ":" in name:
        raise ValueError(f"Unexpected archive path: {name!r}")
    for part in parts:
        if not part or part.endswith((".", " ")) or "\x00" in part:
            raise ValueError(f"Invalid path component: {name!r}")
        if re.fullmatch(r"(?i)(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?", part):
            raise ValueError(f"Reserved path component: {name!r}")
    return root.joinpath(*parts[1:])


def unpack(archive, version):
    """Only create regular files and directories in the private staging directory."""
    root = archive.parent / f"marrow-{version}"
    root.mkdir()
    is_zip = archive.suffix == ".zip"
    reader = zipfile.ZipFile(archive) if is_zip else tarfile.open(archive, "r:gz")
    size = 0
    with reader:
        for entry in reader.infolist() if is_zip else reader:
            if is_zip:
                path = destination(root, entry.filename)
                mode = entry.external_attr >> 16
                directory = entry.is_dir()
                regular = stat.S_IFMT(mode) in (0, stat.S_IFREG)
                size += entry.file_size
            else:
                path = destination(root, entry.name)
                mode = entry.mode
                directory = entry.isdir()
                regular = entry.isreg()
                size += entry.size
            if size > MAX_EXPANDED:
                raise ValueError("Extracted files exceed the size limit.")
            if directory:
                path.mkdir(parents=True, exist_ok=True)
                continue
            if not regular:
                raise ValueError("Links and special files are not allowed in a release.")
            path.parent.mkdir(parents=True, exist_ok=True)
            stream = reader.open(entry) if is_zip else reader.extractfile(entry)
            with stream, path.open("xb") as out:
                shutil.copyfileobj(stream, out)
            if mode & 0o111:
                path.chmod(0o755)
    return root


def verify(root, version, target):
    ext = ".exe" if target == "windows-x86_64" else ""
    for name in ("marrow", "marrow_run", "marrow_hub", "marrow_mcp", "marrow_bench",
                 "marrow_serve", "marrow_hybrid25"):
        if not (root / "build" / (name + ext)).is_file():
            raise ValueError(f"Incomplete bundle. Missing {name}.")
    marker = root / "build/marrow-release.json"
    expected = {"version": version, "target": target}
    if not marker.is_file() or json.loads(marker.read_bytes()) != expected:
        raise ValueError("The release metadata does not match the requested version and platform.")
    if not all((root / "scripts" / name).is_file() for name in
               ("marrow.py", "marrow_bundle.py", "marrow_update.py")):
        raise ValueError("Incomplete bundle. Missing the project launcher.")
    if target != "macos-arm64":
        for name in ("hybrid_ops", "train_ops", "graph_ops", "e4_ops"):
            if not (root / "build" / f"marrow_cuda_{name}.cubin").is_file():
                raise ValueError(f"Incomplete bundle. Missing CUDA module {name}.")
    for name in ("marrow_run", "marrow_hub"):
        result = subprocess.run([root / "build" / (name + ext), "--version"], cwd=root,
                                capture_output=True, timeout=15)
        if result.returncode or result.stdout.strip() != f"{name} {version}".encode():
            raise ValueError(f"The downloaded {name} did not report version {version}.")


def activate(root, staged, backup):
    if backup.exists() or backup.is_symlink():
        raise ValueError(f"Keep or move the previous backup before retrying: {backup}")
    root.rename(backup)
    try:
        staged.rename(root)
    except BaseException:
        try:
            backup.rename(root)
        except OSError as exc:
            raise ValueError(f"Restore the previous installation from {backup}.") from exc
        raise


def install(root, current, latest, target):
    if Path.cwd().resolve().is_relative_to(root):
        raise ValueError("Run marrow update from outside the installation directory.")
    backup = root.with_name(root.name + ".previous-" + current)
    lock = root.with_name("." + root.name + ".updating")
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise ValueError(f"Another update may be running. Check {lock} before retrying.") from exc
    try:
        metadata = json.loads((root / "build/marrow-release.json").read_bytes())
        if metadata != {"version": current, "target": target} or (root / ".git").exists():
            raise ValueError("The installation changed. Run marrow update again.")
        if backup.exists() or backup.is_symlink():
            raise ValueError(f"Move the existing backup before retrying: {backup}")
        with tempfile.TemporaryDirectory(dir=root.parent, prefix=".marrow-") as folder:
            archive = download(Path(folder), latest, target)
            staged = unpack(archive, latest)
            verify(staged, latest, target)
            activate(root, staged, backup)
    finally:
        lock.rmdir()
    return backup
