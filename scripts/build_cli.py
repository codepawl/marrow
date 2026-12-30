"""Install a project command bound to this source checkout and its sibling binaries."""
import argparse
import json
import os
from pathlib import Path
import runpy
import shlex
import shutil
import subprocess
import sys
import tempfile

SOURCE = Path(__file__).resolve().parent


def windows(path, portable):
    # The interpreter used for the build might be an ephemeral uv environment.
    uv = shutil.which("uv.exe")
    values = dict(program=uv or sys.executable,
                  options="run --quiet --offline --no-config --no-project python" if uv else "",
                  script=str(SOURCE / "marrow.py"))
    with tempfile.TemporaryDirectory() as temp:
        header = Path(temp) / "launch_config.h"
        header.write_text("".join(
            f"static const wchar_t {key}[] = L{json.dumps(value, ensure_ascii=False)};\n"
            for key, value in values.items()), encoding="utf8")
        clang = os.environ.get("BLOOD_CC") or "clang"
        flags = ["-DMARROW_PORTABLE"] if portable else ["-I", temp]
        subprocess.run([clang, "-O2", *flags, SOURCE / "marrow_windows.c",
                        "-o", path / "marrow.exe"], check=True, cwd=temp)


def main():
    sys.stdout.reconfigure(encoding="utf8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--with-hybrid", action="store_true", help="Prebuild the Hybrid 25M trainer")
    parser.add_argument("--portable", action="store_true", help="resolve the scripts relative to the installed binaries")
    args = parser.parse_args()
    target = args.directory.resolve()
    target.mkdir(parents=True, exist_ok=True)
    if args.with_hybrid:
        root = SOURCE.parent
        build = runpy.run_path(str(root / "examples/hybrid25/run.py"))["build"]
        with tempfile.TemporaryDirectory(prefix="marrow-hybrid-") as temp:
            trainer, _ = build(root, Path(temp), False)
            shutil.copy2(trainer, target / ("marrow_" + trainer.name))
    if os.name == "nt":
        windows(target, args.portable)
    else:
        file = target / "marrow"
        script = '"$MARROW_BIN_DIR/../scripts/marrow.py"' if args.portable else shlex.quote(str(SOURCE / "marrow.py"))
        file.write_text('#!/bin/sh\nexport MARROW_BIN_DIR="$(cd "$(dirname "$0")" && pwd)"\n'
                        f'exec python3 -I -B {script} "$@"\n',
                        encoding="utf8")
        file.chmod(0o755)


if __name__ == "__main__":
    main()
