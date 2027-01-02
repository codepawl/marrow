"""AOT-compile pkg/marrow_metal/marrow_metal_glimmer.metal into build/marrow_metal_glimmer.metallib on macOS."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "pkg" / "marrow_metal" / "marrow_metal_glimmer.metal"
BUILD = REPO_ROOT / "build"
AIR = BUILD / "marrow_metal_glimmer.air"
METALLIB = BUILD / "marrow_metal_glimmer.metallib"


def main() -> int:
    if sys.platform != "darwin":
        print("build_metal_glimmer.py: skipping (not macOS)")
        return 0
    BUILD.mkdir(parents=True, exist_ok=True)
    # Try Metal 4.0 (Apple10 NAX matmul2d) first, fall back to Metal 3.2 without NAX.
    base_cmd = ["xcrun", "-sdk", "macosx", "metal", "-O3"]
    probe = subprocess.run(
        [*base_cmd, "-std=metal4.0", "-c", str(SRC), "-o", str(AIR)],
        capture_output=True, text=True,
    )
    if probe.returncode == 0:
        cmd_air = [*base_cmd, "-std=metal4.0", "-c", str(SRC), "-o", str(AIR)]
        print(" ".join(cmd_air))
        if probe.stderr:
            print(probe.stderr)
    else:
        print("metal4.0 unavailable, falling back to metal3.2 (-DMARROW_NO_NAX=1)")
        if probe.stderr:
            print(probe.stderr[:400])
        cmd_air = [*base_cmd, "-std=metal3.2", "-DMARROW_NO_NAX=1", "-c", str(SRC), "-o", str(AIR)]
        print(" ".join(cmd_air))
        subprocess.run(cmd_air, check=True)
    cmd_lib = [
        "xcrun", "-sdk", "macosx", "metallib",
        str(AIR),
        "-o", str(METALLIB),
    ]
    print(" ".join(cmd_lib))
    subprocess.run(cmd_lib, check=True)
    AIR.unlink(missing_ok=True)
    print(f"BUILT {METALLIB} ({METALLIB.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
