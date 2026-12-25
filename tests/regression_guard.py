"""Cross-OS static and invariant regression guard for marrow.

Runs purely on Python 3 stdlib with zero external dependencies so Linux,
macOS, and Windows CI catch recurring bug classes in under one second.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent

CORE_PACKAGES = [
    "marrow_core",
    "marrow_autograd",
    "marrow_distributions",
    "marrow_nn",
    "marrow_optim",
    "marrow_io",
    "marrow_tokenizer",
    "marrow_prof",
    "marrow_test",
]

OPT_IN_FFI = ["marrow_cblas_sys", "marrow_cuda", "marrow_metal"]

SOURCE_EXTS = {".blood", ".c", ".m", ".cu", ".metal", ".py", ".md", ".yml", ".yaml", ".sh", ".ps1"}


def git_tracked_files() -> list[Path]:
    out = subprocess.check_output(["git", "ls-files"], cwd=REPO_ROOT, text=True)
    return [REPO_ROOT / line for line in out.splitlines() if line.strip()]


def check_core_sandbox() -> list[str]:
    errs: list[str] = []
    for pkg in CORE_PACKAGES:
        pkg_dir = REPO_ROOT / "pkg" / pkg
        manifest = (pkg_dir / "package.blood").read_text(encoding="utf-8")
        if "caps: []" not in manifest:
            errs.append(f"{pkg}/package.blood missing caps: []")
        for bfile in sorted(pkg_dir.glob("*.blood")):
            for line_number, line in enumerate(bfile.read_text(encoding="utf-8").splitlines(), 1):
                code = line.split("//", 1)[0]
                if re.search(r"\bunsafe\b", code):
                    errs.append(f"{bfile.relative_to(REPO_ROOT)}:{line_number} contains unsafe")
    return errs


def check_opt_in_isolation() -> list[str]:
    errs: list[str] = []
    ws = (REPO_ROOT / "workspace.blood").read_text(encoding="utf-8")
    for pkg in OPT_IN_FFI:
        if pkg in ws:
            errs.append(f"workspace.blood must not include opt-in package {pkg}")
    return errs


def check_manifest_versions() -> list[str]:
    errs: list[str] = []
    core_manifest = (REPO_ROOT / "pkg" / "marrow_core" / "package.blood").read_text(encoding="utf-8")
    version_match = re.search(r'version:\s*"([^"]+)"', core_manifest)
    if not version_match:
        return ["Could not read version from pkg/marrow_core/package.blood"]
    expected = version_match.group(1)
    for base in ("pkg", "tools", "examples"):
        for mf in sorted((REPO_ROOT / base).rglob("package.blood")):
            rel = mf.relative_to(REPO_ROOT).as_posix()
            if "/kernels/" in rel or rel.endswith("kernels/package.blood"):
                continue
            text = mf.read_text(encoding="utf-8")
            mv = re.search(r'version:\s*"([^"]+)"', text)
            if not mv or mv.group(1) != expected:
                found = mv.group(1) if mv else "missing"
                errs.append(f"{rel} version={found}, expected={expected}")
    return errs


def check_paths_and_dashes() -> list[str]:
    errs: list[str] = []
    bad_paths = [
        "C:\\Users\\nxan2",
        "C:/Users/nxan2",
        "/Users/an",
    ]
    for path in git_tracked_files():
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        if path.suffix in SOURCE_EXTS:
            text = path.read_text(encoding="utf-8", errors="ignore")
            for bp in bad_paths:
                if bp in text:
                    if bp in ("D:\\tools", "D:/tools") and rel == "AGENTS.md":
                        continue
                    if rel == "tests/regression_guard.py":
                        continue
                    errs.append(f"{rel} contains personal machine path {bp}")
        if path.suffix == ".md" and not rel.startswith("literature/"):
            text = path.read_text(encoding="utf-8", errors="ignore")
            for line_number, line in enumerate(text.splitlines(), 1):
                if "\u2014" in line or "\u2013" in line:
                    errs.append(f"{rel}:{line_number} contains em/en dash")
    return errs


def check_cuda_smem_barriers() -> list[str]:
    """Ensure every CUDA kernel that reads smem[0]/shared[0] syncs before writing shared memory again."""
    errs: list[str] = []
    kernel_files = [
        REPO_ROOT / "pkg/marrow_cuda/kernels/train_ops.cu",
        REPO_ROOT / "pkg/marrow_cuda/kernels/graph_ops.cu",
    ]
    read_pat = re.compile(r"(?:\bsmem|\bshared)\s*\[\s*0\s*\]")
    write_pat = re.compile(r"(?:\bsmem|\bshared)\s*\[[^\]]+\]\s*=")
    for kf in kernel_files:
        text = kf.read_text(encoding="utf-8")
        starts = [match.start() for match in re.finditer(r'extern\s+"C"\s+__global__\s+', text)]
        for i, st in enumerate(starts):
            en = starts[i + 1] if i + 1 < len(starts) else len(text)
            body = text[st:en]
            name_m = re.search(r"void\s+(\w+)\s*\(", body)
            kname = name_m.group(1) if name_m else f"kernel@{st}"
            lines = body.splitlines()
            saw_broadcast_read = False
            synced_since_read = True
            for lno, line in enumerate(lines, 1):
                code = line.split("//", 1)[0]
                if "__syncthreads()" in code:
                    synced_since_read = True
                    continue
                if saw_broadcast_read and not synced_since_read and write_pat.search(code):
                    # Ignore assignment that also reads the broadcast slot on the same line (no overwrite hazard inside one statement).
                    lhs = code.split("=", 1)[0]
                    if re.search(r"(?:\bsmem|\bshared)\s*\[", lhs):
                        errs.append(
                            f"{kf.relative_to(REPO_ROOT)}:{kname}+{lno} writes shared mem after reading slot 0 without __syncthreads()"
                        )
                        saw_broadcast_read = False
                if "=" in code:
                    rhs = code.split("=", 1)[1]
                    if read_pat.search(rhs):
                        saw_broadcast_read = True
                        synced_since_read = False
    return errs


def check_gpu_shim_guards() -> list[str]:
    errs: list[str] = []
    cuda_shim = (REPO_ROOT / "pkg/marrow_cuda/cuda_shim.c").read_text(encoding="utf-8")
    for needle in ("g->dtype_mode >= 1", "CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT", "min_dim >= 64ULL"):
        if needle not in cuda_shim:
            errs.append(f"pkg/marrow_cuda/cuda_shim.c missing guard: {needle}")

    metal_shim = (REPO_ROOT / "pkg/marrow_metal/metal_shim.m").read_text(encoding="utf-8")
    for needle in ("mm1.batchSize = bk", "min_dim >= 64ULL"):
        if needle not in metal_shim:
            errs.append(f"pkg/marrow_metal/metal_shim.m missing guard: {needle}")

    metal_runner = (REPO_ROOT / "pkg/marrow_metal/metal_graph_runner.blood").read_text(encoding="utf-8")
    if "sh.rank <= 4u8" not in metal_runner or "sh.rank == 2u8" in metal_runner:
        errs.append("metal_graph_runner.blood must use sh.rank <= 4u8 for FP16 weight upload")

    for runner_rel in (
        "pkg/marrow_cuda/cuda_graph_runner.blood",
        "pkg/marrow_metal/metal_graph_runner.blood",
    ):
        txt = (REPO_ROOT / runner_rel).read_text(encoding="utf-8")
        if "in_off == marrow_io.PT2_NO_SLOT" not in txt:
            errs.append(f"{runner_rel} missing PT2_NO_SLOT guard before offset math")
        if "safe_alias" not in txt:
            errs.append(f"{runner_rel} missing safe_alias Conv+BN folding guard")
    return errs


def check_ci_blood_urls() -> list[str]:
    errs: list[str] = []
    for wf in (".github/workflows/ci.yml", ".github/workflows/release.yml"):
        txt = (REPO_ROOT / wf).read_text(encoding="utf-8")
        if "blood-v${BLOOD_VERSION}-" in txt or "blood-v$env:BLOOD_VERSION-" in txt:
            errs.append(f"{wf} uses obsolete blood-v<ver>- asset prefix")
        if "blood-${BLOOD_VERSION}-" not in txt or "blood-$env:BLOOD_VERSION-" not in txt:
            errs.append(f"{wf} missing valid blood-<ver>- release asset prefix")
        if "regression_guard.py" not in txt:
            errs.append(f"{wf} must run tests/regression_guard.py")
        if "blood pkg fetch" not in txt:
            errs.append(f"{wf} must run blood pkg fetch before blood check on fresh machines")
    return errs


def main() -> int:
    checks = [
        ("core_sandbox", check_core_sandbox),
        ("opt_in_ffi_isolation", check_opt_in_isolation),
        ("manifest_versions", check_manifest_versions),
        ("paths_and_dashes", check_paths_and_dashes),
        ("cuda_smem_barriers", check_cuda_smem_barriers),
        ("gpu_shim_guards", check_gpu_shim_guards),
        ("ci_blood_urls", check_ci_blood_urls),
    ]
    failed = 0
    for name, check_function in checks:
        errs = check_function()
        if errs:
            print(f"[FAIL] {name}")
            for error_message in errs:
                print(f"  - {error_message}")
            failed += 1
        else:
            print(f"[PASS] {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
