"""Phase 11 gate: compile and run all 5 runnable examples under examples/."""
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = REPO_ROOT / "build" / "phase11_examples_ws"
RESULTS_DIR = REPO_ROOT / "results"


def find_blood_bin() -> str:
    env_bin = os.environ.get("BLOOD_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    if sys.platform == "win32":
        cand = Path(r"D:\tools\blood-0.0.22\bin\blood.exe")
        if cand.exists():
            return str(cand)
    else:
        for cand in (Path.home() / ".local" / "bin" / "blood", Path.home() / "tools" / "blood-0.0.22" / "blood"):
            if cand.exists():
                return str(cand)
    found = shutil.which("blood")
    if found:
        return found
    raise FileNotFoundError("Could not find blood compiler")


def blood_env() -> dict[str, str]:
    env = os.environ.copy()
    if sys.platform == "win32":
        llvm_bin = r"D:\tools\llvm-21.1.8\bin"
        env["PATH"] = f"D:\\tools\\blood-0.0.22\\bin;{llvm_bin};{env.get('PATH', '')}"
        env["BLOOD_CC"] = os.path.join(llvm_bin, "clang.exe")
    else:
        hb_bin = os.path.join(os.sep, "opt", "homebrew", "bin")
        local_bin = str(Path.home() / ".local" / "bin")
        env["PATH"] = f"{hb_bin}:{local_bin}:{env.get('PATH', '')}"
    return env


def main() -> None:
    blood_bin = find_blood_bin()
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    (WORK_DIR / "pkg").mkdir(parents=True, exist_ok=True)
    (WORK_DIR / "examples").mkdir(parents=True, exist_ok=True)

    core_pkgs = ("marrow_core", "marrow_autograd", "marrow_nn", "marrow_optim", "marrow_io", "marrow_prof")
    for pkg_name in core_pkgs:
        shutil.copytree(REPO_ROOT / "pkg" / pkg_name, WORK_DIR / "pkg" / pkg_name)
    examples = [
        ("quickstart", "marrow_quickstart"),
        ("cnn_resnet", "marrow_cnn_resnet"),
        ("rnn_sequence", "marrow_rnn_sequence"),
        ("transformer_lm", "marrow_transformer_lm"),
        ("pt2_inference", "marrow_pt2_inference"),
    ]
    for folder, _ in examples:
        shutil.copytree(REPO_ROOT / "examples" / folder, WORK_DIR / "examples" / folder)
    if (REPO_ROOT / "package.lock").exists():
        shutil.copy2(REPO_ROOT / "package.lock", WORK_DIR / "package.lock")

    members = [f'"pkg/{name}"' for name in core_pkgs] + [f'"examples/{folder}"' for folder, _ in examples]
    workspace_text = "Workspace {\n    members: [\n" + "".join(f"        {entry},\n" for entry in members) + "    ]\n}\n"
    (WORK_DIR / "workspace.blood").write_text(workspace_text, encoding="utf-8")

    # Export a tiny convnext model + input for pt2_inference
    fixture_dir = WORK_DIR / "fixtures"
    fixture_dir.mkdir(parents=True, exist_ok=True)
    pt2_path = fixture_dir / "convnext.pt2"
    npy_path = fixture_dir / "input.npy"
    trace_path = fixture_dir / "trace.json"
    exp_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "marrow_export.py"),
            "--builtin", "convnext",
            "--out", str(pt2_path),
            "--save-input", str(npy_path),
        ],
        cwd=str(REPO_ROOT),
        env=blood_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if exp_proc.returncode != 0:
        raise RuntimeError(f"marrow_export failed:\n{exp_proc.stdout}\n{exp_proc.stderr}")

    suffix = ".exe" if sys.platform == "win32" else ""
    results = {}
    for folder, pkg_sym in examples:
        out_bin = WORK_DIR / f"{folder}{suffix}"
        build_proc = subprocess.run(
            [blood_bin, "build", f"{pkg_sym}.main", "--release", "-o", str(out_bin)],
            cwd=str(WORK_DIR),
            env=blood_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if build_proc.returncode != 0:
            raise RuntimeError(f"Build failed for {folder}:\n{build_proc.stdout}\n{build_proc.stderr}")
        cmd = [str(out_bin)]
        if folder == "pt2_inference":
            cmd.extend([str(pt2_path), str(npy_path), str(trace_path)])
        run_proc = subprocess.run(
            cmd,
            cwd=str(WORK_DIR),
            env=blood_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if run_proc.returncode != 0:
            raise RuntimeError(f"Run failed for {folder} rc={run_proc.returncode}:\n{run_proc.stdout}\n{run_proc.stderr}")
        stdout_line = run_proc.stdout.strip()
        if f"{folder} ok" not in stdout_line:
            raise AssertionError(f"Unexpected output for {folder}: {stdout_line!r}")
        results[folder] = {"stdout": stdout_line, "passed": True}
        print(f"[example:{folder}] {stdout_line} PASS")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = "pc" if sys.platform == "win32" else "macos"
    out_json = RESULTS_DIR / f"phase11-examples-{tag}.json"
    out_json.write_text(
        json.dumps({"platform": platform.platform(), "examples": results}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"PHASE 11 EXAMPLES GATE PASS (5/5) -> {out_json}")


if __name__ == "__main__":
    main()
