"""Comprehensive black-box QA regression probe for marrow (CLI, AOT, export, install.ps1, examples, Perfetto JSON, live CUDA)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
PROBE_DIR = REPO_ROOT / "build" / "qa_probe"
CUDA_QA_WS = REPO_ROOT / "build" / "cuda_qa_ws"


def find_blood_bin() -> str:
    env_bin = os.environ.get("BLOOD_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    default_win = Path(r"D:\tools\blood-0.0.30\bin\blood.exe")
    if sys.platform == "win32" and default_win.exists():
        return str(default_win)
    found = shutil.which("blood.exe") if sys.platform == "win32" else shutil.which("blood")
    if found:
        return found
    raise FileNotFoundError("Could not locate blood executable")


def blood_env() -> dict[str, str]:
    env = dict(os.environ)
    if sys.platform == "win32":
        env["PATH"] = r"D:\tools\blood-0.0.30\bin;D:\tools\llvm-21.1.8\bin;" + env.get("PATH", "")
        env["BLOOD_CC"] = r"D:\tools\llvm-21.1.8\bin\clang.exe"
    return env


def run_cmd(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd or REPO_ROOT),
        env=env or blood_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def build_binary(blood_bin: str, entry: str, out_path: Path, cwd: Path | None = None) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    proc = run_cmd([blood_bin, "build", entry, "--release", "-o", str(out_path)], cwd=cwd)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed building {entry}:\n{proc.stdout}\n{proc.stderr}")
    return out_path


def test_marrow_run_cli(blood_bin: str) -> None:
    print("==> [1/7] marrow_run CLI (#22, #26, Open Q1)...")
    suffix = ".exe" if sys.platform == "win32" else ""
    marrow_run = build_binary(blood_bin, "marrow_run.main", PROBE_DIR / f"marrow_run{suffix}")

    # Export bf16_mlp and a multi-input f32+i64 custom module
    bf16_pt2 = PROBE_DIR / "bf16_mlp.pt2"
    bf16_in = PROBE_DIR / "bf16_in.npy"
    proc = run_cmd([
        sys.executable, str(REPO_ROOT / "tools" / "marrow_export.py"),
        "--builtin", "bf16_mlp", "--dtype", "bf16",
        "--out", str(bf16_pt2), "--save-input", str(bf16_in),
    ])
    assert proc.returncode == 0, f"bf16_mlp export failed: {proc.stderr}"
    assert "note:" in proc.stderr and "float32" in proc.stderr, f"Missing bf16 save-input note: {proc.stderr}"
    assert np.load(bf16_in).dtype == np.float32

    inspected = run_cmd([str(marrow_run), "--inspect", str(bf16_pt2)])
    assert inspected.returncode == 0, inspected.stderr
    signature = json.loads(inspected.stdout)
    assert signature["inputs"][0]["dtype"] == "Bf16"
    assert signature["inputs"][0]["shape"] == list(np.load(bf16_in).shape)
    assert signature["outputs"] and signature["weights"] > 0 and signature["nodes"] > 0
    forbidden_out = PROBE_DIR / "inspect_should_not_write.npy"
    invalid = run_cmd([str(marrow_run), str(bf16_pt2), "--inspect", "--out", str(forbidden_out)])
    assert invalid.returncode == 2 and not forbidden_out.exists()

    # #26: --help, -v, --version, no args
    h_proc = run_cmd([str(marrow_run), "--help"])
    assert h_proc.returncode == 0 and len(h_proc.stdout.splitlines()) >= 6 and "CPU" in h_proc.stdout

    v_proc = run_cmd([str(marrow_run), "-v"])
    assert v_proc.returncode == 0 and "marrow_run" in v_proc.stdout

    ver_proc = run_cmd([str(marrow_run), "--version"])
    assert ver_proc.returncode == 0 and "marrow_run" in ver_proc.stdout

    noargs = run_cmd([str(marrow_run)])
    assert noargs.returncode == 2 and "[--version]" in noargs.stderr and "[--help]" in noargs.stderr

    # #22: missing flag values, invalid/zero/negative numbers, duplicate positional, extra --out
    for flag in ("--in", "--out", "--trace", "--warmup", "--iters"):
        proc = run_cmd([str(marrow_run), str(bf16_pt2), flag])
        assert proc.returncode == 2, f"Expected exit 2 for missing {flag}, got {proc.returncode}"
        assert f"missing value for {flag}" in proc.stderr, f"Unexpected stderr for {flag}: {proc.stderr}"

    for bad_args in (
        [str(bf16_pt2), "--in", str(bf16_in), "--warmup", "abc"],
        [str(bf16_pt2), "--in", str(bf16_in), "--iters", "0"],
        [str(bf16_pt2), "--in", str(bf16_in), "--iters", "-5"],
        [str(bf16_pt2), str(bf16_pt2), "--in", str(bf16_in)],
        [str(bf16_pt2), "--in", str(bf16_in), "--out", str(PROBE_DIR / "o1.npy"), "--out", str(PROBE_DIR / "o2.npy")],
        [str(bf16_pt2)],
    ):
        proc = run_cmd([str(marrow_run), *bad_args])
        assert proc.returncode == 2, f"Expected exit 2 for {bad_args}, got {proc.returncode}: {proc.stderr}"

    # #26: shape mismatch diagnostic ("expected ... vs got ...")
    bad_shape_npy = PROBE_DIR / "bad_shape.npy"
    np.save(bad_shape_npy, np.zeros((2, 3), dtype=np.float32))
    sm_proc = run_cmd([str(marrow_run), str(bf16_pt2), "--in", str(bad_shape_npy)])
    assert sm_proc.returncode != 0
    assert "expected" in sm_proc.stderr and "vs got" in sm_proc.stderr, f"Bad shape stderr: {sm_proc.stderr}"

    # Open Q1: bf16 warning on stderr + clean --bench JSON on stdout
    bench_proc = run_cmd([
        str(marrow_run), str(bf16_pt2), "--in", str(bf16_in),
        "--warmup", "1", "--iters", "2", "--bench",
    ])
    assert bench_proc.returncode == 0, f"bf16 bench failed: {bench_proc.stderr}"
    bench_json = json.loads(bench_proc.stdout.strip())
    # Auto can select CUDA or Metal. Check its diagnostic and the CPU contract separately.
    device = bench_json["device"]
    label = "CPU" if device == "cpu" else device
    assert f"warning: input 0 expects Bf16; running with F32 {label} upcast" in bench_proc.stderr
    cpu_proc = run_cmd([
        str(marrow_run), str(bf16_pt2), "--in", str(bf16_in), "--device", "cpu", "--bench",
    ])
    assert cpu_proc.returncode == 0 and json.loads(cpu_proc.stdout)["device"] == "cpu"
    assert "warning: input 0 expects Bf16; running with F32 CPU upcast" in cpu_proc.stderr
    for key in ("load_ms", "warmup", "iters", "median_ms", "mean_ms", "min_ms", "nodes"):
        assert key in bench_json, f"Missing bench JSON key {key}: {bench_json}"

    # Open Q1: dtype mismatch (passing I64 npy to Bf16/F32 input)
    bad_dtype_npy = PROBE_DIR / "bad_i64.npy"
    np.save(bad_dtype_npy, np.zeros((2, 8), dtype=np.int64))
    dt_proc = run_cmd([str(marrow_run), str(bf16_pt2), "--in", str(bad_dtype_npy)])
    assert dt_proc.returncode != 0 and "mismatch" in dt_proc.stderr

    # Agent/human ergonomics: --info, --format json (success + error), and marrow_cli doctor --json
    info_proc = run_cmd([str(marrow_run), "--info"])
    assert info_proc.returncode == 0, info_proc.stderr
    info_json = json.loads(info_proc.stdout.strip())
    assert info_json["core_caps"] == [] and info_json["core_unsafe"] == 0 and ".pt2" in info_json["formats"]

    json_ok = run_cmd([str(marrow_run), str(bf16_pt2), "--in", str(bf16_in), "--format", "json"])
    assert json_ok.returncode == 0, json_ok.stderr
    json_ok_obj = json.loads(json_ok.stdout.strip())
    assert json_ok_obj["status"] == "ok" and json_ok_obj["outputs"] >= 1

    json_err = run_cmd([str(marrow_run), "--format", "json"])
    assert json_err.returncode == 2
    json_err_obj = json.loads(json_err.stderr.strip())
    assert json_err_obj["status"] == "error" and json_err_obj["code"] == 2

    cli_doc = run_cmd([sys.executable, str(REPO_ROOT / "tools" / "marrow_cli.py"), "doctor", "--json"])
    assert cli_doc.returncode == 0, cli_doc.stderr
    cli_doc_obj = json.loads(cli_doc.stdout)
    assert cli_doc_obj["core_caps"] == [] and cli_doc_obj["recommended_backend"] in ("cuda", "metal", "cpu_simd")
    print("    marrow_run CLI checks: PASS")


def test_marrow_export_and_aot(blood_bin: str) -> None:
    print("==> [2/7] marrow_export.py & marrow_aot.py (#2, #4, #20, #27, #35)...")

    # #27: --help describes all options
    help_proc = run_cmd([sys.executable, str(REPO_ROOT / "tools" / "marrow_export.py"), "--help"])
    assert help_proc.returncode == 0
    for opt in ("--builtin", "--module-file", "--class", "--shape", "--shapes", "--input-dtype", "--dtype", "--out", "--save-input"):
        assert opt in help_proc.stdout

    # #27: --module-file multi-input (f32 + i64) export + execution in marrow_run
    mod_file = PROBE_DIR / "custom_mod.py"
    mod_file.write_text(
        "import torch\n"
        "import torch.nn as nn\n\n"
        "class MultiIn(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.emb = nn.Embedding(16, 4)\n"
        "    def forward(self, x, ids):\n"
        "        return x + self.emb(ids)\n\n"
        "class AlphaOp(nn.Module):\n"
        "    def forward(self, x, y):\n"
        "        s = torch.sub(x, y, alpha=2.5)\n"
        "        return torch.add(s, y, alpha=0.5)\n\n"
        "class ScalarLhsOp(nn.Module):\n"
        "    def forward(self, x):\n"
        "        return 10.0 - x + torch.rsub(x, 10.0, alpha=-2.5) + 6.0 / (x + 3.0)\n\n"
        "class ConvBn(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.conv = nn.Conv2d(3, 4, 3, padding=1)\n"
        "        self.bn = nn.BatchNorm2d(4)\n"
        "    def forward(self, x):\n"
        "        return self.bn(self.conv(x))\n",
        encoding="utf-8",
    )

    multi_pt2 = PROBE_DIR / "multi_in.pt2"
    exp_multi = run_cmd([
        sys.executable, str(REPO_ROOT / "tools" / "marrow_export.py"),
        "--module-file", str(mod_file), "--class", "MultiIn",
        "--shapes", "1,3,4", "1,3", "--input-dtype", "f32,i64",
        "--out", str(multi_pt2),
    ])
    assert exp_multi.returncode == 0, f"multi-input export failed: {exp_multi.stderr}"

    suffix = ".exe" if sys.platform == "win32" else ""
    marrow_run = PROBE_DIR / f"marrow_run{suffix}"
    inspected = run_cmd([str(marrow_run), str(multi_pt2), "--inspect"])
    assert inspected.returncode == 0, inspected.stderr
    inputs = json.loads(inspected.stdout)["inputs"]
    assert [item["dtype"] for item in inputs] == ["F32", "I64"]
    assert [item["shape"] for item in inputs] == [[1, 3, 4], [1, 3]]
    x_npy = PROBE_DIR / "multi_x.npy"
    id_npy = PROBE_DIR / "multi_id.npy"
    out_npy = PROBE_DIR / "multi_out.npy"
    np.save(x_npy, np.ones((1, 3, 4), dtype=np.float32))
    np.save(id_npy, np.array([[1, 2, 3]], dtype=np.int64))
    run_multi = run_cmd([str(marrow_run), str(multi_pt2), "--in", str(x_npy), "--in", str(id_npy), "--out", str(out_npy)])
    assert run_multi.returncode == 0, f"multi-input marrow_run failed: {run_multi.stderr}"

    # #2: alpha on sub.Tensor / add.Tensor in marrow_aot.py + Blood compile & parity
    alpha_pt2 = PROBE_DIR / "alpha_op.pt2"
    exp_alpha = run_cmd([
        sys.executable, str(REPO_ROOT / "tools" / "marrow_export.py"),
        "--module-file", str(mod_file), "--class", "AlphaOp",
        "--shapes", "2,4", "2,4", "--input-dtype", "f32,f32",
        "--out", str(alpha_pt2),
    ])
    assert exp_alpha.returncode == 0, f"AlphaOp export failed: {exp_alpha.stderr}"

    aot_ws = PROBE_DIR / "aot_alpha_ws"
    if aot_ws.exists():
        shutil.rmtree(aot_ws)
    (aot_ws / "pkg").mkdir(parents=True, exist_ok=True)
    for pkg_name in ("marrow_core", "marrow_io"):
        shutil.copytree(REPO_ROOT / "pkg" / pkg_name, aot_ws / "pkg" / pkg_name)
    if (REPO_ROOT / "package.lock").exists():
        shutil.copy2(REPO_ROOT / "package.lock", aot_ws / "package.lock")
    app_dir = aot_ws / "app"
    app_dir.mkdir(parents=True, exist_ok=True)
    (app_dir / "package.blood").write_text(
        '/// QA AOT alpha probe.\n'
        'Package {\n'
        '    name: "aot_alpha"\n'
        '    version: "0.3.12"\n'
        '    entry: "aot_alpha.main"\n'
        '    caps: [.Fs, .Stdio]\n'
        '    deps: [Dep { name: "marrow_core" }, Dep { name: "marrow_io" }]\n'
        '}\n',
        encoding="utf-8",
    )
    (aot_ws / "workspace.blood").write_text(
        'Workspace {\n    members: [\n        "pkg/marrow_core",\n        "pkg/marrow_io",\n        "app",\n    ]\n}\n',
        encoding="utf-8",
    )
    aot_blood = app_dir / "alpha_aot.blood"
    gen_alpha = run_cmd([
        sys.executable, str(REPO_ROOT / "tools" / "marrow_aot.py"),
        str(alpha_pt2), str(aot_blood),
        "--namespace", "aot_alpha",
    ])
    assert gen_alpha.returncode == 0, f"marrow_aot alpha failed: {gen_alpha.stderr}"

    ax = np.array([[10.0, 20.0, 30.0, 40.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float32)
    ay = np.array([[2.0, 4.0, 6.0, 8.0], [1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    np.save(aot_ws / "ax.npy", ax)
    np.save(aot_ws / "ay.npy", ay)
    expected_alpha = (ax - 2.5 * ay) + 0.5 * ay
    (app_dir / "main.blood").write_text(
        'namespace aot_alpha\n\n'
        'pub fn main() -> u8 needs { std.sys.Fs, std.sys.Stdio } {\n'
        '    provide { marrow_core.Backend.CpuSimd } {\n'
        '        let ctx = marrow_core.Context.default(1u64)\n'
        '        let xb = std.sys.Fs.read("ax.npy") catch { _ => return 1u8 }\n'
        '        let yb = std.sys.Fs.read("ay.npy") catch { _ => return 2u8 }\n'
        '        let x = marrow_io.read_npy_tensor(mut ctx, xb.view_of(), false) catch { _ => return 3u8 }\n'
        '        let y = marrow_io.read_npy_tensor(mut ctx, yb.view_of(), false) catch { _ => return 4u8 }\n'
        '        let weights = Map.new<str, marrow_core.Tensor>()\n'
        '        let outs = forward(mut ctx, weights, [x, y]) catch { _ => return 7u8 }\n'
        '        let npy = marrow_io.write_npy_tensor(ctx, outs[0u64]) catch { _ => return 8u8 }\n'
        '        std.sys.Fs.write_atomic("aout.npy", npy.view_of()) catch { _ => return 9u8 }\n'
        '    }\n'
        '    0u8\n'
        '}\n',
        encoding="utf-8",
    )
    aot_exe = build_binary(blood_bin, "aot_alpha.main", aot_ws / f"aot_alpha{suffix}", cwd=aot_ws)
    aot_exec = run_cmd([str(aot_exe)], cwd=aot_ws)
    assert aot_exec.returncode == 0, f"aot_alpha exe failed: {aot_exec.returncode}"
    actual_alpha = np.load(aot_ws / "aout.npy")
    assert np.max(np.abs(actual_alpha - expected_alpha)) < 1e-5, f"AOT alpha mismatch: {actual_alpha} vs {expected_alpha}"

    # Challenger 1: Scalar-LHS binary ops end-to-end via BOTH marrow_run AND marrow_aot.py
    scalar_pt2 = PROBE_DIR / "scalar_lhs.pt2"
    exp_scalar = run_cmd([
        sys.executable, str(REPO_ROOT / "tools" / "marrow_export.py"),
        "--module-file", str(mod_file), "--class", "ScalarLhsOp",
        "--shape", "2,4", "--input-dtype", "f32", "--out", str(scalar_pt2),
    ])
    assert exp_scalar.returncode == 0, f"ScalarLhsOp export failed: {exp_scalar.stderr}"

    sx = np.array([[0.5, 1.0, 2.0, -1.0], [3.0, -2.0, 0.25, 4.0]], dtype=np.float32)
    expected_scalar = (10.0 - sx) + (10.0 - (-2.5) * sx) + 6.0 / (sx + 3.0)
    sx_npy = PROBE_DIR / "sx.npy"
    sout_run_npy = PROBE_DIR / "sout_run.npy"
    np.save(sx_npy, sx)
    run_scalar = run_cmd([str(marrow_run), str(scalar_pt2), "--in", str(sx_npy), "--out", str(sout_run_npy)])
    assert run_scalar.returncode == 0, f"ScalarLhsOp marrow_run failed: {run_scalar.stderr}"
    actual_scalar_run = np.load(sout_run_npy)
    assert np.max(np.abs(actual_scalar_run - expected_scalar)) <= 1e-4, f"marrow_run scalar-LHS mismatch: {actual_scalar_run} vs {expected_scalar}"

    scalar_ws = PROBE_DIR / "aot_scalar_ws"
    if scalar_ws.exists():
        shutil.rmtree(scalar_ws)
    (scalar_ws / "pkg").mkdir(parents=True, exist_ok=True)
    for pkg_name in ("marrow_core", "marrow_io"):
        shutil.copytree(REPO_ROOT / "pkg" / pkg_name, scalar_ws / "pkg" / pkg_name)
    if (REPO_ROOT / "package.lock").exists():
        shutil.copy2(REPO_ROOT / "package.lock", scalar_ws / "package.lock")
    sapp_dir = scalar_ws / "app"
    sapp_dir.mkdir(parents=True, exist_ok=True)
    (sapp_dir / "package.blood").write_text(
        '/// QA AOT scalar-LHS probe.\n'
        'Package {\n'
        '    name: "aot_scalar"\n'
        '    version: "0.3.12"\n'
        '    entry: "aot_scalar.main"\n'
        '    caps: [.Fs, .Stdio]\n'
        '    deps: [Dep { name: "marrow_core" }, Dep { name: "marrow_io" }]\n'
        '}\n',
        encoding="utf-8",
    )
    (scalar_ws / "workspace.blood").write_text(
        'Workspace {\n    members: [\n        "pkg/marrow_core",\n        "pkg/marrow_io",\n        "app",\n    ]\n}\n',
        encoding="utf-8",
    )
    gen_scalar = run_cmd([
        sys.executable, str(REPO_ROOT / "tools" / "marrow_aot.py"),
        str(scalar_pt2), str(sapp_dir / "scalar_aot.blood"),
        "--namespace", "aot_scalar",
    ])
    assert gen_scalar.returncode == 0, f"marrow_aot scalar-LHS failed: {gen_scalar.stderr}"
    np.save(scalar_ws / "sx.npy", sx)
    (sapp_dir / "main.blood").write_text(
        'namespace aot_scalar\n\n'
        'pub fn main() -> u8 needs { std.sys.Fs, std.sys.Stdio } {\n'
        '    provide { marrow_core.Backend.CpuSimd } {\n'
        '        let ctx = marrow_core.Context.default(1u64)\n'
        '        let xb = std.sys.Fs.read("sx.npy") catch { _ => return 1u8 }\n'
        '        let x = marrow_io.read_npy_tensor(mut ctx, xb.view_of(), false) catch { _ => return 2u8 }\n'
        '        let weights = Map.new<str, marrow_core.Tensor>()\n'
        '        let outs = forward(mut ctx, weights, [x]) catch { _ => return 3u8 }\n'
        '        let npy = marrow_io.write_npy_tensor(ctx, outs[0u64]) catch { _ => return 4u8 }\n'
        '        std.sys.Fs.write_atomic("sout.npy", npy.view_of()) catch { _ => return 5u8 }\n'
        '    }\n'
        '    0u8\n'
        '}\n',
        encoding="utf-8",
    )
    scalar_exe = build_binary(blood_bin, "aot_scalar.main", scalar_ws / f"aot_scalar{suffix}", cwd=scalar_ws)
    scalar_exec = run_cmd([str(scalar_exe)], cwd=scalar_ws)
    assert scalar_exec.returncode == 0, f"aot_scalar exe failed: {scalar_exec.returncode}"
    actual_scalar_aot = np.load(scalar_ws / "sout.npy")
    assert np.max(np.abs(actual_scalar_aot - expected_scalar)) <= 1e-4, f"AOT scalar-LHS mismatch: {actual_scalar_aot} vs {expected_scalar}"

    # #20: FP16 Conv+BN fold must not crash marrow_aot.py
    fp16_pt2 = PROBE_DIR / "convbn_fp16.pt2"
    exp_fp16 = run_cmd([
        sys.executable, str(REPO_ROOT / "tools" / "marrow_export.py"),
        "--module-file", str(mod_file), "--class", "ConvBn",
        "--shape", "1,3,8,8", "--dtype", "f16", "--out", str(fp16_pt2),
    ])
    assert exp_fp16.returncode == 0, f"FP16 ConvBn export failed: {exp_fp16.stderr}"
    gen_fp16 = run_cmd([
        sys.executable, str(REPO_ROOT / "tools" / "marrow_aot.py"),
        str(fp16_pt2), str(PROBE_DIR / "fp16_aot.blood"),
        "--fold-weights", str(PROBE_DIR / "fp16_wt.safetensors"),
    ])
    assert gen_fp16.returncode == 0, f"marrow_aot FP16 Conv+BN crashed: {gen_fp16.stderr}"

    # #20: Symbolic dim warning & arena_has_symbolic_dims
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    import marrow_aot
    import marrow_export

    class TinySym(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = torch.nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(self.fc(x))

    sym_pt2 = PROBE_DIR / "sym.pt2"
    batch_dim = torch.export.Dim("batch", min=1, max=16)
    ep = torch.export.export(TinySym().eval(), (torch.randn(2, 4),), dynamic_shapes={"x": {0: batch_dim}})
    decomposed = ep.run_decompositions(marrow_export.build_marrow_decomp_table())
    torch.export.save(decomposed, sym_pt2)
    sym_info = marrow_aot.analyze_pt2_aot(sym_pt2)
    assert sym_info["arena_has_symbolic_dims"] is True, f"Expected symbolic dims flag: {sym_info}"
    gen_sym = run_cmd([
        sys.executable, str(REPO_ROOT / "tools" / "marrow_aot.py"),
        str(sym_pt2), str(PROBE_DIR / "sym_aot.blood"),
    ])
    assert gen_sym.returncode == 0 and "symbolic" in (gen_sym.stderr + gen_sym.stdout).lower()

    # #35: Missing file and bad ZIP exit 1 cleanly without Python Traceback
    miss_proc = run_cmd([sys.executable, str(REPO_ROOT / "tools" / "marrow_aot.py"), str(PROBE_DIR / "missing.pt2"), str(PROBE_DIR / "miss.blood")])
    assert miss_proc.returncode == 1 and "Traceback" not in miss_proc.stderr
    bad_zip = PROBE_DIR / "bad.pt2"
    bad_zip.write_bytes(b"not a zip file")
    bad_proc = run_cmd([sys.executable, str(REPO_ROOT / "tools" / "marrow_aot.py"), str(bad_zip), str(PROBE_DIR / "bad.blood")])
    assert bad_proc.returncode == 1 and "Traceback" not in bad_proc.stderr

    # #35: 0 unused num_batches_tracked bindings in resnet18 AOT
    res_pt2 = PROBE_DIR / "resnet18.pt2"
    exp_res = run_cmd([
        sys.executable, str(REPO_ROOT / "tools" / "marrow_export.py"),
        "--builtin", "resnet18", "--out", str(res_pt2),
    ])
    assert exp_res.returncode == 0
    res_blood = PROBE_DIR / "resnet18_aot.blood"
    gen_res = run_cmd([
        sys.executable, str(REPO_ROOT / "tools" / "marrow_aot.py"),
        str(res_pt2), str(res_blood),
        "--fold-weights", str(PROBE_DIR / "resnet18_wt.safetensors"),
    ])
    assert gen_res.returncode == 0
    res_src = res_blood.read_text(encoding="utf-8")
    assert "num_batches_tracked" not in res_src, "Found dead num_batches_tracked binding in resnet18 AOT"

    # #4: llama_85m_prefill.pt2 chunked AOT lowering + blood check
    llama_pt2 = REPO_ROOT / "build" / "competitor_models" / "llama_85m_prefill.pt2"
    if not llama_pt2.exists():
        llama_pt2 = REPO_ROOT / "build" / "real_models" / "llama_85m_prefill.pt2"
    assert llama_pt2.exists(), "Expected llama_85m_prefill.pt2 in build/competitor_models or build/real_models"
    llama_ws = PROBE_DIR / "aot_llama_ws"
    if llama_ws.exists():
        shutil.rmtree(llama_ws)
    (llama_ws / "pkg").mkdir(parents=True, exist_ok=True)
    for pkg_name in ("marrow_core", "marrow_io"):
        shutil.copytree(REPO_ROOT / "pkg" / pkg_name, llama_ws / "pkg" / pkg_name)
    if (REPO_ROOT / "package.lock").exists():
        shutil.copy2(REPO_ROOT / "package.lock", llama_ws / "package.lock")
    lapp = llama_ws / "app"
    lapp.mkdir(parents=True, exist_ok=True)
    (lapp / "package.blood").write_text(
        '/// QA Llama-85M AOT resolve-depth check.\n'
        'Package {\n'
        '    name: "aot_llama"\n'
        '    version: "0.3.12"\n'
        '    entry: "aot_llama.main"\n'
        '    caps: [.Stdio]\n'
        '    deps: [Dep { name: "marrow_core" }, Dep { name: "marrow_io" }]\n'
        '}\n',
        encoding="utf-8",
    )
    (llama_ws / "workspace.blood").write_text(
        'Workspace {\n    members: [\n        "pkg/marrow_core",\n        "pkg/marrow_io",\n        "app",\n    ]\n}\n',
        encoding="utf-8",
    )
    llama_blood = lapp / "llama_aot.blood"
    gen_llama = run_cmd([
        sys.executable, str(REPO_ROOT / "tools" / "marrow_aot.py"),
        str(llama_pt2), str(llama_blood),
        "--namespace", "aot_llama",
    ])
    assert gen_llama.returncode == 0, f"marrow_aot llama_85m failed: {gen_llama.stderr}"
    llama_src = llama_blood.read_text(encoding="utf-8")
    assert "forward_chunk_" in llama_src, "Expected chunked helper splitting on llama_85m_prefill.pt2"
    (lapp / "main.blood").write_text(
        'namespace aot_llama\n\npub fn main() -> u8 {\n    0u8\n}\n',
        encoding="utf-8",
    )
    chk_llama = run_cmd([blood_bin, "check"], cwd=llama_ws)
    assert chk_llama.returncode == 0, f"blood check failed on llama_85m AOT:\n{chk_llama.stdout}\n{chk_llama.stderr}"
    print("    marrow_export.py & marrow_aot.py checks: PASS")


def test_install_ps1_blood_cc() -> None:
    print("==> [3/7] scripts/install.ps1 BLOOD_CC precedence (#23)...")
    if sys.platform != "win32":
        print("    skipped (non-Windows)")
        return
    # Strip LLVM bin from PATH so clang.exe cannot be found via Get-Command, while setting BLOOD_CC.
    orig_parts = os.environ.get("PATH", "").split(";")
    clean_parts = [entry for entry in orig_parts if "llvm" not in entry.lower() and not (Path(entry) / "clang.exe").exists()]
    if not any("blood-0.0.30" in entry.lower() for entry in clean_parts):
        clean_parts.insert(0, r"D:\tools\blood-0.0.30\bin")
    env = dict(os.environ)
    env["PATH"] = ";".join(clean_parts)
    env["BLOOD_CC"] = r"D:\tools\llvm-21.1.8\bin\clang.exe"
    # Verify clang.exe is truly absent from PATH
    where_clang = subprocess.run(["where.exe", "clang.exe"], env=env, capture_output=True, text=True)
    assert where_clang.returncode != 0, f"clang.exe unexpectedly still on PATH: {where_clang.stdout}"

    proc = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(REPO_ROOT / "scripts" / "install.ps1")],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, f"install.ps1 failed with BLOOD_CC set and clang off PATH:\n{proc.stdout}\n{proc.stderr}"
    assert "Using BLOOD_CC=D:\\tools\\llvm-21.1.8\\bin\\clang.exe" in proc.stdout
    print("    scripts/install.ps1 BLOOD_CC check: PASS")


def test_examples_stderr(blood_bin: str) -> None:
    print("==> [4/7] examples/pt2_inference & examples/quickstart stderr (#24)...")
    suffix = ".exe" if sys.platform == "win32" else ""
    ex_ws = PROBE_DIR / "ex_ws"
    if ex_ws.exists():
        shutil.rmtree(ex_ws)
    (ex_ws / "pkg").mkdir(parents=True, exist_ok=True)
    (ex_ws / "examples").mkdir(parents=True, exist_ok=True)
    core_pkgs = ("marrow_core", "marrow_autograd", "marrow_nn", "marrow_optim", "marrow_io", "marrow_prof")
    for pkg_name in core_pkgs:
        shutil.copytree(REPO_ROOT / "pkg" / pkg_name, ex_ws / "pkg" / pkg_name)
    for ex_name in ("pt2_inference", "quickstart"):
        shutil.copytree(REPO_ROOT / "examples" / ex_name, ex_ws / "examples" / ex_name)
    if (REPO_ROOT / "package.lock").exists():
        shutil.copy2(REPO_ROOT / "package.lock", ex_ws / "package.lock")
    members = [f'"pkg/{name}"' for name in core_pkgs] + ['"examples/pt2_inference"', '"examples/quickstart"']
    (ex_ws / "workspace.blood").write_text(
        "Workspace {\n    members: [\n" + "".join(f"        {entry},\n" for entry in members) + "    ]\n}\n",
        encoding="utf-8",
    )

    pt2_bin = build_binary(blood_bin, "marrow_pt2_inference.main", ex_ws / f"pt2_inference{suffix}", cwd=ex_ws)

    missing = run_cmd([str(pt2_bin), str(PROBE_DIR / "does_not_exist.pt2"), str(PROBE_DIR / "bf16_in.npy")], cwd=ex_ws)
    assert missing.returncode != 0 and len(missing.stderr.strip()) > 0, f"Expected non-empty stderr on missing pt2: {missing.stderr}"

    unwritable = run_cmd([
        str(pt2_bin),
        str(PROBE_DIR / "bf16_mlp.pt2"),
        str(PROBE_DIR / "bf16_in.npy"),
        str(PROBE_DIR / "nonexistent_dir" / "trace.json"),
    ], cwd=ex_ws)
    assert unwritable.returncode == 10 and "failed to write trace" in unwritable.stderr, f"Expected trace write stderr: {unwritable.stderr}"

    qs_bin = build_binary(blood_bin, "marrow_quickstart.main", ex_ws / f"quickstart{suffix}", cwd=ex_ws)
    qs_proc = run_cmd([str(qs_bin)], cwd=ex_ws)
    assert qs_proc.returncode == 0, f"quickstart failed: {qs_proc.stderr}"
    print("    examples stderr checks: PASS")


def test_perfetto_json_parse(blood_bin: str) -> None:
    print("==> [5/7] marrow_prof Perfetto json.loads control-char check (#13, #37)...")
    suffix = ".exe" if sys.platform == "win32" else ""
    prof_ws = PROBE_DIR / "prof_ws"
    if prof_ws.exists():
        shutil.rmtree(prof_ws)
    (prof_ws / "pkg").mkdir(parents=True, exist_ok=True)
    for pkg_name in ("marrow_core", "marrow_prof"):
        shutil.copytree(REPO_ROOT / "pkg" / pkg_name, prof_ws / "pkg" / pkg_name)
    if (REPO_ROOT / "package.lock").exists():
        shutil.copy2(REPO_ROOT / "package.lock", prof_ws / "package.lock")
    app = prof_ws / "app"
    app.mkdir(parents=True, exist_ok=True)
    (app / "package.blood").write_text(
        '/// QA Perfetto JSON probe.\n'
        'Package {\n'
        '    name: "prof_probe"\n'
        '    version: "0.3.12"\n'
        '    entry: "prof_probe.main"\n'
        '    caps: [.Stdio]\n'
        '    deps: [Dep { name: "marrow_prof" }]\n'
        '}\n',
        encoding="utf-8",
    )
    (prof_ws / "workspace.blood").write_text(
        'Workspace {\n    members: [\n        "pkg/marrow_core",\n        "pkg/marrow_prof",\n        "app",\n    ]\n}\n',
        encoding="utf-8",
    )
    (app / "main.blood").write_text(
        'namespace prof_probe\n\n'
        'pub fn main() -> u8 needs { std.sys.Stdio } {\n'
        '    let rec = marrow_prof.TraceRecorder.new()\n'
        '    rec.record_with_ids("op\\"\\\\name\\n\\t\\u{0001}\\u{001f}", "cat\\r\\u{0008}\\u{000c}", 10u64, 25u64, 7u32, 42u32, "det\\"\\\\\\u{0002}")\n'
        '    let json = rec.to_perfetto_json()\n'
        '    std.sys.Stdio.write_out("${json}\\n") catch { _ => return 1u8 }\n'
        '    0u8\n'
        '}\n',
        encoding="utf-8",
    )
    prof_exe = build_binary(blood_bin, "prof_probe.main", prof_ws / f"prof_probe{suffix}", cwd=prof_ws)
    result = run_cmd([str(prof_exe)], cwd=prof_ws)
    assert result.returncode == 0, f"prof_probe failed: {result.stderr}"
    parsed = json.loads(result.stdout.strip())
    events = parsed["traceEvents"]
    metadata = [entry for entry in events if entry["ph"] == "M" and entry["name"] == "process_name"]
    assert {entry["pid"]: entry["args"]["name"] for entry in metadata} == {1: "CPU", 2: "GPU"}
    (event,) = [entry for entry in events if entry["ph"] == "X"]
    assert event["ts"] == 10 and event["dur"] == 25
    assert event["name"] == 'op"\\name\n\t\x01\x1f'
    assert event["cat"] == "cat\r\x08\x0c"
    assert event["pid"] == 7 and event["tid"] == 42
    assert event["args"]["detail"] == 'det"\\\x02'
    print("    Perfetto JSON json.loads check: PASS")


def test_cuda_regression_suite(blood_bin: str) -> None:
    print("==> [6/7] marrow_cuda qa_regression_tests (#3, #8, #25, Open Q6)...")
    kernels_cubin = REPO_ROOT / "build" / "marrow_cuda_kernels.cubin"
    graph_cubin = REPO_ROOT / "build" / "marrow_cuda_graph_ops.cubin"
    train_cubin = REPO_ROOT / "build" / "marrow_cuda_train_ops.cubin"
    assert kernels_cubin.exists() and graph_cubin.exists() and train_cubin.exists(), "Missing built CUDA cubins in build/"

    if CUDA_QA_WS.exists():
        shutil.rmtree(CUDA_QA_WS)
    (CUDA_QA_WS / "pkg").mkdir(parents=True, exist_ok=True)
    for pkg_name in ("marrow_core", "marrow_io"):
        shutil.copytree(REPO_ROOT / "pkg" / pkg_name, CUDA_QA_WS / "pkg" / pkg_name)
    shutil.copytree(
        REPO_ROOT / "pkg" / "marrow_cuda",
        CUDA_QA_WS / "pkg" / "marrow_cuda",
        ignore=shutil.ignore_patterns("kernels", "workspace.blood"),
    )
    shutil.copy2(kernels_cubin, CUDA_QA_WS / "pkg" / "marrow_cuda" / "marrow_cuda_kernels.cubin")
    shutil.copy2(kernels_cubin, CUDA_QA_WS / "marrow_cuda_kernels.cubin")
    shutil.copy2(graph_cubin, CUDA_QA_WS / "marrow_cuda_graph_ops.cubin")
    shutil.copy2(train_cubin, CUDA_QA_WS / "marrow_cuda_train_ops.cubin")
    if (REPO_ROOT / "package.lock").exists():
        shutil.copy2(REPO_ROOT / "package.lock", CUDA_QA_WS / "package.lock")

    probe_app = CUDA_QA_WS / "cg_probe"
    probe_app.mkdir(parents=True, exist_ok=True)
    (probe_app / "package.blood").write_text(
        '/// Live RTX 3060 probe for marrow_cg_add_gemm d_b16==0 & d_bias16==0.\n'
        'Package {\n'
        '    name: "cg_probe"\n'
        '    version: "0.3.12"\n'
        '    entry: "cg_probe.main"\n'
        '    caps: [.Stdio]\n'
        '    deps: [\n'
        '        Dep { name: "marrow_core" }\n'
        '        Dep { name: "marrow_io" }\n'
        '        Dep { name: "marrow_cuda", allow_ffi: true }\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    (CUDA_QA_WS / "workspace.blood").write_text(
        'Workspace {\n'
        '    members: [\n'
        '        "pkg/marrow_core",\n'
        '        "pkg/marrow_io",\n'
        '        "pkg/marrow_cuda",\n'
        '        "cg_probe",\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    (probe_app / "main.blood").write_text(
        'namespace cg_probe\n\n'
        'pub fn main() -> u8 needs { std.sys.Stdio } {\n'
        '    provide { marrow_cuda.CudaGraphSys } {\n'
        '        let cubin = std.bytes.of_str("marrow_cuda_graph_ops.cubin")\n'
        '        let handle: u64 = 0u64\n'
        '        // dtype_mode = 2 (FP16 Tensor Core)\n'
        '        let rc = marrow_cuda.CudaGraphSys.create(cubin.view_of(), cubin.len(), 2i32, 65536u64, 65536u64, mut handle)\n'
        '        if rc != 0i32 {\n'
        '            std.sys.Stdio.eprintln("create failed: ${rc}")\n'
        '            return 1u8\n'
        '        }\n'
        '        // Case A: d_b16 == 0 (mm/bmm TF32 fallback under dtype_mode=2)\n'
        '        let a_vals = Vec.with_capacity<f32>(16u64)\n'
        '        let b_vals = Vec.with_capacity<f32>(16u64)\n'
        '        for _i in 0u64..16u64 { a_vals.push(1.0f32); b_vals.push(2.0f32) }\n'
        '        let d_a: u64 = 0u64\n'
        '        let d_b: u64 = 0u64\n'
        '        let d_b16: u64 = 0u64\n'
        '        let d_bias: u64 = 0u64\n'
        '        if marrow_cuda.CudaGraphSys.upload_f32(handle, a_vals.view_of(), 16u64, mut d_a) != 0i32 { return 2u8 }\n'
        '        if marrow_cuda.CudaGraphSys.upload_f32(handle, b_vals.view_of(), 16u64, mut d_b) != 0i32 { return 3u8 }\n'
        '        if marrow_cuda.CudaGraphSys.upload_f16_from_f32(handle, b_vals.view_of(), 16u64, mut d_b16) != 0i32 { return 4u8 }\n'
        '        let bias_vals = [0.5f32, 0.5, 0.5, 0.5]\n'
        '        if marrow_cuda.CudaGraphSys.upload_f32(handle, bias_vals, 4u64, mut d_bias) != 0i32 { return 5u8 }\n'
        '        let d_c1 = marrow_cuda.CudaGraphSys.arena_ptr(handle, 0u64)\n'
        '        let d_c2 = marrow_cuda.CudaGraphSys.arena_ptr(handle, 1024u64)\n'
        '        // Case A: d_b16 == 0, d_bias == 0 -> [4,4]@[4,4] = 8.0 everywhere\n'
        '        if marrow_cuda.CudaGraphSys.add_gemm(handle, 0i32, 0i32, 4u64, 4u64, 4u64, d_a, d_b, d_c1, 0u64, 0u64, 0u64) != 0i32 { return 6u8 }\n'
        '        // Case B: d_b16 != 0, d_bias != 0, d_bias16 == 0 -> 8.0 + 0.5 = 8.5 everywhere\n'
        '        if marrow_cuda.CudaGraphSys.add_gemm(handle, 0i32, 0i32, 4u64, 4u64, 4u64, d_a, d_b, d_c2, d_bias, d_b16, 0u64) != 0i32 { return 7u8 }\n'
        '        let host_out = Vec.with_capacity<f32>(16u64)\n'
        '        for _i in 0u64..16u64 { host_out.push(0.0f32) }\n'
        '        let used_graph: i32 = 0i32\n'
        '        let med_ms: f64 = 0.0f64\n'
        '        let min_ms: f64 = 0.0f64\n'
        '        let run_rc = marrow_cuda.CudaGraphSys.compile_and_run(handle, d_c2, mut host_out, 16u64, 1i32, 2i32, mut used_graph, mut med_ms, mut min_ms)\n'
        '        if run_rc != 0i32 {\n'
        '            std.sys.Stdio.eprintln("compile_and_run failed: ${run_rc}")\n'
        '            return 8u8\n'
        '        }\n'
        '        let host_c1 = Vec.with_capacity<f32>(16u64)\n'
        '        for _i in 0u64..16u64 { host_c1.push(0.0f32) }\n'
        '        if marrow_cuda.CudaGraphSys.run_once(handle, d_c1, mut host_c1, 16u64, mut med_ms) != 0i32 { return 9u8 }\n'
        '        marrow_cuda.CudaGraphSys.destroy(handle)\n'
        '        for i in 0u64..16u64 {\n'
        '            if std.f32.abs(host_c1[i] - 8.0f32) > 1e-2f32 {\n'
        '                std.sys.Stdio.eprintln("Case A mismatch at ${i}: ${host_c1[i]}")\n'
        '                return 10u8\n'
        '            }\n'
        '            if std.f32.abs(host_out[i] - 8.5f32) > 1e-1f32 {\n'
        '                std.sys.Stdio.eprintln("Case B mismatch at ${i}: ${host_out[i]}")\n'
        '                return 11u8\n'
        '            }\n'
        '        }\n'
        '        std.sys.Stdio.write_out("cg_probe ok\\n") catch { _ => {} }\n'
        '    }\n'
        '    0u8\n'
        '}\n',
        encoding="utf-8",
    )

    env = blood_env()
    env["BLOOD_NO_VERDICT_CACHE"] = "1"
    test_proc = run_cmd([blood_bin, "test", "marrow_cuda"], cwd=CUDA_QA_WS, env=env)
    print(test_proc.stdout.rstrip())
    if test_proc.stderr:
        print(test_proc.stderr.rstrip())
    assert test_proc.returncode == 0, f"marrow_cuda tests failed: {test_proc.returncode}"

    print("==> [7/7] Live CUDA marrow_cg_add_gemm d_b16==0 & d_bias16==0 probe (Open Q6)...")
    suffix = ".exe" if sys.platform == "win32" else ""
    probe_exe = build_binary(blood_bin, "cg_probe.main", CUDA_QA_WS / f"cg_probe{suffix}", cwd=CUDA_QA_WS)
    probe_run = run_cmd([str(probe_exe)], cwd=CUDA_QA_WS)
    assert probe_run.returncode == 0, f"cg_probe failed ({probe_run.returncode}): {probe_run.stdout} {probe_run.stderr}"
    print("    Live CUDA d_b16==0 & d_bias16==0 probe: PASS")

    print("==> [8/8] tools/run_cuda_checks.py prepare_workspace + blood test marrow_cuda...")
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    import run_cuda_checks

    run_cuda_checks.prepare_workspace()
    cuda_ws_proc = run_cmd([blood_bin, "test", "marrow_cuda"], cwd=run_cuda_checks.CUDA_WS, env=env)
    print(cuda_ws_proc.stdout.rstrip())
    if cuda_ws_proc.stderr:
        print(cuda_ws_proc.stderr.rstrip())
    assert cuda_ws_proc.returncode == 0, f"run_cuda_checks marrow_cuda failed: {cuda_ws_proc.returncode}"
    shutil.rmtree(run_cuda_checks.CUDA_WS, ignore_errors=True)
    print("    run_cuda_checks prepare_workspace + blood test marrow_cuda: PASS")


def main() -> int:
    if PROBE_DIR.exists():
        shutil.rmtree(PROBE_DIR)
    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    blood_bin = find_blood_bin()

    test_marrow_run_cli(blood_bin)
    test_marrow_export_and_aot(blood_bin)
    test_install_ps1_blood_cc()
    test_examples_stderr(blood_bin)
    test_perfetto_json_parse(blood_bin)
    test_cuda_regression_suite(blood_bin)

    shutil.rmtree(PROBE_DIR, ignore_errors=True)
    shutil.rmtree(CUDA_QA_WS, ignore_errors=True)
    print("\nALL QA REGRESSION PROBES PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
