"""Phase 9 end-to-end parity gate: CPU .pt2 (7 models), marrow-aot v2 (5 models), and persistent GPU session."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import marrow_aot
import marrow_export

WORK_DIR = REPO_ROOT / "build" / "phase9_gate"
CUBIN_PATH = REPO_ROOT / "build" / "marrow_cuda_graph_ops.cubin"


def find_blood_bin() -> str:
    env_bin = os.environ.get("BLOOD_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    found = shutil.which("blood.exe") if sys.platform == "win32" else shutil.which("blood")
    if found:
        return found
    if sys.platform == "win32":
        return r"D:\tools\blood-0.0.22\bin\blood.exe"
    return str(Path.home() / ".local" / "bin" / "blood")


def blood_env() -> dict[str, str]:
    env = dict(os.environ)
    if sys.platform == "win32":
        env["PATH"] = r"D:\tools\blood-0.0.22\bin;D:\tools\llvm-21.1.8\bin;" + env.get("PATH", "")
        env["BLOOD_CC"] = r"D:\tools\llvm-21.1.8\bin\clang.exe"
    else:
        brew_bin = os.path.join(os.sep, "opt", "homebrew", "bin")
        local_bin = str(Path.home() / ".local" / "bin")
        env["PATH"] = os.pathsep.join([brew_bin, local_bin, env.get("PATH", "")])
    return env


def save_tensor_npy(tensor: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = tensor.detach().float().cpu().numpy() if tensor.dtype == torch.bfloat16 else tensor.detach().cpu().numpy()
    np.save(path, array)


def build_marrow_run(blood_bin: str) -> Path:
    suffix = ".exe" if sys.platform == "win32" else ""
    output_bin = WORK_DIR / f"marrow_run{suffix}"
    if output_bin.exists():
        return output_bin
    proc = subprocess.run(
        [blood_bin, "build", "marrow_run.main", "--release", "-o", str(output_bin)],
        cwd=str(REPO_ROOT),
        env=blood_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to build marrow_run:\n{proc.stdout}\n{proc.stderr}")
    return output_bin


def run_part_a_cpu_pt2(blood_bin: str) -> dict:
    marrow_run_bin = build_marrow_run(blood_bin)
    models = (
        ("vit", "f32", 1e-4),
        ("unet", "f32", 1e-4),
        ("convnext", "f32", 1e-4),
        ("audio_conv1d", "f32", 1e-4),
        ("moe_topk", "f32", 1e-4),
        ("padded_bert", "f32", 1e-4),
        ("bf16_mlp", "bf16", 2e-2),
    )
    results = {}
    for model_name, dtype_name, tolerance in models:
        model, example_inputs = marrow_export.build_builtin_model(model_name, seed=101)
        if dtype_name == "bf16":
            model = model.to(torch.bfloat16)
            example_inputs = tuple(item.to(torch.bfloat16) if item.is_floating_point() else item for item in example_inputs)
        pt2_path = WORK_DIR / "pt2" / f"{model_name}.pt2"
        ops = marrow_export.export_module_to_pt2(model, example_inputs, pt2_path)
        with torch.no_grad():
            expected = model(*example_inputs).detach().float().cpu().numpy().reshape(-1)
        command = [str(marrow_run_bin), str(pt2_path)]
        for index, input_tensor in enumerate(example_inputs):
            input_path = WORK_DIR / "inputs" / f"{model_name}_in{index}.npy"
            save_tensor_npy(input_tensor, input_path)
            command.extend(["--in", str(input_path)])
        out_path = WORK_DIR / "outputs" / f"{model_name}_cpu.npy"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        command.extend(["--out", str(out_path)])
        proc = subprocess.run(command, cwd=str(REPO_ROOT), env=blood_env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(f"Part A failed on {model_name}:\n{proc.stdout}\n{proc.stderr}")
        actual = np.load(out_path).astype(np.float32).reshape(-1)
        max_diff = float(np.max(np.abs(actual - expected)))
        passed = max_diff <= tolerance
        results[model_name] = {"dtype": dtype_name, "op_count": len(ops), "max_abs_diff": max_diff, "tolerance": tolerance, "passed": passed}
        print(f"[Part A] {model_name:14s} dtype={dtype_name:4s} ops={len(ops):2d} max_diff={max_diff:.3e} tol={tolerance:.0e} {'PASS' if passed else 'FAIL'}")
        if not passed:
            raise AssertionError(f"Part A parity failed for {model_name}: {max_diff} > {tolerance}")
    return results


def run_part_b_aot_v2(blood_bin: str) -> dict:
    aot_ws = WORK_DIR / "aot_ws"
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
        '/// Generated AOT v2 end-to-end verification harness.\n'
        'Package {\n'
        '    name: "aot_gate"\n'
        '    version: "0.1.0"\n'
        '    entry: "aot_gate.main"\n'
        '    caps: [.Fs, .Stdio, .Env]\n'
        '    deps: [\n'
        '        Dep { name: "marrow_core" }\n'
        '        Dep { name: "marrow_io" }\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )

    aot_models = ("resnet18", "convnext", "unet", "vit", "transformer")
    analysis_map = {}
    expected_map = {}
    for model_name in aot_models:
        model, example_inputs = marrow_export.build_builtin_model(model_name, seed=202)
        pt2_path = WORK_DIR / "aot_pt2" / f"{model_name}.pt2"
        marrow_export.export_module_to_pt2(model, example_inputs, pt2_path)
        with torch.no_grad():
            expected_map[model_name] = model(*example_inputs).detach().float().cpu().numpy().reshape(-1)
        input_path = WORK_DIR / "aot_inputs" / f"{model_name}_in0.npy"
        save_tensor_npy(example_inputs[0], input_path)
        blood_out = app_dir / f"{model_name}_aot.blood"
        weights_out = WORK_DIR / "aot_weights" / f"{model_name}.safetensors"
        info = marrow_aot.analyze_pt2_aot(pt2_path)
        source = marrow_aot.emit_static_blood_module(pt2_path, namespace_name=f"aot_{model_name}", fold_conv_bn=True)
        blood_out.write_text(source, encoding="utf-8")
        with zipfile.ZipFile(pt2_path, "r") as archive:
            model_entry = [name for name in archive.namelist() if "/models/" in name and name.endswith(".json")][0]
            model_json = json.loads(archive.read(model_entry).decode("utf-8"))
        folds = marrow_aot.find_conv_bn_folds(model_json)
        marrow_aot.write_folded_safetensors(pt2_path, weights_out, folds)
        analysis_map[model_name] = info

    main_lines = [
        "/// Runs all 5 AOT v2 generated Blood modules.",
        "namespace aot_gate",
        "",
        "fn run_one(weights_path: str, input_path: str, out_path: str, kind: i32) -> u8 needs { std.sys.Fs, std.sys.Stdio } {",
        "    let w_bytes = std.sys.Fs.read(weights_path) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 1u8 } }",
        "    let in_bytes = std.sys.Fs.read(input_path) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 2u8 } }",
        "    let ctx = marrow_core.Context.default(0u64)",
        "    let weights = marrow_io.read_safetensors(mut ctx, w_bytes.view_of(), true) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 3u8 } }",
        "    let inp = marrow_io.read_npy_tensor(mut ctx, in_bytes.view_of(), true) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 4u8 } }",
        "    let outs = provide { marrow_core.Backend.CpuSimd } {",
        "        if kind == 0i32 {",
        "            aot_resnet18.forward(mut ctx, weights, [inp]) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 5u8 } }",
        "        } else if kind == 1i32 {",
        "            aot_convnext.forward(mut ctx, weights, [inp]) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 5u8 } }",
        "        } else if kind == 2i32 {",
        "            aot_unet.forward(mut ctx, weights, [inp]) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 5u8 } }",
        "        } else if kind == 3i32 {",
        "            aot_vit.forward(mut ctx, weights, [inp]) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 5u8 } }",
        "        } else {",
        "            aot_transformer.forward(mut ctx, weights, [inp]) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 5u8 } }",
        "        }",
        "    }",
        "    let npy_out = marrow_io.write_npy_tensor(ctx, outs[0u64]) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 6u8 } }",
        "    std.sys.Fs.write_atomic(out_path, npy_out.view_of()) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 7u8 } }",
        "    0u8",
        "}",
        "",
        "pub fn main() -> u8 needs { std.sys.Fs, std.sys.Stdio, std.sys.Env } {",
        "    let args = std.os.args()",
        "    if args.len() < 3u64 { return 2u8 }",
        "    let base = args[0u64].clone()",
        "    let in_base = args[1u64].clone()",
        "    let out_base = args[2u64].clone()",
        '    if run_one("${base}/resnet18.safetensors", "${in_base}/resnet18_in0.npy", "${out_base}/resnet18_aot.npy", 0i32) != 0u8 { return 10u8 }',
        '    if run_one("${base}/convnext.safetensors", "${in_base}/convnext_in0.npy", "${out_base}/convnext_aot.npy", 1i32) != 0u8 { return 11u8 }',
        '    if run_one("${base}/unet.safetensors", "${in_base}/unet_in0.npy", "${out_base}/unet_aot.npy", 2i32) != 0u8 { return 12u8 }',
        '    if run_one("${base}/vit.safetensors", "${in_base}/vit_in0.npy", "${out_base}/vit_aot.npy", 3i32) != 0u8 { return 13u8 }',
        '    if run_one("${base}/transformer.safetensors", "${in_base}/transformer_in0.npy", "${out_base}/transformer_aot.npy", 4i32) != 0u8 { return 14u8 }',
        "    0u8",
        "}",
        "",
    ]
    (app_dir / "main.blood").write_text("\n".join(main_lines), encoding="utf-8")
    (aot_ws / "workspace.blood").write_text(
        'Workspace {\n'
        '    members: [\n'
        '        "pkg/marrow_core",\n'
        '        "pkg/marrow_io",\n'
        '        "app",\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    suffix = ".exe" if sys.platform == "win32" else ""
    aot_bin = aot_ws / f"aot_gate{suffix}"
    build_proc = subprocess.run(
        [blood_bin, "build", "aot_gate.main", "--release", "-o", str(aot_bin)],
        cwd=str(aot_ws),
        env=blood_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if build_proc.returncode != 0:
        raise RuntimeError(f"Failed building AOT gate:\n{build_proc.stdout}\n{build_proc.stderr}")

    out_dir = WORK_DIR / "aot_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    run_proc = subprocess.run(
        [str(aot_bin), str(WORK_DIR / "aot_weights"), str(WORK_DIR / "aot_inputs"), str(out_dir)],
        cwd=str(aot_ws),
        env=blood_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if run_proc.returncode != 0:
        raise RuntimeError(f"Failed running AOT gate rc={run_proc.returncode}:\n{run_proc.stdout}\n{run_proc.stderr}")

    results = {}
    for model_name in aot_models:
        actual = np.load(out_dir / f"{model_name}_aot.npy").astype(np.float32).reshape(-1)
        expected = expected_map[model_name]
        max_diff = float(np.max(np.abs(actual - expected)))
        passed = max_diff <= 1e-4
        info = analysis_map[model_name]
        results[model_name] = {
            "max_abs_diff": max_diff,
            "bn_folded": info["bn_nodes_folded"],
            "arena_savings_pct": info["arena_savings_pct"],
            "passed": passed,
        }
        print(f"[Part B] {model_name:14s} bn_folded={info['bn_nodes_folded']} arena_saved={info['arena_savings_pct']:5.1f}% max_diff={max_diff:.3e} {'PASS' if passed else 'FAIL'}")
        if not passed:
            raise AssertionError(f"Part B parity failed for {model_name}: {max_diff}")
    return results


def build_gpu_session_bin(blood_bin: str, backend_name: str) -> Path:
    ws_dir = WORK_DIR / f"{backend_name}_ws"
    if ws_dir.exists():
        shutil.rmtree(ws_dir)
    (ws_dir / "pkg").mkdir(parents=True, exist_ok=True)
    for pkg_name in ("marrow_core", "marrow_io"):
        shutil.copytree(REPO_ROOT / "pkg" / pkg_name, ws_dir / "pkg" / pkg_name)
    if backend_name == "cuda":
        shutil.copytree(REPO_ROOT / "pkg" / "marrow_cuda", ws_dir / "pkg" / "marrow_cuda", ignore=shutil.ignore_patterns("kernels", "workspace.blood"))
    else:
        shutil.copytree(REPO_ROOT / "pkg" / "marrow_metal", ws_dir / "pkg" / "marrow_metal", ignore=shutil.ignore_patterns("workspace.blood", "*.metal", "nax_bench.m"))
    if (REPO_ROOT / "package.lock").exists():
        shutil.copy2(REPO_ROOT / "package.lock", ws_dir / "package.lock")

    app_dir = ws_dir / "app"
    app_dir.mkdir(parents=True, exist_ok=True)
    dep_pkg = "marrow_cuda" if backend_name == "cuda" else "marrow_metal"
    (app_dir / "package.blood").write_text(
        f'/// Persistent {backend_name} session verification harness.\n'
        'Package {\n'
        '    name: "gpu_sess_gate"\n'
        '    version: "0.1.0"\n'
        '    entry: "gpu_sess_gate.main"\n'
        '    caps: [.Fs, .Stdio, .Env]\n'
        '    deps: [\n'
        '        Dep { name: "marrow_core" }\n'
        '        Dep { name: "marrow_io" }\n'
        f'        Dep {{ name: "{dep_pkg}", allow_ffi: true }}\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    if backend_name == "cuda":
        code = (
            "/// Compiles CudaGraphSession once and runs twice with two distinct input sets.\n"
            "namespace gpu_sess_gate\n\n"
            "pub fn main() -> u8 needs { std.sys.Fs, std.sys.Stdio, std.sys.Env } {\n"
            "    let args = std.os.args()\n"
            "    if args.len() < 7u64 { return 2u8 }\n"
            "    let pt2_path = args[0u64].clone()\n"
            "    let cubin_path = args[1u64].clone()\n"
            "    let num_inputs = args[2u64].clone()\n"
            "    let in_a_dir = args[3u64].clone()\n"
            "    let in_b_dir = args[4u64].clone()\n"
            "    let out_a = args[5u64].clone()\n"
            "    let out_b = args[6u64].clone()\n"
            "    let has_in1 = num_inputs == \"2\" || num_inputs == \"3\"\n"
            "    let has_in2 = num_inputs == \"3\"\n"
            "    let pt2_bytes = std.sys.Fs.read(pt2_path) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 3u8 } }\n"
            "    let ctx = marrow_core.Context.default(0u64)\n"
            "    let prog = marrow_io.Pt2Program.load(mut ctx, pt2_bytes.view_of(), true) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 4u8 } }\n"
            "    let raw_a0 = std.sys.Fs.read(\"${in_a_dir}/in0.npy\") catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 5u8 } }\n"
            "    let raw_b0 = std.sys.Fs.read(\"${in_b_dir}/in0.npy\") catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 5u8 } }\n"
            "    let t_a0 = marrow_io.read_npy_tensor(mut ctx, raw_a0.view_of(), true) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 6u8 } }\n"
            "    let t_b0 = marrow_io.read_npy_tensor(mut ctx, raw_b0.view_of(), true) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 6u8 } }\n"
            "    let inputs_a = Vec.new<marrow_core.Tensor>()\n"
            "    let inputs_b = Vec.new<marrow_core.Tensor>()\n"
            "    inputs_a.push(t_a0)\n"
            "    inputs_b.push(t_b0)\n"
            "    if has_in1 {\n"
            "        let raw_a1 = std.sys.Fs.read(\"${in_a_dir}/in1.npy\") catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 5u8 } }\n"
            "        let raw_b1 = std.sys.Fs.read(\"${in_b_dir}/in1.npy\") catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 5u8 } }\n"
            "        inputs_a.push(marrow_io.read_npy_tensor(mut ctx, raw_a1.view_of(), true) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 6u8 } })\n"
            "        inputs_b.push(marrow_io.read_npy_tensor(mut ctx, raw_b1.view_of(), true) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 6u8 } })\n"
            "    }\n"
            "    if has_in2 {\n"
            "        let raw_a2 = std.sys.Fs.read(\"${in_a_dir}/in2.npy\") catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 5u8 } }\n"
            "        let raw_b2 = std.sys.Fs.read(\"${in_b_dir}/in2.npy\") catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 5u8 } }\n"
            "        inputs_a.push(marrow_io.read_npy_tensor(mut ctx, raw_a2.view_of(), true) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 6u8 } })\n"
            "        inputs_b.push(marrow_io.read_npy_tensor(mut ctx, raw_b2.view_of(), true) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 6u8 } })\n"
            "    }\n"
            "    let used_graph: i32 = 0i32\n"
            "    let ms_a: f64 = 0.0f64\n"
            "    let ms_b: f64 = 0.0f64\n"
            "    let out_vec_a = Vec.new<f32>()\n"
            "    let out_vec_b = Vec.new<f32>()\n"
            "    provide { marrow_core.Backend.CpuSimd, marrow_cuda.CudaGraphSys } {\n"
            "        let session = marrow_cuda.CudaGraphSession.compile(prog, mut ctx, inputs_a.view_of(), cubin_path, 0i32) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 7u8 } }\n"
            "        used_graph = if session.used_cuda_graph { 1i32 } else { 0i32 }\n"
            "        let (va, ta) = session.run(mut ctx, inputs_a.view_of()) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 8u8 } }\n"
            "        let (vb, tb) = session.run(mut ctx, inputs_b.view_of()) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 9u8 } }\n"
            "        out_vec_a = va\n"
            "        out_vec_b = vb\n"
            "        ms_a = ta\n"
            "        ms_b = tb\n"
            "        session.destroy()\n"
            "    }\n"
            "    let tensor_a = ctx.from_f32_slice(out_vec_a.view_of(), [out_vec_a.len()], false) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 10u8 } }\n"
            "    let tensor_b = ctx.from_f32_slice(out_vec_b.view_of(), [out_vec_b.len()], false) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 10u8 } }\n"
            "    std.sys.Fs.write_atomic(out_a, (marrow_io.write_npy_tensor(ctx, tensor_a) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 11u8 } }).view_of()) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 12u8 } }\n"
            "    std.sys.Fs.write_atomic(out_b, (marrow_io.write_npy_tensor(ctx, tensor_b) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 11u8 } }).view_of()) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 12u8 } }\n"
            "    let str_a = \"\"\n"
            "    let str_b = \"\"\n"
            "    std.text.push_f64(mut str_a, ms_a, 4u8)\n"
            "    std.text.push_f64(mut str_b, ms_b, 4u8)\n"
            "    std.sys.Stdio.write_out(\"{\\\"used_cuda_graph\\\":${used_graph},\\\"ms_a\\\":${str_a},\\\"ms_b\\\":${str_b}}\\n\") catch { err => { std.sys.Stdio.eprintln(std.text.show(err)) } }\n"
            "    0u8\n"
            "}\n"
        )
    else:
        code = (
            "/// Compiles MetalGraphSession once and runs twice with two distinct input sets.\n"
            "namespace gpu_sess_gate\n\n"
            "pub fn main() -> u8 needs { std.sys.Fs, std.sys.Stdio, std.sys.Env } {\n"
            "    let args = std.os.args()\n"
            "    if args.len() < 7u64 { return 2u8 }\n"
            "    let pt2_path = args[0u64].clone()\n"
            "    let _unused_cubin = args[1u64].clone()\n"
            "    let num_inputs = args[2u64].clone()\n"
            "    let in_a_dir = args[3u64].clone()\n"
            "    let in_b_dir = args[4u64].clone()\n"
            "    let out_a = args[5u64].clone()\n"
            "    let out_b = args[6u64].clone()\n"
            "    let has_in1 = num_inputs == \"2\" || num_inputs == \"3\"\n"
            "    let has_in2 = num_inputs == \"3\"\n"
            "    let pt2_bytes = std.sys.Fs.read(pt2_path) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 3u8 } }\n"
            "    let ctx = marrow_core.Context.default(0u64)\n"
            "    let prog = marrow_io.Pt2Program.load(mut ctx, pt2_bytes.view_of(), true) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 4u8 } }\n"
            "    let raw_a0 = std.sys.Fs.read(\"${in_a_dir}/in0.npy\") catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 5u8 } }\n"
            "    let raw_b0 = std.sys.Fs.read(\"${in_b_dir}/in0.npy\") catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 5u8 } }\n"
            "    let t_a0 = marrow_io.read_npy_tensor(mut ctx, raw_a0.view_of(), true) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 6u8 } }\n"
            "    let t_b0 = marrow_io.read_npy_tensor(mut ctx, raw_b0.view_of(), true) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 6u8 } }\n"
            "    let inputs_a = Vec.new<marrow_core.Tensor>()\n"
            "    let inputs_b = Vec.new<marrow_core.Tensor>()\n"
            "    inputs_a.push(t_a0)\n"
            "    inputs_b.push(t_b0)\n"
            "    if has_in1 {\n"
            "        let raw_a1 = std.sys.Fs.read(\"${in_a_dir}/in1.npy\") catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 5u8 } }\n"
            "        let raw_b1 = std.sys.Fs.read(\"${in_b_dir}/in1.npy\") catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 5u8 } }\n"
            "        inputs_a.push(marrow_io.read_npy_tensor(mut ctx, raw_a1.view_of(), true) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 6u8 } })\n"
            "        inputs_b.push(marrow_io.read_npy_tensor(mut ctx, raw_b1.view_of(), true) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 6u8 } })\n"
            "    }\n"
            "    if has_in2 {\n"
            "        let raw_a2 = std.sys.Fs.read(\"${in_a_dir}/in2.npy\") catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 5u8 } }\n"
            "        let raw_b2 = std.sys.Fs.read(\"${in_b_dir}/in2.npy\") catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 5u8 } }\n"
            "        inputs_a.push(marrow_io.read_npy_tensor(mut ctx, raw_a2.view_of(), true) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 6u8 } })\n"
            "        inputs_b.push(marrow_io.read_npy_tensor(mut ctx, raw_b2.view_of(), true) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 6u8 } })\n"
            "    }\n"
            "    let ms_a: f64 = 0.0f64\n"
            "    let ms_b: f64 = 0.0f64\n"
            "    let out_vec_a = Vec.new<f32>()\n"
            "    let out_vec_b = Vec.new<f32>()\n"
            "    provide { marrow_core.Backend.CpuSimd, marrow_metal.MetalGraphSys } {\n"
            "        let session = marrow_metal.MetalGraphSession.compile(prog, mut ctx, inputs_a.view_of(), 0i32) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 7u8 } }\n"
            "        let (va, ta) = session.run(mut ctx, inputs_a.view_of()) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 8u8 } }\n"
            "        let (vb, tb) = session.run(mut ctx, inputs_b.view_of()) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 9u8 } }\n"
            "        out_vec_a = va\n"
            "        out_vec_b = vb\n"
            "        ms_a = ta\n"
            "        ms_b = tb\n"
            "        session.destroy()\n"
            "    }\n"
            "    let tensor_a = ctx.from_f32_slice(out_vec_a.view_of(), [out_vec_a.len()], false) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 10u8 } }\n"
            "    let tensor_b = ctx.from_f32_slice(out_vec_b.view_of(), [out_vec_b.len()], false) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 10u8 } }\n"
            "    std.sys.Fs.write_atomic(out_a, (marrow_io.write_npy_tensor(ctx, tensor_a) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 11u8 } }).view_of()) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 12u8 } }\n"
            "    std.sys.Fs.write_atomic(out_b, (marrow_io.write_npy_tensor(ctx, tensor_b) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 11u8 } }).view_of()) catch { err => { std.sys.Stdio.eprintln(std.text.show(err)); return 12u8 } }\n"
            "    let str_a = \"\"\n"
            "    let str_b = \"\"\n"
            "    std.text.push_f64(mut str_a, ms_a, 4u8)\n"
            "    std.text.push_f64(mut str_b, ms_b, 4u8)\n"
            "    std.sys.Stdio.write_out(\"{\\\"ms_a\\\":${str_a},\\\"ms_b\\\":${str_b}}\\n\") catch { err => { std.sys.Stdio.eprintln(std.text.show(err)) } }\n"
            "    0u8\n"
            "}\n"
        )
    (app_dir / "main.blood").write_text(code, encoding="utf-8")
    (ws_dir / "workspace.blood").write_text(
        'Workspace {\n'
        '    members: [\n'
        '        "pkg/marrow_core",\n'
        '        "pkg/marrow_io",\n'
        f'        "pkg/{dep_pkg}",\n'
        '        "app",\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    suffix = ".exe" if sys.platform == "win32" else ""
    out_bin = ws_dir / f"gpu_sess_gate{suffix}"
    build_proc = subprocess.run(
        [blood_bin, "build", "gpu_sess_gate.main", "--release", "-o", str(out_bin)],
        cwd=str(ws_dir),
        env=blood_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if build_proc.returncode != 0:
        raise RuntimeError(f"Failed building {backend_name} session gate:\n{build_proc.stdout}\n{build_proc.stderr}")
    return out_bin


def build_extra_part_c_model(model_name: str):
    torch.manual_seed(303)
    if model_name == "gqa_sdpa":
        class GqaSdpa(torch.nn.Module):
            def forward(self, query, key, value):
                key_rep = key.repeat_interleave(3, dim=1)
                val_rep = value.repeat_interleave(3, dim=1)
                return torch.nn.functional.scaled_dot_product_attention(query, key_rep, val_rep, is_causal=True)

        class GqaSdpaDirect(torch.nn.Module):
            def forward(self, query, key, value):
                return torch.nn.functional.scaled_dot_product_attention(
                    query, key, value, is_causal=True, enable_gqa=True
                )

        inputs = (
            torch.randn(1, 9, 128, 64),
            torch.randn(1, 3, 128, 64),
            torch.randn(1, 3, 128, 64),
        )
        # Try enable_gqa=True (emits single scaled_dot_product_attention node with kv_heads=3).
        try:
            direct = GqaSdpaDirect().eval()
            with torch.no_grad():
                direct(*inputs)
            return direct, inputs
        except Exception:
            return GqaSdpa().eval(), inputs
    if model_name == "resnet_s1_fold":
        class ResNetS1Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = torch.nn.Conv2d(16, 16, 3, stride=1, padding=1, bias=False)
                self.bn1 = torch.nn.BatchNorm2d(16)
                self.conv2 = torch.nn.Conv2d(16, 16, 3, stride=1, padding=1, bias=False)
                self.bn2 = torch.nn.BatchNorm2d(16)
                self.conv3 = torch.nn.Conv2d(16, 16, 3, stride=1, padding=1, bias=False)
                self.bn3 = torch.nn.BatchNorm2d(16)
                self.conv4 = torch.nn.Conv2d(16, 16, 3, stride=1, padding=1, bias=False)
                self.bn4 = torch.nn.BatchNorm2d(16)

            def forward(self, image):
                hidden = torch.relu(self.bn1(self.conv1(image)))
                hidden = self.bn2(self.conv2(hidden))
                image = torch.relu(image + hidden)
                hidden = torch.relu(self.bn3(self.conv3(image)))
                hidden = self.bn4(self.conv4(hidden))
                return torch.relu(image + hidden)

        return ResNetS1Block().eval(), (torch.randn(1, 16, 16, 16),)
    return marrow_export.build_builtin_model(model_name, seed=303)


def run_part_c_gpu_session(blood_bin: str) -> dict:
    backend_name = "cuda" if sys.platform == "win32" else "metal"
    sess_bin = build_gpu_session_bin(blood_bin, backend_name)
    results = {}
    for model_name in ("convnext", "unet", "padded_bert", "gqa_sdpa", "resnet_s1_fold"):
        model, inputs_a = build_extra_part_c_model(model_name)
        pt2_path = WORK_DIR / "gpu_pt2" / f"{model_name}.pt2"
        marrow_export.export_module_to_pt2(model, inputs_a, pt2_path)
        torch.manual_seed(909)
        if model_name == "padded_bert":
            mask_b = torch.zeros(2, 1, 1, 8, dtype=torch.float32)
            mask_b[:, :, :, 4:] = -1e4
            inputs_b = (torch.randn(2, 8, 32), mask_b)
        else:
            inputs_b = tuple(torch.randn_like(item) for item in inputs_a)

        with torch.no_grad():
            expected_a = model(*inputs_a).detach().float().cpu().numpy().reshape(-1)
            expected_b = model(*inputs_b).detach().float().cpu().numpy().reshape(-1)

        dir_a = WORK_DIR / "gpu_inputs" / model_name / "a"
        dir_b = WORK_DIR / "gpu_inputs" / model_name / "b"
        for index, tensor in enumerate(inputs_a):
            save_tensor_npy(tensor, dir_a / f"in{index}.npy")
        for index, tensor in enumerate(inputs_b):
            save_tensor_npy(tensor, dir_b / f"in{index}.npy")
        out_a = WORK_DIR / "gpu_outputs" / f"{model_name}_a.npy"
        out_b = WORK_DIR / "gpu_outputs" / f"{model_name}_b.npy"
        out_a.parent.mkdir(parents=True, exist_ok=True)
        run_proc = subprocess.run(
            [str(sess_bin), str(pt2_path), str(CUBIN_PATH), str(len(inputs_a)), str(dir_a), str(dir_b), str(out_a), str(out_b)],
            cwd=str(REPO_ROOT),
            env=blood_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if run_proc.returncode != 0:
            raise RuntimeError(f"Part C ({backend_name}) failed on {model_name}:\n{run_proc.stdout}\n{run_proc.stderr}")
        meta = json.loads(run_proc.stdout.strip().splitlines()[-1])
        actual_a = np.load(out_a).astype(np.float32).reshape(-1)
        actual_b = np.load(out_b).astype(np.float32).reshape(-1)
        diff_a = float(np.max(np.abs(actual_a - expected_a)))
        diff_b = float(np.max(np.abs(actual_b - expected_b)))
        inputs_differ = float(np.max(np.abs(actual_a - actual_b))) > 1e-3
        used_graph = bool(meta.get("used_cuda_graph", True)) if backend_name == "cuda" else True
        passed = diff_a <= 1e-4 and diff_b <= 1e-4 and inputs_differ and used_graph
        results[model_name] = {
            "backend": backend_name,
            "max_abs_diff_a": diff_a,
            "max_abs_diff_b": diff_b,
            "inputs_differ": inputs_differ,
            "used_cuda_graph": meta.get("used_cuda_graph"),
            "ms_a": meta["ms_a"],
            "ms_b": meta["ms_b"],
            "passed": passed,
        }
        print(
            f"[Part C:{backend_name}] {model_name:12s} diff_a={diff_a:.3e} diff_b={diff_b:.3e} "
            f"ms=({meta['ms_a']:.3f},{meta['ms_b']:.3f}) graph={meta.get('used_cuda_graph')} {'PASS' if passed else 'FAIL'}"
        )
        if not passed:
            raise AssertionError(f"Part C failed for {model_name}: {results[model_name]}")
    return results


def main() -> int:
    blood_bin = find_blood_bin()
    part_a = run_part_a_cpu_pt2(blood_bin)
    part_b = run_part_b_aot_v2(blood_bin)
    part_c = run_part_c_gpu_session(blood_bin)
    receipt = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "part_a_cpu_pt2": part_a,
        "part_b_aot_v2": part_b,
        "part_c_gpu_session": part_c,
    }
    receipt_name = "phase9-pt2-aot-gpu-pc.json" if sys.platform == "win32" else "phase9-pt2-aot-gpu-macos.json"
    receipt_path = REPO_ROOT / "results" / receipt_name
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"PHASE 9 GATE PASS -> {receipt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
