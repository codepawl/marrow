"""Phase 3 end-to-end zero-CPython `.pt2` parity gate (`6` models + `marrow_convert` + `marrow_aot`)."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as functional

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

from marrow_aot import emit_static_blood_module
from marrow_convert import convert_checkpoint, tensor_to_raw_le_bytes
from marrow_export import export_module_to_pt2

WORK_DIR = REPO_ROOT / "build" / "phase3_models"
MARROW_RUN_EXE = REPO_ROOT / "build" / "marrow_run.exe"
RECEIPT_PATH = REPO_ROOT / "results" / "phase3-pt2-parity.json"
BLOOD_EXE = Path("D:/tools/blood-0.0.22/bin/blood.exe")


def write_npy_tensor(path: Path, tensor: torch.Tensor) -> None:
    cpu_tensor = tensor.detach().contiguous().cpu()
    if cpu_tensor.dtype == torch.float32:
        descr = "<f4"
    elif cpu_tensor.dtype == torch.int64:
        descr = "<i8"
    else:
        raise ValueError(f"Unsupported npy dtype: {cpu_tensor.dtype}")
    shape_tuple = tuple(int(dim) for dim in cpu_tensor.shape)
    header = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_tuple!r}, }}".encode("ascii")
    padding = (64 - ((10 + len(header) + 1) % 64)) % 64
    header = header + (b" " * padding) + b"\n"
    raw = tensor_to_raw_le_bytes(cpu_tensor)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + raw)


def read_npy_f32_flat(path: Path) -> tuple[list[int], list[float]]:
    data = path.read_bytes()
    header_len = struct.unpack_from("<H", data, 8)[0]
    header_text = data[10 : 10 + header_len].decode("ascii")
    start = header_text.index("(") + 1
    end = header_text.index(")", start)
    dims = [int(part.strip()) for part in header_text[start:end].split(",") if part.strip()]
    count = 1
    for dim in dims:
        count *= dim
    payload = data[10 + header_len :]
    values = list(struct.unpack_from(f"<{count}f", payload, 0))
    return dims, values


def compare_outputs(actual_values: list[float], expected_tensor: torch.Tensor, rtol: float = 1e-4, atol: float = 1e-4) -> tuple[bool, float]:
    expected_flat = expected_tensor.detach().contiguous().cpu().reshape(-1).tolist()
    if len(actual_values) != len(expected_flat):
        return False, float("inf")
    max_diff = 0.0
    ok = True
    for position, expected_value in enumerate(expected_flat):
        actual_value = actual_values[position]
        diff = abs(actual_value - expected_value)
        if diff > max_diff:
            max_diff = diff
        if diff > atol + rtol * abs(expected_value):
            ok = False
    return ok, max_diff


class TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(4, 6)
        self.fc2 = nn.Linear(6, 3)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.fc2(functional.relu(self.fc1(features)))


class MiniTransformerBlock(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16, heads: int = 4, hidden: int = 32) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.norm1 = nn.RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.RMSNorm(dim)
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)
        self.heads = heads
        self.head_dim = dim // heads

    def forward(self, tokens: torch.Tensor, cos_table: torch.Tensor, sin_table: torch.Tensor) -> torch.Tensor:
        embedded = self.emb(tokens)
        normed = self.norm1(embedded)
        batch_size, seq_len, dim = normed.shape
        qkv = self.qkv(normed).view(batch_size, seq_len, 3, self.heads, self.head_dim)
        query, key, value = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        q_rot = query * cos_table + torch.cat((-query[..., 2:], query[..., :2]), dim=-1) * sin_table
        k_rot = key * cos_table + torch.cat((-key[..., 2:], key[..., :2]), dim=-1) * sin_table
        attn = functional.scaled_dot_product_attention(q_rot, k_rot, value, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(batch_size, seq_len, dim)
        residual = embedded + self.proj(attn)
        normed2 = self.norm2(residual)
        ffn = self.down(functional.silu(self.gate(normed2)) * self.up(normed2))
        return residual + ffn


class MiniResNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(8)
        self.pool = nn.MaxPool2d(2)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(8, 4)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.pool(functional.relu(self.bn(self.conv(images))))
        pooled = self.gap(features).flatten(1)
        return self.head(pooled)


class NestedPyTreeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 3)

    def forward(self, primary: dict[str, torch.Tensor], extra: tuple[torch.Tensor]) -> dict[str, torch.Tensor]:
        combined = primary["x"] * primary["mask"] + extra[0]
        logits = self.proj(combined)
        loss = logits.pow(2).mean()
        return {"logits": logits, "loss": loss}


class LayerNormGeluMlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 12)
        self.norm = nn.LayerNorm(12)
        self.fc2 = nn.Linear(12, 4)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = functional.gelu(self.norm(self.fc1(features)))
        return functional.softmax(self.fc2(hidden), dim=-1)


class Conv1dAudioNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(2, 4, kernel_size=3, padding=1)
        self.gn = nn.GroupNorm(2, 4)
        self.head = nn.Linear(4, 3)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        hidden = functional.silu(self.gn(self.conv1(audio)))
        pooled = functional.adaptive_avg_pool1d(hidden, 1).squeeze(-1)
        return self.head(pooled)


def flatten_tensors(structure) -> list[torch.Tensor]:
    if isinstance(structure, torch.Tensor):
        return [structure]
    if isinstance(structure, (tuple, list)):
        collected: list[torch.Tensor] = []
        for item in structure:
            collected.extend(flatten_tensors(item))
        return collected
    if isinstance(structure, dict):
        collected = []
        for value in structure.values():
            collected.extend(flatten_tensors(value))
        return collected
    return []


def verify_marrow_convert() -> dict:
    model = TinyMLP().eval()
    pt_path = WORK_DIR / "tiny_mlp_state.pt"
    st_path = WORK_DIR / "tiny_mlp_state.safetensors"
    mckpt_path = WORK_DIR / "tiny_mlp_state.mckpt"
    torch.save(model.state_dict(), str(pt_path))
    st_count = convert_checkpoint(pt_path, st_path, "safetensors")
    mckpt_count = convert_checkpoint(pt_path, mckpt_path, "mckpt")
    with zipfile.ZipFile(mckpt_path, "r") as archive:
        entries = sorted(archive.namelist())
        meta = json.loads(archive.read("meta.json").decode("utf-8"))
    ok = st_count == 4 and mckpt_count == 4 and entries == ["meta.json", "optim.safetensors", "weights.safetensors"] and meta["format"] == "mckpt"
    print(f"[{'PASS' if ok else 'FAIL'}] marrow_convert: st={st_count} mckpt={mckpt_count} entries={entries}")
    return {"pass": ok, "safetensors_tensors": st_count, "mckpt_tensors": mckpt_count, "mckpt_entries": entries}


def verify_marrow_aot(tiny_mlp_pt2: Path, input_tensor: torch.Tensor, expected_tensor: torch.Tensor) -> dict:
    import shutil

    aot_ws = WORK_DIR / "aot_ws"
    aot_dir = aot_ws / "aot_tiny_mlp"
    if aot_ws.exists():
        shutil.rmtree(aot_ws)
    aot_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(REPO_ROOT / "pkg" / "marrow_core", aot_ws / "pkg" / "marrow_core")
    shutil.copytree(REPO_ROOT / "pkg" / "marrow_io", aot_ws / "pkg" / "marrow_io")
    shutil.copy2(REPO_ROOT / "package.lock", aot_ws / "package.lock")
    (aot_ws / "workspace.blood").write_text(
        'Workspace {\n'
        '    members: [\n'
        '        "pkg/marrow_core",\n'
        '        "pkg/marrow_io",\n'
        '        "aot_tiny_mlp",\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )

    generated_source = emit_static_blood_module(tiny_mlp_pt2, namespace_name="aot_tiny_mlp")
    (aot_dir / "aot_model.blood").write_text(generated_source, encoding="utf-8")

    state_path = WORK_DIR / "tiny_mlp_aot.safetensors"
    with zipfile.ZipFile(tiny_mlp_pt2, "r") as archive:
        model_entry = [name for name in archive.namelist() if "/models/" in name and name.endswith(".json")][0]
        prefix = model_entry.split("/")[0]
        weights_config_entry = [name for name in archive.namelist() if name.endswith("_weights_config.json")][0]
        weights_config = json.loads(archive.read(weights_config_entry).decode("utf-8"))["config"]
        header = {}
        chunks = []
        offset = 0
        for weight_name in sorted(weights_config):
            entry = weights_config[weight_name]
            blob = archive.read(f"{prefix}/data/weights/{entry['path_name']}")
            shape = [int(item["as_int"]) for item in entry["tensor_meta"]["sizes"]]
            header[weight_name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + len(blob)]}
            chunks.append(blob)
            offset += len(blob)
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        state_path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks))

    input_npy = aot_dir / "input.npy"
    output_npy = aot_dir / "output.npy"
    write_npy_tensor(input_npy, input_tensor)

    (aot_dir / "package.blood").write_text(
        '/// Auto-generated standalone AOT binary package.\n'
        'Package {\n'
        '    name: "aot_tiny_mlp"\n'
        '    version: "0.1.0"\n'
        '    entry: "aot_tiny_mlp.main"\n'
        '    caps: [.Fs, .Stdio, .Env]\n'
        '    deps: [\n'
        '        Dep { name: "marrow_core" }\n'
        '        Dep { name: "marrow_io" }\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    (aot_dir / "main.blood").write_text(
        '/// Standalone runner for marrow-aot generated TinyMLP.\n'
        'namespace aot_tiny_mlp\n\n'
        'pub fn main() -> u8 needs { std.sys.Fs, std.sys.Stdio, std.sys.Env } {\n'
        '    let args = std.os.args()\n'
        '    if args.len() < 3u64 { return 2u8 }\n'
        '    let ctx = marrow_core.Context.default(0u64)\n'
        '    let st_bytes = std.sys.Fs.read(args[0u64].clone()) catch { err => { std.sys.Stdio.eprintln("${std.text.show(err)}"); return 3u8 } }\n'
        '    let weights = marrow_io.read_safetensors(mut ctx, st_bytes.view_of(), true) catch { err => { std.sys.Stdio.eprintln("${std.text.show(err)}"); return 4u8 } }\n'
        '    let in_bytes = std.sys.Fs.read(args[1u64].clone()) catch { err => { std.sys.Stdio.eprintln("${std.text.show(err)}"); return 5u8 } }\n'
        '    let inp = marrow_io.read_npy_tensor(mut ctx, in_bytes.view_of(), false) catch { err => { std.sys.Stdio.eprintln("${std.text.show(err)}"); return 6u8 } }\n'
        '    let outs = provide { marrow_core.Backend.CpuSimd } {\n'
        '        forward(mut ctx, weights, [inp]) catch { err => { std.sys.Stdio.eprintln("${std.text.show(err)}"); return 7u8 } }\n'
        '    }\n'
        '    let out_npy = marrow_io.write_npy_tensor(ctx, outs[0u64]) catch { err => { std.sys.Stdio.eprintln("${std.text.show(err)}"); return 8u8 } }\n'
        '    std.sys.Fs.write_atomic(args[2u64].clone(), out_npy.view_of()) catch { err => { std.sys.Stdio.eprintln("${std.text.show(err)}"); return 9u8 } }\n'
        '    0u8\n'
        '}\n',
        encoding="utf-8",
    )
    aot_exe = aot_dir / "aot_tiny_mlp.exe"
    build_cmd = [str(BLOOD_EXE), "build", "aot_tiny_mlp.main", "--release", "--opt", "3", "--lto", "full", "-o", str(aot_exe)]
    build_run = subprocess.run(build_cmd, cwd=str(aot_ws), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if build_run.returncode != 0:
        print(f"[FAIL] marrow_aot build failed:\n{build_run.stdout}\n{build_run.stderr}")
        return {"pass": False, "error": "build_failed"}
    exec_run = subprocess.run([str(aot_exe), str(state_path), str(input_npy), str(output_npy)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if exec_run.returncode != 0:
        print(f"[FAIL] marrow_aot exec failed rc={exec_run.returncode}: {exec_run.stderr}")
        return {"pass": False, "error": "exec_failed"}
    dims, actual_vals = read_npy_f32_flat(output_npy)
    ok, max_diff = compare_outputs(actual_vals, expected_tensor, rtol=1e-5, atol=1e-5)
    print(f"[{'PASS' if ok else 'FAIL'}] marrow_aot TinyMLP (--release --opt 3 --lto full): shape={dims} max_diff={max_diff:.3e}")
    return {"pass": ok, "max_abs_diff": max_diff, "generated_bytes": len(generated_source)}


def main() -> int:
    torch.manual_seed(2026)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    if not MARROW_RUN_EXE.exists():
        print(f"Missing native runner: {MARROW_RUN_EXE}")
        return 2

    tiny_input = torch.tensor([[1.0, -0.5, 0.25, 2.0], [-1.0, 0.75, 1.5, -0.25]], dtype=torch.float32)
    tiny_model = TinyMLP().eval()
    models = [
        ("tiny_mlp", tiny_model, (tiny_input,)),
        (
            "mini_transformer",
            MiniTransformerBlock().eval(),
            (torch.randint(0, 32, (1, 4), dtype=torch.long), torch.ones(1, 4, 4, 4), torch.zeros(1, 4, 4, 4)),
        ),
        ("mini_resnet", MiniResNet().eval(), (torch.randn(1, 3, 8, 8),)),
        (
            "nested_pytree",
            NestedPyTreeModel().eval(),
            ({"x": torch.randn(2, 4), "mask": torch.ones(2, 4)}, (torch.randn(2, 4),)),
        ),
        ("layernorm_gelu_mlp", LayerNormGeluMlp().eval(), (torch.randn(2, 8),)),
        ("conv1d_audio_net", Conv1dAudioNet().eval(), (torch.randn(2, 2, 8),)),
    ]

    model_results = []
    passed_models = 0
    tiny_pt2_path = WORK_DIR / "tiny_mlp.pt2"
    tiny_expected = None

    for model_name, module, example_inputs in models:
        pt2_path = WORK_DIR / f"{model_name}.pt2"
        ops = export_module_to_pt2(module, example_inputs, pt2_path)
        with torch.no_grad():
            expected_raw = module(*example_inputs)
        if model_name == "tiny_mlp":
            tiny_expected = expected_raw
        expected_list = flatten_tensors(expected_raw)
        input_list = flatten_tensors(example_inputs)

        command = [str(MARROW_RUN_EXE), str(pt2_path)]
        for position, input_tensor in enumerate(input_list):
            in_file = WORK_DIR / f"{model_name}_in_{position}.npy"
            write_npy_tensor(in_file, input_tensor)
            command.extend(["--in", str(in_file)])
        out_files = []
        for position in range(len(expected_list)):
            out_file = WORK_DIR / f"{model_name}_out_{position}.npy"
            out_files.append(out_file)
            command.extend(["--out", str(out_file)])
        trace_file = WORK_DIR / f"{model_name}_trace.json"
        command.extend(["--trace", str(trace_file)])

        run_result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if run_result.returncode != 0:
            print(f"[FAIL] {model_name}: marrow_run rc={run_result.returncode} stderr={run_result.stderr.strip()}")
            model_results.append({"model": model_name, "pass": False, "ops": ops, "error": run_result.stderr.strip()})
            continue

        trace_json = json.loads(trace_file.read_text(encoding="utf-8"))
        trace_ok = "traceEvents" in trace_json and len(trace_json["traceEvents"]) >= 2
        all_ok = trace_ok
        max_diff_overall = 0.0
        for position, expected_tensor in enumerate(expected_list):
            dims, actual_values = read_npy_f32_flat(out_files[position])
            shape_ok = dims == [int(dim) for dim in expected_tensor.shape]
            values_ok, max_diff = compare_outputs(actual_values, expected_tensor)
            if max_diff > max_diff_overall:
                max_diff_overall = max_diff
            if not (shape_ok and values_ok):
                all_ok = False
        if all_ok:
            passed_models += 1
        print(f"[{'PASS' if all_ok else 'FAIL'}] {model_name}: ops={len(ops)} outputs={len(expected_list)} max_diff={max_diff_overall:.3e} trace_events={len(trace_json.get('traceEvents', []))}")
        model_results.append(
            {
                "model": model_name,
                "pass": all_ok,
                "op_count": len(ops),
                "ops": ops,
                "output_count": len(expected_list),
                "max_abs_diff": max_diff_overall,
                "trace_events": len(trace_json.get("traceEvents", [])),
            }
        )

    convert_receipt = verify_marrow_convert()
    aot_receipt = verify_marrow_aot(tiny_pt2_path, tiny_input, tiny_expected)

    all_pass = (passed_models == len(models)) and convert_receipt["pass"] and aot_receipt["pass"]
    receipt = {
        "torch_version": torch.__version__,
        "runner": "build/marrow_run.exe",
        "models_passed": passed_models,
        "models_total": len(models),
        "models": model_results,
        "marrow_convert": convert_receipt,
        "marrow_aot": aot_receipt,
        "all_pass": all_pass,
    }
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"PHASE 3 SUMMARY: models={passed_models}/{len(models)} convert={convert_receipt['pass']} aot={aot_receipt['pass']}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
