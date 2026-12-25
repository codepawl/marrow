"""Static AOT Blood code generator v2 (`marrow-aot`) with Conv+BN folding and static arena planning."""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def sanitize_ident(raw_name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", raw_name)
    if cleaned and cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    return f"v_{cleaned}"


def extract_arg_value(argument: dict):
    if "as_none" in argument:
        return ("none", None)
    if "as_tensor" in argument:
        return ("tensor", argument["as_tensor"]["name"])
    if "as_optional_tensor" in argument:
        opt = argument["as_optional_tensor"]
        if isinstance(opt, dict) and "as_tensor" in opt:
            return ("tensor", opt["as_tensor"]["name"])
        return ("none", None)
    if "as_tensors" in argument:
        return ("tensors", [entry["name"] for entry in argument["as_tensors"]])
    if "as_optional_tensors" in argument:
        names = []
        for entry in argument["as_optional_tensors"]:
            if isinstance(entry, dict) and "as_tensor" in entry:
                names.append(entry["as_tensor"]["name"])
            else:
                names.append(None)
        return ("opt_tensors", names)
    if "as_ints" in argument:
        return ("ints", [int(value) for value in argument["as_ints"]])
    if "as_sym_ints" in argument:
        values = []
        for entry in argument["as_sym_ints"]:
            if isinstance(entry, dict) and "as_int" in entry:
                values.append(int(entry["as_int"]))
            elif isinstance(entry, int):
                values.append(entry)
        return ("ints", values)
    if "as_int" in argument:
        return ("int", int(argument["as_int"]))
    if "as_sym_int" in argument and isinstance(argument["as_sym_int"], dict) and "as_int" in argument["as_sym_int"]:
        return ("int", int(argument["as_sym_int"]["as_int"]))
    if "as_floats" in argument:
        return ("floats", [float(value) for value in argument["as_floats"]])
    if "as_float" in argument:
        return ("float", float(argument["as_float"]))
    if "as_bool" in argument:
        return ("bool", bool(argument["as_bool"]))
    if "as_string" in argument:
        return ("str", str(argument["as_string"]))
    if "as_scalar_type" in argument:
        return ("int", int(argument["as_scalar_type"]))
    return ("other", None)


def extract_output_names(node: dict) -> list[str | None]:
    names: list[str | None] = []
    for item in node.get("outputs", []):
        if "as_tensor" in item:
            names.append(item["as_tensor"]["name"])
        elif "as_tensors" in item:
            for entry in item["as_tensors"]:
                names.append(entry["name"])
        elif "as_optional_tensor" in item and isinstance(item["as_optional_tensor"], dict) and "as_tensor" in item["as_optional_tensor"]:
            names.append(item["as_optional_tensor"]["as_tensor"]["name"])
        else:
            names.append(None)
    return names


def strip_aten_prefix(target: str) -> str:
    for prefix in ("torch.ops.aten.", "aten."):
        if target.startswith(prefix):
            return target[len(prefix):]
    return target


def align_up_256(size: int) -> int:
    return (size + 255) & ~255


def _pair_i64(values: list[int], default_first: int) -> tuple[int, int]:
    first = values[0] if len(values) > 0 else default_first
    second = values[1] if len(values) > 1 else first
    return (first, second)


def _format_u64_list(values: list[int]) -> str:
    return "[" + ", ".join(f"{value}u64" for value in values) + "]"


def _format_i64_list(values: list[int]) -> str:
    return "[" + ", ".join(f"{value}i64" for value in values) + "]"


def _opt_float(arg_map: dict, key: str, default: float) -> float:
    entry = arg_map.get(key, ("none", None))
    if entry[0] in ("float", "int") and entry[1] is not None:
        return float(entry[1])
    return default


def _load_pt2_json(pt2_path: Path) -> dict:
    with zipfile.ZipFile(pt2_path, "r") as archive:
        entries = [name for name in archive.namelist() if "/models/" in name and name.endswith(".json")]
        if not entries:
            raise ValueError(f"Missing model JSON inside .pt2 archive: {pt2_path}")
        return json.loads(archive.read(entries[0]).decode("utf-8"))


@dataclass
class ArenaPlan:
    naive_bytes: int
    arena_bytes: int
    savings_pct: float
    intermediate_count: int
    has_symbolic_dims: bool = False


def compute_static_arena_plan(model_json: dict) -> ArenaPlan:
    """Greedy first-fit 256B-aligned interval coloring over `.pt2` intermediate tensors."""
    graph_module = model_json["graph_module"]
    signature = graph_module["signature"]
    tensor_values = graph_module["graph"].get("tensor_values", {})
    nodes = graph_module["graph"]["nodes"]

    static_names: set[str] = set()
    for spec in signature["input_specs"]:
        if "parameter" in spec:
            static_names.add(spec["parameter"]["arg"]["name"])
        elif "buffer" in spec:
            static_names.add(spec["buffer"]["arg"]["name"])
        elif "tensor_constant" in spec:
            static_names.add(spec["tensor_constant"]["arg"]["name"])
        elif "user_input" in spec and "as_tensor" in spec["user_input"]["arg"]:
            static_names.add(spec["user_input"]["arg"]["as_tensor"]["name"])

    output_names: set[str] = set()
    for spec in signature["output_specs"]:
        if "user_output" in spec and "as_tensor" in spec["user_output"]["arg"]:
            output_names.add(spec["user_output"]["arg"]["as_tensor"]["name"])

    defs: dict[str, int] = {}
    last_use: dict[str, int] = {}
    sizes: dict[str, int] = {}
    has_symbolic_dims = False

    def tensor_bytes(name: str) -> int:
        nonlocal has_symbolic_dims
        meta = tensor_values.get(name, {})
        raw_sizes = meta.get("sizes", [])
        if not raw_sizes:
            return 0
        dims: list[int] = []
        for item in raw_sizes:
            if isinstance(item, dict) and "as_int" in item:
                dims.append(int(item["as_int"]))
            elif isinstance(item, dict) and "as_sym_int" in item and isinstance(item["as_sym_int"], dict) and "as_int" in item["as_sym_int"]:
                dims.append(int(item["as_sym_int"]["as_int"]))
            else:
                has_symbolic_dims = True
                dims.append(1)
        numel = 1
        for dim in dims:
            numel *= max(1, dim)
        dtype = int(meta.get("dtype", 7))
        elem_size = 8 if dtype in (5, 8, 10, 35) else (2 if dtype in (3, 6, 13, 28) else (1 if dtype in (1, 2, 12) else 4))
        return align_up_256(numel * elem_size)

    for step_index, node in enumerate(nodes):
        for item in node.get("inputs", []):
            kind, value = extract_arg_value(item["arg"])
            if kind == "tensor" and value in defs:
                last_use[value] = step_index
            elif kind == "tensors":
                for tensor_name in value:
                    if tensor_name in defs:
                        last_use[tensor_name] = step_index
            elif kind == "opt_tensors":
                for tensor_name in value:
                    if tensor_name is not None and tensor_name in defs:
                        last_use[tensor_name] = step_index
        for out_name in extract_output_names(node):
            if out_name is not None and out_name not in static_names:
                defs[out_name] = step_index
                last_use[out_name] = step_index
                sizes[out_name] = tensor_bytes(out_name)

    for out_name in output_names:
        if out_name in defs:
            last_use[out_name] = len(nodes)

    naive = sum(sizes.values())
    order = sorted(defs.keys(), key=lambda name: (defs[name], -sizes[name]))
    active: list[tuple[int, int, int]] = []
    peak = 0
    for name in order:
        byte_size = sizes[name]
        if byte_size == 0:
            continue
        start = defs[name]
        end = last_use[name]
        active = [item for item in active if item[0] >= start]
        used_ranges = sorted((item[1], item[2]) for item in active)
        cursor = 0
        for rng_start, rng_end in used_ranges:
            if cursor + byte_size <= rng_start:
                break
            if rng_end > cursor:
                cursor = rng_end
        placed_end = cursor + byte_size
        if placed_end > peak:
            peak = placed_end
        active.append((end, cursor, placed_end))

    savings = ((naive - peak) / naive * 100.0) if naive > 0 else 0.0
    return ArenaPlan(
        naive_bytes=naive,
        arena_bytes=peak,
        savings_pct=savings,
        intermediate_count=len(sizes),
        has_symbolic_dims=has_symbolic_dims,
    )


@dataclass
class FoldSpec:
    conv_index: int
    bn_index: int
    conv_out: str
    bn_out: str
    weight_param: str
    bias_param: str | None
    bn_weight_param: str | None
    bn_bias_param: str | None
    bn_mean_buffer: str
    bn_var_buffer: str
    eps: float
    folded_bias_key: str


def find_conv_bn_folds(model_json: dict) -> list[FoldSpec]:
    """Identify eligible eval-mode F32 Conv2d + BatchNorm2d pairs (for all groups >= 1) for exact compile-time folding."""
    graph_module = model_json["graph_module"]
    signature = graph_module["signature"]
    tensor_values = graph_module["graph"].get("tensor_values", {})
    nodes = graph_module["graph"]["nodes"]

    arg_to_param: dict[str, str] = {}
    for spec in signature["input_specs"]:
        if "parameter" in spec:
            arg_to_param[spec["parameter"]["arg"]["name"]] = spec["parameter"]["parameter_name"]
        elif "buffer" in spec:
            arg_to_param[spec["buffer"]["arg"]["name"]] = spec["buffer"]["buffer_name"]

    use_counts: dict[str, int] = {}
    for node in nodes:
        for item in node.get("inputs", []):
            kind, value = extract_arg_value(item["arg"])
            if kind == "tensor":
                use_counts[value] = use_counts.get(value, 0) + 1
            elif kind == "tensors":
                for tensor_name in value:
                    use_counts[tensor_name] = use_counts.get(tensor_name, 0) + 1
            elif kind == "opt_tensors":
                for tensor_name in value:
                    if tensor_name is not None:
                        use_counts[tensor_name] = use_counts.get(tensor_name, 0) + 1

    folds: list[FoldSpec] = []
    conv_targets = {"convolution.default", "conv2d.default"}
    bn_targets = {"batch_norm.default", "_native_batch_norm_legit_no_training.default", "native_batch_norm.default"}

    def _is_f32_arg(arg_name: str | None) -> bool:
        if arg_name is None:
            return True
        meta = tensor_values.get(arg_name)
        if meta is None:
            return True
        return int(meta.get("dtype", 7)) == 7

    for node_index in range(len(nodes) - 1):
        conv_node = nodes[node_index]
        conv_tgt = strip_aten_prefix(conv_node["target"])
        if conv_tgt not in conv_targets:
            continue
        conv_outs = extract_output_names(conv_node)
        if not conv_outs or conv_outs[0] is None:
            continue
        conv_out = conv_outs[0]
        if use_counts.get(conv_out, 0) != 1:
            continue

        bn_node = nodes[node_index + 1]
        bn_tgt = strip_aten_prefix(bn_node["target"])
        if bn_tgt not in bn_targets:
            continue
        bn_args = {item["name"]: extract_arg_value(item["arg"]) for item in bn_node.get("inputs", [])}
        bn_inp = bn_args.get("input", ("none", None))
        if bn_inp[0] != "tensor" or bn_inp[1] != conv_out:
            continue
        conv_args = {item["name"]: extract_arg_value(item["arg"]) for item in conv_node.get("inputs", [])}
        transposed = bool(conv_args.get("transposed", ("bool", False))[1])
        if transposed:
            continue
        weight_arg = conv_args.get("weight", ("none", None))
        bias_arg = conv_args.get("bias", ("none", None))
        mean_arg = bn_args.get("running_mean", ("none", None))
        var_arg = bn_args.get("running_var", ("none", None))
        if weight_arg[0] != "tensor" or mean_arg[0] != "tensor" or var_arg[0] != "tensor":
            continue
        if weight_arg[1] not in arg_to_param or mean_arg[1] not in arg_to_param or var_arg[1] not in arg_to_param:
            continue
        if bias_arg[0] == "tensor" and bias_arg[1] not in arg_to_param:
            continue
        bn_w_arg = bn_args.get("weight", ("none", None))
        bn_b_arg = bn_args.get("bias", ("none", None))
        bn_w_param = arg_to_param.get(bn_w_arg[1]) if bn_w_arg[0] == "tensor" else None
        bn_b_param = arg_to_param.get(bn_b_arg[1]) if bn_b_arg[0] == "tensor" else None
        bn_outs = extract_output_names(bn_node)
        if not bn_outs or bn_outs[0] is None:
            continue
        # Only fold when mean/rstd outputs (indices 1, 2) are unused.
        extra_used = any(name is not None and use_counts.get(name, 0) > 0 for name in bn_outs[1:])
        if extra_used:
            continue
        # Skip Conv+BN folding when any involved tensor is non-F32 (such as F16 or BF16).
        fold_arg_names = [
            weight_arg[1],
            bias_arg[1] if bias_arg[0] == "tensor" else None,
            mean_arg[1],
            var_arg[1],
            bn_w_arg[1] if bn_w_arg[0] == "tensor" else None,
            bn_b_arg[1] if bn_b_arg[0] == "tensor" else None,
        ]
        if not all(_is_f32_arg(name) for name in fold_arg_names):
            continue
        bn_out = bn_outs[0]
        eps = _opt_float(bn_args, "eps", 1e-5)
        weight_param = arg_to_param[weight_arg[1]]
        folds.append(
            FoldSpec(
                conv_index=node_index,
                bn_index=node_index + 1,
                conv_out=conv_out,
                bn_out=bn_out,
                weight_param=weight_param,
                bias_param=arg_to_param[bias_arg[1]] if bias_arg[0] == "tensor" else None,
                bn_weight_param=bn_w_param,
                bn_bias_param=bn_b_param,
                bn_mean_buffer=arg_to_param[mean_arg[1]],
                bn_var_buffer=arg_to_param[var_arg[1]],
                eps=eps,
                folded_bias_key=f"{weight_param}.__folded_bn_bias",
            )
        )
    return folds


def _read_f32_list(blob: bytes) -> list[float]:
    count = len(blob) // 4
    return list(struct.unpack_from(f"<{count}f", blob, 0))


def _write_f32_list(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def _read_weights_from_archive(archive: zipfile.ZipFile) -> dict[str, tuple[list[int], bytes, str]]:
    model_entries = [name for name in archive.namelist() if "/models/" in name and name.endswith(".json")]
    if not model_entries:
        raise ValueError("Missing model JSON inside .pt2 archive")
    prefix = model_entries[0].split("/")[0]
    cfg_entries = [name for name in archive.namelist() if name.endswith("_weights_config.json")]
    if not cfg_entries:
        raise ValueError("Missing weights_config JSON inside .pt2 archive")
    weights_cfg = json.loads(archive.read(cfg_entries[0]).decode("utf-8"))["config"]
    tensors: dict[str, tuple[list[int], bytes, str]] = {}
    for name, entry in weights_cfg.items():
        blob = archive.read(f"{prefix}/data/weights/{entry['path_name']}")
        shape = [int(dim["as_int"]) for dim in entry["tensor_meta"]["sizes"]]
        dtype_code = int(entry["tensor_meta"].get("dtype", 7))
        st_dtype = {
            1: "U8", 2: "I8", 3: "I16", 4: "I32", 5: "I64",
            6: "F16", 7: "F32", 8: "F64", 12: "BOOL",
            13: "BF16", 28: "U16", 34: "U32", 35: "U64",
        }.get(dtype_code, "F32")
        tensors[name] = (shape, blob, st_dtype)
    return tensors


def write_folded_safetensors(
    pt2_path: Path,
    output_path: Path,
    folds: list[FoldSpec],
    archive: zipfile.ZipFile | None = None,
) -> dict:
    """Apply exact Conv+BN weight/bias folding (including depthwise/grouped) and write `.safetensors`."""
    if archive is not None:
        tensors = _read_weights_from_archive(archive)
    else:
        with zipfile.ZipFile(pt2_path, "r") as opened_archive:
            tensors = _read_weights_from_archive(opened_archive)

    dropped_keys: set[str] = set()
    applied_folds = 0
    for fold in folds:
        weight_shape, weight_blob, weight_dtype = tensors[fold.weight_param]
        fold_keys = [fold.weight_param, fold.bn_mean_buffer, fold.bn_var_buffer]
        for opt_key in (fold.bias_param, fold.bn_weight_param, fold.bn_bias_param):
            if opt_key is not None:
                fold_keys.append(opt_key)
        if any(tensors[key][2] != "F32" for key in fold_keys):
            raise ValueError(f"Conv+BN folding requires F32 tensors for {fold.weight_param}")
        out_channels = weight_shape[0]
        kernel_elems = len(weight_blob) // (4 * out_channels)
        weights = _read_f32_list(weight_blob)
        means = _read_f32_list(tensors[fold.bn_mean_buffer][1])
        variances = _read_f32_list(tensors[fold.bn_var_buffer][1])
        gammas = _read_f32_list(tensors[fold.bn_weight_param][1]) if fold.bn_weight_param else [1.0] * out_channels
        betas = _read_f32_list(tensors[fold.bn_bias_param][1]) if fold.bn_bias_param else [0.0] * out_channels
        conv_bias = _read_f32_list(tensors[fold.bias_param][1]) if fold.bias_param else [0.0] * out_channels

        new_weights = [0.0] * len(weights)
        new_bias = [0.0] * out_channels
        for channel in range(out_channels):
            scale = gammas[channel] / math.sqrt(variances[channel] + fold.eps)
            base = channel * kernel_elems
            for offset in range(kernel_elems):
                new_weights[base + offset] = weights[base + offset] * scale
            new_bias[channel] = (conv_bias[channel] - means[channel]) * scale + betas[channel]

        tensors[fold.weight_param] = (weight_shape, _write_f32_list(new_weights), weight_dtype)
        tensors[fold.folded_bias_key] = ([out_channels], _write_f32_list(new_bias), "F32")
        if fold.bias_param:
            dropped_keys.add(fold.bias_param)
        if fold.bn_weight_param:
            dropped_keys.add(fold.bn_weight_param)
        if fold.bn_bias_param:
            dropped_keys.add(fold.bn_bias_param)
        dropped_keys.add(fold.bn_mean_buffer)
        dropped_keys.add(fold.bn_var_buffer)
        applied_folds += 1

    header: dict[str, dict] = {}
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        if name in dropped_keys:
            continue
        shape, blob, st_dtype = tensors[name]
        header[name] = {"dtype": st_dtype, "shape": shape, "data_offsets": [offset, offset + len(blob)]}
        chunks.append(blob)
        offset += len(blob)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks))
    return {"output_path": str(output_path), "folded_bn_layers": applied_folds, "dropped_keys": len(dropped_keys), "bytes": offset + len(header_bytes) + 8}


def analyze_pt2_aot(pt2_path: Path, model_json: dict | None = None) -> dict:
    """Inspect a `.pt2` archive and return Conv+BN folding and static arena stats."""
    if model_json is None:
        model_json = _load_pt2_json(pt2_path)
    folds = find_conv_bn_folds(model_json)
    arena = compute_static_arena_plan(model_json)
    node_count = len(model_json["graph_module"]["graph"]["nodes"])
    bn_nodes_total = sum(
        1
        for node in model_json["graph_module"]["graph"]["nodes"]
        if strip_aten_prefix(node["target"]) in {"batch_norm.default", "_native_batch_norm_legit_no_training.default", "native_batch_norm.default"}
    )
    return {
        "pt2": str(pt2_path.name),
        "node_count": node_count,
        "bn_nodes_before": bn_nodes_total,
        "bn_nodes_folded": len(folds),
        "bn_nodes_after": bn_nodes_total - len(folds),
        "arena_naive_bytes": arena.naive_bytes,
        "arena_peak_bytes": arena.arena_bytes,
        "arena_savings_pct": round(arena.savings_pct, 2),
        "arena_has_symbolic_dims": arena.has_symbolic_dims,
        "intermediate_tensors": arena.intermediate_count,
    }


def _collect_use_counts(nodes: list[dict]) -> dict[str, int]:
    use_counts: dict[str, int] = {}
    for node in nodes:
        for item in node.get("inputs", []):
            kind, value = extract_arg_value(item["arg"])
            if kind == "tensor":
                use_counts[value] = use_counts.get(value, 0) + 1
            elif kind == "tensors":
                for tensor_name in value:
                    use_counts[tensor_name] = use_counts.get(tensor_name, 0) + 1
            elif kind == "opt_tensors":
                for tensor_name in value:
                    if tensor_name is not None:
                        use_counts[tensor_name] = use_counts.get(tensor_name, 0) + 1
    return use_counts


def _pt2_dtype_name(code: int) -> str:
    table = {
        1: "U8", 2: "I8", 3: "I16", 4: "I32", 5: "I64",
        6: "F16", 7: "F32", 8: "F64", 10: "C64", 12: "Bool",
        13: "Bf16", 28: "U16", 34: "U32", 35: "U64",
    }
    return table.get(code, "F32")


def _emit_lookup_lines(indent: str, ident: str, kind_label: str, key_name: str) -> list[str]:
    return [
        f'{indent}let {ident} = weights.get("{key_name}") catch {{',
        f'{indent}    NotFound => fail marrow_core.MarrowError.InvalidArchive {{ detail: "missing {kind_label} {key_name}" }}',
        f"{indent}}}",
    ]


def emit_static_blood_module(
    pt2_path: Path,
    namespace_name: str = "aot_model",
    fold_conv_bn: bool = True,
    model_json: dict | None = None,
) -> str:
    """Emit a pure-Blood source file implementing topological forward pass with verified `marrow_core` signatures."""
    if model_json is None:
        model_json = _load_pt2_json(pt2_path)

    graph_module = model_json["graph_module"]
    signature = graph_module["signature"]
    tensor_values = graph_module["graph"].get("tensor_values", {})
    nodes = graph_module["graph"]["nodes"]
    folds = find_conv_bn_folds(model_json) if fold_conv_bn else []
    arena = compute_static_arena_plan(model_json)
    use_counts = _collect_use_counts(nodes)

    output_names: list[str] = []
    for spec in signature["output_specs"]:
        if "user_output" in spec and "as_tensor" in spec["user_output"]["arg"]:
            output_names.append(spec["user_output"]["arg"]["as_tensor"]["name"])
    output_name_set = set(output_names)

    fold_by_conv = {fold.conv_index: fold for fold in folds}
    skip_bn_indices = {fold.bn_index for fold in folds}
    dropped_params: set[str] = set()
    for fold in folds:
        if fold.bias_param:
            dropped_params.add(fold.bias_param)
        if fold.bn_weight_param:
            dropped_params.add(fold.bn_weight_param)
        if fold.bn_bias_param:
            dropped_params.add(fold.bn_bias_param)
        dropped_params.add(fold.bn_mean_buffer)
        dropped_params.add(fold.bn_var_buffer)

    weight_lookups: list[tuple[str, str, str]] = []
    user_input_bindings: list[tuple[str, int]] = []
    user_index = 0
    for spec in signature["input_specs"]:
        if "parameter" in spec:
            arg_name = spec["parameter"]["arg"]["name"]
            param_name = spec["parameter"]["parameter_name"]
            if param_name in dropped_params:
                continue
            if use_counts.get(arg_name, 0) == 0 and arg_name not in output_name_set:
                continue
            weight_lookups.append((arg_name, "weight", param_name))
        elif "buffer" in spec:
            arg_name = spec["buffer"]["arg"]["name"]
            buffer_name = spec["buffer"]["buffer_name"]
            if buffer_name in dropped_params:
                continue
            if use_counts.get(arg_name, 0) == 0 and arg_name not in output_name_set:
                continue
            weight_lookups.append((arg_name, "buffer", buffer_name))
        elif "tensor_constant" in spec:
            arg_name = spec["tensor_constant"]["arg"]["name"]
            constant_name = spec["tensor_constant"]["tensor_constant_name"]
            if use_counts.get(arg_name, 0) == 0 and arg_name not in output_name_set:
                continue
            weight_lookups.append((arg_name, "constant", constant_name))
        elif "user_input" in spec:
            arg_name = spec["user_input"]["arg"]["as_tensor"]["name"]
            user_input_bindings.append((arg_name, user_index))
            user_index += 1

    for fold in folds:
        weight_lookups.append((fold.folded_bias_key, "folded bias", fold.folded_bias_key))

    emitted_nodes: list[dict] = []
    for node_index, node in enumerate(nodes):
        if node_index in skip_bn_indices:
            continue
        target = strip_aten_prefix(node["target"])
        arg_map = {item["name"]: extract_arg_value(item["arg"]) for item in node.get("inputs", [])}
        out_names = extract_output_names(node)
        first_out = out_names[0] if out_names and out_names[0] is not None else f"_unused_{node_index}"
        out_id = sanitize_ident(first_out) if first_out != f"_unused_{node_index}" else first_out

        def opt_tensor_expr(key: str) -> str:
            entry = arg_map.get(key, ("none", None))
            return f".Some({sanitize_ident(entry[1])})" if entry[0] == "tensor" else ".None"

        node_uses: list[str] = []
        fold = fold_by_conv.get(node_index) if target in ("convolution.default", "conv2d.default") else None
        for item in node.get("inputs", []):
            if fold is not None and item["name"] == "bias":
                continue
            kind, value = extract_arg_value(item["arg"])
            if kind == "tensor":
                node_uses.append(value)
            elif kind == "tensors":
                node_uses.extend(value)
            elif kind == "opt_tensors":
                node_uses.extend(name for name in value if name is not None)
        if fold is not None:
            node_uses.append(fold.folded_bias_key)

        node_defs: list[str] = []
        node_lines: list[str] = []

        if target == "linear.default":
            input_id = sanitize_ident(arg_map["input"][1])
            weight_id = sanitize_ident(arg_map["weight"][1])
            node_lines.append(f"    let {out_id} = ctx.linear({input_id}, {weight_id}, {opt_tensor_expr('bias')})?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target in ("convolution.default", "conv2d.default"):
            input_id = sanitize_ident(arg_map["input"][1])
            weight_id = sanitize_ident(arg_map["weight"][1])
            stride_vals = arg_map.get("stride", ("ints", [1, 1]))[1]
            pad_vals = arg_map.get("padding", ("ints", [0, 0]))[1]
            dilation_vals = arg_map.get("dilation", ("ints", [1, 1]))[1]
            transposed = bool(arg_map.get("transposed", ("bool", False))[1])
            out_pad_vals = arg_map.get("output_padding", ("ints", [0, 0]))[1]
            groups = int(arg_map.get("groups", ("int", 1))[1] or 1)
            if fold is not None:
                bias_expr = f".Some({sanitize_ident(fold.folded_bias_key)})"
                out_id = sanitize_ident(fold.bn_out)
                node_defs.append(fold.bn_out)
            else:
                bias_expr = opt_tensor_expr("bias")
                if first_out != f"_unused_{node_index}":
                    node_defs.append(first_out)
            input_meta = tensor_values.get(arg_map["input"][1], {})
            input_rank = len(input_meta.get("sizes", [])) or 4
            if input_rank == 4 and not transposed:
                stride_h, stride_w = _pair_i64(stride_vals, 1)
                pad_h, pad_w = _pair_i64(pad_vals, 0)
                dil_h, dil_w = _pair_i64(dilation_vals, 1)
                node_lines.append(
                    f"    let {out_id} = ctx.conv2d({input_id}, {weight_id}, {bias_expr}, "
                    f"{stride_h}i64, {stride_w}i64, {pad_h}i64, {pad_w}i64, {dil_h}i64, {dil_w}i64, {groups}i64)?"
                )
            else:
                transposed_lit = "true" if transposed else "false"
                node_lines.append(
                    f"    let {out_id} = ctx.convolution({input_id}, {weight_id}, {bias_expr}, "
                    f"{_format_i64_list(stride_vals)}, {_format_i64_list(pad_vals)}, {_format_i64_list(dilation_vals)}, "
                    f"{transposed_lit}, {_format_i64_list(out_pad_vals)}, {groups}i64)?"
                )
        elif target in ("max_pool2d.default", "max_pool2d_with_indices.default"):
            self_id = sanitize_ident(arg_map["self"][1])
            kernel_h, kernel_w = _pair_i64(arg_map.get("kernel_size", ("ints", [2, 2]))[1], 2)
            raw_stride = arg_map.get("stride", ("ints", []))[1]
            stride_h, stride_w = _pair_i64(raw_stride if raw_stride else [kernel_h, kernel_w], kernel_h)
            pad_h, pad_w = _pair_i64(arg_map.get("padding", ("ints", [0, 0]))[1], 0)
            has_idx = len(out_names) > 1 and out_names[1] is not None
            idx_out = sanitize_ident(out_names[1]) if has_idx else f"_pool_idx_{node_index}"
            node_lines.append(
                f"    let ({out_id}, {idx_out}) = ctx.max_pool2d_with_indices({self_id}, "
                f"{kernel_h}u64, {kernel_w}u64, {stride_h}u64, {stride_w}u64, {pad_h}u64, {pad_w}u64)?"
            )
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
            if has_idx:
                node_defs.append(out_names[1])
        elif target == "avg_pool2d.default":
            self_id = sanitize_ident(arg_map["self"][1])
            kernel_h, kernel_w = _pair_i64(arg_map.get("kernel_size", ("ints", [2, 2]))[1], 2)
            raw_stride = arg_map.get("stride", ("ints", []))[1]
            stride_h, stride_w = _pair_i64(raw_stride if raw_stride else [kernel_h, kernel_w], kernel_h)
            pad_h, pad_w = _pair_i64(arg_map.get("padding", ("ints", [0, 0]))[1], 0)
            node_lines.append(
                f"    let {out_id} = ctx.avg_pool2d({self_id}, "
                f"{kernel_h}u64, {kernel_w}u64, {stride_h}u64, {stride_w}u64, {pad_h}u64, {pad_w}u64)?"
            )
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "_adaptive_avg_pool2d.default":
            self_id = sanitize_ident(arg_map["self"][1])
            out_h, out_w = _pair_i64(arg_map.get("output_size", ("ints", [1, 1]))[1], 1)
            node_lines.append(f"    let {out_id} = ctx.adaptive_avg_pool2d({self_id}, {out_h}u64, {out_w}u64)?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "adaptive_avg_pool1d.default":
            self_id = sanitize_ident(arg_map["self"][1])
            out_len = arg_map.get("output_size", ("ints", [1]))[1][0]
            node_lines.append(f"    let {out_id} = ctx.adaptive_avg_pool1d({self_id}, {out_len}u64)?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "mean.default":
            node_lines.append(f"    let {out_id} = ctx.mean_all({sanitize_ident(arg_map['self'][1])})?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "mean.dim":
            self_id = sanitize_ident(arg_map["self"][1])
            dim_vals = arg_map.get("dim", ("ints", [-1]))[1]
            keepdim = "true" if arg_map.get("keepdim", ("bool", False))[1] else "false"
            node_lines.append(f"    let {out_id} = ctx.mean_dims({self_id}, {_format_i64_list(dim_vals)}, {keepdim})?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "sum.dim_IntList":
            self_id = sanitize_ident(arg_map["self"][1])
            dim_vals = arg_map.get("dim", ("ints", [-1]))[1]
            keepdim = "true" if arg_map.get("keepdim", ("bool", False))[1] else "false"
            node_lines.append(f"    let {out_id} = ctx.sum_dims({self_id}, {_format_i64_list(dim_vals)}, {keepdim})?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target in ("view.default", "reshape.default"):
            self_id = sanitize_ident(arg_map["self"][1])
            size_vals = arg_map.get("size", arg_map.get("shape", ("ints", [])))[1]
            contig_id = f"_ctg_{node_index}"
            node_lines.append(f"    let {contig_id} = ctx.contiguous({self_id})?")
            node_lines.append(f"    let {out_id} = ctx.view_i64({contig_id}, {_format_i64_list(size_vals)})?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "permute.default":
            self_id = sanitize_ident(arg_map["self"][1])
            dim_vals = arg_map["dims"][1]
            node_lines.append(f"    let {out_id} = ctx.permute({self_id}, {_format_i64_list(dim_vals)})?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target in ("transpose.int", "transpose.default"):
            self_id = sanitize_ident(arg_map["self"][1])
            dim0 = int(arg_map.get("dim0", ("int", 0))[1])
            dim1 = int(arg_map.get("dim1", ("int", 1))[1])
            node_lines.append(f"    let {out_id} = ctx.transpose({self_id}, {dim0}i64, {dim1}i64)?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "expand.default":
            self_id = sanitize_ident(arg_map["self"][1])
            size_vals = [abs(int(axis_value)) for axis_value in arg_map["size"][1]]
            node_lines.append(f"    let {out_id} = ctx.expand({self_id}, {_format_u64_list(size_vals)})?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "repeat.default":
            self_id = sanitize_ident(arg_map["self"][1])
            rep_vals = [int(axis_value) for axis_value in arg_map["repeats"][1]]
            node_lines.append(f"    let {out_id} = ctx.repeat_tensor({self_id}, {_format_u64_list(rep_vals)})?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target in ("squeeze.dim", "squeeze.default"):
            self_id = sanitize_ident(arg_map["self"][1])
            dim_val = int(arg_map.get("dim", ("int", 0))[1])
            node_lines.append(f"    let {out_id} = ctx.squeeze({self_id}, {dim_val}i64)?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "squeeze.dims":
            self_id = sanitize_ident(arg_map["self"][1])
            dim_vals = arg_map.get("dim", ("ints", []))[1]
            node_lines.append(f"    let {out_id} = ctx.squeeze_dims({self_id}, {_format_i64_list(dim_vals)})?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "unsqueeze.default":
            self_id = sanitize_ident(arg_map["self"][1])
            dim_val = int(arg_map.get("dim", ("int", 0))[1])
            node_lines.append(f"    let {out_id} = ctx.unsqueeze({self_id}, {dim_val}i64)?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target in ("select.int", "select.default"):
            self_id = sanitize_ident(arg_map["self"][1])
            dim_val = int(arg_map.get("dim", ("int", 0))[1])
            sel_index = int(arg_map.get("index", ("int", 0))[1])
            node_lines.append(f"    let {out_id} = ctx.select_int({self_id}, {dim_val}i64, {sel_index}i64)?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target in ("slice.Tensor", "slice.default"):
            self_id = sanitize_ident(arg_map["self"][1])
            dim_val = int(arg_map.get("dim", ("int", 0))[1])
            start_val = int(arg_map.get("start", ("int", 0))[1])
            end_raw = int(arg_map.get("end", ("int", 9223372036854775807))[1])
            step_val = int(arg_map.get("step", ("int", 1))[1])
            meta_var = f"_meta_{node_index}"
            dim_var = f"_dim_{node_index}"
            len_var = f"_len_{node_index}"
            end_var = f"_end_{node_index}"
            node_lines.append(f"    let {meta_var} = ctx.resolve_meta({self_id})?")
            node_lines.append(f"    let {dim_var} = marrow_core.normalize_dim({dim_val}i64, {meta_var}.rank)?")
            node_lines.append(f"    let {len_var} = {meta_var}.shape[{dim_var}].to_i64()")
            node_lines.append(f"    let {end_var} = if {end_raw}i64 > {len_var} {{ {len_var} }} else {{ {end_raw}i64 }}")
            node_lines.append(f"    let {out_id} = ctx.slice_dim({self_id}, {dim_val}i64, {start_val}i64, {end_var}, {step_val}i64)?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "cat.default":
            tensor_names = arg_map["tensors"][1]
            dim_val = int(arg_map.get("dim", ("int", 0))[1])
            elems = ", ".join(sanitize_ident(name) for name in tensor_names)
            node_lines.append(f"    let {out_id} = ctx.cat([{elems}], {dim_val}i64)?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "clone.default":
            node_lines.append(f"    let {out_id} = ctx.clone_tensor({sanitize_ident(arg_map['self'][1])})?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "alias.default":
            node_lines.append(f"    let {out_id} = ctx.alias_tensor({sanitize_ident(arg_map['self'][1])})?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "_to_copy.default":
            self_id = sanitize_ident(arg_map["self"][1])
            dtype_entry = arg_map.get("dtype", ("none", None))
            if dtype_entry[0] == "int":
                dtype_name = _pt2_dtype_name(int(dtype_entry[1]))
                node_lines.append(f"    let {out_id} = ctx.to_dtype({self_id}, marrow_core.DType.{dtype_name})?")
            else:
                node_lines.append(f"    let {out_id} = ctx.clone_tensor({self_id})?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "addmm.default":
            bias_id = sanitize_ident(arg_map["self"][1])
            mat1_id = sanitize_ident(arg_map["mat1"][1])
            mat2_id = sanitize_ident(arg_map["mat2"][1])
            beta = _opt_float(arg_map, "beta", 1.0)
            alpha = _opt_float(arg_map, "alpha", 1.0)
            node_lines.append(f"    let {out_id} = ctx.addmm({bias_id}, {mat1_id}, {mat2_id}, {beta}f32, {alpha}f32)?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "mm.default":
            node_lines.append(f"    let {out_id} = ctx.mm({sanitize_ident(arg_map['self'][1])}, {sanitize_ident(arg_map['mat2'][1])})?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "bmm.default":
            node_lines.append(f"    let {out_id} = ctx.bmm({sanitize_ident(arg_map['self'][1])}, {sanitize_ident(arg_map['mat2'][1])})?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "matmul.default":
            node_lines.append(f"    let {out_id} = ctx.matmul({sanitize_ident(arg_map['self'][1])}, {sanitize_ident(arg_map['other'][1])})?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target in (
            "relu.default", "silu.default", "sigmoid.default", "tanh.default",
            "neg.default", "sqrt.default", "rsqrt.default", "exp.default", "abs.default",
            "reciprocal.default", "log.default", "sin.default", "cos.default",
            "erf.default", "floor.default", "ceil.default", "round.default", "sign.default",
        ):
            op_name = target.split(".")[0]
            node_lines.append(f"    let {out_id} = ctx.{op_name}({sanitize_ident(arg_map['self'][1])})?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "gelu.default":
            approx = "true" if arg_map.get("approximate", ("str", "none"))[1] == "tanh" else "false"
            node_lines.append(f"    let {out_id} = ctx.gelu({sanitize_ident(arg_map['self'][1])}, {approx})?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "_softmax.default":
            dim_val = int(arg_map.get("dim", ("int", -1))[1])
            node_lines.append(f"    let {out_id} = ctx.softmax({sanitize_ident(arg_map['self'][1])}, {dim_val}i64)?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "_log_softmax.default":
            dim_val = int(arg_map.get("dim", ("int", -1))[1])
            node_lines.append(f"    let {out_id} = ctx.log_softmax({sanitize_ident(arg_map['self'][1])}, {dim_val}i64)?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "embedding.default":
            node_lines.append(f"    let {out_id} = ctx.embedding({sanitize_ident(arg_map['weight'][1])}, {sanitize_ident(arg_map['indices'][1])})?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "rms_norm.default":
            input_id = sanitize_ident(arg_map["input"][1])
            eps = _opt_float(arg_map, "eps", 1e-6)
            node_lines.append(f"    let {out_id} = ctx.rms_norm({input_id}, {opt_tensor_expr('weight')}, {eps}f32)?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target in ("native_layer_norm.default", "layer_norm.default"):
            input_id = sanitize_ident(arg_map["input"][1])
            eps = _opt_float(arg_map, "eps", 1e-5)
            extra_used = any(name is not None and use_counts.get(name, 0) > 0 for name in out_names[1:])
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
            if extra_used:
                has_m = len(out_names) > 1 and out_names[1] is not None
                has_r = len(out_names) > 2 and out_names[2] is not None
                mean_id = sanitize_ident(out_names[1]) if has_m else f"_ln_m_{node_index}"
                rstd_id = sanitize_ident(out_names[2]) if has_r else f"_ln_r_{node_index}"
                node_lines.append(f"    let ({out_id}, {mean_id}, {rstd_id}) = ctx.native_layer_norm({input_id}, {opt_tensor_expr('weight')}, {opt_tensor_expr('bias')}, {eps}f32)?")
                if has_m:
                    node_defs.append(out_names[1])
                if has_r:
                    node_defs.append(out_names[2])
            else:
                node_lines.append(f"    let {out_id} = ctx.layer_norm({input_id}, {opt_tensor_expr('weight')}, {opt_tensor_expr('bias')}, {eps}f32)?")
        elif target == "native_group_norm.default":
            input_id = sanitize_ident(arg_map["input"][1])
            batch = int(arg_map.get("N", ("int", 1))[1])
            channels = int(arg_map.get("C", ("int", 1))[1])
            spatial = int(arg_map.get("HxW", ("int", 1))[1])
            groups = int(arg_map.get("group", ("int", 1))[1])
            eps = _opt_float(arg_map, "eps", 1e-5)
            has_m = len(out_names) > 1 and out_names[1] is not None
            has_r = len(out_names) > 2 and out_names[2] is not None
            mean_id = sanitize_ident(out_names[1]) if has_m else f"_gn_m_{node_index}"
            rstd_id = sanitize_ident(out_names[2]) if has_r else f"_gn_r_{node_index}"
            node_lines.append(
                f"    let ({out_id}, {mean_id}, {rstd_id}) = ctx.native_group_norm("
                f"{input_id}, {opt_tensor_expr('weight')}, {opt_tensor_expr('bias')}, "
                f"{batch}u64, {channels}u64, {spatial}u64, {groups}u64, {eps}f32)?"
            )
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
            if has_m:
                node_defs.append(out_names[1])
            if has_r:
                node_defs.append(out_names[2])
        elif target in ("_native_batch_norm_legit_no_training.default", "_native_batch_norm_legit.default"):
            input_id = sanitize_ident(arg_map["input"][1])
            training = "true" if (target == "_native_batch_norm_legit.default" and arg_map.get("training", ("bool", False))[1]) else "false"
            eps = _opt_float(arg_map, "eps", 1e-5)
            has_m = len(out_names) > 1 and out_names[1] is not None
            has_r = len(out_names) > 2 and out_names[2] is not None
            sm_id = sanitize_ident(out_names[1]) if has_m else f"_bn_m_{node_index}"
            sr_id = sanitize_ident(out_names[2]) if has_r else f"_bn_r_{node_index}"
            node_lines.append(
                f"    let ({out_id}, {sm_id}, {sr_id}) = ctx.native_batch_norm("
                f"{input_id}, {opt_tensor_expr('weight')}, {opt_tensor_expr('bias')}, "
                f"{opt_tensor_expr('running_mean')}, {opt_tensor_expr('running_var')}, {training}, {eps}f32)?"
            )
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
            if has_m:
                node_defs.append(out_names[1])
            if has_r:
                node_defs.append(out_names[2])
        elif target == "scaled_dot_product_attention.default":
            query_id = sanitize_ident(arg_map["query"][1])
            key_id = sanitize_ident(arg_map["key"][1])
            value_id = sanitize_ident(arg_map["value"][1])
            mask_expr = opt_tensor_expr("attn_mask")
            is_causal = "true" if arg_map.get("is_causal", ("bool", False))[1] else "false"
            scale_val = _opt_float(arg_map, "scale", -1.0)
            node_lines.append(f"    let {out_id} = ctx.sdpa_masked({query_id}, {key_id}, {value_id}, {mask_expr}, {is_causal}, {scale_val}f32)?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "upsample_bilinear2d.vec":
            input_entry = arg_map.get("input", arg_map.get("self"))
            self_id = sanitize_ident(input_entry[1])
            out_h, out_w = _pair_i64(arg_map.get("output_size", ("ints", [0, 0]))[1], 0)
            align_corners = "true" if arg_map.get("align_corners", ("bool", False))[1] else "false"
            node_lines.append(f"    let {out_id} = ctx.upsample_bilinear2d({self_id}, {out_h}u64, {out_w}u64, {align_corners})?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "upsample_nearest2d.vec":
            input_entry = arg_map.get("input", arg_map.get("self"))
            self_id = sanitize_ident(input_entry[1])
            out_h, out_w = _pair_i64(arg_map.get("output_size", ("ints", [0, 0]))[1], 0)
            node_lines.append(f"    let {out_id} = ctx.upsample_nearest2d({self_id}, {out_h}u64, {out_w}u64)?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "constant_pad_nd.default":
            self_id = sanitize_ident(arg_map["self"][1])
            pad_vals = arg_map.get("pad", ("ints", []))[1]
            fill_val = _opt_float(arg_map, "value", 0.0)
            node_lines.append(f"    let {out_id} = ctx.constant_pad_nd({self_id}, {_format_i64_list(pad_vals)}, {fill_val}f32)?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "where.self":
            cond_id = sanitize_ident(arg_map["condition"][1])
            lhs_id = sanitize_ident(arg_map["self"][1])
            rhs_id = sanitize_ident(arg_map["other"][1])
            node_lines.append(f"    let {out_id} = ctx.where_self({cond_id}, {lhs_id}, {rhs_id})?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "pow.Tensor_Scalar":
            self_id = sanitize_ident(arg_map["self"][1])
            exponent = _opt_float(arg_map, "exponent", 1.0)
            node_lines.append(f"    let {out_id} = ctx.pow_scalar({self_id}, {exponent}f32)?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target == "scalar_tensor.default":
            scalar_val = _opt_float(arg_map, "s", 0.0)
            node_lines.append(f"    let {out_id} = ctx.scalar_tensor_f32({scalar_val}f32, false)?")
            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        elif target in ("add.Tensor", "sub.Tensor", "mul.Tensor", "div.Tensor", "rsub.Tensor", "add.Scalar", "sub.Scalar", "mul.Scalar", "div.Scalar", "rsub.Scalar"):
            op_name = target.split(".")[0]
            self_entry = arg_map["self"]
            other_entry = arg_map["other"]
            alpha = _opt_float(arg_map, "alpha", 1.0)
            self_is_tensor = self_entry[0] == "tensor"
            other_is_tensor = other_entry[0] == "tensor"

            if self_is_tensor and other_is_tensor:
                lhs_id = sanitize_ident(self_entry[1])
                rhs_id = sanitize_ident(other_entry[1])
                if op_name == "rsub":
                    lhs_id, rhs_id = rhs_id, lhs_id
                    op_name = "sub"
                if op_name in ("add", "sub") and alpha != 1.0:
                    scaled_id = f"_alpha_{node_index}"
                    node_lines.append(f"    let {scaled_id} = ctx.mul_scalar({rhs_id}, {alpha}f32)?")
                    node_lines.append(f"    let {out_id} = ctx.{op_name}({lhs_id}, {scaled_id})?")
                else:
                    node_lines.append(f"    let {out_id} = ctx.{op_name}({lhs_id}, {rhs_id})?")
            elif self_is_tensor and not other_is_tensor:
                lhs_id = sanitize_ident(self_entry[1])
                scalar_val = float(other_entry[1])
                if op_name == "rsub":
                    scaled_id = f"_rsub_{node_index}"
                    node_lines.append(f"    let {scaled_id} = ctx.mul_scalar({lhs_id}, {-alpha}f32)?")
                    node_lines.append(f"    let {out_id} = ctx.add_scalar({scaled_id}, {scalar_val}f32)?")
                else:
                    if op_name in ("add", "sub"):
                        scalar_val *= alpha
                    node_lines.append(f"    let {out_id} = ctx.{op_name}_scalar({lhs_id}, {scalar_val}f32)?")
            elif not self_is_tensor and other_is_tensor:
                scalar_val = float(self_entry[1])
                rhs_id = sanitize_ident(other_entry[1])
                if op_name == "add":
                    if alpha == 1.0:
                        node_lines.append(f"    let {out_id} = ctx.add_scalar({rhs_id}, {scalar_val}f32)?")
                    else:
                        scaled_id = f"_alpha_{node_index}"
                        node_lines.append(f"    let {scaled_id} = ctx.mul_scalar({rhs_id}, {alpha}f32)?")
                        node_lines.append(f"    let {out_id} = ctx.add_scalar({scaled_id}, {scalar_val}f32)?")
                elif op_name == "sub":
                    if alpha == -1.0:
                        node_lines.append(f"    let {out_id} = ctx.add_scalar({rhs_id}, {scalar_val}f32)?")
                    else:
                        scaled_id = f"_rsub_{node_index}"
                        node_lines.append(f"    let {scaled_id} = ctx.mul_scalar({rhs_id}, {-alpha}f32)?")
                        node_lines.append(f"    let {out_id} = ctx.add_scalar({scaled_id}, {scalar_val}f32)?")
                elif op_name == "rsub":
                    node_lines.append(f"    let {out_id} = ctx.sub_scalar({rhs_id}, {alpha * scalar_val}f32)?")
                elif op_name == "mul":
                    node_lines.append(f"    let {out_id} = ctx.mul_scalar({rhs_id}, {scalar_val}f32)?")
                elif op_name == "div":
                    num_id = f"_num_{node_index}"
                    node_lines.append(f"    let {num_id} = ctx.full_like({rhs_id}, {scalar_val}f32, false)?")
                    node_lines.append(f"    let {out_id} = ctx.div({num_id}, {rhs_id})?")
            else:
                lhs_val = float(self_entry[1])
                rhs_val = float(other_entry[1])
                if op_name == "add":
                    res_val = lhs_val + alpha * rhs_val
                elif op_name == "sub":
                    res_val = lhs_val - alpha * rhs_val
                elif op_name == "rsub":
                    res_val = rhs_val - alpha * lhs_val
                elif op_name == "mul":
                    res_val = lhs_val * rhs_val
                else:
                    res_val = lhs_val / rhs_val
                node_lines.append(f"    let {out_id} = ctx.scalar_tensor_f32({res_val}f32, false)?")

            if first_out != f"_unused_{node_index}":
                node_defs.append(first_out)
        else:
            raise ValueError(f"marrow-aot v2 does not yet lower target: {target}")

        emitted_nodes.append({"uses": node_uses, "defs": node_defs, "lines": node_lines})

    sym_note = " (symbolic dims: lower-bound estimate)" if arena.has_symbolic_dims else ""
    lines = [
        f"/// Auto-generated static AOT v2 forward graph from {pt2_path.name} (marrow-aot).",
        f"/// Conv+BN folded: {len(folds)} | Static arena: {arena.arena_bytes} B vs {arena.naive_bytes} B naive ({arena.savings_pct:.1f}% saved){sym_note}.",
        f"namespace {namespace_name}",
        "",
    ]

    if len(emitted_nodes) <= 40:
        lines.extend([
            "pub fn forward(",
            "    mut ctx: marrow_core.Context,",
            "    weights: Map<str, marrow_core.Tensor>,",
            "    user_inputs: [marrow_core.Tensor],",
            ") -> Vec<marrow_core.Tensor> needs { marrow_core.Backend } fails { marrow_core.MarrowError } {",
        ])
        for arg_name, kind_label, key_name in weight_lookups:
            lines.extend(_emit_lookup_lines("    ", sanitize_ident(arg_name), kind_label, key_name))
        for arg_name, u_idx in user_input_bindings:
            lines.append(f"    let {sanitize_ident(arg_name)} = user_inputs[{u_idx}u64]")
        for entry in emitted_nodes:
            lines.extend(entry["lines"])
        lines.append("    let outputs = Vec.new<marrow_core.Tensor>()")
        for out_name in output_names:
            lines.append(f"    outputs.push({sanitize_ident(out_name)})")
        lines.append("    outputs")
        lines.append("}")
        lines.append("")
        return "\n".join(lines)

    chunk_size = 32
    chunks = [emitted_nodes[i : i + chunk_size] for i in range(0, len(emitted_nodes), chunk_size)]
    num_chunks = len(chunks)

    chunk_uses_ordered: list[list[str]] = []
    chunk_defs_ordered: list[list[str]] = []
    chunk_defs_sets: list[set[str]] = []
    chunk_uses_sets: list[set[str]] = []
    for chunk in chunks:
        c_defs: list[str] = []
        c_defs_set: set[str] = set()
        c_uses: list[str] = []
        c_uses_set: set[str] = set()
        for entry in chunk:
            for u_name in entry["uses"]:
                if u_name not in c_defs_set and u_name not in c_uses_set:
                    c_uses.append(u_name)
                    c_uses_set.add(u_name)
            for d_name in entry["defs"]:
                if d_name not in c_defs_set:
                    c_defs.append(d_name)
                    c_defs_set.add(d_name)
        chunk_uses_ordered.append(c_uses)
        chunk_defs_ordered.append(c_defs)
        chunk_defs_sets.append(c_defs_set)
        chunk_uses_sets.append(c_uses_set)

    weight_lookup_map = {arg_name: (kind_label, key_name) for arg_name, kind_label, key_name in weight_lookups}
    chunk_local_weights: list[list[str]] = [[] for _ in range(num_chunks)]
    chunk_local_weight_sets: list[set[str]] = [set() for _ in range(num_chunks)]
    forward_shared_weights: list[str] = []
    for arg_name, _kind_label, _key_name in weight_lookups:
        using_chunks = [ci for ci in range(num_chunks) if arg_name in chunk_uses_sets[ci]]
        if not using_chunks and arg_name not in output_name_set:
            continue
        if len(using_chunks) == 1 and arg_name not in output_name_set:
            ci = using_chunks[0]
            chunk_local_weights[ci].append(arg_name)
            chunk_local_weight_sets[ci].add(arg_name)
        else:
            forward_shared_weights.append(arg_name)

    chunk_live_ins: list[list[str]] = []
    chunk_live_outs: list[list[str]] = []
    for ci in range(num_chunks):
        live_in = [name for name in chunk_uses_ordered[ci] if name not in chunk_local_weight_sets[ci]]
        future_uses: set[str] = set(output_name_set)
        for c2 in range(ci + 1, num_chunks):
            future_uses.update(chunk_uses_sets[c2])
        live_out = [name for name in chunk_defs_ordered[ci] if name in future_uses]
        chunk_live_ins.append(live_in)
        chunk_live_outs.append(live_out)

        local_ws = chunk_local_weights[ci]
        if len(live_out) == 0:
            ret_type = "()"
        elif len(live_out) == 1:
            ret_type = "marrow_core.Tensor"
        else:
            ret_type = "Vec<marrow_core.Tensor>"

        params = ["    mut ctx: marrow_core.Context,"]
        if local_ws:
            params.append("    weights: Map<str, marrow_core.Tensor>,")
        for in_name in live_in:
            params.append(f"    {sanitize_ident(in_name)}: marrow_core.Tensor,")
        lines.append(f"fn forward_chunk_{ci}(")
        lines.extend(params)
        lines.append(f") -> {ret_type} needs {{ marrow_core.Backend }} fails {{ marrow_core.MarrowError }} {{")
        for w_name in local_ws:
            kind_label, key_name = weight_lookup_map[w_name]
            lines.extend(_emit_lookup_lines("    ", sanitize_ident(w_name), kind_label, key_name))
        for entry in chunks[ci]:
            lines.extend(entry["lines"])
        if len(live_out) == 1:
            lines.append(f"    {sanitize_ident(live_out[0])}")
        elif len(live_out) > 1:
            lines.append("    let _chunk_outputs = Vec.new<marrow_core.Tensor>()")
            for out_name in live_out:
                lines.append(f"    _chunk_outputs.push({sanitize_ident(out_name)})")
            lines.append("    _chunk_outputs")
        lines.append("}")
        lines.append("")

    lines.extend([
        "pub fn forward(",
        "    mut ctx: marrow_core.Context,",
        "    weights: Map<str, marrow_core.Tensor>,",
        "    user_inputs: [marrow_core.Tensor],",
        ") -> Vec<marrow_core.Tensor> needs { marrow_core.Backend } fails { marrow_core.MarrowError } {",
    ])
    for w_name in forward_shared_weights:
        kind_label, key_name = weight_lookup_map[w_name]
        lines.extend(_emit_lookup_lines("    ", sanitize_ident(w_name), kind_label, key_name))
    for arg_name, u_idx in user_input_bindings:
        lines.append(f"    let {sanitize_ident(arg_name)} = user_inputs[{u_idx}u64]")

    for ci in range(num_chunks):
        call_args = ["mut ctx"]
        if chunk_local_weights[ci]:
            call_args.append("weights")
        for in_name in chunk_live_ins[ci]:
            call_args.append(sanitize_ident(in_name))
        call_expr = f"forward_chunk_{ci}({', '.join(call_args)})?"
        live_out = chunk_live_outs[ci]
        if len(live_out) == 0:
            lines.append(f"    {call_expr}")
        elif len(live_out) == 1:
            lines.append(f"    let {sanitize_ident(live_out[0])} = {call_expr}")
        else:
            res_var = f"_chunk_res_{ci}"
            lines.append(f"    let {res_var} = {call_expr}")
            for out_idx, out_name in enumerate(live_out):
                lines.append(f"    let {sanitize_ident(out_name)} = {res_var}[{out_idx}u64]")

    lines.append("    let outputs = Vec.new<marrow_core.Tensor>()")
    for out_name in output_names:
        lines.append(f"    outputs.push({sanitize_ident(out_name)})")
    lines.append("    outputs")
    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate static Blood v2 AOT code from a .pt2 archive.")
    parser.add_argument("pt2_path", type=Path)
    parser.add_argument("output_blood", type=Path)
    parser.add_argument("--namespace", default="aot_model")
    parser.add_argument("--fold-weights", type=Path, default=None)
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--no-fold", action="store_true")
    args = parser.parse_args()

    try:
        with zipfile.ZipFile(args.pt2_path, "r") as archive:
            entries = [name for name in archive.namelist() if "/models/" in name and name.endswith(".json")]
            if not entries:
                print(f"error: missing model JSON inside .pt2 archive: {args.pt2_path}", file=sys.stderr)
                return 1
            model_json = json.loads(archive.read(entries[0]).decode("utf-8"))
            analysis = analyze_pt2_aot(args.pt2_path, model_json=model_json)
            if analysis["arena_has_symbolic_dims"]:
                print(
                    "warning: .pt2 graph contains symbolic dimensions; static arena size is a lower-bound estimate",
                    file=sys.stderr,
                )
            source = emit_static_blood_module(
                args.pt2_path,
                args.namespace,
                fold_conv_bn=not args.no_fold,
                model_json=model_json,
            )
            args.output_blood.parent.mkdir(parents=True, exist_ok=True)
            args.output_blood.write_text(source, encoding="utf-8")

            if args.fold_weights is not None:
                folds = find_conv_bn_folds(model_json) if not args.no_fold else []
                analysis["folded_safetensors"] = write_folded_safetensors(
                    args.pt2_path,
                    args.fold_weights,
                    folds,
                    archive=archive,
                )
    except FileNotFoundError:
        print(f"error: .pt2 file not found: {args.pt2_path}", file=sys.stderr)
        return 1
    except zipfile.BadZipFile:
        print(f"error: invalid .pt2 zip archive: {args.pt2_path}", file=sys.stderr)
        return 1
    except (ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"error: failed to process .pt2 archive {args.pt2_path}: {exc}", file=sys.stderr)
        return 1

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(analysis, indent=2), encoding="utf-8")

    print(json.dumps(analysis, indent=2))
    print(f"Generated static Blood AOT v2 module -> {args.output_blood} ({len(source)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
