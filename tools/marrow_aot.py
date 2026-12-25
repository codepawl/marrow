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


@dataclass
class ArenaPlan:
    naive_bytes: int
    arena_bytes: int
    savings_pct: float
    intermediate_count: int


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

    def tensor_bytes(name: str) -> int:
        meta = tensor_values.get(name, {})
        dims = [int(item.get("as_int", 1)) for item in meta.get("sizes", []) if "as_int" in item]
        if not dims:
            return 0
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
    return ArenaPlan(naive_bytes=naive, arena_bytes=peak, savings_pct=savings, intermediate_count=len(sizes))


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
    """Identify eligible eval-mode Conv2d + BatchNorm2d pairs (for all groups >= 1) for exact compile-time folding."""
    graph_module = model_json["graph_module"]
    signature = graph_module["signature"]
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
        bn_out = bn_outs[0]
        eps = float(bn_args.get("eps", ("float", 1e-5))[1] or 1e-5)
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


def write_folded_safetensors(pt2_path: Path, output_path: Path, folds: list[FoldSpec]) -> dict:
    """Apply exact Conv+BN weight/bias folding (including depthwise/grouped) and write `.safetensors`."""
    with zipfile.ZipFile(pt2_path, "r") as archive:
        model_entry = [name for name in archive.namelist() if "/models/" in name and name.endswith(".json")][0]
        prefix = model_entry.split("/")[0]
        weights_cfg_entry = [name for name in archive.namelist() if name.endswith("_weights_config.json")][0]
        weights_cfg = json.loads(archive.read(weights_cfg_entry).decode("utf-8"))["config"]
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

    dropped_keys: set[str] = set()
    for fold in folds:
        weight_shape, weight_blob, weight_dtype = tensors[fold.weight_param]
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
    return {"output_path": str(output_path), "folded_bn_layers": len(folds), "dropped_keys": len(dropped_keys), "bytes": offset + len(header_bytes) + 8}


def analyze_pt2_aot(pt2_path: Path) -> dict:
    """Inspect a `.pt2` archive and return Conv+BN folding and static arena stats."""
    with zipfile.ZipFile(pt2_path, "r") as archive:
        model_entry = [name for name in archive.namelist() if "/models/" in name and name.endswith(".json")][0]
        model_json = json.loads(archive.read(model_entry).decode("utf-8"))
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


def emit_static_blood_module(pt2_path: Path, namespace_name: str = "aot_model", fold_conv_bn: bool = True) -> str:
    """Emit a pure-Blood source file implementing topological forward pass with verified `marrow_core` signatures."""
    with zipfile.ZipFile(pt2_path, "r") as archive:
        model_entry = [name for name in archive.namelist() if "/models/" in name and name.endswith(".json")][0]
        model_json = json.loads(archive.read(model_entry).decode("utf-8"))

    graph_module = model_json["graph_module"]
    signature = graph_module["signature"]
    tensor_values = graph_module["graph"].get("tensor_values", {})
    nodes = graph_module["graph"]["nodes"]
    folds = find_conv_bn_folds(model_json) if fold_conv_bn else []
    arena = compute_static_arena_plan(model_json)
    use_counts = _collect_use_counts(nodes)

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

    lines = [
        f"/// Auto-generated static AOT v2 forward graph from {pt2_path.name} (marrow-aot).",
        f"/// Conv+BN folded: {len(folds)} | Static arena: {arena.arena_bytes} B vs {arena.naive_bytes} B naive ({arena.savings_pct:.1f}% saved).",
        f"namespace {namespace_name}",
        "",
        "pub fn forward(",
        "    mut ctx: marrow_core.Context,",
        "    weights: Map<str, marrow_core.Tensor>,",
        "    user_inputs: [marrow_core.Tensor],",
        ") -> Vec<marrow_core.Tensor> needs { marrow_core.Backend } fails { marrow_core.MarrowError } {",
    ]

    user_index = 0
    for spec in signature["input_specs"]:
        if "parameter" in spec:
            arg_name = spec["parameter"]["arg"]["name"]
            param_name = spec["parameter"]["parameter_name"]
            if param_name in dropped_params:
                continue
            ident = sanitize_ident(arg_name)
            lines.append(f'    let {ident} = weights.get("{param_name}") catch {{')
            lines.append(f'        NotFound => fail marrow_core.MarrowError.InvalidArchive {{ detail: "missing weight {param_name}" }}')
            lines.append("    }")
        elif "buffer" in spec:
            arg_name = spec["buffer"]["arg"]["name"]
            buffer_name = spec["buffer"]["buffer_name"]
            if buffer_name in dropped_params:
                continue
            ident = sanitize_ident(arg_name)
            lines.append(f'    let {ident} = weights.get("{buffer_name}") catch {{')
            lines.append(f'        NotFound => fail marrow_core.MarrowError.InvalidArchive {{ detail: "missing buffer {buffer_name}" }}')
            lines.append("    }")
        elif "tensor_constant" in spec:
            arg_name = spec["tensor_constant"]["arg"]["name"]
            constant_name = spec["tensor_constant"]["tensor_constant_name"]
            ident = sanitize_ident(arg_name)
            lines.append(f'    let {ident} = weights.get("{constant_name}") catch {{')
            lines.append(f'        NotFound => fail marrow_core.MarrowError.InvalidArchive {{ detail: "missing constant {constant_name}" }}')
            lines.append("    }")
        elif "user_input" in spec:
            arg_name = spec["user_input"]["arg"]["as_tensor"]["name"]
            ident = sanitize_ident(arg_name)
            lines.append(f"    let {ident} = user_inputs[{user_index}u64]")
            user_index += 1

    for fold in folds:
        bias_ident = sanitize_ident(fold.folded_bias_key)
        lines.append(f'    let {bias_ident} = weights.get("{fold.folded_bias_key}") catch {{')
        lines.append(f'        NotFound => fail marrow_core.MarrowError.InvalidArchive {{ detail: "missing folded bias {fold.folded_bias_key}" }}')
        lines.append("    }")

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

        if target == "linear.default":
            input_id = sanitize_ident(arg_map["input"][1])
            weight_id = sanitize_ident(arg_map["weight"][1])
            lines.append(f"    let {out_id} = ctx.linear({input_id}, {weight_id}, {opt_tensor_expr('bias')})?")
        elif target in ("convolution.default", "conv2d.default"):
            input_id = sanitize_ident(arg_map["input"][1])
            weight_id = sanitize_ident(arg_map["weight"][1])
            stride_vals = arg_map.get("stride", ("ints", [1, 1]))[1]
            pad_vals = arg_map.get("padding", ("ints", [0, 0]))[1]
            dilation_vals = arg_map.get("dilation", ("ints", [1, 1]))[1]
            transposed = bool(arg_map.get("transposed", ("bool", False))[1])
            out_pad_vals = arg_map.get("output_padding", ("ints", [0, 0]))[1]
            groups = int(arg_map.get("groups", ("int", 1))[1] or 1)
            fold = fold_by_conv.get(node_index)
            if fold is not None:
                bias_expr = f".Some({sanitize_ident(fold.folded_bias_key)})"
                out_id = sanitize_ident(fold.bn_out)
            else:
                bias_expr = opt_tensor_expr("bias")
            input_meta = tensor_values.get(arg_map["input"][1], {})
            input_rank = len(input_meta.get("sizes", [])) or 4
            if input_rank == 4 and not transposed:
                stride_h, stride_w = _pair_i64(stride_vals, 1)
                pad_h, pad_w = _pair_i64(pad_vals, 0)
                dil_h, dil_w = _pair_i64(dilation_vals, 1)
                lines.append(
                    f"    let {out_id} = ctx.conv2d({input_id}, {weight_id}, {bias_expr}, "
                    f"{stride_h}i64, {stride_w}i64, {pad_h}i64, {pad_w}i64, {dil_h}i64, {dil_w}i64, {groups}i64)?"
                )
            else:
                transposed_lit = "true" if transposed else "false"
                lines.append(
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
            idx_out = sanitize_ident(out_names[1]) if len(out_names) > 1 and out_names[1] is not None else f"_pool_idx_{node_index}"
            lines.append(
                f"    let ({out_id}, {idx_out}) = ctx.max_pool2d_with_indices({self_id}, "
                f"{kernel_h}u64, {kernel_w}u64, {stride_h}u64, {stride_w}u64, {pad_h}u64, {pad_w}u64)?"
            )
        elif target == "avg_pool2d.default":
            self_id = sanitize_ident(arg_map["self"][1])
            kernel_h, kernel_w = _pair_i64(arg_map.get("kernel_size", ("ints", [2, 2]))[1], 2)
            raw_stride = arg_map.get("stride", ("ints", []))[1]
            stride_h, stride_w = _pair_i64(raw_stride if raw_stride else [kernel_h, kernel_w], kernel_h)
            pad_h, pad_w = _pair_i64(arg_map.get("padding", ("ints", [0, 0]))[1], 0)
            lines.append(
                f"    let {out_id} = ctx.avg_pool2d({self_id}, "
                f"{kernel_h}u64, {kernel_w}u64, {stride_h}u64, {stride_w}u64, {pad_h}u64, {pad_w}u64)?"
            )
        elif target == "_adaptive_avg_pool2d.default":
            self_id = sanitize_ident(arg_map["self"][1])
            out_h, out_w = _pair_i64(arg_map.get("output_size", ("ints", [1, 1]))[1], 1)
            lines.append(f"    let {out_id} = ctx.adaptive_avg_pool2d({self_id}, {out_h}u64, {out_w}u64)?")
        elif target == "adaptive_avg_pool1d.default":
            self_id = sanitize_ident(arg_map["self"][1])
            out_len = arg_map.get("output_size", ("ints", [1]))[1][0]
            lines.append(f"    let {out_id} = ctx.adaptive_avg_pool1d({self_id}, {out_len}u64)?")
        elif target == "mean.default":
            lines.append(f"    let {out_id} = ctx.mean_all({sanitize_ident(arg_map['self'][1])})?")
        elif target == "mean.dim":
            self_id = sanitize_ident(arg_map["self"][1])
            dim_vals = arg_map.get("dim", ("ints", [-1]))[1]
            keepdim = "true" if arg_map.get("keepdim", ("bool", False))[1] else "false"
            lines.append(f"    let {out_id} = ctx.mean_dims({self_id}, {_format_i64_list(dim_vals)}, {keepdim})?")
        elif target == "sum.dim_IntList":
            self_id = sanitize_ident(arg_map["self"][1])
            dim_vals = arg_map.get("dim", ("ints", [-1]))[1]
            keepdim = "true" if arg_map.get("keepdim", ("bool", False))[1] else "false"
            lines.append(f"    let {out_id} = ctx.sum_dims({self_id}, {_format_i64_list(dim_vals)}, {keepdim})?")
        elif target in ("view.default", "reshape.default"):
            self_id = sanitize_ident(arg_map["self"][1])
            size_vals = arg_map.get("size", arg_map.get("shape", ("ints", [])))[1]
            contig_id = f"_ctg_{node_index}"
            lines.append(f"    let {contig_id} = ctx.contiguous({self_id})?")
            lines.append(f"    let {out_id} = ctx.view_i64({contig_id}, {_format_i64_list(size_vals)})?")
        elif target == "permute.default":
            self_id = sanitize_ident(arg_map["self"][1])
            dim_vals = arg_map["dims"][1]
            lines.append(f"    let {out_id} = ctx.permute({self_id}, {_format_i64_list(dim_vals)})?")
        elif target in ("transpose.int", "transpose.default"):
            self_id = sanitize_ident(arg_map["self"][1])
            dim0 = int(arg_map.get("dim0", ("int", 0))[1])
            dim1 = int(arg_map.get("dim1", ("int", 1))[1])
            lines.append(f"    let {out_id} = ctx.transpose({self_id}, {dim0}i64, {dim1}i64)?")
        elif target == "expand.default":
            self_id = sanitize_ident(arg_map["self"][1])
            size_vals = [abs(int(axis_value)) for axis_value in arg_map["size"][1]]
            lines.append(f"    let {out_id} = ctx.expand({self_id}, {_format_u64_list(size_vals)})?")
        elif target == "repeat.default":
            self_id = sanitize_ident(arg_map["self"][1])
            rep_vals = [int(axis_value) for axis_value in arg_map["repeats"][1]]
            lines.append(f"    let {out_id} = ctx.repeat_tensor({self_id}, {_format_u64_list(rep_vals)})?")
        elif target in ("squeeze.dim", "squeeze.default"):
            self_id = sanitize_ident(arg_map["self"][1])
            dim_val = int(arg_map.get("dim", ("int", 0))[1])
            lines.append(f"    let {out_id} = ctx.squeeze({self_id}, {dim_val}i64)?")
        elif target == "squeeze.dims":
            self_id = sanitize_ident(arg_map["self"][1])
            dim_vals = arg_map.get("dim", ("ints", []))[1]
            lines.append(f"    let {out_id} = ctx.squeeze_dims({self_id}, {_format_i64_list(dim_vals)})?")
        elif target == "unsqueeze.default":
            self_id = sanitize_ident(arg_map["self"][1])
            dim_val = int(arg_map.get("dim", ("int", 0))[1])
            lines.append(f"    let {out_id} = ctx.unsqueeze({self_id}, {dim_val}i64)?")
        elif target in ("select.int", "select.default"):
            self_id = sanitize_ident(arg_map["self"][1])
            dim_val = int(arg_map.get("dim", ("int", 0))[1])
            sel_index = int(arg_map.get("index", ("int", 0))[1])
            lines.append(f"    let {out_id} = ctx.select_int({self_id}, {dim_val}i64, {sel_index}i64)?")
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
            lines.append(f"    let {meta_var} = ctx.resolve_meta({self_id})?")
            lines.append(f"    let {dim_var} = marrow_core.normalize_dim({dim_val}i64, {meta_var}.rank)?")
            lines.append(f"    let {len_var} = {meta_var}.shape[{dim_var}].to_i64()")
            lines.append(f"    let {end_var} = if {end_raw}i64 > {len_var} {{ {len_var} }} else {{ {end_raw}i64 }}")
            lines.append(f"    let {out_id} = ctx.slice_dim({self_id}, {dim_val}i64, {start_val}i64, {end_var}, {step_val}i64)?")
        elif target == "cat.default":
            tensor_names = arg_map["tensors"][1]
            dim_val = int(arg_map.get("dim", ("int", 0))[1])
            elems = ", ".join(sanitize_ident(name) for name in tensor_names)
            lines.append(f"    let {out_id} = ctx.cat([{elems}], {dim_val}i64)?")
        elif target == "clone.default":
            lines.append(f"    let {out_id} = ctx.clone_tensor({sanitize_ident(arg_map['self'][1])})?")
        elif target == "alias.default":
            lines.append(f"    let {out_id} = ctx.alias_tensor({sanitize_ident(arg_map['self'][1])})?")
        elif target == "_to_copy.default":
            self_id = sanitize_ident(arg_map["self"][1])
            dtype_entry = arg_map.get("dtype", ("none", None))
            if dtype_entry[0] == "int":
                dtype_name = _pt2_dtype_name(int(dtype_entry[1]))
                lines.append(f"    let {out_id} = ctx.to_dtype({self_id}, marrow_core.DType.{dtype_name})?")
            else:
                lines.append(f"    let {out_id} = ctx.clone_tensor({self_id})?")
        elif target == "addmm.default":
            bias_id = sanitize_ident(arg_map["self"][1])
            mat1_id = sanitize_ident(arg_map["mat1"][1])
            mat2_id = sanitize_ident(arg_map["mat2"][1])
            beta = float(arg_map.get("beta", ("float", 1.0))[1] or 1.0)
            alpha = float(arg_map.get("alpha", ("float", 1.0))[1] or 1.0)
            lines.append(f"    let {out_id} = ctx.addmm({bias_id}, {mat1_id}, {mat2_id}, {beta}f32, {alpha}f32)?")
        elif target == "mm.default":
            lines.append(f"    let {out_id} = ctx.mm({sanitize_ident(arg_map['self'][1])}, {sanitize_ident(arg_map['mat2'][1])})?")
        elif target == "bmm.default":
            lines.append(f"    let {out_id} = ctx.bmm({sanitize_ident(arg_map['self'][1])}, {sanitize_ident(arg_map['mat2'][1])})?")
        elif target == "matmul.default":
            lines.append(f"    let {out_id} = ctx.matmul({sanitize_ident(arg_map['self'][1])}, {sanitize_ident(arg_map['other'][1])})?")
        elif target in ("relu.default", "silu.default", "sigmoid.default", "tanh.default", "neg.default", "sqrt.default", "rsqrt.default", "exp.default", "abs.default"):
            op_name = target.split(".")[0]
            lines.append(f"    let {out_id} = ctx.{op_name}({sanitize_ident(arg_map['self'][1])})?")
        elif target == "gelu.default":
            approx = "true" if arg_map.get("approximate", ("str", "none"))[1] == "tanh" else "false"
            lines.append(f"    let {out_id} = ctx.gelu({sanitize_ident(arg_map['self'][1])}, {approx})?")
        elif target == "_softmax.default":
            dim_val = int(arg_map.get("dim", ("int", -1))[1])
            lines.append(f"    let {out_id} = ctx.softmax({sanitize_ident(arg_map['self'][1])}, {dim_val}i64)?")
        elif target == "_log_softmax.default":
            dim_val = int(arg_map.get("dim", ("int", -1))[1])
            lines.append(f"    let {out_id} = ctx.log_softmax({sanitize_ident(arg_map['self'][1])}, {dim_val}i64)?")
        elif target == "embedding.default":
            lines.append(f"    let {out_id} = ctx.embedding({sanitize_ident(arg_map['weight'][1])}, {sanitize_ident(arg_map['indices'][1])})?")
        elif target == "rms_norm.default":
            input_id = sanitize_ident(arg_map["input"][1])
            eps = float(arg_map.get("eps", ("float", 1e-6))[1] or 1e-6)
            lines.append(f"    let {out_id} = ctx.rms_norm({input_id}, {opt_tensor_expr('weight')}, {eps}f32)?")
        elif target in ("native_layer_norm.default", "layer_norm.default"):
            input_id = sanitize_ident(arg_map["input"][1])
            eps = float(arg_map.get("eps", ("float", 1e-5))[1] or 1e-5)
            extra_used = any(name is not None and use_counts.get(name, 0) > 0 for name in out_names[1:])
            if extra_used:
                mean_id = sanitize_ident(out_names[1]) if len(out_names) > 1 and out_names[1] else f"_ln_m_{node_index}"
                rstd_id = sanitize_ident(out_names[2]) if len(out_names) > 2 and out_names[2] else f"_ln_r_{node_index}"
                lines.append(f"    let ({out_id}, {mean_id}, {rstd_id}) = ctx.native_layer_norm({input_id}, {opt_tensor_expr('weight')}, {opt_tensor_expr('bias')}, {eps}f32)?")
            else:
                lines.append(f"    let {out_id} = ctx.layer_norm({input_id}, {opt_tensor_expr('weight')}, {opt_tensor_expr('bias')}, {eps}f32)?")
        elif target == "native_group_norm.default":
            input_id = sanitize_ident(arg_map["input"][1])
            batch = int(arg_map.get("N", ("int", 1))[1])
            channels = int(arg_map.get("C", ("int", 1))[1])
            spatial = int(arg_map.get("HxW", ("int", 1))[1])
            groups = int(arg_map.get("group", ("int", 1))[1])
            eps = float(arg_map.get("eps", ("float", 1e-5))[1] or 1e-5)
            mean_id = sanitize_ident(out_names[1]) if len(out_names) > 1 and out_names[1] else f"_gn_m_{node_index}"
            rstd_id = sanitize_ident(out_names[2]) if len(out_names) > 2 and out_names[2] else f"_gn_r_{node_index}"
            lines.append(
                f"    let ({out_id}, {mean_id}, {rstd_id}) = ctx.native_group_norm("
                f"{input_id}, {opt_tensor_expr('weight')}, {opt_tensor_expr('bias')}, "
                f"{batch}u64, {channels}u64, {spatial}u64, {groups}u64, {eps}f32)?"
            )
        elif target in ("_native_batch_norm_legit_no_training.default", "_native_batch_norm_legit.default"):
            input_id = sanitize_ident(arg_map["input"][1])
            training = "true" if (target == "_native_batch_norm_legit.default" and arg_map.get("training", ("bool", False))[1]) else "false"
            eps = float(arg_map.get("eps", ("float", 1e-5))[1] or 1e-5)
            sm_id = sanitize_ident(out_names[1]) if len(out_names) > 1 and out_names[1] else f"_bn_m_{node_index}"
            sr_id = sanitize_ident(out_names[2]) if len(out_names) > 2 and out_names[2] else f"_bn_r_{node_index}"
            lines.append(
                f"    let ({out_id}, {sm_id}, {sr_id}) = ctx.native_batch_norm("
                f"{input_id}, {opt_tensor_expr('weight')}, {opt_tensor_expr('bias')}, "
                f"{opt_tensor_expr('running_mean')}, {opt_tensor_expr('running_var')}, {training}, {eps}f32)?"
            )
        elif target == "scaled_dot_product_attention.default":
            query_id = sanitize_ident(arg_map["query"][1])
            key_id = sanitize_ident(arg_map["key"][1])
            value_id = sanitize_ident(arg_map["value"][1])
            mask_expr = opt_tensor_expr("attn_mask")
            is_causal = "true" if arg_map.get("is_causal", ("bool", False))[1] else "false"
            scale_entry = arg_map.get("scale", ("none", None))
            scale_val = float(scale_entry[1]) if scale_entry[0] == "float" else -1.0
            lines.append(f"    let {out_id} = ctx.sdpa_masked({query_id}, {key_id}, {value_id}, {mask_expr}, {is_causal}, {scale_val}f32)?")
        elif target == "upsample_bilinear2d.vec":
            input_entry = arg_map.get("input", arg_map.get("self"))
            self_id = sanitize_ident(input_entry[1])
            out_h, out_w = _pair_i64(arg_map.get("output_size", ("ints", [0, 0]))[1], 0)
            align_corners = "true" if arg_map.get("align_corners", ("bool", False))[1] else "false"
            lines.append(f"    let {out_id} = ctx.upsample_bilinear2d({self_id}, {out_h}u64, {out_w}u64, {align_corners})?")
        elif target == "upsample_nearest2d.vec":
            input_entry = arg_map.get("input", arg_map.get("self"))
            self_id = sanitize_ident(input_entry[1])
            out_h, out_w = _pair_i64(arg_map.get("output_size", ("ints", [0, 0]))[1], 0)
            lines.append(f"    let {out_id} = ctx.upsample_nearest2d({self_id}, {out_h}u64, {out_w}u64)?")
        elif target == "constant_pad_nd.default":
            self_id = sanitize_ident(arg_map["self"][1])
            pad_vals = arg_map.get("pad", ("ints", []))[1]
            fill_val = float(arg_map.get("value", ("float", 0.0))[1] or 0.0)
            lines.append(f"    let {out_id} = ctx.constant_pad_nd({self_id}, {_format_i64_list(pad_vals)}, {fill_val}f32)?")
        elif target == "where.self":
            cond_id = sanitize_ident(arg_map["condition"][1])
            lhs_id = sanitize_ident(arg_map["self"][1])
            rhs_id = sanitize_ident(arg_map["other"][1])
            lines.append(f"    let {out_id} = ctx.where_self({cond_id}, {lhs_id}, {rhs_id})?")
        elif target == "pow.Tensor_Scalar":
            self_id = sanitize_ident(arg_map["self"][1])
            exponent = float(arg_map.get("exponent", ("float", 1.0))[1] or 1.0)
            lines.append(f"    let {out_id} = ctx.pow_scalar({self_id}, {exponent}f32)?")
        elif target == "scalar_tensor.default":
            scalar_val = float(arg_map.get("s", ("float", 0.0))[1] or 0.0)
            lines.append(f"    let {out_id} = ctx.scalar_tensor_f32({scalar_val}f32, false)?")
        elif target in ("add.Tensor", "sub.Tensor", "mul.Tensor", "div.Tensor"):
            op_name = target.split(".")[0]
            lhs_id = sanitize_ident(arg_map["self"][1])
            other = arg_map["other"]
            if other[0] == "tensor":
                lines.append(f"    let {out_id} = ctx.{op_name}({lhs_id}, {sanitize_ident(other[1])})?")
            else:
                lines.append(f"    let {out_id} = ctx.{op_name}_scalar({lhs_id}, {float(other[1])}f32)?")
        elif target in ("add.Scalar", "sub.Scalar", "mul.Scalar", "div.Scalar"):
            op_name = target.split(".")[0]
            lhs_id = sanitize_ident(arg_map["self"][1])
            lines.append(f"    let {out_id} = ctx.{op_name}_scalar({lhs_id}, {float(arg_map['other'][1])}f32)?")
        else:
            raise ValueError(f"marrow-aot v2 does not yet lower target: {target}")

    lines.append("    let outputs = Vec.new<marrow_core.Tensor>()")
    for spec in signature["output_specs"]:
        if "user_output" in spec and "as_tensor" in spec["user_output"]["arg"]:
            out_id = sanitize_ident(spec["user_output"]["arg"]["as_tensor"]["name"])
            lines.append(f"    outputs.push({out_id})")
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

    analysis = analyze_pt2_aot(args.pt2_path)
    source = emit_static_blood_module(args.pt2_path, args.namespace, fold_conv_bn=not args.no_fold)
    args.output_blood.parent.mkdir(parents=True, exist_ok=True)
    args.output_blood.write_text(source, encoding="utf-8")

    if args.fold_weights is not None:
        with zipfile.ZipFile(args.pt2_path, "r") as archive:
            model_entry = [name for name in archive.namelist() if "/models/" in name and name.endswith(".json")][0]
            model_json = json.loads(archive.read(model_entry).decode("utf-8"))
        folds = find_conv_bn_folds(model_json) if not args.no_fold else []
        analysis["folded_safetensors"] = write_folded_safetensors(args.pt2_path, args.fold_weights, folds)

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(analysis, indent=2), encoding="utf-8")

    print(json.dumps(analysis, indent=2))
    print(f"Generated static Blood AOT v2 module -> {args.output_blood} ({len(source)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
