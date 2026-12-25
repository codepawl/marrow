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
    if "as_tensor" in argument:
        return ("tensor", argument["as_tensor"]["name"])
    if "as_ints" in argument:
        return ("ints", [int(value) for value in argument["as_ints"]])
    if "as_int" in argument:
        return ("int", int(argument["as_int"]))
    if "as_float" in argument:
        return ("float", float(argument["as_float"]))
    if "as_bool" in argument:
        return ("bool", bool(argument["as_bool"]))
    if "as_string" in argument:
        return ("str", str(argument["as_string"]))
    if "as_none" in argument:
        return ("none", None)
    return ("other", None)


def strip_aten_prefix(target: str) -> str:
    for prefix in ("torch.ops.aten.", "aten."):
        if target.startswith(prefix):
            return target[len(prefix):]
    return target


def align_up_256(size: int) -> int:
    return (size + 255) & ~255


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
        dtype = int(meta.get("dtype", 6))
        elem_size = 8 if dtype in (4, 7) else (2 if dtype in (5, 15) else (1 if dtype in (1, 11) else 4))
        return align_up_256(numel * elem_size)

    for step_idx, node in enumerate(nodes):
        for item in node.get("inputs", []):
            kind, val = extract_arg_value(item["arg"])
            if kind == "tensor" and val in defs:
                last_use[val] = step_idx
            elif "as_tensors" in item["arg"]:
                for t_ref in item["arg"]["as_tensors"]:
                    t_name = t_ref["name"]
                    if t_name in defs:
                        last_use[t_name] = step_idx
        for out_item in node.get("outputs", []):
            if "as_tensor" in out_item:
                name = out_item["as_tensor"]["name"]
                if name not in static_names:
                    defs[name] = step_idx
                    last_use[name] = step_idx
                    sizes[name] = tensor_bytes(name)

    for out_name in output_names:
        if out_name in defs:
            last_use[out_name] = len(nodes)

    naive = sum(sizes.values())
    order = sorted(defs.keys(), key=lambda name: (defs[name], -sizes[name]))
    # List of (end_step, start_offset, end_offset)
    active: list[tuple[int, int, int]] = []
    peak = 0
    for name in order:
        sz = sizes[name]
        if sz == 0:
            continue
        start = defs[name]
        end = last_use[name]
        active = [item for item in active if item[0] >= start]
        used_ranges = sorted((item[1], item[2]) for item in active)
        cursor = 0
        for rng_start, rng_end in used_ranges:
            if cursor + sz <= rng_start:
                break
            if rng_end > cursor:
                cursor = rng_end
        placed_end = cursor + sz
        if placed_end > peak:
            peak = placed_end
        active.append((end, cursor, placed_end))

    savings = ((naive - peak) / naive * 100.0) if naive > 0 else 0.0
    return ArenaPlan(naive_bytes=naive, arena_bytes=peak, savings_pct=savings, intermediate_count=len(sizes))


@dataclass
class FoldSpec:
    conv_idx: int
    bn_idx: int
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
    """Identify eligible eval-mode Conv2d + BatchNorm2d pairs for exact compile-time weight folding."""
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
            kind, val = extract_arg_value(item["arg"])
            if kind == "tensor":
                use_counts[val] = use_counts.get(val, 0) + 1
            elif "as_tensors" in item["arg"]:
                for t_ref in item["arg"]["as_tensors"]:
                    t_name = t_ref["name"]
                    use_counts[t_name] = use_counts.get(t_name, 0) + 1

    folds: list[FoldSpec] = []
    conv_targets = {"convolution.default", "conv2d.default"}
    bn_targets = {"batch_norm.default", "_native_batch_norm_legit_no_training.default", "native_batch_norm.default"}

    for node_index in range(len(nodes) - 1):
        conv_node = nodes[node_index]
        conv_tgt = strip_aten_prefix(conv_node["target"])
        if conv_tgt not in conv_targets:
            continue
        if not conv_node.get("outputs") or "as_tensor" not in conv_node["outputs"][0]:
            continue
        conv_out = conv_node["outputs"][0]["as_tensor"]["name"]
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
        groups = int(conv_args.get("groups", ("int", 1))[1] or 1)
        if groups != 1:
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
        if not bn_node.get("outputs") or "as_tensor" not in bn_node["outputs"][0]:
            continue
        bn_out = bn_node["outputs"][0]["as_tensor"]["name"]
        eps = float(bn_args.get("eps", ("float", 1e-5))[1] or 1e-5)
        w_param = arg_to_param[weight_arg[1]]
        folds.append(
            FoldSpec(
                conv_idx=node_index,
                bn_idx=node_index + 1,
                conv_out=conv_out,
                bn_out=bn_out,
                weight_param=w_param,
                bias_param=arg_to_param[bias_arg[1]] if bias_arg[0] == "tensor" else None,
                bn_weight_param=bn_w_param,
                bn_bias_param=bn_b_param,
                bn_mean_buffer=arg_to_param[mean_arg[1]],
                bn_var_buffer=arg_to_param[var_arg[1]],
                eps=eps,
                folded_bias_key=f"{w_param}.__folded_bn_bias",
            )
        )
    return folds


def _read_f32_list(blob: bytes) -> list[float]:
    count = len(blob) // 4
    return list(struct.unpack_from(f"<{count}f", blob, 0))


def _write_f32_list(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def write_folded_safetensors(pt2_path: Path, output_path: Path, folds: list[FoldSpec]) -> dict:
    """Apply exact Conv+BN weight/bias folding and write a compact `.safetensors` file."""
    with zipfile.ZipFile(pt2_path, "r") as archive:
        model_entry = [name for name in archive.namelist() if "/models/" in name and name.endswith(".json")][0]
        prefix = model_entry.split("/")[0]
        weights_cfg_entry = [name for name in archive.namelist() if name.endswith("_weights_config.json")][0]
        weights_cfg = json.loads(archive.read(weights_cfg_entry).decode("utf-8"))["config"]
        tensors: dict[str, tuple[list[int], bytes]] = {}
        for name, entry in weights_cfg.items():
            blob = archive.read(f"{prefix}/data/weights/{entry['path_name']}")
            shape = [int(dim["as_int"]) for dim in entry["tensor_meta"]["sizes"]]
            tensors[name] = (shape, blob)

    dropped_keys: set[str] = set()
    for fold in folds:
        w_shape, w_blob = tensors[fold.weight_param]
        out_ch = w_shape[0]
        kernel_elems = len(w_blob) // (4 * out_ch)
        weights = _read_f32_list(w_blob)
        means = _read_f32_list(tensors[fold.bn_mean_buffer][1])
        variances = _read_f32_list(tensors[fold.bn_var_buffer][1])
        gammas = _read_f32_list(tensors[fold.bn_weight_param][1]) if fold.bn_weight_param else [1.0] * out_ch
        betas = _read_f32_list(tensors[fold.bn_bias_param][1]) if fold.bn_bias_param else [0.0] * out_ch
        conv_bias = _read_f32_list(tensors[fold.bias_param][1]) if fold.bias_param else [0.0] * out_ch

        new_weights = [0.0] * len(weights)
        new_bias = [0.0] * out_ch
        for ch in range(out_ch):
            scale = gammas[ch] / math.sqrt(variances[ch] + fold.eps)
            base = ch * kernel_elems
            for offset in range(kernel_elems):
                new_weights[base + offset] = weights[base + offset] * scale
            new_bias[ch] = (conv_bias[ch] - means[ch]) * scale + betas[ch]

        tensors[fold.weight_param] = (w_shape, _write_f32_list(new_weights))
        tensors[fold.folded_bias_key] = ([out_ch], _write_f32_list(new_bias))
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
        shape, blob = tensors[name]
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + len(blob)]}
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


def emit_static_blood_module(pt2_path: Path, namespace_name: str = "aot_model", fold_conv_bn: bool = True) -> str:
    """Emit a pure-Blood source file implementing topological forward pass for supported `.pt2` ops."""
    with zipfile.ZipFile(pt2_path, "r") as archive:
        model_entry = [name for name in archive.namelist() if "/models/" in name and name.endswith(".json")][0]
        model_json = json.loads(archive.read(model_entry).decode("utf-8"))

    graph_module = model_json["graph_module"]
    signature = graph_module["signature"]
    nodes = graph_module["graph"]["nodes"]
    folds = find_conv_bn_folds(model_json) if fold_conv_bn else []
    arena = compute_static_arena_plan(model_json)

    fold_by_conv = {fold.conv_idx: fold for fold in folds}
    skip_bn_idxs = {fold.bn_idx for fold in folds}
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
        elif "user_input" in spec:
            arg_name = spec["user_input"]["arg"]["as_tensor"]["name"]
            ident = sanitize_ident(arg_name)
            lines.append(f"    let {ident} = user_inputs[{user_index}u64]")
            user_index += 1

    for fold in folds:
        b_ident = sanitize_ident(fold.folded_bias_key)
        lines.append(f'    let {b_ident} = weights.get("{fold.folded_bias_key}") catch {{')
        lines.append(f'        NotFound => fail marrow_core.MarrowError.InvalidArchive {{ detail: "missing folded bias {fold.folded_bias_key}" }}')
        lines.append("    }")

    for node_index, node in enumerate(nodes):
        if node_index in skip_bn_idxs:
            continue
        target = strip_aten_prefix(node["target"])
        arg_map = {item["name"]: extract_arg_value(item["arg"]) for item in node.get("inputs", [])}
        out_name = node["outputs"][0]["as_tensor"]["name"]
        out_id = sanitize_ident(out_name)

        if target == "linear.default":
            inp_id = sanitize_ident(arg_map["input"][1])
            weight_id = sanitize_ident(arg_map["weight"][1])
            bias_entry = arg_map.get("bias", ("none", None))
            bias_expr = f".Some({sanitize_ident(bias_entry[1])})" if bias_entry[0] == "tensor" else ".None"
            lines.append(f"    let {out_id} = ctx.linear({inp_id}, {weight_id}, {bias_expr})?")
        elif target in ("convolution.default", "conv2d.default"):
            inp_id = sanitize_ident(arg_map["input"][1])
            weight_id = sanitize_ident(arg_map["weight"][1])
            stride = arg_map.get("stride", ("ints", [1, 1]))[1]
            padding = arg_map.get("padding", ("ints", [0, 0]))[1]
            dilation = arg_map.get("dilation", ("ints", [1, 1]))[1]
            groups = int(arg_map.get("groups", ("int", 1))[1] or 1)
            fold = fold_by_conv.get(node_index)
            if fold is not None:
                bias_expr = f".Some({sanitize_ident(fold.folded_bias_key)})"
                out_id = sanitize_ident(fold.bn_out)
            else:
                bias_entry = arg_map.get("bias", ("none", None))
                bias_expr = f".Some({sanitize_ident(bias_entry[1])})" if bias_entry[0] == "tensor" else ".None"
            s_pair = f"[{stride[0]}u64, {stride[1] if len(stride) > 1 else stride[0]}u64]"
            p_pair = f"[{padding[0]}u64, {padding[1] if len(padding) > 1 else padding[0]}u64]"
            d_pair = f"[{dilation[0]}u64, {dilation[1] if len(dilation) > 1 else dilation[0]}u64]"
            lines.append(f"    let {out_id} = ctx.conv2d({inp_id}, {weight_id}, {bias_expr}, {s_pair}, {p_pair}, {d_pair}, {groups}u64)?")
        elif target in ("max_pool2d.default", "max_pool2d_with_indices.default"):
            self_id = sanitize_ident(arg_map["self"][1])
            k_sz = arg_map.get("kernel_size", ("ints", [2, 2]))[1]
            stride = arg_map.get("stride", ("ints", k_sz))[1] or k_sz
            padding = arg_map.get("padding", ("ints", [0, 0]))[1]
            k_pair = f"[{k_sz[0]}u64, {k_sz[1] if len(k_sz) > 1 else k_sz[0]}u64]"
            s_pair = f"[{stride[0]}u64, {stride[1] if len(stride) > 1 else stride[0]}u64]"
            p_pair = f"[{padding[0]}u64, {padding[1] if len(padding) > 1 else padding[0]}u64]"
            lines.append(f"    let {out_id} = ctx.max_pool2d({self_id}, {k_pair}, {s_pair}, {p_pair})?")
        elif target == "mean.dim":
            self_id = sanitize_ident(arg_map["self"][1])
            dims_list = ", ".join(f"{axis_value}i64" for axis_value in arg_map.get("dim", ("ints", [-1]))[1])
            keepdim = "true" if arg_map.get("keepdim", ("bool", False))[1] else "false"
            lines.append(f"    let {out_id} = ctx.mean_dim({self_id}, [{dims_list}], {keepdim})?")
        elif target in ("view.default", "reshape.default"):
            self_id = sanitize_ident(arg_map["self"][1])
            dims_list = ", ".join(f"{axis_value}i64" for axis_value in arg_map.get("size", arg_map.get("shape", ("ints", [])))[1])
            lines.append(f"    let {out_id} = ctx.reshape({self_id}, [{dims_list}])?")
        elif target == "permute.default":
            self_id = sanitize_ident(arg_map["self"][1])
            dims_list = ", ".join(f"{axis_value}i64" for axis_value in arg_map["dims"][1])
            lines.append(f"    let {out_id} = ctx.permute({self_id}, [{dims_list}])?")
        elif target == "addmm.default":
            bias_id = sanitize_ident(arg_map["self"][1])
            mat1_id = sanitize_ident(arg_map["mat1"][1])
            mat2_id = sanitize_ident(arg_map["mat2"][1])
            beta = float(arg_map.get("beta", ("float", 1.0))[1] or 1.0)
            alpha = float(arg_map.get("alpha", ("float", 1.0))[1] or 1.0)
            lines.append(f"    let {out_id} = ctx.addmm({bias_id}, {mat1_id}, {mat2_id}, {beta}f32, {alpha}f32)?")
        elif target == "relu.default":
            lines.append(f"    let {out_id} = ctx.relu({sanitize_ident(arg_map['self'][1])})?")
        elif target == "silu.default":
            lines.append(f"    let {out_id} = ctx.silu({sanitize_ident(arg_map['self'][1])})?")
        elif target == "gelu.default":
            approx = "true" if arg_map.get("approximate", ("str", "none"))[1] == "tanh" else "false"
            lines.append(f"    let {out_id} = ctx.gelu({sanitize_ident(arg_map['self'][1])}, {approx})?")
        elif target == "neg.default":
            lines.append(f"    let {out_id} = ctx.neg({sanitize_ident(arg_map['self'][1])})?")
        elif target == "sqrt.default":
            lines.append(f"    let {out_id} = ctx.sqrt({sanitize_ident(arg_map['self'][1])})?")
        elif target == "embedding.default":
            w_id = sanitize_ident(arg_map["weight"][1])
            idx_id = sanitize_ident(arg_map["indices"][1])
            lines.append(f"    let {out_id} = ctx.embedding({w_id}, {idx_id})?")
        elif target == "rms_norm.default":
            inp_id = sanitize_ident(arg_map["input"][1])
            w_entry = arg_map.get("weight", ("none", None))
            w_expr = f".Some({sanitize_ident(w_entry[1])})" if w_entry[0] == "tensor" else ".None"
            eps = float(arg_map.get("eps", ("float", 1e-6))[1] or 1e-6)
            lines.append(f"    let {out_id} = ctx.rms_norm({inp_id}, {w_expr}, {eps}f32)?")
        elif target in ("native_layer_norm.default", "layer_norm.default"):
            inp_id = sanitize_ident(arg_map["input"][1])
            w_entry = arg_map.get("weight", ("none", None))
            b_entry = arg_map.get("bias", ("none", None))
            w_expr = f".Some({sanitize_ident(w_entry[1])})" if w_entry[0] == "tensor" else ".None"
            b_expr = f".Some({sanitize_ident(b_entry[1])})" if b_entry[0] == "tensor" else ".None"
            eps = float(arg_map.get("eps", ("float", 1e-5))[1] or 1e-5)
            lines.append(f"    let {out_id} = ctx.layer_norm({inp_id}, {w_expr}, {b_expr}, {eps}f32)?")
        elif target == "scaled_dot_product_attention.default":
            q_id = sanitize_ident(arg_map["query"][1])
            k_id = sanitize_ident(arg_map["key"][1])
            v_id = sanitize_ident(arg_map["value"][1])
            is_causal = "true" if arg_map.get("is_causal", ("bool", False))[1] else "false"
            lines.append(f"    let {out_id} = ctx.sdpa({q_id}, {k_id}, {v_id}, {is_causal})?")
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
        elif target == "mm.default":
            lhs_id = sanitize_ident(arg_map["self"][1])
            rhs_id = sanitize_ident(arg_map["mat2"][1])
            lines.append(f"    let {out_id} = ctx.mm({lhs_id}, {rhs_id})?")
        else:
            raise ValueError(f"marrow-aot v2 does not yet lower target: {target}")

    lines.append("    let outputs = Vec.new<marrow_core.Tensor>()")
    for spec in signature["output_specs"]:
        if "user_output" in spec:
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
