"""Static AOT Blood code generator (`marrow-aot`) compiling `.pt2` graphs with zero JSON dispatch."""

from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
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
    if "as_none" in argument:
        return ("none", None)
    return ("other", None)


def emit_static_blood_module(pt2_path: Path, namespace_name: str = "aot_model") -> str:
    """Emit a pure-Blood source file implementing topological forward pass for supported `.pt2` ops."""
    with zipfile.ZipFile(pt2_path, "r") as archive:
        model_entry = [name for name in archive.namelist() if "/models/" in name and name.endswith(".json")][0]
        model_json = json.loads(archive.read(model_entry).decode("utf-8"))

    graph_module = model_json["graph_module"]
    signature = graph_module["signature"]
    nodes = graph_module["graph"]["nodes"]

    lines = [
        f"/// Auto-generated static AOT forward graph from {pt2_path.name} (marrow-aot).",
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
            ident = sanitize_ident(arg_name)
            lines.append(f'    let {ident} = weights.get("{param_name}") catch {{')
            lines.append(f'        NotFound => fail marrow_core.MarrowError.InvalidArchive {{ detail: "missing weight {param_name}" }}')
            lines.append("    }")
        elif "buffer" in spec:
            arg_name = spec["buffer"]["arg"]["name"]
            buffer_name = spec["buffer"]["buffer_name"]
            ident = sanitize_ident(arg_name)
            lines.append(f'    let {ident} = weights.get("{buffer_name}") catch {{')
            lines.append(f'        NotFound => fail marrow_core.MarrowError.InvalidArchive {{ detail: "missing buffer {buffer_name}" }}')
            lines.append("    }")
        elif "user_input" in spec:
            arg_name = spec["user_input"]["arg"]["as_tensor"]["name"]
            ident = sanitize_ident(arg_name)
            lines.append(f"    let {ident} = user_inputs[{user_index}u64]")
            user_index += 1

    for node in nodes:
        target = node["target"]
        for prefix in ("torch.ops.aten.", "aten."):
            if target.startswith(prefix):
                target = target[len(prefix):]
        arg_map = {item["name"]: extract_arg_value(item["arg"]) for item in node["inputs"]}
        out_name = node["outputs"][0]["as_tensor"]["name"]
        out_id = sanitize_ident(out_name)

        if target == "linear.default":
            inp_id = sanitize_ident(arg_map["input"][1])
            weight_id = sanitize_ident(arg_map["weight"][1])
            bias_entry = arg_map.get("bias", ("none", None))
            bias_expr = f".Some({sanitize_ident(bias_entry[1])})" if bias_entry[0] == "tensor" else ".None"
            lines.append(f"    let {out_id} = ctx.linear({inp_id}, {weight_id}, {bias_expr})?")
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
            self_id = sanitize_ident(arg_map["self"][1])
            lines.append(f"    let {out_id} = ctx.relu({self_id})?")
        elif target == "silu.default":
            self_id = sanitize_ident(arg_map["self"][1])
            lines.append(f"    let {out_id} = ctx.silu({self_id})?")
        elif target == "gelu.default":
            self_id = sanitize_ident(arg_map["self"][1])
            lines.append(f"    let {out_id} = ctx.gelu({self_id}, false)?")
        elif target == "add.Tensor":
            lhs_id = sanitize_ident(arg_map["self"][1])
            rhs_id = sanitize_ident(arg_map["other"][1])
            lines.append(f"    let {out_id} = ctx.add({lhs_id}, {rhs_id})?")
        elif target == "mul.Tensor":
            lhs_id = sanitize_ident(arg_map["self"][1])
            rhs_id = sanitize_ident(arg_map["other"][1])
            lines.append(f"    let {out_id} = ctx.mul({lhs_id}, {rhs_id})?")
        elif target == "mm.default":
            lhs_id = sanitize_ident(arg_map["self"][1])
            rhs_id = sanitize_ident(arg_map["mat2"][1])
            lines.append(f"    let {out_id} = ctx.mm({lhs_id}, {rhs_id})?")
        else:
            raise ValueError(f"marrow-aot does not yet lower target: {target}")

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
    parser = argparse.ArgumentParser(description="Generate static Blood forward code from a .pt2 archive.")
    parser.add_argument("pt2_path", type=Path)
    parser.add_argument("output_blood", type=Path)
    parser.add_argument("--namespace", default="aot_model")
    args = parser.parse_args()
    source = emit_static_blood_module(args.pt2_path, args.namespace)
    args.output_blood.parent.mkdir(parents=True, exist_ok=True)
    args.output_blood.write_text(source, encoding="utf-8")
    print(f"Generated static Blood AOT module -> {args.output_blood} ({len(source)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
