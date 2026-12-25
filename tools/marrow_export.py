"""Selective-decomposition PyTorch `.pt2` exporter for marrow (Spec 04 §1.2)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.export import default_decompositions, export, save

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PRESERVED_FUSED_TARGETS = (
    "linear.default",
    "scaled_dot_product_attention.default",
    "rms_norm.default",
    "silu.default",
)

CORE_ATEN_OPS = {
    "abs", "acos", "acosh", "asin", "asinh", "atan", "atanh", "bitwise_not", "ceil",
    "cos", "cosh", "erf", "exp", "expm1", "floor", "isinf", "isnan", "log", "log10",
    "log1p", "log2", "logical_not", "neg", "reciprocal", "round", "rsqrt", "sign",
    "sin", "sinh", "sqrt", "tan", "tanh", "trunc",
    "add.Tensor", "add.Scalar", "sub.Tensor", "sub.Scalar", "mul.Tensor", "mul.Scalar",
    "div.Tensor", "div.Tensor_mode", "div.Scalar", "div.Scalar_mode",
    "pow.Tensor_Tensor", "pow.Scalar", "pow.Tensor_Scalar",
    "fmod.Scalar", "fmod.Tensor", "remainder.Scalar", "remainder.Tensor",
    "atan2", "atan2.out", "maximum", "minimum", "clamp", "clamp.Tensor", "where.self",
    "bitwise_and.Scalar", "bitwise_and.Tensor", "bitwise_or.Scalar", "bitwise_or.Tensor",
    "bitwise_xor.Scalar", "bitwise_xor.Tensor", "logical_and", "logical_or", "logical_xor",
    "eq.Scalar", "eq.Tensor", "ne.Scalar", "ne.Tensor", "ge.Scalar", "ge.Tensor",
    "le.Scalar", "le.Tensor", "gt.Scalar", "gt.Tensor", "lt.Scalar", "lt.Tensor",
    "sum.dim_IntList", "mean", "mean.dim", "prod", "prod.dim_int", "var.dim",
    "var.correction", "max.dim", "amax", "min.dim", "amin", "argmax", "argmin",
    "any", "any.dim", "any.dims", "cumsum", "sort", "topk",
    "mm", "bmm", "addmm",
    "view", "as_strided", "permute", "expand", "repeat", "squeeze.dim", "squeeze.dims",
    "unsqueeze", "slice.Tensor", "select.int", "diagonal", "flip", "cat",
    "split_with_sizes", "alias", "clone", "copy", "_to_copy", "resize_",
    "slice_scatter", "select_scatter", "masked_scatter", "index.Tensor", "index_put",
    "index_select", "gather", "scatter.src", "scatter.value", "scatter_add",
    "scatter_reduce.two", "nonzero", "_local_scalar_dense", "sym_size.int",
    "sym_stride.int", "sym_numel", "sym_storage_offset", "sym_is_contiguous",
    "empty.memory_format", "empty_strided", "full", "full_like", "fill.Scalar",
    "scalar_tensor", "arange.start_step", "rand", "randn", "randperm",
    "relu", "gelu", "sigmoid", "elu", "hardtanh", "leaky_relu", "_softmax",
    "_log_softmax", "native_dropout", "embedding", "embedding_dense_backward",
    "_embedding_bag", "native_layer_norm", "native_layer_norm_backward",
    "native_group_norm", "native_group_norm_backward", "_native_batch_norm_legit",
    "_native_batch_norm_legit_no_training", "_native_batch_norm_legit.no_stats",
    "convolution", "convolution_backward", "col2im", "avg_pool1d", "avg_pool2d",
    "avg_pool2d_backward", "avg_pool3d", "adaptive_avg_pool1d", "_adaptive_avg_pool2d",
    "_adaptive_avg_pool2d_backward", "_adaptive_avg_pool3d", "max_pool2d_with_indices",
    "max_pool2d_with_indices_backward", "max_pool3d_with_indices", "constant_pad_nd",
    "reflection_pad1d", "reflection_pad2d", "reflection_pad3d", "replication_pad2d",
    "replication_pad3d", "upsample_bilinear2d.vec", "upsample_nearest2d.vec",
    "grid_sampler_2d", "_cdist_forward", "_pdist_forward", "_fft_r2c", "_fft_c2r",
}


def build_marrow_decomp_table() -> dict:
    """Return PyTorch default decompositions minus marrow preserved fused ops."""
    table = dict(default_decompositions())
    for target in (
        torch.ops.aten.linear.default,
        torch.ops.aten.scaled_dot_product_attention.default,
        torch.ops.aten.rms_norm.default,
        torch.ops.aten.silu.default,
    ):
        table.pop(target, None)
    return table


def normalize_op_name(target_name: str) -> str:
    for prefix in ("torch.ops.aten.", "aten."):
        if target_name.startswith(prefix):
            return target_name[len(prefix):]
    return target_name


def is_in_marrow_197_ops(target_name: str) -> bool:
    normalized = normalize_op_name(target_name)
    if normalized in CORE_ATEN_OPS or normalized in PRESERVED_FUSED_TARGETS:
        return True
    base_name = normalized.split(".")[0]
    if base_name in CORE_ATEN_OPS:
        return True
    return normalized.endswith(".default") and base_name in CORE_ATEN_OPS


def collect_program_ops(program: torch.export.ExportedProgram) -> list[str]:
    ops = set()
    for node in program.graph.nodes:
        if node.op == "call_function":
            target_text = str(node.target)
            if target_text.startswith("aten."):
                ops.add(normalize_op_name(target_text))
            elif not target_text.startswith("<built-in"):
                ops.add(target_text)
    return sorted(ops)


def export_module_to_pt2(
    model: torch.nn.Module,
    example_inputs: tuple,
    output_path: Path,
    use_core_decomp: bool = False,
) -> list[str]:
    """Export a PyTorch module with marrow decompositions and validate ops against the 197-op matrix."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    exported = export(model, example_inputs)
    if use_core_decomp:
        decomposed = exported.run_decompositions()
    else:
        decomposed = exported.run_decompositions(decomp_table=build_marrow_decomp_table())
    ops = collect_program_ops(decomposed)
    outside = [name for name in ops if not is_in_marrow_197_ops(name)]
    if outside:
        raise ValueError(f"Exported graph contains ops outside marrow 197-op matrix: {outside}")
    save(decomposed, str(output_path))
    return ops


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate marrow selective decomposition table.")
    parser.add_argument("--dump-preserved", action="store_true")
    args = parser.parse_args()
    table = build_marrow_decomp_table()
    if args.dump_preserved:
        print(json.dumps({"decomp_table_size": len(table), "preserved": list(PRESERVED_FUSED_TARGETS)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
