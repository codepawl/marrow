"""Selective-decomposition PyTorch `.pt2` exporter and CLI for marrow (Spec 04 §1.2)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
    "mm", "bmm", "addmm", "matmul",
    "view", "reshape", "as_strided", "permute", "transpose", "transpose.int", "expand",
    "repeat", "squeeze.dim", "squeeze.dims", "unsqueeze", "slice.Tensor", "select.int",
    "diagonal", "flip", "cat", "split_with_sizes", "alias", "clone", "copy", "_to_copy",
    "resize_", "slice_scatter", "select_scatter", "masked_scatter", "index.Tensor",
    "index_put", "index_select", "gather", "scatter.src", "scatter.value", "scatter_add",
    "scatter_reduce.two", "nonzero", "_local_scalar_dense", "sym_size.int",
    "sym_stride.int", "sym_numel", "sym_storage_offset", "sym_is_contiguous",
    "empty.memory_format", "empty_strided", "full", "full_like", "fill.Scalar",
    "scalar_tensor", "arange.start_step", "rand", "randn", "randperm",
    "relu", "relu6", "gelu", "sigmoid", "hardsigmoid", "hardswish", "softplus", "mish",
    "elu", "hardtanh", "leaky_relu", "masked_fill", "tril", "triu", "logsumexp",
    "_softmax", "_log_softmax", "native_dropout", "embedding", "embedding_dense_backward",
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


class _MiniResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(input_tensor)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + input_tensor)


class BuiltinResNet18(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
        )
        self.pool = nn.MaxPool2d(2, stride=2)
        self.block1 = _MiniResBlock(16)
        self.block2 = _MiniResBlock(16)
        self.head = nn.Linear(16, 10)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        out = self.pool(self.stem(input_tensor))
        out = self.block2(self.block1(out))
        out = out.mean(dim=(2, 3))
        return self.head(out)


class BuiltinViT(nn.Module):
    def __init__(self, embed_dim: int = 32, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.patch = nn.Conv2d(3, embed_dim, kernel_size=4, stride=4)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, embed_dim * 2)
        self.fc2 = nn.Linear(embed_dim * 2, embed_dim)
        self.head = nn.Linear(embed_dim, 10)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        tokens = self.patch(input_tensor).flatten(2).transpose(1, 2)
        batch_size, seq_len, dim = tokens.shape
        normed = self.norm1(tokens)
        qkv = self.qkv(normed).view(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        query = qkv[:, :, 0].transpose(1, 2)
        key = qkv[:, :, 1].transpose(1, 2)
        value = qkv[:, :, 2].transpose(1, 2)
        attn = F.scaled_dot_product_attention(query, key, value).transpose(1, 2).contiguous().view(batch_size, seq_len, dim)
        tokens = tokens + self.proj(attn)
        tokens = tokens + self.fc2(F.gelu(self.fc1(self.norm2(tokens))))
        return self.head(tokens.mean(dim=1))


class BuiltinUNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.GroupNorm(4, 8), nn.SiLU())
        self.enc2 = nn.Sequential(nn.Conv2d(8, 16, 3, padding=1), nn.GroupNorm(4, 16), nn.SiLU())
        self.pool = nn.AvgPool2d(2, stride=2)
        self.dec1 = nn.Sequential(nn.Conv2d(24, 8, 3, padding=1), nn.GroupNorm(4, 8), nn.SiLU())
        self.head = nn.Conv2d(8, 2, 1)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        skip = self.enc1(input_tensor)
        bottleneck = self.enc2(self.pool(skip))
        up = F.interpolate(bottleneck, size=(skip.shape[2], skip.shape[3]), mode="bilinear", align_corners=False)
        merged = torch.cat([skip, up], dim=1)
        return self.head(self.dec1(merged))


class BuiltinConvNeXt(nn.Module):
    def __init__(self, channels: int = 16) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.bn = nn.BatchNorm2d(channels)
        self.pw1 = nn.Conv2d(channels, channels * 2, 1)
        self.pw2 = nn.Conv2d(channels * 2, channels, 1)
        self.head = nn.Linear(channels, 8)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        residual = input_tensor
        out = self.bn(self.dwconv(input_tensor))
        out = self.pw2(F.gelu(self.pw1(out))) + residual
        return self.head(out.mean(dim=(2, 3)))


class BuiltinTransformer(nn.Module):
    def __init__(self, vocab: int = 64, dim: int = 32, heads: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.embed = nn.Embedding(vocab, dim)
        self.norm1 = nn.RMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.RMSNorm(dim)
        self.w_gate = nn.Linear(dim, dim * 2, bias=False)
        self.w_up = nn.Linear(dim, dim * 2, bias=False)
        self.w_down = nn.Linear(dim * 2, dim, bias=False)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = token_ids.shape
        hidden = self.embed(token_ids)
        normed = self.norm1(hidden)
        query = self.q_proj(normed).view(batch_size, seq_len, self.heads, self.head_dim).transpose(1, 2)
        key = self.k_proj(normed).view(batch_size, seq_len, self.heads, self.head_dim).transpose(1, 2)
        value = self.v_proj(normed).view(batch_size, seq_len, self.heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(query, key, value, is_causal=True).transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        hidden = hidden + self.o_proj(attn)
        normed2 = self.norm2(hidden)
        hidden = hidden + self.w_down(F.silu(self.w_gate(normed2)) * self.w_up(normed2))
        return self.lm_head(hidden)


class BuiltinAudioConv1d(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(2, 8, kernel_size=3, padding=1)
        self.pool = nn.AvgPool1d(2, stride=2)
        self.head = nn.Linear(8, 4)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        out = self.pool(F.silu(self.conv(input_tensor)))
        return self.head(out.mean(dim=2))


class BuiltinMoeTopk(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.gate = nn.Linear(dim, 4, bias=False)
        self.expert = nn.Linear(dim, dim, bias=False)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        scores = self.gate(input_tensor)
        top_vals, _top_indices = torch.topk(scores, 2, dim=-1)
        weights = F.softmax(top_vals, dim=-1).sum(dim=-1, keepdim=True)
        return self.expert(input_tensor) * weights


class BuiltinPaddedBert(nn.Module):
    def __init__(self, dim: int = 32, heads: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)

    def forward(self, hidden: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, dim = hidden.shape
        normed = self.norm(hidden)
        query = self.q_proj(normed).view(batch_size, seq_len, self.heads, self.head_dim).transpose(1, 2)
        key = self.k_proj(normed).view(batch_size, seq_len, self.heads, self.head_dim).transpose(1, 2)
        value = self.v_proj(normed).view(batch_size, seq_len, self.heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask).transpose(1, 2).contiguous().view(batch_size, seq_len, dim)
        return hidden + self.o_proj(attn)


class BuiltinBf16Mlp(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(input_tensor)))


def build_builtin_model(name: str, seed: int = 42) -> tuple[nn.Module, tuple]:
    torch.manual_seed(seed)
    if name == "resnet18":
        return BuiltinResNet18().eval(), (torch.randn(2, 3, 16, 16),)
    if name == "vit":
        return BuiltinViT().eval(), (torch.randn(2, 3, 16, 16),)
    if name == "unet":
        return BuiltinUNet().eval(), (torch.randn(2, 3, 16, 16),)
    if name == "convnext":
        return BuiltinConvNeXt().eval(), (torch.randn(2, 16, 8, 8),)
    if name == "transformer":
        return BuiltinTransformer().eval(), (torch.randint(0, 64, (1, 12), dtype=torch.int64),)
    if name == "audio_conv1d":
        return BuiltinAudioConv1d().eval(), (torch.randn(2, 2, 16),)
    if name == "moe_topk":
        return BuiltinMoeTopk().eval(), (torch.randn(2, 16),)
    if name == "padded_bert":
        mask = torch.zeros(2, 1, 1, 8, dtype=torch.float32)
        mask[:, :, :, 6:] = -1e4
        return BuiltinPaddedBert().eval(), (torch.randn(2, 8, 32), mask)
    if name == "bf16_mlp":
        return BuiltinBf16Mlp().eval(), (torch.randn(4, 32),)
    raise ValueError(f"Unknown builtin model: {name}")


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


def _parse_shape_specs(shape_spec: str) -> list[list[int]]:
    groups = [group.strip() for group in shape_spec.split("|") if group.strip()]
    if not groups:
        raise ValueError("Empty --shape specification")
    parsed: list[list[int]] = []
    for group in groups:
        dims = [int(part.strip()) for part in group.split(",") if part.strip()]
        if not dims:
            raise ValueError(f"Invalid shape group: {group!r}")
        parsed.append(dims)
    return parsed


def _load_custom_module(
    module_file: Path,
    class_name: str,
    shape_spec: str,
    input_dtypes: str = "f32",
) -> tuple[nn.Module, tuple]:
    spec = importlib.util.spec_from_file_location("marrow_user_module", module_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {module_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = getattr(module, class_name)
    model = cls().eval()
    shape_groups = _parse_shape_specs(shape_spec)
    dtype_tokens = [tok.strip().lower() for tok in input_dtypes.split(",") if tok.strip()] or ["f32"]
    if len(dtype_tokens) == 1 and len(shape_groups) > 1:
        dtype_tokens = dtype_tokens * len(shape_groups)
    if len(dtype_tokens) != len(shape_groups):
        raise ValueError(f"--input-dtype count ({len(dtype_tokens)}) must match --shape count ({len(shape_groups)})")
    inputs: list[torch.Tensor] = []
    for dims, dt in zip(shape_groups, dtype_tokens):
        if dt == "i64":
            inputs.append(torch.randint(0, 16, tuple(dims), dtype=torch.int64))
        elif dt == "f32":
            inputs.append(torch.randn(*dims, dtype=torch.float32))
        else:
            raise ValueError(f"Unsupported --input-dtype {dt!r}; expected f32 or i64")
    return model, tuple(inputs)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export PyTorch modules to marrow .pt2 with selective decomposition.")
    parser.add_argument("--dump-preserved", action="store_true", help="Print preserved fused ATen targets and decomposition count as JSON, then exit.")
    parser.add_argument("--dump-ops", action="store_true", help="Print the 197 Core ATen op matrix, or include exported ops in JSON output.")
    parser.add_argument(
        "--builtin",
        choices=("resnet18", "vit", "unet", "convnext", "transformer", "audio_conv1d", "moe_topk", "padded_bert", "bf16_mlp"),
        help="Export a built-in reference PyTorch model.",
    )
    parser.add_argument("--module-file", type=Path, default=None, help="Path to a Python file containing a custom torch.nn.Module.")
    parser.add_argument("--class", dest="class_name", default=None, help="Class name inside --module-file to instantiate.")
    parser.add_argument("--shape", default=None, help="Input shape(s), e.g. 2,3,16,16 or 1,8|1,8 for multiple inputs.")
    parser.add_argument("--shapes", nargs="+", default=None, help="Alternative multi-input shapes, e.g. --shapes 1,8 1,8.")
    parser.add_argument("--input-dtype", default="f32", help="Input dtype(s) for --module-file (f32 or i64, comma-separated for multiple inputs).")
    parser.add_argument("--dtype", choices=("f32", "f16", "bf16"), default="f32", help="Model parameter and floating-input precision (default: f32).")
    parser.add_argument("--out", type=Path, default=None, help="Output .pt2 archive path (default: build/<model>.pt2).")
    parser.add_argument("--save-input", type=Path, default=None, help="Save the first example input tensor as .npy (bf16 saves as float32 .npy).")
    args = parser.parse_args()

    table = build_marrow_decomp_table()
    if args.dump_preserved:
        print(json.dumps({"decomp_table_size": len(table), "preserved": list(PRESERVED_FUSED_TARGETS)}, indent=2))
        return 0
    if args.dump_ops and not args.builtin and not args.module_file:
        print(json.dumps({"core_ops_count": len(CORE_ATEN_OPS), "preserved": list(PRESERVED_FUSED_TARGETS), "ops": sorted(CORE_ATEN_OPS)}, indent=2))
        return 0

    shape_spec = args.shape
    if args.shapes:
        shape_spec = "|".join(args.shapes)

    if args.builtin:
        model, example_inputs = build_builtin_model(args.builtin)
    elif args.module_file and args.class_name and shape_spec:
        model, example_inputs = _load_custom_module(args.module_file, args.class_name, shape_spec, args.input_dtype)
    else:
        parser.error("Provide --builtin, --module-file/--class/--shape(s), --dump-preserved, or --dump-ops.")

    dtype_map = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}
    target_dtype = dtype_map[args.dtype]
    if target_dtype != torch.float32:
        model = model.to(target_dtype)
        example_inputs = tuple(
            item.to(target_dtype) if item.is_floating_point() else item
            for item in example_inputs
        )

    output_path = args.out or Path(f"build/{args.builtin or args.class_name}.pt2")
    ops = export_module_to_pt2(model, example_inputs, output_path)
    saved_input_dtype: str | None = None
    if args.save_input is not None:
        args.save_input.parent.mkdir(parents=True, exist_ok=True)
        first_input = example_inputs[0]
        if first_input.dtype == torch.bfloat16:
            input_array = first_input.float().numpy()
            saved_input_dtype = "f32"
            print(
                f"note: --save-input wrote bf16 input as float32 .npy ({args.save_input}) because NumPy .npy lacks native bfloat16",
                file=sys.stderr,
            )
        else:
            input_array = first_input.numpy()
            saved_input_dtype = str(input_array.dtype)
        np.save(args.save_input, input_array)

    result = {"out": str(output_path), "dtype": args.dtype, "op_count": len(ops)}
    if saved_input_dtype is not None:
        result["saved_input_dtype"] = saved_input_dtype
    if args.dump_ops:
        result["ops"] = ops
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
