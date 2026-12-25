"""Spike A: Empirical PyTorch 2.16.0+cpu .pt2 export, decompositions, joint graph, and PyTree probe.

Writes machine-readable JSON receipts and a small tiny_mlp.pt2 fixture for Spike B (Blood v0.0.22).
"""

from __future__ import annotations

import inspect
import json
import sys
import zipfile
from pathlib import Path

import torch
import torch.autograd
import torch.nn as nn
import torch.nn.functional as functional
import torch.testing._comparison as comparison_module
from torch.export import default_decompositions, export, save

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
RESULTS_PATH = Path(__file__).resolve().parent / "artifacts" / "spike_a_pytorch.json"

CORE_ATEN_OPS = {
    # Unary (33)
    "abs", "acos", "acosh", "asin", "asinh", "atan", "atanh", "bitwise_not", "ceil",
    "cos", "cosh", "erf", "exp", "expm1", "floor", "isinf", "isnan", "log", "log10",
    "log1p", "log2", "logical_not", "neg", "reciprocal", "round", "rsqrt", "sign",
    "sin", "sinh", "sqrt", "tan", "tanh", "trunc",
    # Binary / ternary / cmp (45)
    "add.Tensor", "add.Scalar", "sub.Tensor", "sub.Scalar", "mul.Tensor", "mul.Scalar",
    "div.Tensor", "div.Tensor_mode", "div.Scalar", "div.Scalar_mode",
    "pow.Tensor_Tensor", "pow.Scalar", "pow.Tensor_Scalar",
    "fmod.Scalar", "fmod.Tensor", "remainder.Scalar", "remainder.Tensor",
    "atan2", "atan2.out", "maximum", "minimum", "clamp", "clamp.Tensor", "where.self",
    "bitwise_and.Scalar", "bitwise_and.Tensor", "bitwise_or.Scalar", "bitwise_or.Tensor",
    "bitwise_xor.Scalar", "bitwise_xor.Tensor", "logical_and", "logical_or", "logical_xor",
    "eq.Scalar", "eq.Tensor", "ne.Scalar", "ne.Tensor", "ge.Scalar", "ge.Tensor",
    "le.Scalar", "le.Tensor", "gt.Scalar", "gt.Tensor", "lt.Scalar", "lt.Tensor",
    # Reductions / sort (19)
    "sum.dim_IntList", "mean", "mean.dim", "prod", "prod.dim_int", "var.dim",
    "var.correction", "max.dim", "amax", "min.dim", "amin", "argmax", "argmin",
    "any", "any.dim", "any.dims", "cumsum", "sort", "topk",
    # Linalg (3)
    "mm", "bmm", "addmm",
    # Shape / views / copy / indexing / sym (37)
    "view", "as_strided", "permute", "expand", "repeat", "squeeze.dim", "squeeze.dims",
    "unsqueeze", "slice.Tensor", "select.int", "diagonal", "flip", "cat",
    "split_with_sizes", "alias", "clone", "copy", "_to_copy", "resize_",
    "slice_scatter", "select_scatter", "masked_scatter", "index.Tensor", "index_put",
    "index_select", "gather", "scatter.src", "scatter.value", "scatter_add",
    "scatter_reduce.two", "nonzero", "_local_scalar_dense", "sym_size.int",
    "sym_stride.int", "sym_numel", "sym_storage_offset", "sym_is_contiguous",
    # Creation / RNG (10)
    "empty.memory_format", "empty_strided", "full", "full_like", "fill.Scalar",
    "scalar_tensor", "arange.start_step", "rand", "randn", "randperm",
    # NN (19)
    "relu", "gelu", "sigmoid", "elu", "hardtanh", "leaky_relu", "_softmax",
    "_log_softmax", "native_dropout", "embedding", "embedding_dense_backward",
    "_embedding_bag", "native_layer_norm", "native_layer_norm_backward",
    "native_group_norm", "native_group_norm_backward", "_native_batch_norm_legit",
    "_native_batch_norm_legit_no_training", "_native_batch_norm_legit.no_stats",
    # Conv / pool / pad / vision / FFT (27)
    "convolution", "convolution_backward", "col2im", "avg_pool1d", "avg_pool2d",
    "avg_pool2d_backward", "avg_pool3d", "adaptive_avg_pool1d", "_adaptive_avg_pool2d",
    "_adaptive_avg_pool2d_backward", "_adaptive_avg_pool3d", "max_pool2d_with_indices",
    "max_pool2d_with_indices_backward", "max_pool3d_with_indices", "constant_pad_nd",
    "reflection_pad1d", "reflection_pad2d", "reflection_pad3d", "replication_pad2d",
    "replication_pad3d", "upsample_bilinear2d.vec", "upsample_nearest2d.vec",
    "grid_sampler_2d", "_cdist_forward", "_pdist_forward", "_fft_r2c", "_fft_c2r",
}

PRESERVED_FUSED_OPS = {
    "linear.default",
    "scaled_dot_product_attention.default",
    "rms_norm.default",
    "silu.default",
}


def normalize_op_name(target_str: str) -> str:
    prefix = "aten."
    if target_str.startswith(prefix):
        return target_str[len(prefix):]
    return target_str


def is_in_marrow_set(op_name: str) -> bool:
    if op_name in CORE_ATEN_OPS or op_name in PRESERVED_FUSED_OPS:
        return True
    base = op_name.split(".")[0]
    if base in CORE_ATEN_OPS:
        return True
    return op_name.endswith(".default") and base in CORE_ATEN_OPS


class TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(4, 6)
        self.fc2 = nn.Linear(6, 3)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = functional.relu(self.fc1(inputs))
        return self.fc2(hidden)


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


def collect_ops(program: torch.export.ExportedProgram) -> list[str]:
    ops = set()
    for node in program.graph.nodes:
        if node.op == "call_function":
            target_str = str(node.target)
            if target_str.startswith("aten."):
                ops.add(normalize_op_name(target_str))
            elif not target_str.startswith("<built-in"):
                ops.add(target_str)
    return sorted(ops)


def build_selective_decomp_table() -> dict:
    table = dict(default_decompositions())
    preserve_targets = [
        torch.ops.aten.linear.default,
        torch.ops.aten.scaled_dot_product_attention.default,
        torch.ops.aten.rms_norm.default,
        torch.ops.aten.silu.default,
    ]
    removed = []
    for target in preserve_targets:
        if target in table:
            del table[target]
            removed.append(str(target))
    print(f"[decomp] default size={len(default_decompositions())}, removed={removed}")
    return table


def export_joint_training_probe() -> dict:
    model = TinyMLP()
    model.train()
    example_x = torch.randn(2, 4)
    example_y = torch.tensor([0, 2], dtype=torch.long)

    class LossWrapper(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
            logits = self.inner(features)
            return functional.cross_entropy(logits, labels)

    wrapper = LossWrapper(model)
    result: dict = {"method": None, "output_specs": [], "ops": [], "outside_197": []}
    try:
        ep = export(wrapper, (example_x, example_y))
        decomposed = ep.run_decompositions(decomp_table={})
        from torch._functorch.aot_autograd import aot_export_joint_with_descriptors
        result["aot_joint_available"] = callable(aot_export_joint_with_descriptors)
        result["pre_decomp_ops"] = collect_ops(ep)
        result["post_empty_decomp_ops"] = collect_ops(decomposed)
    except Exception as exc:
        result["export_error"] = str(exc)

    try:
        from torch.func import grad_and_value
        params = dict(wrapper.named_parameters())

        def loss_fn(param_dict: dict[str, torch.Tensor], features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
            return torch.func.functional_call(wrapper, param_dict, (features, labels))

        grads, loss_val = grad_and_value(loss_fn)(params, example_x, example_y)
        result["method"] = "torch.func.grad_and_value"
        result["loss_value"] = float(loss_val.item())
        result["grad_shapes"] = {name: list(tensor.shape) for name, tensor in grads.items()}
    except Exception as exc:
        result["grad_and_value_error"] = str(exc)

    try:
        from torch._export.serde.schema import OutputSpecKind
        result["output_spec_kinds"] = [member.name for member in OutputSpecKind]
    except Exception as exc:
        result["output_spec_kinds_error"] = str(exc)

    try:
        class TrainStep(nn.Module):
            def __init__(self, inner: nn.Module) -> None:
                super().__init__()
                self.inner = inner

            def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
                logits = self.inner(features)
                return functional.cross_entropy(logits, labels)

        step_model = TrainStep(TinyMLP())
        train_ep = torch.export.export(step_model, (example_x, example_y), strict=False)
        decomposed_train = train_ep.run_decompositions(decomp_table=build_selective_decomp_table())
        train_ops = collect_ops(decomposed_train)
        result["train_loss_graph_ops"] = train_ops
        result["train_loss_outside_197"] = [op for op in train_ops if not is_in_marrow_set(op)]
    except Exception as exc:
        result["train_step_error"] = str(exc)

    return result


def main() -> int:
    torch.manual_seed(42)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    decomp_table = build_selective_decomp_table()

    # 1. TinyMLP export + fixture for Blood Spike B
    tiny_mlp = TinyMLP().eval()
    mlp_input = torch.tensor([[1.0, -0.5, 0.25, 2.0], [-1.0, 0.75, 1.5, -0.25]], dtype=torch.float32)
    with torch.no_grad():
        mlp_expected = tiny_mlp(mlp_input)

    ep_mlp_pre = export(tiny_mlp, (mlp_input,))
    ep_mlp_sel = export(tiny_mlp, (mlp_input,)).run_decompositions(decomp_table=decomp_table)
    ep_mlp_core = export(tiny_mlp, (mlp_input,)).run_decompositions()

    pt2_path = ARTIFACTS_DIR / "tiny_mlp.pt2"
    save(ep_mlp_core, str(pt2_path))

    zip_entries = []
    with zipfile.ZipFile(pt2_path, "r") as archive:
        zip_entries = archive.namelist()
        model_json_name = [name for name in zip_entries if "/models/" in name and name.endswith(".json")][0]
        model_json_text = archive.read(model_json_name).decode("utf-8")
        weights_cfg_name = [name for name in zip_entries if name.endswith("_weights_config.json")][0]
        weights_cfg = json.loads(archive.read(weights_cfg_name).decode("utf-8"))
        archive_prefix = model_json_name.split("/")[0]

    (ARTIFACTS_DIR / "tiny_mlp_expected.json").write_text(
        json.dumps(
            {
                "torch_version": torch.__version__,
                "input_shape": list(mlp_input.shape),
                "input_data": mlp_input.reshape(-1).tolist(),
                "output_shape": list(mlp_expected.shape),
                "output_data": mlp_expected.reshape(-1).tolist(),
                "zip_entries": zip_entries,
                "weights_config": weights_cfg,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 2. MiniTransformer
    transformer = MiniTransformerBlock().eval()
    tokens = torch.randint(0, 32, (1, 4), dtype=torch.long)
    cos_table = torch.ones(1, 4, 4, 4)
    sin_table = torch.zeros(1, 4, 4, 4)
    ep_tr_pre = export(transformer, (tokens, cos_table, sin_table))
    ep_tr_sel = export(transformer, (tokens, cos_table, sin_table)).run_decompositions(decomp_table=decomp_table)

    # 3. MiniResNet
    resnet = MiniResNet().eval()
    images = torch.randn(1, 3, 8, 8)
    ep_rn_pre = export(resnet, (images,))
    ep_rn_sel = export(resnet, (images,)).run_decompositions(decomp_table=decomp_table)

    # 4. Nested PyTree model
    pytree_model = NestedPyTreeModel().eval()
    nested_primary = {"x": torch.randn(2, 4), "mask": torch.ones(2, 4)}
    nested_extra = (torch.randn(2, 4),)
    ep_pt = export(pytree_model, (nested_primary, nested_extra)).run_decompositions(decomp_table=decomp_table)
    pt_path = ARTIFACTS_DIR / "nested_pytree.pt2"
    save(ep_pt, str(pt_path))
    with zipfile.ZipFile(pt_path, "r") as archive:
        nested_model_json_name = [name for name in archive.namelist() if "/models/" in name and name.endswith(".json")][0]
        nested_model_json = json.loads(archive.read(nested_model_json_name).decode("utf-8"))
    call_graph = nested_model_json["graph_module"]["module_call_graph"]
    pytree_specs = {
        "in_spec": call_graph[0]["signature"]["in_spec"],
        "out_spec": call_graph[0]["signature"]["out_spec"],
    }

    # 5. Exact assert_close tolerances + gradcheck defaults
    dtype_precisions = {
        str(dtype): [float(rtol), float(atol)]
        for dtype, (rtol, atol) in comparison_module._DTYPE_PRECISIONS.items()
    }
    gradcheck_sig = inspect.signature(torch.autograd.gradcheck)
    gradcheck_defaults = {
        name: str(param.default)
        for name, param in gradcheck_sig.parameters.items()
        if param.default is not inspect.Parameter.empty
    }

    # 6. Joint training probe
    joint_info = export_joint_training_probe()

    models_report = {}
    for label, pre_ep, sel_ep in [
        ("TinyMLP", ep_mlp_pre, ep_mlp_sel),
        ("MiniTransformer", ep_tr_pre, ep_tr_sel),
        ("MiniResNet", ep_rn_pre, ep_rn_sel),
        ("NestedPyTree", ep_pt, ep_pt),
    ]:
        pre_ops = collect_ops(pre_ep)
        sel_ops = collect_ops(sel_ep)
        models_report[label] = {
            "pre_decomp_ops": pre_ops,
            "selective_decomp_ops": sel_ops,
            "outside_197": [op for op in sel_ops if not is_in_marrow_set(op)],
        }

    mlp_core_ops = collect_ops(ep_mlp_core)
    models_report["TinyMLP"]["core_decomp_ops"] = mlp_core_ops
    models_report["TinyMLP"]["core_outside_197"] = [op for op in mlp_core_ops if not is_in_marrow_set(op)]

    all_outside = sorted({op for info in models_report.values() for op in info["outside_197"]})
    report = {
        "torch_version": torch.__version__,
        "core_aten_count_in_checker": len(CORE_ATEN_OPS),
        "preserved_fused_ops": sorted(PRESERVED_FUSED_OPS),
        "tiny_mlp_pt2_bytes": pt2_path.stat().st_size,
        "tiny_mlp_archive_prefix": archive_prefix,
        "tiny_mlp_model_json_bytes": len(model_json_text),
        "tiny_mlp_zip_entries": zip_entries,
        "models": models_report,
        "all_outside_197_ops": all_outside,
        "pytree_specs": pytree_specs,
        "joint_training_probe": joint_info,
        "dtype_precisions": dtype_precisions,
        "gradcheck_defaults": gradcheck_defaults,
    }
    RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"[spike-a] torch={torch.__version__}, tiny_mlp.pt2={pt2_path.stat().st_size} B")
    for label, info in models_report.items():
        print(f"  {label}: pre={len(info['pre_decomp_ops'])}, sel={len(info['selective_decomp_ops'])}, outside_197={info['outside_197']}")
    print(f"  all_outside_197={all_outside}")
    print(f"  pytree in_spec={pytree_specs['in_spec']}")
    print(f"  pytree out_spec={pytree_specs['out_spec']}")
    print(f"  joint method={joint_info.get('method')}, train_loss_outside_197={joint_info.get('train_loss_outside_197')}")
    print(f"  gradcheck_defaults={gradcheck_defaults}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
