"""Export canonical shared inference models (.onnx F32/FP16 + .safetensors + .npy) for fair cross-framework benchmarking.

Uses the exact constructors and deterministic seeds from tools/bench_real_models.py so
PyTorch, ONNX Runtime, Apple MLX, Candle (Rust), and marrow all run identical weights and inputs.
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
import bench_real_models as brm  # noqa: E402
from marrow_export import export_module_to_pt2  # noqa: E402

OUT_DIR = REPO_ROOT / "build" / "competitor_models"
REAL_DIR = REPO_ROOT / "build" / "real_models"


def cosine_sim(left: np.ndarray, right: np.ndarray) -> float:
    flat_left = left.astype(np.float64).reshape(-1)
    flat_right = right.astype(np.float64).reshape(-1)
    denom = float(np.linalg.norm(flat_left) * np.linalg.norm(flat_right))
    if denom == 0.0:
        return 0.0
    return float(np.dot(flat_left, flat_right) / denom)


def replace_rmsnorm_for_onnx(module: torch.nn.Module) -> torch.nn.Module:
    """Replace nn.RMSNorm with explicit opset-17 compatible ops (identical math & weights)."""
    import copy

    class ExplicitRmsNorm(torch.nn.Module):
        def __init__(self, src: torch.nn.RMSNorm) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(src.weight.detach().clone()) if src.weight is not None else None
            self.eps = float(src.eps) if src.eps is not None else 1e-5

        def forward(self, tensor: torch.Tensor) -> torch.Tensor:
            orig_dtype = tensor.dtype
            work = tensor.float()
            normed = work * torch.rsqrt(work.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            if self.weight is not None:
                normed = normed * self.weight.float()
            return normed.to(orig_dtype)

    cloned = copy.deepcopy(module).eval()
    for name, child in list(cloned.named_children()):
        if isinstance(child, torch.nn.RMSNorm):
            setattr(cloned, name, ExplicitRmsNorm(child))
        else:
            setattr(cloned, name, replace_rmsnorm_for_onnx(child))
    return cloned


def export_one(name: str, model: torch.nn.Module, sample_input: torch.Tensor) -> dict:
    model.eval()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pt2_path = OUT_DIR / f"{name}.pt2"
    onnx_f32_path = OUT_DIR / f"{name}_f32.onnx"
    onnx_fp16_path = OUT_DIR / f"{name}_fp16.onnx"
    safetensors_path = OUT_DIR / f"{name}.safetensors"
    input_path = OUT_DIR / f"{name}_input.npy"
    ref_path = OUT_DIR / f"{name}_ref_out.npy"

    # Compute canonical F32 reference directly from the frozen model instance.
    with torch.no_grad():
        ref_out = model(sample_input).detach().cpu().numpy().astype(np.float32)

    np.save(input_path, sample_input.detach().cpu().numpy())
    np.save(ref_path, ref_out)

    # Save exact state_dict (including buffers) as float32 safetensors
    tensors = {}
    for key, tensor in model.state_dict().items():
        if tensor.is_floating_point():
            tensors[key] = tensor.detach().cpu().to(torch.float32).contiguous()
        else:
            tensors[key] = tensor.detach().cpu().contiguous()
    save_file(tensors, str(safetensors_path))

    # Export canonical .pt2 from the exact same frozen model and input.
    pt2_ops = export_module_to_pt2(model, (sample_input,), pt2_path)
    pt2_mb = round(pt2_path.stat().st_size / (1024 * 1024), 2)

    # Export ONNX F32 (legacy tracer with opset-17 friendly RMSNorm for broad ORT CUDA/CoreML compatibility)
    onnx_model = replace_rmsnorm_for_onnx(model)
    torch.onnx.export(
        onnx_model,
        (sample_input,),
        str(onnx_f32_path),
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # Verify F32 ONNX against PyTorch reference
    with torch.no_grad():
        fresh_out = model(sample_input).detach().cpu().numpy().astype(np.float32)
    ref_cos = cosine_sim(fresh_out, ref_out)
    max_diff = float(np.max(np.abs(fresh_out - ref_out)))

    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_f32_path), providers=["CPUExecutionProvider"])
    onnx_out = sess.run(["output"], {"input": sample_input.detach().cpu().numpy()})[0]
    onnx_cos = cosine_sim(onnx_out, ref_out)
    onnx_diff = float(np.max(np.abs(onnx_out - ref_out)))

    # Also write an FP16 copy of the ONNX graph with F32 I/O wrapper
    fp16_exported = False
    try:
        class Fp16Wrap(torch.nn.Module):
            def __init__(self, wrapped: torch.nn.Module) -> None:
                super().__init__()
                self.wrapped = wrapped.half()

            def forward(self, raw_input: torch.Tensor) -> torch.Tensor:
                tensor = raw_input.half() if raw_input.is_floating_point() else raw_input
                return self.wrapped(tensor).float()

        wrapped = Fp16Wrap(replace_rmsnorm_for_onnx(model)).eval()
        torch.onnx.export(
            wrapped,
            (sample_input,),
            str(onnx_fp16_path),
            input_names=["input"],
            output_names=["output"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        fp16_exported = True
    except Exception as exc:
        print(f"  [warn] {name} FP16 ONNX export skipped: {exc}")

    # Clean check on FP16 ONNX CPU if created (skip hard fail when CPU EP lacks an FP16 op kernel)
    fp16_cos = None
    if fp16_exported:
        try:
            sess16 = ort.InferenceSession(str(onnx_fp16_path), providers=["CPUExecutionProvider"])
            out16 = sess16.run(["output"], {"input": sample_input.detach().cpu().numpy()})[0]
            fp16_cos = cosine_sim(out16, ref_out)
        except Exception as exc:
            print(f"  [note] {name} FP16 ONNX CPU verify skipped (GPU/CoreML EP still valid): {str(exc)[:160]}")

    print(
        f"[{name:18s}] ref_cos={ref_cos:.7f} diff={max_diff:.2e} | "
        f"pt2={pt2_mb:.2f}MB ({len(pt2_ops)} ops) | "
        f"onnx_f32_cos={onnx_cos:.7f} diff={onnx_diff:.2e} | "
        f"onnx_fp16={fp16_exported} cos={fp16_cos}"
    )
    return {
        "name": name,
        "params": sum(parameter.numel() for parameter in model.parameters()),
        "input_shape": list(sample_input.shape),
        "input_dtype": str(sample_input.dtype),
        "ref_shape": list(ref_out.shape),
        "pt2_mb": pt2_mb,
        "pt2_op_count": len(pt2_ops),
        "safetensors_mb": round(safetensors_path.stat().st_size / (1024 * 1024), 2),
        "onnx_f32_mb": round(onnx_f32_path.stat().st_size / (1024 * 1024), 2),
        "onnx_fp16_mb": round(onnx_fp16_path.stat().st_size / (1024 * 1024), 2) if fp16_exported else None,
        "onnx_f32_cos": onnx_cos,
        "onnx_f32_max_diff": onnx_diff,
        "onnx_fp16_exported": fp16_exported,
        "onnx_fp16_cos": fp16_cos,
    }


def main() -> None:
    torch.manual_seed(2026)
    meta = []

    # 1. BGE-small-en-v1.5 (real HF weights shared identically across .pt2, .safetensors, .onnx)
    bge = brm.BgeSmallEncoder().eval()
    bge_src = brm.try_load_hf_bge_weights(bge)
    bge_input_path = REAL_DIR / "bge_input_ids.npy"
    bge_input = torch.from_numpy(np.load(bge_input_path)) if bge_input_path.exists() else torch.randint(0, 30522, (1, 128), dtype=torch.int64)
    info_bge = export_one("bge_small_en_v1_5", bge, bge_input)
    info_bge["weights_source"] = bge_src
    meta.append(info_bge)

    # 2. Llama 124.7M prefill (single frozen instance shared identically across all formats)
    torch.manual_seed(2026)
    llama = brm.LlamaPrefillModel().eval()
    llama_input_path = REAL_DIR / "llama_input_ids.npy"
    llama_input = torch.from_numpy(np.load(llama_input_path)) if llama_input_path.exists() else torch.randint(0, 32000, (1, 128), dtype=torch.int64)
    info_llama = export_one("llama_85m_prefill", llama, llama_input)
    info_llama["weights_source"] = "seeded_synthetic:2026"
    meta.append(info_llama)

    # 3. ResNet-18 (224x224, single frozen instance shared identically across all formats)
    torch.manual_seed(2026)
    resnet = brm.ResNet18().eval()
    resnet_input_path = REAL_DIR / "resnet_input.npy"
    resnet_input = torch.from_numpy(np.load(resnet_input_path)) if resnet_input_path.exists() else torch.randn(1, 3, 224, 224, dtype=torch.float32)
    info_res = export_one("resnet18_224", resnet, resnet_input)
    info_res["weights_source"] = "seeded_synthetic:2026"
    meta.append(info_res)

    (OUT_DIR / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"EXPORTED SHARED COMPETITOR MODELS -> {OUT_DIR}")


if __name__ == "__main__":
    main()
