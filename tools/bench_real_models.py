"""Real-world end-to-end model benchmark suite comparing marrow vs PyTorch 2.16.0.

Benchmarks four workloads across CPU (1T / multi-thread), Apple Accelerate, CUDA, and Metal:
  1. bge_small_en_v1_5   (33.4M params, 12-layer BERT encoder, seq=128, cached HF weights if present)
  2. llama_85m_prefill   (85.1M params, 12-layer Llama decoder, d=768, 12Q/4KV GQA, seq=128)
  3. resnet18_224        (11.7M params, standard ImageNet ResNet-18, 1x3x224x224 -> 1000 logits)
  4. llama_4l_train_step (4-layer TransformerBlock, d=256, ffn=768, seq=128, fwd+bwd+AdamW)
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from marrow_export import export_module_to_pt2  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = REPO_ROOT / "build" / "real_models"
RESULTS_DIR = REPO_ROOT / "results"


# ---------------------------------------------------------------------------
# Pure-PyTorch model definitions (exact architectures, export-friendly)
# ---------------------------------------------------------------------------

class BertSelfAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, seq, dim = hidden.shape
        queries = self.query(hidden).view(batch, seq, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.key(hidden).view(batch, seq, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.value(hidden).view(batch, seq, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        attn = F.scaled_dot_product_attention(queries, k, v)
        merged = attn.permute(0, 2, 1, 3).contiguous().view(batch, seq, dim)
        return self.layer_norm(hidden + self.dense(merged))


class BertBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int) -> None:
        super().__init__()
        self.attention = BertSelfAttention(hidden_size, num_heads)
        self.ffn_in = nn.Linear(hidden_size, intermediate_size)
        self.ffn_out = nn.Linear(intermediate_size, hidden_size)
        self.output_norm = nn.LayerNorm(hidden_size, eps=1e-12)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        attn_out = self.attention(hidden)
        ffn = self.ffn_out(F.gelu(self.ffn_in(attn_out)))
        return self.output_norm(attn_out + ffn)


class BgeSmallEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int = 30522,
        hidden_size: int = 384,
        num_layers: int = 12,
        num_heads: int = 12,
        intermediate_size: int = 1536,
        max_pos: int = 512,
        seq_len: int = 128,
    ) -> None:
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, hidden_size)
        self.position_embeddings = nn.Embedding(max_pos, hidden_size)
        self.token_type_embeddings = nn.Embedding(2, hidden_size)
        self.embed_norm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.layers = nn.ModuleList(
            [BertBlock(hidden_size, num_heads, intermediate_size) for _ in range(num_layers)]
        )
        self.register_buffer("pos_ids", torch.arange(seq_len, dtype=torch.long).unsqueeze(0))
        self.register_buffer("type_ids", torch.zeros((1, seq_len), dtype=torch.long))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden = (
            self.word_embeddings(input_ids)
            + self.position_embeddings(self.pos_ids)
            + self.token_type_embeddings(self.type_ids)
        )
        hidden = self.embed_norm(hidden)
        for layer in self.layers:
            hidden = layer(hidden)
        cls = hidden[:, 0, :]
        norm = torch.sqrt((cls * cls).sum(dim=-1, keepdim=True) + 1e-12)
        return cls / norm


def try_load_hf_bge_weights(model: BgeSmallEncoder) -> str:
    """Load cached BAAI/bge-small-en-v1.5 weights from local HuggingFace cache if present."""
    cache_root = Path.home() / ".cache" / "huggingface" / "hub" / "models--BAAI--bge-small-en-v1.5" / "snapshots"
    snaps = sorted(cache_root.glob("*/model.safetensors")) if cache_root.exists() else []
    if not snaps:
        return "seeded_synthetic"
    try:
        from safetensors.torch import load_file
    except ImportError:
        return "seeded_synthetic"
    st_path = snaps[-1]
    if not st_path.exists():
        return "seeded_synthetic"
    state = load_file(str(st_path))
    mapped: dict[str, torch.Tensor] = {}
    mapped["word_embeddings.weight"] = state["embeddings.word_embeddings.weight"]
    mapped["position_embeddings.weight"] = state["embeddings.position_embeddings.weight"]
    mapped["token_type_embeddings.weight"] = state["embeddings.token_type_embeddings.weight"]
    mapped["embed_norm.weight"] = state["embeddings.LayerNorm.weight"]
    mapped["embed_norm.bias"] = state["embeddings.LayerNorm.bias"]
    for layer_index in range(len(model.layers)):
        pfx = f"encoder.layer.{layer_index}"
        dst = f"layers.{layer_index}"
        for part in ("query", "key", "value"):
            mapped[f"{dst}.attention.{part}.weight"] = state[f"{pfx}.attention.self.{part}.weight"]
            mapped[f"{dst}.attention.{part}.bias"] = state[f"{pfx}.attention.self.{part}.bias"]
        mapped[f"{dst}.attention.dense.weight"] = state[f"{pfx}.attention.output.dense.weight"]
        mapped[f"{dst}.attention.dense.bias"] = state[f"{pfx}.attention.output.dense.bias"]
        mapped[f"{dst}.attention.layer_norm.weight"] = state[f"{pfx}.attention.output.LayerNorm.weight"]
        mapped[f"{dst}.attention.layer_norm.bias"] = state[f"{pfx}.attention.output.LayerNorm.bias"]
        mapped[f"{dst}.ffn_in.weight"] = state[f"{pfx}.intermediate.dense.weight"]
        mapped[f"{dst}.ffn_in.bias"] = state[f"{pfx}.intermediate.dense.bias"]
        mapped[f"{dst}.ffn_out.weight"] = state[f"{pfx}.output.dense.weight"]
        mapped[f"{dst}.ffn_out.bias"] = state[f"{pfx}.output.dense.bias"]
        mapped[f"{dst}.output_norm.weight"] = state[f"{pfx}.output.LayerNorm.weight"]
        mapped[f"{dst}.output_norm.bias"] = state[f"{pfx}.output.LayerNorm.bias"]
    model.load_state_dict(mapped, strict=False)
    return "huggingface:BAAI/bge-small-en-v1.5"


def apply_half_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class LlamaBlock(nn.Module):
    def __init__(self, dim: int, q_heads: int, kv_heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.q_heads = q_heads
        self.kv_heads = kv_heads
        self.head_dim = dim // q_heads
        self.repeat_factor = q_heads // kv_heads
        self.norm1 = nn.RMSNorm(dim, eps=1e-5)
        self.q_proj = nn.Linear(dim, q_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.RMSNorm(dim, eps=1e-5)
        self.gate_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.up_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch, seq, dim = x.shape
        h = self.norm1(x)
        queries = self.q_proj(h).view(batch, seq, self.q_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(h).view(batch, seq, self.kv_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(h).view(batch, seq, self.kv_heads, self.head_dim).permute(0, 2, 1, 3)
        queries = apply_half_rope(queries, cos, sin)
        k = apply_half_rope(k, cos, sin)
        if self.repeat_factor > 1:
            k = k.unsqueeze(2).expand(batch, self.kv_heads, self.repeat_factor, seq, self.head_dim).reshape(
                batch, self.q_heads, seq, self.head_dim
            )
            v = v.unsqueeze(2).expand(batch, self.kv_heads, self.repeat_factor, seq, self.head_dim).reshape(
                batch, self.q_heads, seq, self.head_dim
            )
        attn = F.scaled_dot_product_attention(queries, k, v, is_causal=True)
        merged = attn.permute(0, 2, 1, 3).contiguous().view(batch, seq, dim)
        x = x + self.o_proj(merged)
        h2 = self.norm2(x)
        ffn = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + ffn


class LlamaPrefillModel(nn.Module):
    def __init__(
        self,
        vocab_size: int = 32000,
        dim: int = 768,
        num_layers: int = 12,
        q_heads: int = 12,
        kv_heads: int = 4,
        ffn_dim: int = 2048,
        seq_len: int = 128,
    ) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList(
            [LlamaBlock(dim, q_heads, kv_heads, ffn_dim) for _ in range(num_layers)]
        )
        self.norm = nn.RMSNorm(dim, eps=1e-5)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        head_dim = dim // q_heads
        half = head_dim // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) / half))
        pos = torch.arange(seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("rope_cos", torch.cos(freqs).view(1, 1, seq_len, half))
        self.register_buffer("rope_sin", torch.sin(freqs).view(1, 1, seq_len, half))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(input_ids)
        for layer in self.layers:
            x = layer(x, self.rope_cos, self.rope_sin)
        return self.lm_head(self.norm(x))


class BasicBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.downsample: nn.Module | None = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + identity)


class ResNet18(nn.Module):
    def __init__(self, num_classes: int = 1000) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = nn.Sequential(BasicBlock(64, 64, 1), BasicBlock(64, 64, 1))
        self.layer2 = nn.Sequential(BasicBlock(64, 128, 2), BasicBlock(128, 128, 1))
        self.layer3 = nn.Sequential(BasicBlock(128, 256, 2), BasicBlock(256, 256, 1))
        self.layer4 = nn.Sequential(BasicBlock(256, 512, 2), BasicBlock(512, 512, 1))
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(F.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = self.avgpool(x).view(x.shape[0], 512)
        return self.fc(x)


class TorchTrainBlock(nn.Module):
    """Matches marrow_nn.TransformerBlock.forward exactly on 2D [seq, dim] input."""

    def __init__(self, dim: int, ffn_dim: int, head_dim: int) -> None:
        super().__init__()
        self.scale = 1.0 / math.sqrt(head_dim)
        self.norm1 = nn.RMSNorm(dim, eps=1e-5)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.RMSNorm(dim, eps=1e-5)
        self.gate_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.up_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        queries = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h)
        scores = torch.mm(queries, k.t()) * self.scale
        probs = F.softmax(scores, dim=-1)
        attn = torch.mm(probs, v)
        x1 = x + self.o_proj(attn)
        h2 = self.norm2(x1)
        gated = F.silu(self.gate_proj(h2)) * self.up_proj(h2)
        return x1 + self.down_proj(gated)


class TorchTrainStack(nn.Module):
    def __init__(self, num_layers: int = 4, dim: int = 256, ffn_dim: int = 768, heads: int = 4) -> None:
        super().__init__()
        head_dim = dim // heads
        self.blocks = nn.ModuleList([TorchTrainBlock(dim, ffn_dim, head_dim) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        return x


# ---------------------------------------------------------------------------
# Helpers: timing, parity, runner generation
# ---------------------------------------------------------------------------

def count_params(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def time_callable(callback, warmup: int, iters: int, sync_fn=None) -> dict:
    for _ in range(warmup):
        callback()
        if sync_fn is not None:
            sync_fn()
    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        callback()
        if sync_fn is not None:
            sync_fn()
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
    return {
        "warmup": warmup,
        "iters": iters,
        "median_ms": round(statistics.median(times_ms), 3),
        "mean_ms": round(statistics.fmean(times_ms), 3),
        "min_ms": round(min(times_ms), 3),
    }


def export_all_models() -> dict:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    meta: dict = {}
    torch.manual_seed(2026)

    # 1. BGE-small-en-v1.5 (seq=128)
    bge = BgeSmallEncoder(seq_len=128).eval()
    weights_src = try_load_hf_bge_weights(bge)
    bge_ids = torch.randint(100, 15000, (1, 128), dtype=torch.long)
    bge_pt2 = WORK_DIR / "bge_small_en_v1_5.pt2"
    ops_bge = export_module_to_pt2(bge, (bge_ids,), bge_pt2)
    with torch.no_grad():
        bge_ref = bge(bge_ids).cpu().numpy().astype(np.float32)
    np.save(WORK_DIR / "bge_input_ids.npy", bge_ids.numpy().astype(np.int64))
    np.save(WORK_DIR / "bge_ref_out.npy", bge_ref)
    meta["bge_small_en_v1_5"] = {
        "params": count_params(bge),
        "weights_source": weights_src,
        "seq_len": 128,
        "ops": ops_bge,
        "pt2_size_mb": round(bge_pt2.stat().st_size / (1024 * 1024), 2),
    }
    print(f"[export] bge_small_en_v1_5: {meta['bge_small_en_v1_5']['params']:,} params ({weights_src}), {len(ops_bge)} ops, {meta['bge_small_en_v1_5']['pt2_size_mb']} MB")

    # 2. Llama-85M prefill (seq=128)
    llama = LlamaPrefillModel(seq_len=128).eval()
    llama_ids = torch.randint(0, 32000, (1, 128), dtype=torch.long)
    llama_pt2 = WORK_DIR / "llama_85m_prefill.pt2"
    ops_llama = export_module_to_pt2(llama, (llama_ids,), llama_pt2)
    with torch.no_grad():
        llama_ref = llama(llama_ids).cpu().numpy().astype(np.float32)
    np.save(WORK_DIR / "llama_input_ids.npy", llama_ids.numpy().astype(np.int64))
    np.save(WORK_DIR / "llama_ref_out.npy", llama_ref)
    meta["llama_85m_prefill"] = {
        "params": count_params(llama),
        "weights_source": "seeded_synthetic",
        "seq_len": 128,
        "ops": ops_llama,
        "pt2_size_mb": round(llama_pt2.stat().st_size / (1024 * 1024), 2),
    }
    print(f"[export] llama_85m_prefill: {meta['llama_85m_prefill']['params']:,} params, {len(ops_llama)} ops, {meta['llama_85m_prefill']['pt2_size_mb']} MB")

    # 3. ResNet-18 (1x3x224x224)
    resnet = ResNet18().eval()
    img = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    resnet_pt2 = WORK_DIR / "resnet18_224.pt2"
    ops_resnet = export_module_to_pt2(resnet, (img,), resnet_pt2)
    with torch.no_grad():
        resnet_ref = resnet(img).cpu().numpy().astype(np.float32)
    np.save(WORK_DIR / "resnet_input.npy", img.numpy().astype(np.float32))
    np.save(WORK_DIR / "resnet_ref_out.npy", resnet_ref)
    meta["resnet18_224"] = {
        "params": count_params(resnet),
        "weights_source": "seeded_synthetic",
        "input_shape": [1, 3, 224, 224],
        "ops": ops_resnet,
        "pt2_size_mb": round(resnet_pt2.stat().st_size / (1024 * 1024), 2),
    }
    print(f"[export] resnet18_224: {meta['resnet18_224']['params']:,} params, {len(ops_resnet)} ops, {meta['resnet18_224']['pt2_size_mb']} MB")

    (WORK_DIR / "models_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def find_blood_exe() -> str:
    found = shutil.which("blood.exe") or shutil.which("blood")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / "blood"
    return str(candidate)


def build_optin_runner(backend: str, blood_exe: str) -> Path:
    """Build a standalone release marrow_run binary bound to the specified backend layer."""
    if backend == "cpusimd":
        ext = ".exe" if platform.system() == "Windows" else ""
        default_bin = REPO_ROOT / "build" / f"marrow_run{ext}"
        if not default_bin.exists():
            subprocess.run([blood_exe, "build", "marrow_run.main", "--release", "-o", str(default_bin)], cwd=str(REPO_ROOT), check=True)
        return default_bin

    ws = WORK_DIR / f"runner_{backend}"
    if ws.exists():
        shutil.rmtree(ws)
    (ws / "pkg").mkdir(parents=True, exist_ok=True)
    for pkg_name in ("marrow_core", "marrow_io", "marrow_prof"):
        shutil.copytree(REPO_ROOT / "pkg" / pkg_name, ws / "pkg" / pkg_name)
    if backend != "cblas_sys" and (REPO_ROOT / "package.lock").exists():
        shutil.copy2(REPO_ROOT / "package.lock", ws / "package.lock")

    extra_dep = ""
    extra_member = ""
    provide_open = ""
    provide_close = ""
    if backend == "cuda":
        shutil.copytree(REPO_ROOT / "pkg" / "marrow_cuda", ws / "pkg" / "marrow_cuda", ignore=shutil.ignore_patterns("kernels", "workspace.blood"))
        extra_dep = '        Dep { name: "marrow_cuda", allow_ffi: true }\n'
        extra_member = '        "pkg/marrow_cuda",\n'
        provide_open = "provide { marrow_cuda.CudaSys, marrow_cuda.Cuda } {"
        provide_close = "}"
    elif backend == "metal":
        shutil.copytree(REPO_ROOT / "pkg" / "marrow_metal", ws / "pkg" / "marrow_metal", ignore=shutil.ignore_patterns("workspace.blood"))
        extra_dep = '        Dep { name: "marrow_metal", allow_ffi: true }\n'
        extra_member = '        "pkg/marrow_metal",\n'
        provide_open = "provide { marrow_metal.MetalSys, marrow_metal.Metal } {"
        provide_close = "}"
    elif backend == "cblas_sys":
        shutil.copytree(REPO_ROOT / "pkg" / "marrow_cblas_sys", ws / "pkg" / "marrow_cblas_sys")
        extra_dep = (
            '        Dep { name: "blas", source: .Blood }\n'
            '        Dep { name: "blas.cblas", source: .Blood, allow_ffi: true }\n'
            '        Dep { name: "marrow_cblas_sys" }\n'
        )
        extra_member = '        "pkg/marrow_cblas_sys",\n'
        provide_open = "provide { blas.cblas.Sys, blas.cblas.Live, marrow_cblas_sys.Cblas } {"
        provide_close = "}"
    else:
        raise ValueError(f"Unknown backend: {backend}")

    app_dir = ws / "app"
    app_dir.mkdir(parents=True, exist_ok=True)
    (app_dir / "package.blood").write_text(
        f'/// Opt-in {backend} runner for real-model benchmarks.\n'
        'Package {\n'
        '    name: "marrow_run_opt"\n'
        '    version: "0.1.0"\n'
        '    entry: "marrow_run_opt.main"\n'
        '    caps: [.Fs, .Stdio, .Env]\n'
        '    deps: [\n'
        '        Dep { name: "marrow_core" }\n'
        '        Dep { name: "marrow_io" }\n'
        '        Dep { name: "marrow_prof" }\n'
        f'{extra_dep}'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    src = (REPO_ROOT / "tools" / "marrow_run" / "main.blood").read_text(encoding="utf-8")
    src = src.replace("namespace marrow_run", "namespace marrow_run_opt", 1)
    src = src.replace("provide { marrow_core.Backend.CpuSimd } {", provide_open, 1)
    (app_dir / "main.blood").write_text(src, encoding="utf-8")
    (ws / "workspace.blood").write_text(
        'Workspace {\n'
        '    members: [\n'
        '        "pkg/marrow_core",\n'
        '        "pkg/marrow_io",\n'
        '        "pkg/marrow_prof",\n'
        f'{extra_member}'
        '        "app",\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    if backend == "cblas_sys":
        subprocess.run([blood_exe, "pkg", "lock"], cwd=str(ws), check=True)
    ext = ".exe" if platform.system() == "Windows" else ""
    out_bin = ws / f"marrow_run_{backend}{ext}"
    proc = subprocess.run(
        [blood_exe, "build", "marrow_run_opt.main", "--release", "-o", str(out_bin)],
        cwd=str(ws),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed building runner_{backend}:\n{proc.stdout}\n{proc.stderr}")
    return out_bin


def build_train_bin(backend: str, blood_exe: str) -> Path:
    """Build 4-layer TransformerBlock fwd+bwd+AdamW benchmark binary for the requested backend."""
    ws = WORK_DIR / f"train_{backend}"
    if ws.exists():
        shutil.rmtree(ws)
    (ws / "pkg").mkdir(parents=True, exist_ok=True)
    for pkg_name in ("marrow_core", "marrow_autograd", "marrow_nn", "marrow_optim"):
        shutil.copytree(REPO_ROOT / "pkg" / pkg_name, ws / "pkg" / pkg_name)
    if backend != "cblas_sys" and (REPO_ROOT / "package.lock").exists():
        shutil.copy2(REPO_ROOT / "package.lock", ws / "package.lock")

    extra_dep = ""
    extra_member = ""
    provide_hdr = "provide { marrow_core.Backend.CpuSimd } {"
    if backend == "cuda":
        shutil.copytree(REPO_ROOT / "pkg" / "marrow_cuda", ws / "pkg" / "marrow_cuda", ignore=shutil.ignore_patterns("kernels", "workspace.blood"))
        extra_dep = '        Dep { name: "marrow_cuda", allow_ffi: true }\n'
        extra_member = '        "pkg/marrow_cuda",\n'
        provide_hdr = "provide { marrow_cuda.CudaSys, marrow_cuda.Cuda } {"
    elif backend == "metal":
        shutil.copytree(REPO_ROOT / "pkg" / "marrow_metal", ws / "pkg" / "marrow_metal", ignore=shutil.ignore_patterns("workspace.blood"))
        extra_dep = '        Dep { name: "marrow_metal", allow_ffi: true }\n'
        extra_member = '        "pkg/marrow_metal",\n'
        provide_hdr = "provide { marrow_metal.MetalSys, marrow_metal.Metal } {"
    elif backend == "cblas_sys":
        shutil.copytree(REPO_ROOT / "pkg" / "marrow_cblas_sys", ws / "pkg" / "marrow_cblas_sys")
        extra_dep = (
            '        Dep { name: "blas", source: .Blood }\n'
            '        Dep { name: "blas.cblas", source: .Blood, allow_ffi: true }\n'
            '        Dep { name: "marrow_cblas_sys" }\n'
        )
        extra_member = '        "pkg/marrow_cblas_sys",\n'
        provide_hdr = "provide { blas.cblas.Sys, blas.cblas.Live, marrow_cblas_sys.Cblas } {"

    app_dir = ws / "app"
    app_dir.mkdir(parents=True, exist_ok=True)
    (app_dir / "package.blood").write_text(
        '/// 4-layer TransformerBlock fwd+bwd+AdamW benchmark.\n'
        'Package {\n'
        '    name: "train_bench"\n'
        '    version: "0.1.0"\n'
        '    entry: "train_bench.main"\n'
        '    caps: [.Stdio]\n'
        '    deps: [\n'
        '        Dep { name: "marrow_core" }\n'
        '        Dep { name: "marrow_autograd" }\n'
        '        Dep { name: "marrow_nn" }\n'
        '        Dep { name: "marrow_optim" }\n'
        f'{extra_dep}'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    (app_dir / "main.blood").write_text(
        '/// 4-layer TransformerBlock (d=256, ffn=768, heads=4, seq=128) fwd+bwd+AdamW.\n'
        'namespace train_bench\n\n'
        'fn sort_f64(mut vals: Vec<f64>) {\n'
        '    for i in 1u64..vals.len() {\n'
        '        let key = vals[i]\n'
        '        let j = i\n'
        '        while j > 0u64 && vals[j - 1u64] > key { vals[j] = vals[j - 1u64]; j -= 1u64 }\n'
        '        vals[j] = key\n'
        '    }\n'
        '}\n\n'
        'pub fn main() -> u8 needs { std.sys.Stdio } {\n'
        f'    {provide_hdr}\n'
        '        let ctx = marrow_core.Context.default(2026u64)\n'
        '        let reg = marrow_nn.ModuleRegistry.new()\n'
        '        let root = reg.add_module("stack")\n'
        '        let b0 = marrow_nn.TransformerBlock.new(mut ctx, mut reg, "b0", 256u64, 768u64, 4u64, 4u64, 1e-5f32) catch { _ => { return 1u8 } }\n'
        '        let b1 = marrow_nn.TransformerBlock.new(mut ctx, mut reg, "b1", 256u64, 768u64, 4u64, 4u64, 1e-5f32) catch { _ => { return 1u8 } }\n'
        '        let b2 = marrow_nn.TransformerBlock.new(mut ctx, mut reg, "b2", 256u64, 768u64, 4u64, 4u64, 1e-5f32) catch { _ => { return 1u8 } }\n'
        '        let b3 = marrow_nn.TransformerBlock.new(mut ctx, mut reg, "b3", 256u64, 768u64, 4u64, 4u64, 1e-5f32) catch { _ => { return 1u8 } }\n'
        '        reg.register_child(root, "b0", b0.mod_id)\n'
        '        reg.register_child(root, "b1", b1.mod_id)\n'
        '        reg.register_child(root, "b2", b2.mod_id)\n'
        '        reg.register_child(root, "b3", b3.mod_id)\n'
        '        let params = reg.parameters(root)\n'
        '        for param in params {\n'
        '            ctx.set_requires_grad(param, true) catch { _ => { return 2u8 } }\n'
        '            ctx.pin(param) catch { _ => { return 2u8 } }\n'
        '        }\n'
        '        let opt = marrow_optim.AdamW.new(ctx, params, 1e-3f32, 0.9f32, 0.999f32, 1e-8f32, 0.01f32, true) catch { _ => { return 2u8 } }\n'
        '        let x = ctx.randn_f32([128u64, 256u64], false) catch { _ => { return 3u8 } }\n'
        '        let target = ctx.randn_f32([128u64, 256u64], false) catch { _ => { return 3u8 } }\n'
        '        ctx.pin(x) catch { _ => { return 3u8 } }\n'
        '        ctx.pin(target) catch { _ => { return 3u8 } }\n'
        '        let tape = marrow_autograd.Tape.new()\n'
        '        let first_loss: f32 = 0.0f32\n'
        '        let last_loss: f32 = 0.0f32\n'
        '        let warmup: u64 = 3u64\n'
        '        let iters: u64 = 10u64\n'
        '        let times = Vec.with_capacity<f64>(iters)\n'
        '        for step in 0u64..(warmup + iters) {\n'
        '            let mark = ctx.begin_scope()\n'
        '            let t0 = std.perf.now_ns()\n'
        '            opt.zero_grad(mut ctx) catch { _ => { return 4u8 } }\n'
        '            for param in params { ctx.set_grad_node(param, marrow_core.NO_GRAD_NODE) catch { _ => { return 4u8 } } }\n'
        '            tape.clear()\n'
        '            let h0 = b0.forward(mut ctx, mut tape, x) catch { _ => { return 5u8 } }\n'
        '            let h1 = b1.forward(mut ctx, mut tape, h0) catch { _ => { return 5u8 } }\n'
        '            let h2 = b2.forward(mut ctx, mut tape, h1) catch { _ => { return 5u8 } }\n'
        '            let h3 = b3.forward(mut ctx, mut tape, h2) catch { _ => { return 5u8 } }\n'
        '            let loss = marrow_autograd.ag_mse_loss(mut ctx, mut tape, h3, target) catch { _ => { return 5u8 } }\n'
        '            let lv = ctx.to_f32_vec(loss) catch { _ => { return 5u8 } }\n'
        '            if step == 0u64 { first_loss = lv[0u64] }\n'
        '            last_loss = lv[0u64]\n'
        '            tape.backward(mut ctx, loss, .None, false) catch { _ => { return 6u8 } }\n'
        '            opt.step(mut ctx) catch { _ => { return 7u8 } }\n'
        '            let t1 = std.perf.now_ns()\n'
        '            ctx.end_scope(mark)\n'
        '            if step >= warmup { times.push((t1 - t0).to_f64() / 1.0e6f64) }\n'
        '        }\n'
        '        let sum_ms: f64 = 0.0f64\n'
        '        for i in 0u64..times.len() { sum_ms += times[i] }\n'
        '        let mean_ms = sum_ms / times.len().to_f64()\n'
        '        sort_f64(mut times)\n'
        '        let med_ms = times[times.len() / 2u64]\n'
        '        let min_ms = times[0u64]\n'
        '        let med_s = ""\n'
        '        let mean_s = ""\n'
        '        let min_s = ""\n'
        '        let l0_s = ""\n'
        '        let l1_s = ""\n'
        '        std.text.push_f64(mut med_s, med_ms, 3u8)\n'
        '        std.text.push_f64(mut mean_s, mean_ms, 3u8)\n'
        '        std.text.push_f64(mut min_s, min_ms, 3u8)\n'
        '        std.text.push_f64(mut l0_s, first_loss.to_f64(), 4u8)\n'
        '        std.text.push_f64(mut l1_s, last_loss.to_f64(), 4u8)\n'
        '        std.sys.Stdio.write_out("{\\"median_ms\\":${med_s},\\"mean_ms\\":${mean_s},\\"min_ms\\":${min_s},\\"first_loss\\":${l0_s},\\"last_loss\\":${l1_s},\\"params\\":${params.len()}}\\n") catch { err => { std.sys.Stdio.eprintln(std.text.show(err)) } }\n'
        '    }\n'
        '    0u8\n'
        '}\n',
        encoding="utf-8",
    )
    (ws / "workspace.blood").write_text(
        'Workspace {\n'
        '    members: [\n'
        '        "pkg/marrow_core",\n'
        '        "pkg/marrow_autograd",\n'
        '        "pkg/marrow_nn",\n'
        '        "pkg/marrow_optim",\n'
        f'{extra_member}'
        '        "app",\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    if backend == "cblas_sys":
        subprocess.run([blood_exe, "pkg", "lock"], cwd=str(ws), check=True)
    ext = ".exe" if platform.system() == "Windows" else ""
    out_bin = ws / f"train_{backend}{ext}"
    proc = subprocess.run(
        [blood_exe, "build", "train_bench.main", "--release", "-o", str(out_bin)],
        cwd=str(ws),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed building train_{backend}:\n{proc.stdout}\n{proc.stderr}")
    return out_bin


def compare_outputs(actual_path: Path, ref_path: Path) -> dict:
    actual = np.load(actual_path).astype(np.float32)
    ref = np.load(ref_path).astype(np.float32)
    diff = np.abs(actual - ref)
    max_diff = float(diff.max())
    mean_diff = float(diff.mean())
    a_flat = actual.reshape(-1).astype(np.float64)
    r_flat = ref.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(a_flat) * np.linalg.norm(r_flat))
    cos = float(np.dot(a_flat, r_flat) / denom) if denom > 0.0 else 0.0
    return {
        "shape": list(ref.shape),
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
        "cosine_sim": cos,
    }


def run_pytorch_inference_benchmarks(warmup: int, iters: int) -> dict:
    results: dict = {}
    configs: list[tuple[str, str, int | None]] = [("cpu_1t", "cpu", 1)]
    cpu_threads = torch.get_num_threads()
    if cpu_threads > 1:
        configs.append((f"cpu_{cpu_threads}t", "cpu", cpu_threads))
    if platform.system() == "Darwin" and torch.backends.mps.is_available():
        configs.append(("mps", "mps", None))
    if torch.cuda.is_available():
        configs.append(("cuda", "cuda", None))

    bge_ids_np = np.load(WORK_DIR / "bge_input_ids.npy")
    llama_ids_np = np.load(WORK_DIR / "llama_input_ids.npy")
    img_np = np.load(WORK_DIR / "resnet_input.npy")

    torch.manual_seed(2026)
    bge = BgeSmallEncoder(seq_len=128).eval()
    try_load_hf_bge_weights(bge)
    llama = LlamaPrefillModel(seq_len=128).eval()
    resnet = ResNet18().eval()

    model_specs = [
        ("bge_small_en_v1_5", bge, torch.from_numpy(bge_ids_np), 128, "tok/s"),
        ("llama_85m_prefill", llama, torch.from_numpy(llama_ids_np), 128, "tok/s"),
        ("resnet18_224", resnet, torch.from_numpy(img_np), 1, "img/s"),
    ]
    for model_name, model, inp, units, unit_label in model_specs:
        results[model_name] = {}
        for label, device, nthreads in configs:
            if nthreads is not None:
                torch.set_num_threads(nthreads)
            m_dev = model.to(device)
            x_dev = inp.to(device)
            sync_fn = (
                torch.mps.synchronize if device == "mps"
                else (torch.cuda.synchronize if device == "cuda" else None)
            )
            with torch.no_grad():
                stats = time_callable(lambda: m_dev(x_dev), warmup, iters, sync_fn=sync_fn)
            stats["throughput"] = round(units / (stats["median_ms"] / 1000.0), 2)
            stats["unit"] = unit_label
            results[model_name][f"pytorch_{label}"] = stats
            print(f"[torch] {model_name} {label}: median={stats['median_ms']} ms ({stats['throughput']} {unit_label})")
            model.to("cpu")

    # Training benchmark (4-layer TransformerBlock, seq=128, d=256, ffn=768)
    results["llama_4l_train_step"] = {}
    for label, device, nthreads in configs:
        if nthreads is not None:
            torch.set_num_threads(nthreads)
        torch.manual_seed(2026)
        stack = TorchTrainStack(4, 256, 768, 4).to(device)
        opt = torch.optim.AdamW(stack.parameters(), lr=1e-3, weight_decay=0.01)
        x = torch.randn(128, 256, device=device)
        target = torch.randn(128, 256, device=device)
        sync_fn = (
            torch.mps.synchronize if device == "mps"
            else (torch.cuda.synchronize if device == "cuda" else None)
        )
        losses: list[float] = []

        def step() -> None:
            opt.zero_grad(set_to_none=True)
            out = stack(x)
            loss = F.mse_loss(out, target)
            losses.append(float(loss.item()))
            loss.backward()
            opt.step()

        stats = time_callable(step, 3, 10, sync_fn=sync_fn)
        stats["first_loss"] = round(losses[0], 4)
        stats["last_loss"] = round(losses[-1], 4)
        stats["throughput"] = round(128.0 / (stats["median_ms"] / 1000.0), 2)
        stats["unit"] = "tok/s"
        results["llama_4l_train_step"][f"pytorch_{label}"] = stats
        print(f"[torch] llama_4l_train_step {label}: median={stats['median_ms']} ms ({stats['throughput']} tok/s) loss {stats['first_loss']}->{stats['last_loss']}")
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--backends", type=str, default="")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    if not args.skip_export:
        meta = export_all_models()
    else:
        meta = json.loads((WORK_DIR / "models_meta.json").read_text(encoding="utf-8"))
    if args.export_only:
        return 0

    if args.backends:
        backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    elif platform.system() == "Darwin" and platform.machine() == "arm64":
        backends = ["cpusimd", "cblas_sys", "metal"]
    elif shutil.which("nvidia-smi") or shutil.which("nvidia-smi.exe"):
        backends = ["cpusimd", "cuda"]
    else:
        backends = ["cpusimd"]

    out_path = Path(args.out) if args.out else (
        RESULTS_DIR / ("real-model-benchmarks-macos.json" if platform.system() == "Darwin" else "real-model-benchmarks-pc.json")
    )
    blood_exe = find_blood_exe()
    host_info = {
        "os": platform.system(),
        "arch": platform.machine(),
        "cpu": (
            subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            if platform.system() == "Darwin"
            else platform.processor()
        ),
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "torch_mps": bool(platform.system() == "Darwin" and torch.backends.mps.is_available()),
        "torch_cuda": bool(torch.cuda.is_available()),
    }

    print(f"=== Running PyTorch baselines ({host_info['os']} {host_info['arch']}) ===")
    torch_results = run_pytorch_inference_benchmarks(args.warmup, args.iters)

    marrow_results: dict = {k: {} for k in ("bge_small_en_v1_5", "llama_85m_prefill", "resnet18_224", "llama_4l_train_step")}
    parity_summary: dict = {}

    model_io = [
        ("bge_small_en_v1_5", "bge_small_en_v1_5.pt2", "bge_input_ids.npy", "bge_ref_out.npy", 128, "tok/s", 1e-4),
        ("llama_85m_prefill", "llama_85m_prefill.pt2", "llama_input_ids.npy", "llama_ref_out.npy", 128, "tok/s", 1e-3),
        ("resnet18_224", "resnet18_224.pt2", "resnet_input.npy", "resnet_ref_out.npy", 1, "img/s", 1e-3),
    ]

    for backend in backends:
        print(f"=== Building marrow runner for backend={backend} ===")
        runner_bin = build_optin_runner(backend, blood_exe)
        for model_name, pt2_file, in_file, ref_file, units, unit_label, tol in model_io:
            actual_out = WORK_DIR / f"{model_name}_{backend}_out.npy"
            cmd = [
                str(runner_bin),
                str(WORK_DIR / pt2_file),
                "--in", str(WORK_DIR / in_file),
                "--out", str(actual_out),
                "--warmup", str(args.warmup),
                "--iters", str(args.iters),
                "--bench",
            ]
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
            if proc.returncode != 0:
                print(f"[FAIL] {model_name} {backend}: rc={proc.returncode} stderr={proc.stderr.strip()}")
                marrow_results[model_name][f"marrow_{backend}"] = {"error": proc.stderr.strip(), "returncode": proc.returncode}
                continue
            timing = json.loads(proc.stdout.strip().splitlines()[-1])
            parity = compare_outputs(actual_out, WORK_DIR / ref_file)
            passed = parity["max_abs_diff"] < tol and parity["cosine_sim"] >= 0.99999
            timing["throughput"] = round(units / (timing["median_ms"] / 1000.0), 2)
            timing["unit"] = unit_label
            timing["parity_pass"] = passed
            timing["max_abs_diff"] = parity["max_abs_diff"]
            timing["cosine_sim"] = parity["cosine_sim"]
            marrow_results[model_name][f"marrow_{backend}"] = timing
            if backend == "cpusimd":
                parity_summary[model_name] = {**parity, "tol": tol, "pass": passed}
            print(f"[marrow:{backend}] {model_name}: median={timing['median_ms']} ms ({timing['throughput']} {unit_label}) max_diff={parity['max_abs_diff']:.2e} cos={parity['cosine_sim']:.7f} pass={passed}")

        print(f"=== Building marrow training bench for backend={backend} ===")
        train_bin = build_train_bin(backend, blood_exe)
        tproc = subprocess.run([str(train_bin)], cwd=str(REPO_ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if tproc.returncode != 0:
            print(f"[FAIL] train {backend}: rc={tproc.returncode} stderr={tproc.stderr.strip()}")
            marrow_results["llama_4l_train_step"][f"marrow_{backend}"] = {"error": tproc.stderr.strip(), "returncode": tproc.returncode}
        else:
            tstats = json.loads(tproc.stdout.strip().splitlines()[-1])
            tstats["throughput"] = round(128.0 / (tstats["median_ms"] / 1000.0), 2)
            tstats["unit"] = "tok/s"
            marrow_results["llama_4l_train_step"][f"marrow_{backend}"] = tstats
            print(f"[marrow:{backend}] llama_4l_train_step: median={tstats['median_ms']} ms ({tstats['throughput']} tok/s) loss {tstats['first_loss']}->{tstats['last_loss']}")

    merged_models = {}
    for model_name in ("bge_small_en_v1_5", "llama_85m_prefill", "resnet18_224", "llama_4l_train_step"):
        merged_models[model_name] = {
            **torch_results.get(model_name, {}),
            **marrow_results.get(model_name, {}),
        }

    receipt = {
        "schema": "marrow-real-model-benchmarks/v1",
        "host": host_info,
        "models_meta": meta,
        "parity": parity_summary,
        "benchmarks": merged_models,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"Saved receipt to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
