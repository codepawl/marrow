"""End-to-end Wave E3 CUDA/Metal perf & parity, CPU LLM decode, Qwen3-0.6B bench, and profiler gate."""
from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]

GPU_E3_PROBE_BLOOD = r"""
namespace e3_gpu_probe

fn fmt_f(val: f64, digits: u8) -> str {
    let out = ""
    std.text.push_f64(mut out, val, digits)
    out
}

pub fn main() -> u8 needs { std.sys.Stdio } {
    provide { __NEEDS_SERVICES__ } {
    let init_rc = __GPU_INIT__
    if init_rc != 0i32 {
        std.sys.Stdio.write_out("ERR init=${init_rc}\n") catch { _ => {} }
        return 10u8
    }
    provide { __BACKEND_LAYER__ } {
        let base_live = __LIVE_ALLOCS__
        let dev = __DEVICE_VAL__
        let ctx = marrow_core.Context.default(930u64)

        // 1. Native typed BF16 embedding (vocab=8192, dim=256) + softmax + CE + RoPE parity
        let mark1 = ctx.begin_scope()
        let vocab: u64 = 8192u64
        let dim: u64 = 256u64
        let emb_vals = Vec.with_capacity<f32>(vocab * dim)
        for i in 0u64..(vocab * dim) {
            emb_vals.push(((i % 31u64).to_f32() - 15.0f32) * 0.05f32)
        }
        let emb_bf16 = Vec.with_capacity<marrow_core.Bf16>(vocab * dim)
        for i in 0u64..(vocab * dim) { emb_bf16.push(marrow_core.Bf16.from_f32_rne(emb_vals[i])) }
        let emb_c = ctx.from_bf16_slice(emb_bf16.view_of(), [vocab, dim], false) catch { _ => return 11u8 }
        let emb_d = ctx.to_device_backend(emb_c, dev) catch { _ => return 11u8 }
        let ids_c = ctx.from_i64_slice([0i64, 17i64, 4095i64, 8191i64], [1u64, 4u64], false) catch { _ => return 11u8 }
        let ids_d = ctx.to_device_backend(ids_c, dev) catch { _ => return 11u8 }
        let eo_d = ctx.dev_embedding(emb_d, ids_d) catch { _ => return 12u8 }
        let eo_c = ctx.to_f32_vec(ctx.to_device_backend(eo_d, marrow_core.Device.Cpu) catch { _ => return 12u8 }) catch { _ => return 12u8 }
        let emb_err: f32 = 0.0f32
        let check_ids = [0u64, 17u64, 4095u64, 8191u64]
        for row_idx in 0u64..4u64 {
            let tok_id = check_ids[row_idx]
            for col_idx in 0u64..dim {
                let want = emb_bf16[tok_id * dim + col_idx].to_f32()
                let diff = std.f32.abs(eo_c[row_idx * dim + col_idx] - want)
                if diff > emb_err { emb_err = diff }
            }
        }
        // Native BF16 softmax + RoPE
        let sm_d = ctx.softmax(eo_d, -1i64) catch { _ => return 13u8 }
        let sm_c = ctx.to_f32_vec(ctx.to_device_backend(sm_d, marrow_core.Device.Cpu) catch { _ => return 13u8 }) catch { _ => return 13u8 }
        let sm_sum: f32 = 0.0f32
        for col_idx in 0u64..dim { sm_sum += sm_c[col_idx] }
        let sm_err = std.f32.abs(sm_sum - 1.0f32)
        // Native BF16 CE fwd+bwd
        let tgt_c = ctx.from_i64_slice([3i64, 10i64, 100i64, 255i64], [4u64], false) catch { _ => return 14u8 }
        let tgt_d = ctx.to_device_backend(tgt_c, dev) catch { _ => return 14u8 }
        let eo_2d = ctx.view(eo_d, [4u64, dim]) catch { _ => return 14u8 }
        let (ce_loss_d, ce_dl_opt) = ctx.dev_ce_fwd_bwd(eo_2d, tgt_d, -100i64, 0.0f32, true, 1.0f32) catch { _ => return 14u8 }
        let ce_lv = (ctx.to_f32_vec(ctx.to_device_backend(ce_loss_d, marrow_core.Device.Cpu) catch { _ => return 14u8 }) catch { _ => return 14u8 })[0u64]
        let has_ce_dl = ce_dl_opt is .Some(_)
        // Native BF16 RoPE
        let r_in_d = ctx.view(eo_d, [1u64, 1u64, 4u64, dim]) catch { _ => return 15u8 }
        let r_out_d = ctx.dev_rope(r_in_d, 4u64, 0i64, 10000.0f32, false) catch { _ => return 15u8 }
        let r_back_d = ctx.dev_rope(r_out_d, 4u64, 0i64, 10000.0f32, true) catch { _ => return 15u8 }
        let r_back_c = ctx.to_f32_vec(ctx.to_device_backend(r_back_d, marrow_core.Device.Cpu) catch { _ => return 15u8 }) catch { _ => return 15u8 }
        let rope_err: f32 = 0.0f32
        for i in 0u64..(4u64 * dim) {
            let diff = std.f32.abs(r_back_c[i] - eo_c[i])
            if diff > rope_err { rope_err = diff }
        }
        ctx.end_scope_backend(mark1)
        if !(emb_err < 1.0e-5f32 && sm_err < 2.0e-2f32 && ce_lv > 0.0f32 && has_ce_dl && rope_err < 5.0e-2f32) {
            std.sys.Stdio.write_out("ERR bf16 emb=${fmt_f(emb_err.to_f64(), 6u8)} sm=${fmt_f(sm_err.to_f64(), 5u8)} ce=${fmt_f(ce_lv.to_f64(), 4u8)} rope=${fmt_f(rope_err.to_f64(), 5u8)}\n") catch { _ => {} }
            return 16u8
        }

        // 2. Block-parallel reduce_axis (sum, mean, max, min, argmax over 65536 elements)
        let mark2 = ctx.begin_scope()
        let rn: u64 = 65536u64
        let r_vals = Vec.with_capacity<f32>(rn)
        let ref_sum: f64 = 0.0f64
        let ref_max: f32 = -3.0e38f32
        let ref_min: f32 = 3.0e38f32
        let ref_argmax: i64 = 0i64
        for i in 0u64..rn {
            let v = ((i % 257u64).to_f32() - 128.0f32) * 0.01f32 + (if i == 43211u64 { 5.0f32 } else if i == 12345u64 { -6.0f32 } else { 0.0f32 })
            r_vals.push(v)
            ref_sum += v.to_f64()
            if v > ref_max { ref_max = v; ref_argmax = i.to_i64() }
            if v < ref_min { ref_min = v }
        }
        let r_cpu = ctx.from_f32_slice(r_vals.view_of(), [1u64, rn], false) catch { _ => return 20u8 }
        let r_dev = ctx.to_device_backend(r_cpu, dev) catch { _ => return 20u8 }
        let t_r0 = std.perf.now_ns()
        let sum_d = ctx.sum_dim(r_dev, 1i64, false) catch { _ => return 21u8 }
        let mean_d = ctx.mean_dim(r_dev, 1i64, false) catch { _ => return 21u8 }
        let (max_d, max_idx_d) = ctx.dev_minmax_dim(r_dev, 1i64, false, true) catch { _ => return 21u8 }
        let (min_d, _min_idx_d) = ctx.dev_minmax_dim(r_dev, 1i64, false, false) catch { _ => return 21u8 }
        let _sync_rc = marrow_core.Backend.dev_sync(dev)
        let red_ms = (std.perf.now_ns() - t_r0).to_f64() / 1.0e6f64
        let sum_v = (ctx.to_f32_vec(ctx.to_device_backend(sum_d, marrow_core.Device.Cpu) catch { _ => return 22u8 }) catch { _ => return 22u8 })[0u64]
        let mean_v = (ctx.to_f32_vec(ctx.to_device_backend(mean_d, marrow_core.Device.Cpu) catch { _ => return 22u8 }) catch { _ => return 22u8 })[0u64]
        let max_v = (ctx.to_f32_vec(ctx.to_device_backend(max_d, marrow_core.Device.Cpu) catch { _ => return 22u8 }) catch { _ => return 22u8 })[0u64]
        let min_v = (ctx.to_f32_vec(ctx.to_device_backend(min_d, marrow_core.Device.Cpu) catch { _ => return 22u8 }) catch { _ => return 22u8 })[0u64]
        let argmax_v = (ctx.to_i64_vec(ctx.to_device_backend(max_idx_d, marrow_core.Device.Cpu) catch { _ => return 22u8 }) catch { _ => return 22u8 })[0u64]
        let red_err = std.f32.abs(sum_v - ref_sum.to_f32()) + std.f32.abs(mean_v - (ref_sum / rn.to_f64()).to_f32())
        ctx.end_scope_backend(mark2)
        if !(red_err < 1.0e-2f32 && std.f32.abs(max_v - ref_max) < 1.0e-5f32 && std.f32.abs(min_v - ref_min) < 1.0e-5f32 && argmax_v == ref_argmax) {
            std.sys.Stdio.write_out("ERR reduce sum=${fmt_f(sum_v.to_f64(), 4u8)} vs ${fmt_f(ref_sum, 4u8)} argmax=${argmax_v} vs ${ref_argmax}\n") catch { _ => {} }
            return 23u8
        }

        // 3. im2col+GEMM Conv2d fwd + bwd parity vs CPU (B=2, C=16->32, H=16, W=16, k=3, pad=1)
        let mark3 = ctx.begin_scope()
        let cx_c = ctx.randn_f32([2u64, 16u64, 16u64, 16u64], true) catch { _ => return 30u8 }
        let cw_c = ctx.randn_f32([32u64, 16u64, 3u64, 3u64], true) catch { _ => return 30u8 }
        let cb_c = ctx.randn_f32([32u64], true) catch { _ => return 30u8 }
        let cy_ref = provide { marrow_core.Backend.CpuSimd } { ctx.conv2d(cx_c, cw_c, .Some(cb_c), 1i64, 1i64, 1i64, 1i64, 1i64, 1i64, 1i64) catch { _ => return 30u8 } }
        let cy_ref_v = ctx.to_f32_vec(cy_ref) catch { _ => return 30u8 }

        let cx_d = ctx.to_device_backend(cx_c, dev) catch { _ => return 31u8 }
        let cw_d = ctx.to_device_backend(cw_c, dev) catch { _ => return 31u8 }
        let cb_d = ctx.to_device_backend(cb_c, dev) catch { _ => return 31u8 }
        ctx.pin(cx_d) catch { _ => return 31u8 }
        ctx.pin(cw_d) catch { _ => return 31u8 }
        ctx.pin(cb_d) catch { _ => return 31u8 }
        ctx.set_requires_grad(cx_d, true) catch { _ => return 31u8 }
        ctx.set_requires_grad(cw_d, true) catch { _ => return 31u8 }
        ctx.set_requires_grad(cb_d, true) catch { _ => return 31u8 }
        let t_c0 = std.perf.now_ns()
        let ctape = marrow_autograd.Tape.new()
        let cy_d = marrow_autograd.ag_conv2d(mut ctx, mut ctape, cx_d, cw_d, .Some(cb_d), 1u64, 1u64, 1u64, 1u64, 1u64, 1u64, 1u64) catch { _ => return 32u8 }
        let closs = marrow_autograd.ag_mean_all(mut ctx, mut ctape, cy_d) catch { _ => return 32u8 }
        ctape.backward(mut ctx, closs, .None, false) catch { _ => return 32u8 }
        let _sync_c = marrow_core.Backend.dev_sync(dev)
        let conv_ms = (std.perf.now_ns() - t_c0).to_f64() / 1.0e6f64
        let cy_gpu_v = ctx.to_f32_vec(ctx.to_device_backend(cy_d, marrow_core.Device.Cpu) catch { _ => return 32u8 }) catch { _ => return 32u8 }
        let conv_err: f32 = 0.0f32
        for i in 0u64..cy_ref_v.len() {
            let diff = std.f32.abs(cy_gpu_v[i] - cy_ref_v[i])
            if diff > conv_err { conv_err = diff }
        }
        let has_cg = ((ctx.get_grad(cx_d) catch { _ => return 33u8 }) is .Some(_)) && ((ctx.get_grad(cw_d) catch { _ => return 33u8 }) is .Some(_)) && ((ctx.get_grad(cb_d) catch { _ => return 33u8 }) is .Some(_))
        ctx.zero_grad_backend(cx_d) catch { _ => return 33u8 }
        ctx.zero_grad_backend(cw_d) catch { _ => return 33u8 }
        ctx.zero_grad_backend(cb_d) catch { _ => return 33u8 }
        ctx.unpin_and_release(cx_d) catch { _ => return 33u8 }
        ctx.unpin_and_release(cw_d) catch { _ => return 33u8 }
        ctx.unpin_and_release(cb_d) catch { _ => return 33u8 }
        ctx.end_scope_backend(mark3)
        if !(conv_err < 1.0e-3f32 && has_cg) {
            std.sys.Stdio.write_out("ERR conv err=${fmt_f(conv_err.to_f64(), 6u8)} grads=${has_cg}\n") catch { _ => {} }
            return 34u8
        }

        // 4. BMM (batch=8, 64x64 @ 64x64) + Muon (64x64) + D2D clone loop + allocator split/coalesce
        let mark4 = ctx.begin_scope()
        let ba_c = ctx.randn_f32([8u64, 64u64, 64u64], false) catch { _ => return 40u8 }
        let bb_c = ctx.randn_f32([8u64, 64u64, 64u64], false) catch { _ => return 40u8 }
        let bc_ref = provide { marrow_core.Backend.CpuSimd } { ctx.bmm(ba_c, bb_c) catch { _ => return 40u8 } }
        let bc_ref_v = ctx.to_f32_vec(bc_ref) catch { _ => return 40u8 }
        let ba_d = ctx.to_device_backend(ba_c, dev) catch { _ => return 41u8 }
        let bb_d = ctx.to_device_backend(bb_c, dev) catch { _ => return 41u8 }
        let t_b0 = std.perf.now_ns()
        let bc_d = ctx.dev_bmm(ba_d, bb_d) catch { _ => return 41u8 }
        let bc_d2 = ctx.dev_clone_tensor(bc_d) catch { _ => return 41u8 }
        let _sync_b = marrow_core.Backend.dev_sync(dev)
        let bmm_ms = (std.perf.now_ns() - t_b0).to_f64() / 1.0e6f64
        let bc_gpu_v = ctx.to_f32_vec(ctx.to_device_backend(bc_d2, marrow_core.Device.Cpu) catch { _ => return 41u8 }) catch { _ => return 41u8 }
        let bmm_err: f32 = 0.0f32
        for i in 0u64..bc_ref_v.len() {
            let diff = std.f32.abs(bc_gpu_v[i] - bc_ref_v[i])
            if diff > bmm_err { bmm_err = diff }
        }
        // Muon 64x64 3-step on GPU
        let mw_c = ctx.randn_f32([64u64, 64u64], false) catch { _ => return 42u8 }
        let mg_c = ctx.randn_f32([64u64, 64u64], false) catch { _ => return 42u8 }
        let mw_d = ctx.to_device_backend(mw_c, dev) catch { _ => return 42u8 }
        let mg_d = ctx.to_device_backend(mg_c, dev) catch { _ => return 42u8 }
        let mm_d = ctx.full_on_device([64u64, 64u64], 0.0f32, marrow_core.DType.F32, dev, true) catch { _ => return 42u8 }
        let (mp_ptr, _mp_d, _mp_m) = ctx.dev_tensor_ptr(mw_d) catch { _ => return 42u8 }
        let (mg_ptr, _mg_d, _mg_m) = ctx.dev_tensor_ptr(mg_d) catch { _ => return 42u8 }
        let (mm_ptr, _mm_d, _mm_m) = ctx.dev_tensor_ptr(mm_d) catch { _ => return 42u8 }
        ctx.pin(mw_d) catch { _ => return 42u8 }
        let t_m0 = std.perf.now_ns()
        for _step in 0u64..3u64 {
            match marrow_core.Backend.dev_exec(dev, marrow_core.DEV_OP_MUON_STEP, marrow_core.DType.F32, [mp_ptr, mg_ptr, mm_ptr], [64i64, 64i64, 5i64], [0.02f32, 0.95f32, 0.01f32]) {
                .Ok(_) => {}
                .Err(_) => return 42u8
            }
        }
        let _sync_m = marrow_core.Backend.dev_sync(dev)
        let muon_ms = (std.perf.now_ns() - t_m0).to_f64() / 1.0e6f64
        ctx.unpin_and_release(mw_d) catch { _ => return 42u8 }
        ctx.unpin_and_release(mm_d) catch { _ => return 42u8 }
        // Allocator split/coalesce stress loop
        for iter in 0u64..6u64 {
            let lmark = ctx.begin_scope()
            let sz = 1024u64 + iter * 2048u64
            let a_tmp = ctx.full_on_device([sz], 1.0f32, marrow_core.DType.F32, dev, false) catch { _ => return 43u8 }
            let _b_tmp = ctx.dev_clone_tensor(a_tmp) catch { _ => return 43u8 }
            ctx.end_scope_backend(lmark)
        }
        ctx.end_scope_backend(mark4)
        if !(bmm_err < 1.0e-3f32) {
            std.sys.Stdio.write_out("ERR bmm err=${fmt_f(bmm_err.to_f64(), 6u8)}\n") catch { _ => {} }
            return 44u8
        }

        ctx.drain_external_frees_backend()
        let leak = __LIVE_ALLOCS__ - base_live
        std.sys.Stdio.write_out("GPU_E3_OK emb=${fmt_f(emb_err.to_f64(), 6u8)} sm=${fmt_f(sm_err.to_f64(), 5u8)} rope=${fmt_f(rope_err.to_f64(), 5u8)} red_ms=${fmt_f(red_ms, 2u8)} conv_err=${fmt_f(conv_err.to_f64(), 6u8)} conv_ms=${fmt_f(conv_ms, 2u8)} bmm_err=${fmt_f(bmm_err.to_f64(), 6u8)} bmm_ms=${fmt_f(bmm_ms, 2u8)} muon_ms=${fmt_f(muon_ms, 2u8)} leak=${leak}\n") catch { _ => {} }
        if leak != 0u64 { return 99u8 }
    }
    }
    0u8
}
"""


def find_local_qwen3_hf() -> Path | None:
    env_dir = os.environ.get("MARROW_QWEN3_DIR")
    if env_dir and (Path(env_dir) / "model.safetensors").is_file():
        return Path(env_dir)
    candidates = [
        Path.home() / ".cache" / "models" / "hf_marrow" / "Qwen3-0.6B",
        Path("D:" + os.sep) / "models" / "hf_marrow" / "Qwen3-0.6B",
        Path.home() / ".cache" / "marrow_hf" / "Qwen3-0.6B",
    ]
    for candidate in candidates:
        if (candidate / "model.safetensors").is_file() and (candidate / "config.json").is_file() and (candidate / "tokenizer.json").is_file():
            return candidate
    return None


def find_local_qwen3_gguf() -> Path | None:
    env_gguf = os.environ.get("MARROW_QWEN3_GGUF")
    if env_gguf and Path(env_gguf).is_file():
        return Path(env_gguf)
    roots = [
        Path.home() / "models",
        Path.home() / ".cache" / "models",
        Path("D:" + os.sep) / "models",
    ]
    for root in roots:
        if not root.is_dir():
            continue
        for match in sorted(root.rglob("*Qwen3-0.6B*.gguf")):
            if match.is_file():
                return match
        for match in sorted(root.rglob("*qwen3-0.6b*.gguf")):
            if match.is_file():
                return match
    return None


def write_mini_qwen3_hf(target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    vocab, dim, hidden, depth, heads, kv_heads, head_dim = 64, 32, 64, 2, 4, 2, 8
    config = {
        "model_type": "qwen3",
        "hidden_size": dim,
        "intermediate_size": hidden,
        "num_hidden_layers": depth,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": True,
        "eos_token_id": 4,
    }
    (target_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    tokens = {chr(97 + i): i + 10 for i in range(26)}
    tokens.update({"<|im_start|>": 1, "<|im_end|>": 4, "user": 2, "assistant": 3, "\n": 5, " ": 6, "Hello": 7, "!": 8, "?": 9})
    tok = {
        "version": "1.0",
        "added_tokens": [
            {"id": 1, "content": "<|im_start|>", "special": True},
            {"id": 4, "content": "<|im_end|>", "special": True},
        ],
        "model": {"type": "BPE", "vocab": tokens, "merges": []},
    }
    (target_dir / "tokenizer.json").write_text(json.dumps(tok), encoding="utf-8")

    def make_tensor(shape: list[int], seed: int) -> bytes:
        count = math.prod(shape)
        vals = [math.sin((seed * 131 + i * 17) * 0.13) * 0.08 for i in range(count)]
        return struct.pack(f"<{count}f", *vals)

    def make_ones(shape: list[int]) -> bytes:
        count = math.prod(shape)
        return struct.pack(f"<{count}f", *([1.0] * count))

    tensors: dict[str, tuple[list[int], bytes]] = {}
    tensors["model.embed_tokens.weight"] = ([vocab, dim], make_tensor([vocab, dim], 1))
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    for layer_index in range(depth):
        prefix = f"model.layers.{layer_index}"
        tensors[f"{prefix}.input_layernorm.weight"] = ([dim], make_ones([dim]))
        tensors[f"{prefix}.post_attention_layernorm.weight"] = ([dim], make_ones([dim]))
        tensors[f"{prefix}.self_attn.q_norm.weight"] = ([head_dim], make_ones([head_dim]))
        tensors[f"{prefix}.self_attn.k_norm.weight"] = ([head_dim], make_ones([head_dim]))
        tensors[f"{prefix}.self_attn.q_proj.weight"] = ([q_dim, dim], make_tensor([q_dim, dim], 10 + layer_index * 7))
        tensors[f"{prefix}.self_attn.k_proj.weight"] = ([kv_dim, dim], make_tensor([kv_dim, dim], 11 + layer_index * 7))
        tensors[f"{prefix}.self_attn.v_proj.weight"] = ([kv_dim, dim], make_tensor([kv_dim, dim], 12 + layer_index * 7))
        tensors[f"{prefix}.self_attn.o_proj.weight"] = ([dim, q_dim], make_tensor([dim, q_dim], 13 + layer_index * 7))
        tensors[f"{prefix}.mlp.gate_proj.weight"] = ([hidden, dim], make_tensor([hidden, dim], 14 + layer_index * 7))
        tensors[f"{prefix}.mlp.up_proj.weight"] = ([hidden, dim], make_tensor([hidden, dim], 15 + layer_index * 7))
        tensors[f"{prefix}.mlp.down_proj.weight"] = ([dim, hidden], make_tensor([dim, hidden], 16 + layer_index * 7))
    tensors["model.norm.weight"] = ([dim], make_ones([dim]))

    header = {}
    payload = bytearray()
    for name, (shape, data) in tensors.items():
        start = len(payload)
        payload.extend(data)
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [start, len(payload)]}
    header_bytes = json.dumps(header).encode("utf-8")
    (target_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(payload))
    return target_dir


def run_gpu_e3_probe(is_macos: bool, env: dict) -> dict:
    workspace = ROOT / "build" / ("e3_metal_ws" if is_macos else "e3_cuda_ws")
    if workspace.exists():
        shutil.rmtree(workspace)
    (workspace / "pkg").mkdir(parents=True, exist_ok=True)
    for name in ["marrow_core", "marrow_autograd", "marrow_nn", "marrow_optim", "marrow_io", "marrow_tokenizer", "marrow_data"]:
        shutil.copytree(ROOT / "pkg" / name, workspace / "pkg" / name)
    gpu_pkg = "marrow_metal" if is_macos else "marrow_cuda"
    shutil.copytree(ROOT / "pkg" / gpu_pkg, workspace / "pkg" / gpu_pkg, ignore=shutil.ignore_patterns("kernels", "workspace.blood"))
    if (ROOT / "package.lock").exists():
        shutil.copy2(ROOT / "package.lock", workspace / "package.lock")
    if not is_macos:
        cubin = ROOT / "build" / "marrow_cuda_train_ops.cubin"
        shutil.copy2(cubin, workspace / "marrow_cuda_train_ops.cubin")
        (workspace / "build").mkdir(exist_ok=True)
        shutil.copy2(cubin, workspace / "build" / "marrow_cuda_train_ops.cubin")

    probe_dir = workspace / "probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    if is_macos:
        source = (
            GPU_E3_PROBE_BLOOD.replace("__BACKEND_LAYER__", "marrow_metal.MetalDevice")
            .replace("__NEEDS_SERVICES__", "marrow_metal.MetalSys, marrow_metal.MetalTrainSys, marrow_metal.MetalDevSys")
            .replace("__GPU_INIT__", "marrow_metal.MetalTrainSys.init()")
            .replace("__LIVE_ALLOCS__", "marrow_metal.MetalTrainSys.live_allocs()")
            .replace("__DEVICE_VAL__", "marrow_core.Device.Metal { index: 0u8 }")
        )
    else:
        source = (
            GPU_E3_PROBE_BLOOD.replace("__BACKEND_LAYER__", "marrow_cuda.CudaDevice")
            .replace("__NEEDS_SERVICES__", "marrow_cuda.CudaSys, marrow_cuda.CudaTrainSys, marrow_cuda.CudaDevSys")
            .replace("__GPU_INIT__", 'marrow_cuda.CudaTrainSys.init(std.bytes.of_str("build/marrow_cuda_train_ops.cubin"), 33u64)')
            .replace("__LIVE_ALLOCS__", "marrow_cuda.CudaTrainSys.live_allocs()")
            .replace("__DEVICE_VAL__", "marrow_core.Device.Cuda { index: 0u8 }")
        )
    pkg_toml = (
        'Package {\n  name: "e3_gpu_probe"\n  version: "0.1.0"\n'
        '  caps: [.Stdio, .Fs, .Env]\n'
        '  deps: [\n'
        '    Dep { name: "marrow_core" }\n'
        '    Dep { name: "marrow_autograd" }\n'
        '    Dep { name: "marrow_nn" }\n'
        '    Dep { name: "marrow_optim" }\n'
        '    Dep { name: "marrow_io" }\n'
        f'    Dep {{ name: "{gpu_pkg}", allow_ffi: true }}\n'
        '  ]\n}\n'
    )
    (probe_dir / "main.blood").write_text(source, encoding="utf-8")
    (probe_dir / "package.blood").write_text(pkg_toml, encoding="utf-8")
    ws_blood = (
        'Workspace {\n  members: [\n'
        '    "pkg/marrow_core",\n'
        '    "pkg/marrow_autograd",\n'
        '    "pkg/marrow_nn",\n'
        '    "pkg/marrow_optim",\n'
        '    "pkg/marrow_io",\n'
        '    "pkg/marrow_tokenizer",\n'
        '    "pkg/marrow_data",\n'
        f'    "pkg/{gpu_pkg}",\n'
        '    "probe",\n'
        '  ]\n}\n'
    )
    (workspace / "workspace.blood").write_text(ws_blood, encoding="utf-8")

    proc = subprocess.run(
        ["blood", "run", "--release", "e3_gpu_probe.main"],
        cwd=str(workspace),
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    print("GPU_E3_PROBE:", proc.returncode, repr(proc.stdout.strip()), repr(proc.stderr.strip()[-400:]))
    assert proc.returncode == 0 and "GPU_E3_OK" in proc.stdout, f"E3 GPU probe failed rc={proc.returncode}: {proc.stdout}\n{proc.stderr}"
    return {"passed": True, "output": proc.stdout.strip()}


def run_json_cmd(cmd: list[str], env: dict, timeout: int = 300) -> dict:
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise AssertionError(f"cmd failed rc={proc.returncode}: {cmd}\nstdout={proc.stdout}\nstderr={proc.stderr}")
    line = proc.stdout.strip().splitlines()[-1]
    return json.loads(line)


def run_decode_checks(is_macos: bool, env: dict) -> dict:
    exe = ROOT / "build" / ("marrow_run" if is_macos else "marrow_run.exe")
    work = ROOT / "build" / "e3_cli_work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    mini_dir = write_mini_qwen3_hf(work / "mini_qwen3")

    cpu_f32 = run_json_cmd([str(exe), "generate", str(mini_dir), "--prompt", "Hello", "--device", "cpu", "--quant", "f32", "--deterministic", "--max-tokens", "8", "--format", "json"], env)
    gpu_f32 = run_json_cmd([str(exe), "generate", str(mini_dir), "--prompt", "Hello", "--device", "auto", "--quant", "f32", "--deterministic", "--max-tokens", "8", "--format", "json"], env)
    assert cpu_f32["device"] == "cpu" and cpu_f32["generated_tokens"] > 0, f"bad cpu decode: {cpu_f32}"
    assert cpu_f32["token_ids"] == gpu_f32["token_ids"], f"CPU/GPU greedy mismatch: cpu={cpu_f32['token_ids']} gpu={gpu_f32['token_ids']}"

    cpu_i4 = run_json_cmd([str(exe), "generate", str(mini_dir), "--prompt", "Hello", "--device", "cpu", "--quant", "i4", "--deterministic", "--max-tokens", "8", "--format", "json"], env)
    assert cpu_i4["device"] == "cpu" and cpu_i4["generated_tokens"] > 0, f"bad cpu i4 decode: {cpu_i4}"

    summary: dict = {
        "mini_cpu_gpu_parity": True,
        "mini_gpu_device": gpu_f32["device"],
        "mini_token_ids": cpu_f32["token_ids"],
        "mini_cpu_i4_tokens": cpu_i4["generated_tokens"],
    }

    qwen_hf = find_local_qwen3_hf()
    if qwen_hf is not None:
        hf_bench = run_json_cmd([
            str(exe), "generate", str(qwen_hf),
            "--prompt", "Explain what a compiler does in one sentence.",
            "--quant", "i4", "--max-tokens", "64", "--deterministic", "--format", "json",
        ], env, timeout=300)
        summary["qwen3_hf_i4"] = {
            "device": hf_bench["device"],
            "decode_tok_s": hf_bench["decode_tok_s"],
            "prefill_ms": hf_bench["prefill_ms"],
            "weight_bytes": hf_bench["weight_bytes"],
            "kv_bytes": hf_bench["kv_bytes"],
            "generated_tokens": hf_bench["generated_tokens"],
            "text_preview": hf_bench["text"][:160],
        }
        print("QWEN3_HF_I4:", summary["qwen3_hf_i4"])

    qwen_gguf = find_local_qwen3_gguf()
    if qwen_gguf is not None:
        tok_path = qwen_hf / "tokenizer.json" if qwen_hf is not None else None
        cmd = [
            str(exe), "generate", str(qwen_gguf),
            "--prompt", "Explain what a compiler does in one sentence.",
            "--max-tokens", "64", "--deterministic", "--format", "json",
        ]
        if tok_path is not None and tok_path.is_file():
            cmd.extend(["--tokenizer", str(tok_path)])
        gguf_bench = run_json_cmd(cmd, env, timeout=300)
        summary["qwen3_gguf"] = {
            "device": gguf_bench["device"],
            "decode_tok_s": gguf_bench["decode_tok_s"],
            "prefill_ms": gguf_bench["prefill_ms"],
            "weight_bytes": gguf_bench["weight_bytes"],
            "kv_bytes": gguf_bench["kv_bytes"],
            "generated_tokens": gguf_bench["generated_tokens"],
            "text_preview": gguf_bench["text"][:160],
        }
        print("QWEN3_GGUF:", summary["qwen3_gguf"])
    return summary


def main() -> int:
    is_macos = sys.platform == "darwin"
    env = dict(os.environ)
    if os.name == "nt":
        env["PATH"] = f"D:\\tools\\blood-0.0.30\\bin;D:\\tools\\llvm-21.1.8\\bin;{env.get('PATH', '')}"
        env["BLOOD_CC"] = r"D:\tools\llvm-21.1.8\bin\clang.exe"

    receipt: dict = {"platform": sys.platform}
    receipt["gpu_e3_probe"] = run_gpu_e3_probe(is_macos, env)
    receipt["decode_checks"] = run_decode_checks(is_macos, env)
    receipt["status"] = "pass"

    out_name = "e3_perf_macos.json" if is_macos else "e3_perf_pc.json"
    out_path = ROOT / "results" / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"PASS -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
