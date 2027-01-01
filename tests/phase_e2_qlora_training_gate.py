"""End-to-end Wave E2 GPU QLoRA, real grad_checkpoint, chunked CE, AMP, mckpt v2, and CLI gate."""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]

GPU_E2_PROBE_BLOOD = r"""
namespace e2_gpu_probe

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
        let ctx = marrow_core.Context.default(900u64)

        // 1. DEV_OP_DEQUANT_4BIT parity (NF4 & INT4, F32 & BF16)
        let w_vals = Vec.with_capacity<f32>(128u64)
        for i in 0u64..128u64 { w_vals.push(((i % 19u64).to_f32() - 9.0f32) / 9.0f32) }
        let q_nf4 = marrow_core.quantize_nf4_groupwise(w_vals.view_of(), 2u64, 64u64, 64u64) catch { _ => return 11u8 }
        let ref_nf4 = marrow_core.dequantize_nf4_groupwise(marrow_core.QuantNf4Weight {
            rows: q_nf4.rows, cols: q_nf4.cols, group_size: q_nf4.group_size,
            packed: q_nf4.packed.clone(), scales: q_nf4.scales.clone(),
        })
        let mark1 = ctx.begin_scope()
        let p_c = ctx.from_raw_bytes(q_nf4.packed.view_of(), [2u64, 32u64], marrow_core.DType.U8, false) catch { _ => return 11u8 }
        let s_c = ctx.from_f32_slice(q_nf4.scales.view_of(), [2u64, 1u64], false) catch { _ => return 11u8 }
        let p_d = ctx.to_device_backend(p_c, dev) catch { _ => return 11u8 }
        let s_d = ctx.to_device_backend(s_c, dev) catch { _ => return 11u8 }
        let dq_f32 = ctx.dev_dequant_4bit(p_d, s_d, .None, 2u64, 64u64, 64u64, true, marrow_core.DType.F32) catch { _ => return 12u8 }
        let dq_bf16 = ctx.dev_dequant_4bit(p_d, s_d, .None, 2u64, 64u64, 64u64, true, marrow_core.DType.Bf16) catch { _ => return 12u8 }
        let out_f32 = ctx.to_f32_vec(ctx.to_device_backend(dq_f32, marrow_core.Device.Cpu) catch { _ => return 12u8 }) catch { _ => return 12u8 }
        let out_bf16 = ctx.to_f32_vec(ctx.to_device_backend(dq_bf16, marrow_core.Device.Cpu) catch { _ => return 12u8 }) catch { _ => return 12u8 }
        let max_f32: f32 = 0.0f32
        let max_bf16: f32 = 0.0f32
        for i in 0u64..128u64 {
            let e1 = std.f32.abs(out_f32[i] - ref_nf4[i])
            let e2 = std.f32.abs(out_bf16[i] - ref_nf4[i])
            if e1 > max_f32 { max_f32 = e1 }
            if e2 > max_bf16 { max_bf16 = e2 }
        }
        ctx.end_scope_backend(mark1)
        if !(max_f32 < 1.0e-5f32 && max_bf16 < 1.0e-2f32) {
            std.sys.Stdio.write_out("ERR nf4 deq f32=${fmt_f(max_f32.to_f64(), 6u8)} bf16=${fmt_f(max_bf16.to_f64(), 6u8)}\n") catch { _ => {} }
            return 13u8
        }

        // INT4 dequant parity
        let q_i4 = marrow_core.quantize_int4_groupwise(w_vals.view_of(), 2u64, 64u64, 64u64) catch { _ => return 14u8 }
        let ref_i4 = marrow_core.dequantize_int4_groupwise(marrow_core.QuantInt4Weight {
            rows: q_i4.rows, cols: q_i4.cols, group_size: q_i4.group_size,
            packed: q_i4.packed.clone(), scales: q_i4.scales.clone(), zeros: q_i4.zeros.clone(),
        })
        let mark1b = ctx.begin_scope()
        let pi_cpu = ctx.from_raw_bytes(q_i4.packed.view_of(), [2u64, 32u64], marrow_core.DType.U8, false) catch { _ => return 14u8 }
        let si_cpu = ctx.from_f32_slice(q_i4.scales.view_of(), [2u64, 1u64], false) catch { _ => return 14u8 }
        let zi_cpu = ctx.from_f32_slice(q_i4.zeros.view_of(), [2u64, 1u64], false) catch { _ => return 14u8 }
        let pi_d = ctx.to_device_backend(pi_cpu, dev) catch { _ => return 14u8 }
        let si_d = ctx.to_device_backend(si_cpu, dev) catch { _ => return 14u8 }
        let zi_d = ctx.to_device_backend(zi_cpu, dev) catch { _ => return 14u8 }
        let dqi = ctx.dev_dequant_4bit(pi_d, si_d, .Some(zi_d), 2u64, 64u64, 64u64, false, marrow_core.DType.F32) catch { _ => return 14u8 }
        let out_i4 = ctx.to_f32_vec(ctx.to_device_backend(dqi, marrow_core.Device.Cpu) catch { _ => return 14u8 }) catch { _ => return 14u8 }
        let max_i4: f32 = 0.0f32
        for i in 0u64..128u64 {
            let e = std.f32.abs(out_i4[i] - ref_i4[i])
            if e > max_i4 { max_i4 = e }
        }
        ctx.end_scope_backend(mark1b)
        if !(max_i4 < 1.0e-5f32) {
            std.sys.Stdio.write_out("ERR i4 deq=${fmt_f(max_i4.to_f64(), 6u8)}\n") catch { _ => {} }
            return 15u8
        }

        // 2. GPU ag_chunked_cross_entropy exact parity vs full ag_cross_entropy (with -100 padding)
        let mark2 = ctx.begin_scope()
        let h_cpu = ctx.randn_f32([7u64, 8u64], true) catch { _ => return 20u8 }
        let w_cpu = ctx.randn_f32([11u64, 8u64], true) catch { _ => return 20u8 }
        let h1 = ctx.to_device_backend(h_cpu, dev) catch { _ => return 20u8 }
        let w1 = ctx.to_device_backend(w_cpu, dev) catch { _ => return 20u8 }
        let h2 = ctx.dev_clone_tensor(h1) catch { _ => return 20u8 }
        let w2 = ctx.dev_clone_tensor(w1) catch { _ => return 20u8 }
        ctx.pin(h1) catch { _ => return 20u8 }
        ctx.pin(w1) catch { _ => return 20u8 }
        ctx.pin(h2) catch { _ => return 20u8 }
        ctx.pin(w2) catch { _ => return 20u8 }
        ctx.set_requires_grad(h1, true) catch { _ => return 20u8 }
        ctx.set_requires_grad(w1, true) catch { _ => return 20u8 }
        ctx.set_requires_grad(h2, true) catch { _ => return 20u8 }
        ctx.set_requires_grad(w2, true) catch { _ => return 20u8 }
        let tgt_cpu = ctx.from_i64_slice([2i64, -100i64, 5i64, 0i64, -100i64, 10i64, 3i64], [7u64], false) catch { _ => return 20u8 }
        let tgt_d = ctx.to_device_backend(tgt_cpu, dev) catch { _ => return 20u8 }

        let t1 = marrow_autograd.Tape.new()
        let logits_f = marrow_autograd.ag_linear(mut ctx, mut t1, h1, w1, .None) catch { _ => return 21u8 }
        let lf_t = marrow_autograd.ag_cross_entropy(mut ctx, mut t1, logits_f, tgt_d, -100i64, 0.0f32) catch { _ => return 21u8 }
        let lf_val = (ctx.to_f32_vec(ctx.to_device_backend(lf_t, marrow_core.Device.Cpu) catch { _ => return 21u8 }) catch { _ => return 21u8 })[0u64]
        t1.backward(mut ctx, lf_t, .None, false) catch { _ => return 21u8 }

        let t2 = marrow_autograd.Tape.new()
        let lc_t = marrow_autograd.ag_chunked_cross_entropy(mut ctx, mut t2, h2, w2, tgt_d, -100i64, 0.0f32, 3u64) catch { _ => return 22u8 }
        let lc_val = (ctx.to_f32_vec(ctx.to_device_backend(lc_t, marrow_core.Device.Cpu) catch { _ => return 22u8 }) catch { _ => return 22u8 })[0u64]
        t2.backward(mut ctx, lc_t, .None, false) catch { _ => return 22u8 }

        let ce_err = std.f32.abs(lf_val - lc_val)
        let dh_err: f32 = 0.0f32
        let dw_err: f32 = 0.0f32
        if (ctx.get_grad(h1) catch { _ => return 22u8 }) is .Some(g1) {
            if (ctx.get_grad(h2) catch { _ => return 22u8 }) is .Some(g2) {
                let v1 = ctx.to_f32_vec(ctx.to_device_backend(g1, marrow_core.Device.Cpu) catch { _ => return 22u8 }) catch { _ => return 22u8 }
                let v2 = ctx.to_f32_vec(ctx.to_device_backend(g2, marrow_core.Device.Cpu) catch { _ => return 22u8 }) catch { _ => return 22u8 }
                for i in 0u64..v1.len() { let e = std.f32.abs(v1[i] - v2[i]); if e > dh_err { dh_err = e } }
            }
        }
        if (ctx.get_grad(w1) catch { _ => return 22u8 }) is .Some(g1) {
            if (ctx.get_grad(w2) catch { _ => return 22u8 }) is .Some(g2) {
                let v1 = ctx.to_f32_vec(ctx.to_device_backend(g1, marrow_core.Device.Cpu) catch { _ => return 22u8 }) catch { _ => return 22u8 }
                let v2 = ctx.to_f32_vec(ctx.to_device_backend(g2, marrow_core.Device.Cpu) catch { _ => return 22u8 }) catch { _ => return 22u8 }
                for i in 0u64..v1.len() { let e = std.f32.abs(v1[i] - v2[i]); if e > dw_err { dw_err = e } }
            }
        }
        ctx.unpin_and_release(h1) catch { _ => return 23u8 }
        ctx.unpin_and_release(w1) catch { _ => return 23u8 }
        ctx.unpin_and_release(h2) catch { _ => return 23u8 }
        ctx.unpin_and_release(w2) catch { _ => return 23u8 }
        ctx.end_scope_backend(mark2)
        if !(ce_err < 1.0e-4f32 && dh_err < 1.0e-4f32 && dw_err < 1.0e-4f32) {
            std.sys.Stdio.write_out("ERR ce_err=${fmt_f(ce_err.to_f64(), 6u8)} dh=${fmt_f(dh_err.to_f64(), 6u8)} dw=${fmt_f(dw_err.to_f64(), 6u8)}\n") catch { _ => {} }
            return 24u8
        }

        // 3. GPU QLoRA CausalLM (qk_norm=true, tied_lm_head=true, separate head_dim=8) grad_checkpoint parity + 6-step drop
        let sctx = marrow_core.Context.default(901u64)
        let sreg = marrow_nn.ModuleRegistry.new()
        let mcfg = marrow_nn.CausalLMConfig.qwen3(32u64, 16u64, 32u64, 2u64, 4u64, 2u64, 8u64)
        let base_m = marrow_nn.CausalLM.new(mut sctx, mut sreg, "base", mcfg) catch { _ => return 30u8 }
        let lcfg = marrow_nn.LoraConfig.qlora(4u64, marrow_core.DType.F32)
        lcfg.qlora_group_size = 8u64
        let reg = marrow_nn.ModuleRegistry.new()
        let tape = marrow_autograd.Tape.new()
        let lm = marrow_nn.LoraCausalLM.from_causal_lm(mut ctx, mut reg, "qlora", mut sctx, base_m, mcfg, lcfg, dev) catch { _ => return 31u8 }
        let params = lm.trainable_params(reg)
        let mark3 = ctx.begin_scope()
        let ids_cpu = ctx.from_i64_slice([1i64, 2i64, 3i64, 4i64, 5i64, 6i64], [1u64, 6u64], false) catch { _ => return 31u8 }
        let tgt_cpu2 = ctx.from_i64_slice([2i64, 3i64, -100i64, 5i64, 6i64, 7i64], [1u64, 6u64], false) catch { _ => return 31u8 }
        let ids_d = ctx.to_device_backend(ids_cpu, dev) catch { _ => return 31u8 }
        let tgt_d2 = ctx.to_device_backend(tgt_cpu2, dev) catch { _ => return 31u8 }

        let l_ref = lm.forward_backward_step(mut ctx, mut tape, ids_d, tgt_d2, -100i64, 0.0f32, 3u64, false, 1.0f32) catch { _ => return 32u8 }
        let g_ref = Vec.new<f32>()
        if (ctx.get_grad(params[0u64]) catch { _ => return 32u8 }) is .Some(gr) {
            g_ref = ctx.to_f32_vec(ctx.to_device_backend(gr, marrow_core.Device.Cpu) catch { _ => return 32u8 }) catch { _ => return 32u8 }
        }
        for i in 0u64..params.len() { ctx.zero_grad_backend(params[i]) catch { _ => return 32u8 } }
        let l_ckpt = lm.forward_backward_step(mut ctx, mut tape, ids_d, tgt_d2, -100i64, 0.0f32, 3u64, true, 1.0f32) catch { _ => return 33u8 }
        let g_ckpt_err: f32 = 0.0f32
        if (ctx.get_grad(params[0u64]) catch { _ => return 33u8 }) is .Some(gc) {
            let gv = ctx.to_f32_vec(ctx.to_device_backend(gc, marrow_core.Device.Cpu) catch { _ => return 33u8 }) catch { _ => return 33u8 }
            for i in 0u64..g_ref.len() {
                let e = std.f32.abs(g_ref[i] - gv[i])
                if e > g_ckpt_err { g_ckpt_err = e }
            }
        }
        if !(std.f32.abs(l_ref - l_ckpt) < 1.0e-4f32 && g_ckpt_err < 1.0e-4f32) {
            std.sys.Stdio.write_out("ERR ckpt loss=${fmt_f(l_ref.to_f64(), 5u8)} vs ${fmt_f(l_ckpt.to_f64(), 5u8)} gerr=${fmt_f(g_ckpt_err.to_f64(), 6u8)}\n") catch { _ => {} }
            return 34u8
        }

        // Train 6 steps with GPU GradScaler + AdamW
        let opt = marrow_optim.AdamW.with_lr(ctx, params.view_of(), 0.05f32) catch { _ => return 35u8 }
        let first_l: f32 = 0.0f32
        let last_l: f32 = 0.0f32
        for st in 0u64..6u64 {
            opt.zero_grad_backend(mut ctx) catch { _ => return 35u8 }
            let lv = lm.forward_backward_step(mut ctx, mut tape, ids_d, tgt_d2, -100i64, 0.0f32, 3u64, true, 1.0f32) catch { _ => return 35u8 }
            if st == 0u64 { first_l = lv }
            last_l = lv
            opt.step(mut ctx) catch { _ => return 35u8 }
        }
        opt.zero_grad_backend(mut ctx) catch { _ => return 35u8 }
        opt.release_device_state(mut ctx) catch { _ => return 35u8 }
        lm.release_device_tensors(mut ctx) catch { _ => return 36u8 }
        ctx.end_scope_backend(mark3)

        // Check GPU GradScaler unscale + NaN backoff
        let mark4 = ctx.begin_scope()
        let gw_cpu = ctx.from_f32_slice([1.0f32, 2.0f32], [2u64], true) catch { _ => return 37u8 }
        let gg_cpu = ctx.from_f32_slice([8.0f32, 16.0f32], [2u64], true) catch { _ => return 37u8 }
        let gw = ctx.to_device_backend(gw_cpu, dev) catch { _ => return 37u8 }
        let gg = ctx.to_device_backend(gg_cpu, dev) catch { _ => return 37u8 }
        ctx.pin(gg) catch { _ => return 37u8 }
        ctx.set_grad(gw, gg) catch { _ => return 37u8 }
        let scaler = marrow_optim.GradScaler.new(true)
        scaler.scale = 4.0f32
        let sc_ok = scaler.unscale_and_check_backend(mut ctx, [gw]) catch { _ => return 37u8 }
        let nan_bits = std.f32.from_bits(0x7FC00000u32)
        let gg2_cpu = ctx.from_f32_slice([nan_bits, 1.0f32], [2u64], true) catch { _ => return 37u8 }
        let gg2 = ctx.to_device_backend(gg2_cpu, dev) catch { _ => return 37u8 }
        ctx.pin(gg2) catch { _ => return 37u8 }
        ctx.set_grad(gw, gg2) catch { _ => return 37u8 }
        let sc_nan = scaler.unscale_and_check_backend(mut ctx, [gw]) catch { _ => return 37u8 }
        ctx.zero_grad_backend(gw) catch { _ => return 37u8 }
        ctx.unpin_and_release(gw) catch { _ => return 37u8 }
        ctx.end_scope_backend(mark4)
        ctx.drain_external_frees_backend()
        let leak = __LIVE_ALLOCS__ - base_live
        if !sc_ok || sc_nan || !(last_l < first_l) {
            std.sys.Stdio.write_out("ERR scaler ok=${sc_ok} nan=${sc_nan} loss=${fmt_f(first_l.to_f64(), 4u8)}->${fmt_f(last_l.to_f64(), 4u8)}\n") catch { _ => {} }
            return 38u8
        }
        std.sys.Stdio.write_out("GPU_E2_OK deq_f32=${fmt_f(max_f32.to_f64(), 6u8)} deq_bf16=${fmt_f(max_bf16.to_f64(), 5u8)} ce_err=${fmt_f(ce_err.to_f64(), 6u8)} ckpt_gerr=${fmt_f(g_ckpt_err.to_f64(), 6u8)} qlora=${fmt_f(first_l.to_f64(), 4u8)}->${fmt_f(last_l.to_f64(), 4u8)} leak=${leak}\n") catch { _ => {} }
        if leak != 0u64 { return 99u8 }
    }
    }
    0u8
}
"""


def find_local_qwen3() -> Path | None:
    env_dir = os.environ.get("MARROW_QWEN3_DIR")
    if env_dir and (Path(env_dir) / "model.safetensors").is_file():
        return Path(env_dir)
    cands = [
        Path.home() / ".cache" / "models" / "hf_marrow" / "Qwen3-0.6B",
        Path("D:" + os.sep) / "models" / "hf_marrow" / "Qwen3-0.6B",
        Path.home() / ".cache" / "marrow_hf" / "Qwen3-0.6B",
    ]
    for candidate in cands:
        if (candidate / "model.safetensors").is_file() and (candidate / "config.json").is_file() and (candidate / "tokenizer.json").is_file():
            return candidate
    return None


def write_mini_qwen3_hf(target_dir: Path) -> Path:
    """Create a tiny valid Qwen3 HF directory (config.json, tokenizer.json, model.safetensors) for cross-OS CLI smoke."""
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

    import math
    def make_tensor(shape: list[int], seed: int) -> bytes:
        n = math.prod(shape)
        scale = 0.08
        vals = [math.sin((seed * 131 + i * 17) * 0.13) * scale for i in range(n)]
        return struct.pack(f"<{n}f", *vals)

    def make_ones(shape: list[int]) -> bytes:
        n = math.prod(shape)
        return struct.pack(f"<{n}f", *([1.0] * n))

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
    hb = json.dumps(header).encode("utf-8")
    (target_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(payload))
    return target_dir


def run_gpu_e2_probe(is_macos: bool, env: dict) -> dict:
    ws = ROOT / "build" / ("e2_metal_ws" if is_macos else "e2_cuda_ws")
    if ws.exists():
        shutil.rmtree(ws)
    (ws / "pkg").mkdir(parents=True, exist_ok=True)
    for name in ["marrow_core", "marrow_autograd", "marrow_nn", "marrow_optim", "marrow_io", "marrow_tokenizer", "marrow_data"]:
        shutil.copytree(ROOT / "pkg" / name, ws / "pkg" / name)
    gpu_pkg = "marrow_metal" if is_macos else "marrow_cuda"
    shutil.copytree(ROOT / "pkg" / gpu_pkg, ws / "pkg" / gpu_pkg, ignore=shutil.ignore_patterns("kernels", "workspace.blood"))
    if (ROOT / "package.lock").exists():
        shutil.copy2(ROOT / "package.lock", ws / "package.lock")
    if not is_macos:
        cubin = ROOT / "build" / "marrow_cuda_train_ops.cubin"
        shutil.copy2(cubin, ws / "marrow_cuda_train_ops.cubin")
        (ws / "build").mkdir(exist_ok=True)
        shutil.copy2(cubin, ws / "build" / "marrow_cuda_train_ops.cubin")

    probe_dir = ws / "probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    if is_macos:
        src = (
            GPU_E2_PROBE_BLOOD.replace("__BACKEND_LAYER__", "marrow_metal.MetalDevice")
            .replace("__NEEDS_SERVICES__", "marrow_metal.MetalSys, marrow_metal.MetalTrainSys, marrow_metal.MetalDevSys")
            .replace("__GPU_INIT__", "marrow_metal.MetalTrainSys.init()")
            .replace("__LIVE_ALLOCS__", "marrow_metal.MetalTrainSys.live_allocs()")
            .replace("__DEVICE_VAL__", "marrow_core.Device.Metal { index: 0u8 }")
        )
    else:
        src = (
            GPU_E2_PROBE_BLOOD.replace("__BACKEND_LAYER__", "marrow_cuda.CudaDevice")
            .replace("__NEEDS_SERVICES__", "marrow_cuda.CudaSys, marrow_cuda.CudaTrainSys, marrow_cuda.CudaDevSys")
            .replace("__GPU_INIT__", 'marrow_cuda.CudaTrainSys.init(std.bytes.of_str("build/marrow_cuda_train_ops.cubin"), 33u64)')
            .replace("__LIVE_ALLOCS__", "marrow_cuda.CudaTrainSys.live_allocs()")
            .replace("__DEVICE_VAL__", "marrow_core.Device.Cuda { index: 0u8 }")
        )
    pkg_toml = (
        'Package {\n  name: "e2_gpu_probe"\n  version: "0.1.0"\n'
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
    (probe_dir / "main.blood").write_text(src, encoding="utf-8")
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
    (ws / "workspace.blood").write_text(ws_blood, encoding="utf-8")

    proc = subprocess.run(
        ["blood", "run", "--release", "e2_gpu_probe.main"],
        cwd=str(ws),
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    print("GPU_E2_PROBE:", proc.returncode, repr(proc.stdout.strip()), repr(proc.stderr.strip()[-400:]))
    assert proc.returncode == 0 and "GPU_E2_OK" in proc.stdout, f"E2 GPU probe failed rc={proc.returncode}: {proc.stdout}\n{proc.stderr}"
    return {"passed": True, "output": proc.stdout.strip()}


def run_json_cmd(cmd: list[str], env: dict, timeout: int = 300) -> dict:
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise AssertionError(f"cmd failed rc={proc.returncode}: {cmd}\nstdout={proc.stdout}\nstderr={proc.stderr}")
    line = proc.stdout.strip().splitlines()[-1]
    return json.loads(line)


def run_cli_checks(is_macos: bool, env: dict) -> dict:
    exe = ROOT / "build" / ("marrow_run" if is_macos else "marrow_run.exe")
    if not exe.is_file():
        raise AssertionError(f"missing release binary: {exe}")
    work = ROOT / "build" / "e2_cli_work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)

    # 2a. Train from scratch + .mckpt v2 save & resume
    ckpt_dir = work / "ckpt_v2"
    tel_path = work / "train_tel.jsonl"
    tr1 = run_json_cmd([str(exe), "train", "--arch", "tiny", "--steps", "8", "--save-ckpt", str(ckpt_dir), "--telemetry", str(tel_path), "--format", "json"], env)
    assert tr1["step"] == 8 and tr1["last_loss"] < tr1["first_loss"], f"train failed: {tr1}"
    assert (ckpt_dir / "meta.json").is_file() and (ckpt_dir / "model-1-of-1.safetensors").is_file() and tel_path.is_file()
    tr2 = run_json_cmd([str(exe), "train", "--arch", "tiny", "--steps", "4", "--resume", str(ckpt_dir), "--format", "json"], env)
    assert tr2["step"] == 12, f"resume step mismatch: {tr2}"

    # 2b. QLoRA finetune -> eval -> merge-lora -> generate
    real_qwen = find_local_qwen3()
    used_real = real_qwen is not None
    if real_qwen is not None:
        model_dir = real_qwen
        chat_lines = [
            {"messages": [{"role": "user", "content": "What is marrow?"}, {"role": "assistant", "content": "Marrow is a pure Blood ML runtime with zero Python overhead."}]},
            {"messages": [{"role": "user", "content": "Name one advantage of marrow."}, {"role": "assistant", "content": "Marrow runs QLoRA natively on CUDA and Metal with zero GPU leaks."}]},
        ]
        seq_len = 48
        steps = 8
        group_size = 64
        chunk_ce = 24
        lr = "5e-4"
        model_label = "Qwen3-0.6B"
    else:
        model_dir = write_mini_qwen3_hf(work / "mini_qwen3")
        chat_lines = [
            {"messages": [{"role": "user", "content": "abc"}, {"role": "assistant", "content": "defg"}]},
            {"messages": [{"role": "user", "content": "hij"}, {"role": "assistant", "content": "klmn"}]},
        ]
        seq_len = 24
        steps = 10
        group_size = 8
        chunk_ce = 12
        lr = "2e-2"
        model_label = "mini_qwen3"

    data_path = work / "sft_chat.jsonl"
    data_path.write_text("\n".join(json.dumps(x) for x in chat_lines) + "\n", encoding="utf-8")
    adapter_dir = work / "adapter"
    merged_dir = work / "merged"
    ft_tel = work / "ft_tel.jsonl"

    ev_pre = run_json_cmd([str(exe), "eval", str(model_dir), "--data", str(data_path), "--seq-len", str(seq_len), "--chunk-ce", str(chunk_ce), "--format", "json"], env, timeout=300)
    ft = run_json_cmd([
        str(exe), "finetune", str(model_dir),
        "--data", str(data_path),
        "--out", str(adapter_dir),
        "--qlora", "--grad-checkpoint", "--bf16", "--pack",
        "--rank", "8", "--group-size", str(group_size),
        "--steps", str(steps), "--seq-len", str(seq_len),
        "--chunk-ce", str(chunk_ce), "--lr", lr,
        "--telemetry", str(ft_tel),
        "--format", "json",
    ], env, timeout=600)
    assert ft["last_loss"] < ft["first_loss"], f"finetune loss did not drop: {ft}"
    assert (adapter_dir / "adapter_model.safetensors").is_file() and (adapter_dir / "adapter_config.json").is_file() and ft_tel.is_file()
    if not is_macos and used_real:
        assert ft["peak_vram_bytes"] < 8 * 1024 * 1024 * 1024, f"peak VRAM exceeded 8 GiB: {ft['peak_vram_bytes']}"

    ev_post = run_json_cmd([str(exe), "eval", str(model_dir), "--data", str(data_path), "--adapter", str(adapter_dir), "--seq-len", str(seq_len), "--chunk-ce", str(chunk_ce), "--format", "json"], env, timeout=300)
    assert ev_post["loss"] < ev_pre["loss"], f"eval loss did not improve: pre={ev_pre} post={ev_post}"

    mg = run_json_cmd([str(exe), "merge-lora", str(model_dir), "--adapter", str(adapter_dir), "--out", str(merged_dir), "--dtype", "bf16", "--format", "json"], env, timeout=300)
    assert mg["merged_layers"] > 0 and (merged_dir / "model.safetensors").is_file()

    gen_proc = subprocess.run([str(exe), "generate", str(merged_dir), "--prompt", "Hello", "--max-tokens", "6", "--format", "json"], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=180)
    assert gen_proc.returncode == 0, f"generate after merge failed: {gen_proc.stdout}\n{gen_proc.stderr}"

    return {
        "model": model_label,
        "used_real_qwen3": used_real,
        "train_step_end": tr2["step"],
        "train_loss": [tr1["first_loss"], tr1["last_loss"]],
        "qlora_device": ft["device"],
        "qlora_loss": [ft["first_loss"], ft["last_loss"]],
        "qlora_tok_s": ft["tok_s"],
        "peak_vram_mb": round(ft["peak_vram_bytes"] / (1024 * 1024), 1),
        "eval_pre_loss": ev_pre["loss"],
        "eval_post_loss": ev_post["loss"],
        "merged_layers": mg["merged_layers"],
        "generate_ok": True,
    }


def main() -> int:
    is_macos = sys.platform == "darwin"
    env = dict(os.environ)
    if os.name == "nt":
        env["PATH"] = f"D:\\tools\\blood-0.0.30\\bin;D:\\tools\\llvm-21.1.8\\bin;{env.get('PATH', '')}"
        env["BLOOD_CC"] = r"D:\tools\llvm-21.1.8\bin\clang.exe"

    receipt: dict = {"platform": sys.platform}
    receipt["gpu_e2_probe"] = run_gpu_e2_probe(is_macos, env)
    receipt["cli_e2e"] = run_cli_checks(is_macos, env)
    receipt["status"] = "pass"

    out_name = "e2_qlora_training_macos.json" if is_macos else "e2_qlora_training_pc.json"
    out_path = ROOT / "results" / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"PASS -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
