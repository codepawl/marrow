"""Phase 8 parity gate: verify 6 real architectures (fwd + bwd + optim step) in marrow vs PyTorch."""

from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as functional

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_WS = REPO_ROOT / "build" / "phase8_parity_ws"
RECEIPT_PATH = REPO_ROOT / "results" / "phase8-arch-parity.json"


def find_blood() -> str:
    found = shutil.which("blood") or shutil.which("blood.exe")
    if found:
        return found
    candidate = Path("D:/tools/blood-0.0.22/bin/blood.exe")
    if candidate.exists():
        return str(candidate)
    return str(Path.home() / ".local" / "bin" / "blood")


def write_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, tensor in tensors.items():
        t_f32 = tensor.detach().contiguous().to(torch.float32)
        raw = t_f32.numpy().tobytes()
        end = offset + len(raw)
        header[name] = {
            "dtype": "F32",
            "shape": list(t_f32.shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    payload = struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)
    path.write_bytes(payload)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    batch, kvh, seq, hd = x.shape
    return x[:, :, None, :, :].expand(batch, kvh, n_rep, seq, hd).reshape(batch, kvh * n_rep, seq, hd)


def apply_rope(x: torch.Tensor, theta: float = 10000.0, pos_offset: int = 0) -> torch.Tensor:
    batch, heads, seq, hd = x.shape
    half = hd // 2
    pos = torch.arange(pos_offset, pos_offset + seq, dtype=x.dtype).view(1, 1, seq, 1)
    freq_idx = torch.arange(half, dtype=x.dtype).view(1, 1, 1, half)
    freqs = theta ** (-2.0 * freq_idx / float(hd))
    ang = pos * freqs
    cos = torch.cos(ang)
    sin = torch.sin(ang)
    x0 = x[..., :half]
    x1 = x[..., half:]
    return torch.cat([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * weight


def build_blood_driver(tensors_path: Path) -> str:
    if WORK_WS.exists():
        shutil.rmtree(WORK_WS)
    (WORK_WS / "pkg").mkdir(parents=True, exist_ok=True)
    for name in ("marrow_core", "marrow_autograd", "marrow_nn", "marrow_optim", "marrow_io"):
        shutil.copytree(REPO_ROOT / "pkg" / name, WORK_WS / "pkg" / name)
    if (REPO_ROOT / "package.lock").exists():
        shutil.copy2(REPO_ROOT / "package.lock", WORK_WS / "package.lock")
    app_dir = WORK_WS / "app"
    app_dir.mkdir(parents=True, exist_ok=True)
    (app_dir / "package.blood").write_text(
        '/// Phase 8 6-architecture parity probe.\n'
        'Package {\n'
        '    name: "p8_probe"\n'
        '    version: "0.1.0"\n'
        '    entry: "p8_probe.main"\n'
        '    caps: [.Fs, .Stdio]\n'
        '    deps: [\n'
        '        Dep { name: "marrow_core" }\n'
        '        Dep { name: "marrow_autograd" }\n'
        '        Dep { name: "marrow_nn" }\n'
        '        Dep { name: "marrow_optim" }\n'
        '        Dep { name: "marrow_io" }\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    shutil.copy2(tensors_path, WORK_WS / "inputs.safetensors")

    blood_src = r'''/// Phase 8 parity driver exercising all 6 target architectures against PyTorch float32.
namespace p8_probe

fn fmt_vec(vals: [f32]) -> str {
    let out = "["
    for i in 0u64..vals.len() {
        if i > 0u64 { out = "${out}," }
        std.text.push_f64(mut out, vals[i].to_f64(), 7u8)
    }
    "${out}]"
}

fn load_tensor(mut ctx: marrow_core.Context, m: Map<str, marrow_core.Tensor>, key: str) -> marrow_core.Tensor fails { marrow_core.MarrowError } {
    m.get(key.clone()) catch {
        NotFound => fail marrow_core.MarrowError.InvalidArchive { detail: "missing key: ${key}" }
    }
}

fn copy_into(mut ctx: marrow_core.Context, dst: marrow_core.Tensor, m: Map<str, marrow_core.Tensor>, key: str) fails { marrow_core.MarrowError } {
    let src = load_tensor(mut ctx, m, key)?
    ctx.copy_tensor_data_inplace(dst, src)?
}

fn arch1_mlp(mut ctx: marrow_core.Context, m: Map<str, marrow_core.Tensor>) -> str needs { marrow_core.Backend } fails { marrow_core.MarrowError } {
    let reg = marrow_nn.ModuleRegistry.new()
    let tape = marrow_autograd.Tape.new()
    let seq = marrow_nn.Sequential.new(mut reg, "mlp")
    let l1 = marrow_nn.Linear.new(mut ctx, mut reg, "fc1", 6u64, 8u64, true)?
    let ln = marrow_nn.LayerNorm.new(mut ctx, mut reg, "ln", 8u64, 1e-5f32)?
    let l2 = marrow_nn.Linear.new(mut ctx, mut reg, "fc2", 8u64, 4u64, true)?
    copy_into(mut ctx, l1.weight, m, "a1.w1")?
    if l1.bias is .Some(b1) { copy_into(mut ctx, b1, m, "a1.b1")? }
    copy_into(mut ctx, ln.weight, m, "a1.lnw")?
    copy_into(mut ctx, ln.bias, m, "a1.lnb")?
    copy_into(mut ctx, l2.weight, m, "a1.w2")?
    if l2.bias is .Some(b2) { copy_into(mut ctx, b2, m, "a1.b2")? }
    seq.push(mut reg, marrow_nn.Layer.Linear { inner: l1 })
    seq.push(mut reg, marrow_nn.Layer.LayerNorm { inner: ln })
    seq.push(mut reg, marrow_nn.Layer.Gelu)
    seq.push(mut reg, marrow_nn.Layer.Linear { inner: l2 })

    let x = load_tensor(mut ctx, m, "a1.x")?
    let y_tgt = load_tensor(mut ctx, m, "a1.y")?
    let sched = marrow_optim.SequentialLR.new(
        [
            marrow_optim.SchedulerKind.Linear { base_lr: 0.05f32, start_factor: 0.5f32, end_factor: 1.0f32, total_iters: 2u64 },
            marrow_optim.SchedulerKind.Cosine { base_lr: 0.05f32, min_lr: 0.005f32, total_steps: 4u64 },
        ],
        [2u64],
    )
    let opt = marrow_optim.AdamW.new(ctx, reg.parameters(seq.mod_id), sched.get_lr(0u64), 0.9f32, 0.999f32, 1e-8f32, 0.01f32, true)?
    let out = seq.forward(mut ctx, mut tape, reg, x)?
    let out_v = ctx.to_f32_vec(out)?
    let loss = marrow_nn.mse_loss(mut ctx, mut tape, out, y_tgt)?
    tape.backward(mut ctx, loss, .None, false)?
    let .Some(dw1_t) = ctx.get_grad(l1.weight)? else { fail marrow_core.MarrowError.InvalidArchive { detail: "a1 dw1 none" } }
    let dw1_v = ctx.to_f32_vec(dw1_t)?
    opt.set_lr(sched.get_lr(0u64))
    opt.step(mut ctx)?
    let w1_post = ctx.to_f32_vec(l1.weight)?
    "\"a1_out\":${fmt_vec(out_v.view_of())},\"a1_dw1\":${fmt_vec(dw1_v.view_of())},\"a1_w1_post\":${fmt_vec(w1_post.view_of())}"
}

fn arch2_cnn(mut ctx: marrow_core.Context, m: Map<str, marrow_core.Tensor>) -> str needs { marrow_core.Backend } fails { marrow_core.MarrowError } {
    let reg = marrow_nn.ModuleRegistry.new()
    let tape = marrow_autograd.Tape.new()
    let c1 = marrow_nn.Conv2d.new(mut ctx, mut reg, "c1", 2u64, 4u64, 3u64, 3u64, 1i64, 1i64, 1i64, 1i64, true)?
    let bn1 = marrow_nn.BatchNorm2d.new(mut ctx, mut reg, "bn1", 4u64, 1e-5f32, 0.1f32)?
    let mp = marrow_nn.MaxPool2d.new(2u64, 2u64, 2u64, 2u64, 0u64, 0u64)
    let c2 = marrow_nn.Conv2d.new(mut ctx, mut reg, "c2", 4u64, 4u64, 3u64, 3u64, 1i64, 1i64, 1i64, 1i64, true)?
    let up = marrow_nn.Upsample.new_size(4u64, 4u64, marrow_nn.UpsampleMode.Bilinear)
    let aap = marrow_nn.AdaptiveAvgPool2d.new(1u64, 1u64)
    let flat = marrow_nn.Flatten.new(1i64, -1i64)
    let fc = marrow_nn.Linear.new(mut ctx, mut reg, "fc", 4u64, 3u64, true)?
    copy_into(mut ctx, c1.weight, m, "a2.c1w")?
    if c1.bias is .Some(b) { copy_into(mut ctx, b, m, "a2.c1b")? }
    copy_into(mut ctx, bn1.weight, m, "a2.bnw")?
    copy_into(mut ctx, bn1.bias, m, "a2.bnb")?
    copy_into(mut ctx, c2.weight, m, "a2.c2w")?
    if c2.bias is .Some(b) { copy_into(mut ctx, b, m, "a2.c2b")? }
    copy_into(mut ctx, fc.weight, m, "a2.fcw")?
    if fc.bias is .Some(b) { copy_into(mut ctx, b, m, "a2.fcb")? }
    let x = load_tensor(mut ctx, m, "a2.x")?
    let h1 = c1.forward(mut ctx, mut tape, x)?
    let h2 = bn1.forward(mut ctx, mut tape, reg, h1)?
    let h3 = marrow_autograd.ag_relu(mut ctx, mut tape, h2)?
    let h4 = mp.forward(mut ctx, mut tape, h3)?
    let r = c2.forward(mut ctx, mut tape, h4)?
    let h5 = marrow_autograd.ag_add(mut ctx, mut tape, h4, r)?
    let h6 = up.forward(mut ctx, mut tape, h5)?
    let h7 = aap.forward(mut ctx, mut tape, h6)?
    let h8 = flat.forward(mut ctx, mut tape, h7)?
    let out = fc.forward(mut ctx, mut tape, h8)?
    let out_v = ctx.to_f32_vec(out)?
    let loss = marrow_autograd.ag_sum_all(mut ctx, mut tape, out)?
    tape.backward(mut ctx, loss, .None, false)?
    let .Some(dc1_t) = ctx.get_grad(c1.weight)? else { fail marrow_core.MarrowError.InvalidArchive { detail: "a2 dc1 none" } }
    let dc1_v = ctx.to_f32_vec(dc1_t)?

    // Check fuse_conv_bn_eval equivalence in eval mode
    reg.eval(bn1.mod_id)
    tape.clear()
    let c1_ev = c1.forward(mut ctx, mut tape, x)?
    let bn_ev = bn1.forward(mut ctx, mut tape, reg, c1_ev)?
    let fused = marrow_nn.fuse_conv_bn_eval(mut ctx, mut reg, "fused", c1, bn1)?
    let fu_ev = fused.forward(mut ctx, mut tape, x)?
    let bnv = ctx.to_f32_vec(bn_ev)?
    let fuv = ctx.to_f32_vec(fu_ev)?
    let max_fuse_diff: f32 = 0.0f32
    for i in 0u64..bnv.len() {
        let d = std.f32.abs(bnv[i] - fuv[i])
        if d > max_fuse_diff { max_fuse_diff = d }
    }
    "\"a2_out\":${fmt_vec(out_v.view_of())},\"a2_dc1\":${fmt_vec(dc1_v.view_of())},\"a2_fuse_diff\":${fmt_vec([max_fuse_diff])}"
}

fn arch3_rnn(mut ctx: marrow_core.Context, m: Map<str, marrow_core.Tensor>) -> str needs { marrow_core.Backend } fails { marrow_core.MarrowError } {
    let reg = marrow_nn.ModuleRegistry.new()
    let tape = marrow_autograd.Tape.new()
    let lstm = marrow_nn.LSTM.new(mut ctx, mut reg, "lstm", 4u64, 3u64, 1u64, true, true, true)?
    copy_into(mut ctx, lstm.cells_fwd[0u64].weight_ih, m, "a3.l_wih_f")?
    copy_into(mut ctx, lstm.cells_fwd[0u64].weight_hh, m, "a3.l_whh_f")?
    if lstm.cells_fwd[0u64].bias_ih is .Some(b) { copy_into(mut ctx, b, m, "a3.l_bih_f")? }
    if lstm.cells_fwd[0u64].bias_hh is .Some(b) { copy_into(mut ctx, b, m, "a3.l_bhh_f")? }
    copy_into(mut ctx, lstm.cells_rev[0u64].weight_ih, m, "a3.l_wih_r")?
    copy_into(mut ctx, lstm.cells_rev[0u64].weight_hh, m, "a3.l_whh_r")?
    if lstm.cells_rev[0u64].bias_ih is .Some(b) { copy_into(mut ctx, b, m, "a3.l_bih_r")? }
    if lstm.cells_rev[0u64].bias_hh is .Some(b) { copy_into(mut ctx, b, m, "a3.l_bhh_r")? }

    let gru = marrow_nn.GRU.new(mut ctx, mut reg, "gru", 6u64, 4u64, 1u64, false, true, true)?
    copy_into(mut ctx, gru.cells_fwd[0u64].weight_ih, m, "a3.g_wih")?
    copy_into(mut ctx, gru.cells_fwd[0u64].weight_hh, m, "a3.g_whh")?
    if gru.cells_fwd[0u64].bias_ih is .Some(b) { copy_into(mut ctx, b, m, "a3.g_bih")? }
    if gru.cells_fwd[0u64].bias_hh is .Some(b) { copy_into(mut ctx, b, m, "a3.g_bhh")? }

    let x = load_tensor(mut ctx, m, "a3.x")?
    let (l_out, _lh, _lc) = lstm.forward(mut ctx, mut tape, x, .None, .None)?
    let (g_out, _gh) = gru.forward(mut ctx, mut tape, l_out, .None)?
    let out_v = ctx.to_f32_vec(g_out)?
    let loss = marrow_autograd.ag_sum_all(mut ctx, mut tape, g_out)?
    tape.backward(mut ctx, loss, .None, false)?
    let .Some(dl_t) = ctx.get_grad(lstm.cells_fwd[0u64].weight_ih)? else { fail marrow_core.MarrowError.InvalidArchive { detail: "a3 dl none" } }
    let .Some(dg_t) = ctx.get_grad(gru.cells_fwd[0u64].weight_ih)? else { fail marrow_core.MarrowError.InvalidArchive { detail: "a3 dg none" } }
    let dl_v = ctx.to_f32_vec(dl_t)?
    let dg_v = ctx.to_f32_vec(dg_t)?
    "\"a3_out\":${fmt_vec(out_v.view_of())},\"a3_dl_wih\":${fmt_vec(dl_v.view_of())},\"a3_dg_wih\":${fmt_vec(dg_v.view_of())}"
}

fn arch4_transformer(mut ctx: marrow_core.Context, m: Map<str, marrow_core.Tensor>) -> str needs { marrow_core.Backend } fails { marrow_core.MarrowError } {
    let reg = marrow_nn.ModuleRegistry.new()
    let tape = marrow_autograd.Tape.new()
    let blk = marrow_nn.TransformerBlock.new(mut ctx, mut reg, "blk", 16u64, 24u64, 4u64, 2u64, 1e-5f32)?
    copy_into(mut ctx, blk.norm1.weight, m, "a4.n1")?
    copy_into(mut ctx, blk.q_proj.weight, m, "a4.q")?
    copy_into(mut ctx, blk.k_proj.weight, m, "a4.k")?
    copy_into(mut ctx, blk.v_proj.weight, m, "a4.v")?
    copy_into(mut ctx, blk.o_proj.weight, m, "a4.o")?
    copy_into(mut ctx, blk.norm2.weight, m, "a4.n2")?
    copy_into(mut ctx, blk.gate_proj.weight, m, "a4.gate")?
    copy_into(mut ctx, blk.up_proj.weight, m, "a4.up")?
    copy_into(mut ctx, blk.down_proj.weight, m, "a4.down")?

    let x = load_tensor(mut ctx, m, "a4.x")?
    let out = blk.forward_with_options(mut ctx, mut tape, x, .None, true, true, 10000.0f32)?
    let out_v = ctx.to_f32_vec(out)?
    let loss = marrow_autograd.ag_sum_all(mut ctx, mut tape, out)?
    tape.backward(mut ctx, loss, .None, false)?
    let .Some(dq_t) = ctx.get_grad(blk.q_proj.weight)? else { fail marrow_core.MarrowError.InvalidArchive { detail: "a4 dq none" } }
    let .Some(dk_t) = ctx.get_grad(blk.k_proj.weight)? else { fail marrow_core.MarrowError.InvalidArchive { detail: "a4 dk none" } }
    let dq_v = ctx.to_f32_vec(dq_t)?
    let dk_v = ctx.to_f32_vec(dk_t)?

    // KVCache incremental decode check on [1, 6, 16]: prefill [0..4] then decode token 4 and 5
    tape.clear()
    let prev_g = tape.grad_enabled
    tape.grad_enabled = false
    let x1 = ctx.slice_dim(x, 0i64, 0i64, 1i64, 1i64)?
    let full1 = blk.forward_with_options(mut ctx, mut tape, x1, .None, true, true, 10000.0f32)?
    let full1_v = ctx.to_f32_vec(full1)?
    let cache = marrow_nn.KVCache.new(1u64)
    let x_pre = ctx.slice_dim(x1, 1i64, 0i64, 4i64, 1i64)?
    let _o_pre = blk.forward_cached(mut ctx, mut tape, x_pre, mut cache, 0u64, true, 10000.0f32)?
    let x_t4 = ctx.slice_dim(x1, 1i64, 4i64, 5i64, 1i64)?
    let _o_t4 = blk.forward_cached(mut ctx, mut tape, x_t4, mut cache, 0u64, true, 10000.0f32)?
    let x_t5 = ctx.slice_dim(x1, 1i64, 5i64, 6i64, 1i64)?
    let o_t5 = blk.forward_cached(mut ctx, mut tape, x_t5, mut cache, 0u64, true, 10000.0f32)?
    let o_t5_v = ctx.to_f32_vec(o_t5)?
    let kv_diff: f32 = 0.0f32
    let last_off = 5u64 * 16u64
    for dim_idx in 0u64..16u64 {
        let diff = std.f32.abs(full1_v[last_off + dim_idx] - o_t5_v[dim_idx])
        if diff > kv_diff { kv_diff = diff }
    }
    tape.grad_enabled = prev_g
    "\"a4_out\":${fmt_vec(out_v.view_of())},\"a4_dq\":${fmt_vec(dq_v.view_of())},\"a4_dk\":${fmt_vec(dk_v.view_of())},\"a4_kv_diff\":${fmt_vec([kv_diff])}"
}

fn arch5_moe_lora(mut ctx: marrow_core.Context, m: Map<str, marrow_core.Tensor>) -> str needs { marrow_core.Backend } fails { marrow_core.MarrowError } {
    let reg = marrow_nn.ModuleRegistry.new()
    let root = reg.add_module("a5")
    let base_w = load_tensor(mut ctx, m, "a5.base_w")?
    let base_w_copy = ctx.contiguous(base_w)?
    let lora = marrow_nn.LoRALinear.new(mut ctx, mut reg, "lora", base_w_copy, .None, 2u64, 4.0f32)?
    copy_into(mut ctx, lora.lora_a, m, "a5.lora_a")?
    copy_into(mut ctx, lora.lora_b, m, "a5.lora_b")?
    let moe = marrow_nn.MoELayer.new(mut ctx, mut reg, "moe", 8u64, 12u64, 3u64, 2u64)?
    copy_into(mut ctx, moe.router.weight, m, "a5.router")?
    for expert_idx in 0u64..3u64 {
        copy_into(mut ctx, moe.experts[expert_idx].gate_proj.weight, m, "a5.e${expert_idx}_g")?
        copy_into(mut ctx, moe.experts[expert_idx].up_proj.weight, m, "a5.e${expert_idx}_u")?
        copy_into(mut ctx, moe.experts[expert_idx].down_proj.weight, m, "a5.e${expert_idx}_d")?
    }
    reg.register_module(root, "lora", lora.mod_id)
    reg.register_module(root, "moe", moe.mod_id)

    let x = load_tensor(mut ctx, m, "a5.x")?
    let tape = marrow_autograd.Tape.new()
    let h_un = lora.forward(mut ctx, mut tape, x)?
    let h_un_v = ctx.to_f32_vec(h_un)?
    let (m_out, aux) = moe.forward(mut ctx, mut tape, h_un)?
    let out_v = ctx.to_f32_vec(m_out)?
    let aux_v = ctx.to_f32_vec(aux)?
    let m_mean = marrow_autograd.ag_mean_all(mut ctx, mut tape, m_out)?
    let loss = marrow_autograd.ag_add(mut ctx, mut tape, m_mean, aux)?
    tape.backward(mut ctx, loss, .None, false)?
    let .Some(dlb_t) = ctx.get_grad(lora.lora_b)? else { fail marrow_core.MarrowError.InvalidArchive { detail: "a5 dlb none" } }
    let .Some(dr_t) = ctx.get_grad(moe.router.weight)? else { fail marrow_core.MarrowError.InvalidArchive { detail: "a5 dr none" } }
    let dlb_v = ctx.to_f32_vec(dlb_t)?
    let dr_v = ctx.to_f32_vec(dr_t)?

    // Check merge/unmerge equivalence
    tape.clear()
    lora.merge_weights(mut ctx)?
    let h_mg_v = ctx.to_f32_vec(lora.forward(mut ctx, mut tape, x)?)?
    lora.unmerge_weights(mut ctx)?
    let merge_diff: f32 = 0.0f32
    for i in 0u64..h_un_v.len() {
        let d = std.f32.abs(h_un_v[i] - h_mg_v[i])
        if d > merge_diff { merge_diff = d }
    }

    // Check .mckpt save/load step continuity
    let named = reg.named_parameters(root)
    let p_names = Vec.with_capacity<str>(named.len())
    let p_tensors = Vec.with_capacity<marrow_core.Tensor>(named.len())
    for i in 0u64..named.len() {
        p_names.push(named[i].name.clone())
        p_tensors.push(named[i].tensor)
    }
    let opt = marrow_optim.AdamW.new(ctx, p_tensors.view_of(), 0.01f32, 0.9f32, 0.999f32, 1e-8f32, 0.0f32, true)?
    opt.step(mut ctx)?
    let w_step1_v = ctx.to_f32_vec(lora.lora_b)?
    let meta = marrow_io.CheckpointMeta {
        step: opt.step_count, epoch: 0u64, lr: 0.01f64, grad_scaler: 1.0f64,
        philox_seed: ctx.rng.seed, philox_offset: ctx.rng.offset, scheduler_name: "const", scheduler_last_step: opt.step_count,
    }
    let ckpt = marrow_io.write_mckpt_bytes(ctx, reg.state_dict(root), opt.export_state_dict(mut ctx, p_names.view_of())?, meta)?
    let bundle = marrow_io.read_mckpt_bytes(mut ctx, ckpt.view_of(), true)?
    let restored_lb = bundle.weights.get("lora.lora_b") catch { _ => fail marrow_core.MarrowError.InvalidArchive { detail: "missing lora.lora_b" } }
    let r_v = ctx.to_f32_vec(restored_lb)?
    let ckpt_diff: f32 = 0.0f32
    for i in 0u64..w_step1_v.len() {
        let d = std.f32.abs(w_step1_v[i] - r_v[i])
        if d > ckpt_diff { ckpt_diff = d }
    }
    "\"a5_out\":${fmt_vec(out_v.view_of())},\"a5_aux\":${fmt_vec(aux_v.view_of())},\"a5_dlb\":${fmt_vec(dlb_v.view_of())},\"a5_dr\":${fmt_vec(dr_v.view_of())},\"a5_merge_diff\":${fmt_vec([merge_diff])},\"a5_ckpt_diff\":${fmt_vec([ckpt_diff])}"
}

fn arch6_audio(mut ctx: marrow_core.Context, m: Map<str, marrow_core.Tensor>) -> str needs { marrow_core.Backend } fails { marrow_core.MarrowError } {
    let reg = marrow_nn.ModuleRegistry.new()
    let tape = marrow_autograd.Tape.new()
    let conv1d = marrow_nn.Conv1d.new(mut ctx, mut reg, "c1d", 2u64, 3u64, 3u64, 1u64, 1u64, 1u64, 1u64, true)?
    copy_into(mut ctx, conv1d.weight, m, "a6.w")?
    if conv1d.bias is .Some(b) { copy_into(mut ctx, b, m, "a6.b")? }
    let x = load_tensor(mut ctx, m, "a6.x")?
    let y = conv1d.forward(mut ctx, mut tape, x)?
    let y_v = ctx.to_f32_vec(y)?
    let loss = marrow_autograd.ag_sum_all(mut ctx, mut tape, y)?
    tape.backward(mut ctx, loss, .None, false)?
    let .Some(dw_t) = ctx.get_grad(conv1d.weight)? else { fail marrow_core.MarrowError.InvalidArchive { detail: "a6 dw none" } }
    let dw_v = ctx.to_f32_vec(dw_t)?

    let sig = load_tensor(mut ctx, m, "a6.sig")?
    let win = ctx.hann_window(8u64, true)
    let spec = ctx.stft(sig, 8u64, 4u64, .Some(win))?
    let spec_raw = ctx.to_raw_bytes(spec)?
    let spec_v = Vec.with_capacity<f32>(spec_raw.len() / 4u64)
    for i in 0u64..(spec_raw.len() / 4u64) {
        spec_v.push(std.f32.from_bits(std.bytes.load_u32_le(spec_raw.view_of(), i * 4u64)))
    }
    "\"a6_out\":${fmt_vec(y_v.view_of())},\"a6_dw\":${fmt_vec(dw_v.view_of())},\"a6_stft\":${fmt_vec(spec_v.view_of())}"
}

pub fn main() -> u8 needs { std.sys.Fs, std.sys.Stdio } {
    provide { marrow_core.Backend.CpuSimd } {
        let raw = std.sys.Fs.read("inputs.safetensors") catch { _ => { return 1u8 } }
        let ctx = marrow_core.Context.default(7u64)
        let m = marrow_io.read_safetensors(mut ctx, raw.view_of(), true) catch { _ => { return 2u8 } }
        let s1 = arch1_mlp(mut ctx, m) catch { err => { std.sys.Stdio.eprintln("a1: ${std.text.show(err)}"); return 11u8 } }
        let s2 = arch2_cnn(mut ctx, m) catch { err => { std.sys.Stdio.eprintln("a2: ${std.text.show(err)}"); return 12u8 } }
        let s3 = arch3_rnn(mut ctx, m) catch { err => { std.sys.Stdio.eprintln("a3: ${std.text.show(err)}"); return 13u8 } }
        let s4 = arch4_transformer(mut ctx, m) catch { err => { std.sys.Stdio.eprintln("a4: ${std.text.show(err)}"); return 14u8 } }
        let s5 = arch5_moe_lora(mut ctx, m) catch { err => { std.sys.Stdio.eprintln("a5: ${std.text.show(err)}"); return 15u8 } }
        let s6 = arch6_audio(mut ctx, m) catch { err => { std.sys.Stdio.eprintln("a6: ${std.text.show(err)}"); return 16u8 } }
        let line = "{${s1},${s2},${s3},${s4},${s5},${s6}}\n"
        std.sys.Stdio.write_out(line) catch { _ => { return 9u8 } }
    }
    0u8
}
'''
    (app_dir / "main.blood").write_text(blood_src, encoding="utf-8")
    (WORK_WS / "workspace.blood").write_text(
        'Workspace {\n'
        '    members: [\n'
        '        "pkg/marrow_core",\n'
        '        "pkg/marrow_autograd",\n'
        '        "pkg/marrow_nn",\n'
        '        "pkg/marrow_optim",\n'
        '        "pkg/marrow_io",\n'
        '        "app",\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    exe_name = "p8_probe.exe" if sys.platform == "win32" else "p8_probe"
    out_exe = WORK_WS / exe_name
    blood_exe = find_blood()
    build_proc = subprocess.run(
        [blood_exe, "build", "p8_probe.main", "--release", "-o", str(out_exe)],
        cwd=str(WORK_WS),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if build_proc.returncode != 0:
        raise RuntimeError(f"p8_probe build failed:\n{build_proc.stdout}\n{build_proc.stderr}")
    run_proc = subprocess.run(
        [str(out_exe)],
        cwd=str(WORK_WS),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if run_proc.returncode != 0:
        raise RuntimeError(f"p8_probe run failed rc={run_proc.returncode}:\n{run_proc.stderr}")
    return run_proc.stdout.strip().splitlines()[-1]


def max_abs_diff(actual: list[float], expected: list[float]) -> float:
    return max(abs(a - b) for a, b in zip(actual, expected, strict=True))


def main() -> int:
    gen = torch.Generator().manual_seed(2026)

    def rand(*shape: int, scale: float = 0.3) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float32) * scale

    tensors: dict[str, torch.Tensor] = {
        # Arch 1: Sequential MLP
        "a1.w1": rand(8, 6), "a1.b1": rand(8), "a1.lnw": torch.ones(8) + rand(8, scale=0.1), "a1.lnb": rand(8, scale=0.1),
        "a1.w2": rand(4, 8), "a1.b2": rand(4), "a1.x": rand(3, 6, scale=0.5), "a1.y": rand(3, 4, scale=0.5),
        # Arch 2: CNN
        "a2.c1w": rand(4, 2, 3, 3), "a2.c1b": rand(4), "a2.bnw": torch.ones(4) + rand(4, scale=0.1), "a2.bnb": rand(4, scale=0.1),
        "a2.c2w": rand(4, 4, 3, 3), "a2.c2b": rand(4), "a2.fcw": rand(3, 4), "a2.fcb": rand(3), "a2.x": rand(2, 2, 4, 4, scale=0.5),
        # Arch 3: Bi-LSTM + GRU
        "a3.l_wih_f": rand(12, 4), "a3.l_whh_f": rand(12, 3), "a3.l_bih_f": rand(12), "a3.l_bhh_f": rand(12),
        "a3.l_wih_r": rand(12, 4), "a3.l_whh_r": rand(12, 3), "a3.l_bih_r": rand(12), "a3.l_bhh_r": rand(12),
        "a3.g_wih": rand(12, 6), "a3.g_whh": rand(12, 4), "a3.g_bih": rand(12), "a3.g_bhh": rand(12),
        "a3.x": rand(2, 4, 4, scale=0.5),
        # Arch 4: Batched causal GQA + RoPE Transformer
        "a4.n1": torch.ones(16) + rand(16, scale=0.1), "a4.q": rand(16, 16), "a4.k": rand(8, 16), "a4.v": rand(8, 16), "a4.o": rand(16, 16),
        "a4.n2": torch.ones(16) + rand(16, scale=0.1), "a4.gate": rand(24, 16), "a4.up": rand(24, 16), "a4.down": rand(16, 24),
        "a4.x": rand(2, 6, 16, scale=0.5),
        # Arch 5: MoELayer + LoRALinear
        "a5.base_w": rand(8, 8), "a5.lora_a": rand(2, 8), "a5.lora_b": rand(8, 2), "a5.router": rand(3, 8),
        "a5.e0_g": rand(12, 8), "a5.e0_u": rand(12, 8), "a5.e0_d": rand(8, 12),
        "a5.e1_g": rand(12, 8), "a5.e1_u": rand(12, 8), "a5.e1_d": rand(8, 12),
        "a5.e2_g": rand(12, 8), "a5.e2_u": rand(12, 8), "a5.e2_d": rand(8, 12),
        "a5.x": rand(4, 8, scale=0.5),
        # Arch 6: Audio Conv1d + STFT
        "a6.w": rand(3, 2, 3), "a6.b": rand(3), "a6.x": rand(2, 2, 8, scale=0.5), "a6.sig": rand(16, scale=0.5),
    }

    # --- Run Blood ---
    tmp_st = REPO_ROOT / "build" / "phase8_inputs.safetensors"
    tmp_st.parent.mkdir(parents=True, exist_ok=True)
    write_safetensors(tmp_st, tensors)
    raw_json = build_blood_driver(tmp_st)
    actual = json.loads(raw_json)

    # --- Reference PyTorch ---
    expected: dict[str, list[float]] = {}

    # Arch 1
    w1 = tensors["a1.w1"].clone().requires_grad_(True)
    b1 = tensors["a1.b1"].clone().requires_grad_(True)
    lnw = tensors["a1.lnw"].clone().requires_grad_(True)
    lnb = tensors["a1.lnb"].clone().requires_grad_(True)
    w2 = tensors["a1.w2"].clone().requires_grad_(True)
    b2 = tensors["a1.b2"].clone().requires_grad_(True)
    opt1 = torch.optim.AdamW([w1, b1, lnw, lnb, w2, b2], lr=0.025, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    h1 = functional.linear(tensors["a1.x"], w1, b1)
    h1 = functional.layer_norm(h1, (8,), lnw, lnb, 1e-5)
    h1 = functional.gelu(h1)
    out1 = functional.linear(h1, w2, b2)
    expected["a1_out"] = out1.detach().reshape(-1).tolist()
    functional.mse_loss(out1, tensors["a1.y"]).backward()
    expected["a1_dw1"] = w1.grad.reshape(-1).tolist()
    opt1.step()
    expected["a1_w1_post"] = w1.detach().reshape(-1).tolist()

    # Arch 2
    c1w = tensors["a2.c1w"].clone().requires_grad_(True)
    c1b = tensors["a2.c1b"].clone().requires_grad_(True)
    bnw = tensors["a2.bnw"].clone().requires_grad_(True)
    bnb = tensors["a2.bnb"].clone().requires_grad_(True)
    c2w = tensors["a2.c2w"].clone().requires_grad_(True)
    c2b = tensors["a2.c2b"].clone().requires_grad_(True)
    fcw = tensors["a2.fcw"].clone().requires_grad_(True)
    fcb = tensors["a2.fcb"].clone().requires_grad_(True)
    y2 = functional.conv2d(tensors["a2.x"], c1w, c1b, stride=1, padding=1)
    y2 = functional.batch_norm(y2, torch.zeros(4), torch.ones(4), bnw, bnb, training=True, momentum=0.1, eps=1e-5)
    y2 = functional.relu(y2)
    y2 = functional.max_pool2d(y2, 2, 2)
    y2 = y2 + functional.conv2d(y2, c2w, c2b, stride=1, padding=1)
    y2 = functional.interpolate(y2, size=(4, 4), mode="bilinear", align_corners=False)
    y2 = functional.adaptive_avg_pool2d(y2, (1, 1)).flatten(1)
    out2 = functional.linear(y2, fcw, fcb)
    expected["a2_out"] = out2.detach().reshape(-1).tolist()
    out2.sum().backward()
    expected["a2_dc1"] = c1w.grad.reshape(-1).tolist()

    # Arch 3
    lstm = nn.LSTM(4, 3, num_layers=1, bidirectional=True, batch_first=True)
    gru = nn.GRU(6, 4, num_layers=1, bidirectional=False, batch_first=True)
    with torch.no_grad():
        lstm.weight_ih_l0.copy_(tensors["a3.l_wih_f"])
        lstm.weight_hh_l0.copy_(tensors["a3.l_whh_f"])
        lstm.bias_ih_l0.copy_(tensors["a3.l_bih_f"])
        lstm.bias_hh_l0.copy_(tensors["a3.l_bhh_f"])
        lstm.weight_ih_l0_reverse.copy_(tensors["a3.l_wih_r"])
        lstm.weight_hh_l0_reverse.copy_(tensors["a3.l_whh_r"])
        lstm.bias_ih_l0_reverse.copy_(tensors["a3.l_bih_r"])
        lstm.bias_hh_l0_reverse.copy_(tensors["a3.l_bhh_r"])
        gru.weight_ih_l0.copy_(tensors["a3.g_wih"])
        gru.weight_hh_l0.copy_(tensors["a3.g_whh"])
        gru.bias_ih_l0.copy_(tensors["a3.g_bih"])
        gru.bias_hh_l0.copy_(tensors["a3.g_bhh"])
    lo, _ = lstm(tensors["a3.x"])
    go, _ = gru(lo)
    expected["a3_out"] = go.detach().reshape(-1).tolist()
    go.sum().backward()
    expected["a3_dl_wih"] = lstm.weight_ih_l0.grad.reshape(-1).tolist()
    expected["a3_dg_wih"] = gru.weight_ih_l0.grad.reshape(-1).tolist()

    # Arch 4
    n1 = tensors["a4.n1"].clone().requires_grad_(True)
    wq = tensors["a4.q"].clone().requires_grad_(True)
    wk = tensors["a4.k"].clone().requires_grad_(True)
    wv = tensors["a4.v"].clone().requires_grad_(True)
    wo = tensors["a4.o"].clone().requires_grad_(True)
    n2 = tensors["a4.n2"].clone().requires_grad_(True)
    wg = tensors["a4.gate"].clone().requires_grad_(True)
    wu = tensors["a4.up"].clone().requires_grad_(True)
    wd = tensors["a4.down"].clone().requires_grad_(True)
    x4 = tensors["a4.x"]
    h4 = rms_norm(x4, n1)
    query = apply_rope(functional.linear(h4, wq).reshape(2, 6, 4, 4).permute(0, 2, 1, 3))
    k = repeat_kv(apply_rope(functional.linear(h4, wk).reshape(2, 6, 2, 4).permute(0, 2, 1, 3)), 2)
    v = repeat_kv(functional.linear(h4, wv).reshape(2, 6, 2, 4).permute(0, 2, 1, 3), 2)
    at = functional.scaled_dot_product_attention(query, k, v, is_causal=True, scale=0.5)
    at = functional.linear(at.permute(0, 2, 1, 3).reshape(2, 6, 16), wo)
    x41 = x4 + at
    h42 = rms_norm(x41, n2)
    out4 = x41 + functional.linear(functional.silu(functional.linear(h42, wg)) * functional.linear(h42, wu), wd)
    expected["a4_out"] = out4.detach().reshape(-1).tolist()
    out4.sum().backward()
    expected["a4_dq"] = wq.grad.reshape(-1).tolist()
    expected["a4_dk"] = wk.grad.reshape(-1).tolist()

    # Arch 5
    lora_a = tensors["a5.lora_a"].clone().requires_grad_(True)
    lora_b = tensors["a5.lora_b"].clone().requires_grad_(True)
    wr = tensors["a5.router"].clone().requires_grad_(True)
    exp_params = [
        (tensors[f"a5.e{expert_idx}_g"].clone().requires_grad_(True), tensors[f"a5.e{expert_idx}_u"].clone().requires_grad_(True), tensors[f"a5.e{expert_idx}_d"].clone().requires_grad_(True))
        for expert_idx in range(3)
    ]
    h5 = functional.linear(tensors["a5.x"], tensors["a5.base_w"]) + 2.0 * functional.linear(functional.linear(tensors["a5.x"], lora_a), lora_b)
    r_logits = functional.linear(h5, wr)
    tk_vals, tk_idx = torch.topk(r_logits, 2, dim=-1)
    gates = torch.softmax(tk_vals, dim=-1)
    probs = torch.softmax(r_logits, dim=-1)
    counts = torch.zeros(3)
    for idx_val in tk_idx.reshape(-1).tolist():
        counts[int(idx_val)] += 1.0
    frac = counts / float(4 * 2)
    aux = 3.0 * (probs.mean(dim=0) * frac).sum()
    exp_outs = [functional.linear(functional.silu(functional.linear(h5, eg)) * functional.linear(h5, eu), ed) for eg, eu, ed in exp_params]
    out5 = torch.zeros_like(h5)
    for expert_idx in range(3):
        w_col = (gates * (tk_idx == expert_idx).float()).sum(dim=1, keepdim=True)
        out5 = out5 + exp_outs[expert_idx] * w_col
    expected["a5_out"] = out5.detach().reshape(-1).tolist()
    expected["a5_aux"] = [float(aux.item())]
    (out5.mean() + aux).backward()
    expected["a5_dlb"] = lora_b.grad.reshape(-1).tolist()
    expected["a5_dr"] = wr.grad.reshape(-1).tolist()

    # Arch 6
    c1dw = tensors["a6.w"].clone().requires_grad_(True)
    c1db = tensors["a6.b"].clone().requires_grad_(True)
    y6 = functional.conv1d(tensors["a6.x"], c1dw, c1db, stride=1, padding=1)
    expected["a6_out"] = y6.detach().reshape(-1).tolist()
    y6.sum().backward()
    expected["a6_dw"] = c1dw.grad.reshape(-1).tolist()
    stft_c = torch.stft(tensors["a6.sig"], n_fft=8, hop_length=4, window=torch.hann_window(8, periodic=True), center=False, return_complex=True)
    expected["a6_stft"] = torch.view_as_real(stft_c).reshape(-1).tolist()

    tol = 1e-4
    checks: dict[str, dict[str, object]] = {}
    all_pass = True
    for key, exp_list in expected.items():
        diff = max_abs_diff(actual[key], exp_list)
        passed = math.isfinite(diff) and diff < tol
        if not passed:
            all_pass = False
        checks[key] = {"max_abs_diff": diff, "tol": tol, "pass": passed}
        print(f"[{'PASS' if passed else 'FAIL'}] {key}: max_abs_diff={diff:.3e}")

    internal_checks = {
        "a2_fuse_diff": actual["a2_fuse_diff"][0],
        "a4_kv_diff": actual["a4_kv_diff"][0],
        "a5_merge_diff": actual["a5_merge_diff"][0],
        "a5_ckpt_diff": actual["a5_ckpt_diff"][0],
    }
    for name, diff_value in internal_checks.items():
        passed = math.isfinite(diff_value) and diff_value < 1e-5
        if not passed:
            all_pass = False
        checks[name] = {"max_abs_diff": diff_value, "tol": 1e-5, "pass": passed}
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: max_abs_diff={diff_value:.3e}")

    receipt = {
        "torch_version": torch.__version__,
        "checks": checks,
        "all_pass": all_pass,
    }
    RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    shutil.rmtree(WORK_WS, ignore_errors=True)
    if tmp_st.exists():
        tmp_st.unlink()
    passed_count = sum(1 for item in checks.values() if item["pass"])
    print(f"PHASE 8 PARITY: {passed_count}/{len(checks)} PASS -> {RECEIPT_PATH}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
