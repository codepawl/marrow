"""End-to-end Wave E1 Authoring DX, GraphBuilder DSL, Model Zoo, and GPU training primitives gate."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]

GPU_E1_PROBE_BLOOD = r"""
namespace e1_gpu_probe

layer GpuCkptLayer: marrow_autograd.CheckpointRunner needs { marrow_core.Backend } {
    fn run(_fn_id: u32, _payload_id: u64, mut ctx: marrow_core.Context, mut tape: marrow_autograd.Tape, inputs: [marrow_core.Tensor]) -> marrow_core.Tensor fails { marrow_core.MarrowError } {
        let h = marrow_autograd.ag_mul_scalar(mut ctx, mut tape, inputs[0u64], 2.0f32)?
        marrow_autograd.ag_relu(mut ctx, mut tape, h)?
    }
}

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
    provide { __BACKEND_LAYER__, GpuCkptLayer, marrow_autograd.CustomOpRunner.None } {
        let base_live = __LIVE_ALLOCS__
        let dev = __DEVICE_VAL__

        // 1. ~40-line GraphBuilder + ModelCtx residual CNN trained on GPU
        let m = marrow_nn.ModelCtx.new(710u64, "e1_cnn")
        let g = marrow_nn.GraphBuilder.new()
        let x0 = g.input()
        let s0 = g.conv2d(mut m, "c1", x0, 3u64, 4u64, 3u64, 1i64, 1i64, false) catch { _ => return 11u8 }
        let s1 = g.bn2d(mut m, "bn1", s0, 4u64) catch { _ => return 11u8 }
        let s = g.relu(s1)
        let b0 = g.conv2d(mut m, "c2", s, 4u64, 4u64, 3u64, 1i64, 1i64, false) catch { _ => return 11u8 }
        let b1 = g.bn2d(mut m, "bn2", b0, 4u64) catch { _ => return 11u8 }
        let r = g.relu(g.add(b1, s))
        let fl = g.flatten(g.adaptive_avg_pool2d(r, 1u64, 1u64), 1i64, -1i64)
        let out_n = g.linear(mut m, "head", fl, 4u64, 3u64, true) catch { _ => return 11u8 }
        m.to_device(dev) catch { _ => return 12u8 }
        let params = m.params()
        let opt = marrow_optim.AdamW.with_lr(m.ctx, params.view_of(), 0.05f32) catch { _ => return 12u8 }
        let img_c = m.ctx.randn_f32([2u64, 3u64, 6u64, 6u64], true) catch { _ => return 12u8 }
        let tgt_c = m.ctx.from_i64_slice([0i64, 2i64], [2u64], true) catch { _ => return 12u8 }
        let images = m.ctx.to_device_backend(img_c, dev) catch { _ => return 12u8 }
        let targets = m.ctx.to_device_backend(tgt_c, dev) catch { _ => return 12u8 }
        let first_l: f32 = 0.0f32
        let last_l: f32 = 0.0f32
        for step in 0u64..8u64 {
            let mark = m.begin_step()
            let logits = g.forward_node(mut m, images, out_n) catch { _ => return 13u8 }
            let loss = marrow_nn.cross_entropy_loss(mut m.ctx, mut m.tape, logits, targets, -100i64, 0.0f32) catch { _ => return 13u8 }
            last_l = opt.backward_step(mut m.ctx, mut m.tape, loss) catch { _ => return 14u8 }
            if step == 0u64 { first_l = last_l }
            m.end_step(mark)
        }
        if !(last_l < first_l) {
            std.sys.Stdio.write_out("ERR cnn loss did not drop: ${fmt_f(first_l.to_f64(), 4u8)} -> ${fmt_f(last_l.to_f64(), 4u8)}\n") catch { _ => {} }
            return 15u8
        }
        // Release CNN state before next checks
        let ema = marrow_nn.EMA.new(mut m.ctx, params.view_of(), 0.9f32) catch { _ => return 16u8 }
        ema.update(mut m.ctx, params.view_of()) catch { _ => return 16u8 }
        ema.apply_shadow(mut m.ctx, params.view_of()) catch { _ => return 16u8 }
        ema.restore(mut m.ctx, params.view_of()) catch { _ => return 16u8 }
        ema.release(mut m.ctx) catch { _ => return 16u8 }
        opt.release_device_state(mut m.ctx) catch { _ => return 16u8 }

        // 2. GPU CheckpointRunner + NoGradGuard + ag_detach + LossExt + distributions + RMSprop/Adagrad/Adafactor
        let ctx = marrow_core.Context.default(711u64)
        let tape = marrow_autograd.Tape.new()
        let mark2 = ctx.begin_scope()
        let w_cpu = ctx.zeros([4u64, 4u64], marrow_core.DType.F32, false) catch { _ => return 20u8 }
        let w = ctx.to_device_backend(w_cpu, dev) catch { _ => return 20u8 }
        ctx.pin(w) catch { _ => return 20u8 }
        marrow_nn.orthogonal_(mut ctx, w, 1.0f32) catch { _ => return 20u8 }
        marrow_nn.sparse_(mut ctx, w, 0.25f32, 0.5f32) catch { _ => return 20u8 }
        ctx.set_requires_grad(w, true) catch { _ => return 20u8 }
        let guard = tape.no_grad()
        let det_ok = try {
            let _det = marrow_autograd.ag_detach(mut ctx, w)?
            true
        } catch { _ => false }
        tape.restore_grad(move guard)
        if !det_ok { return 21u8 }
        let cw = marrow_autograd.ag_checkpoint_service(mut ctx, mut tape, 0u32, 1u64, [w]) catch { _ => return 21u8 }
        let target_t = ctx.full_on_device([4u64, 4u64], 0.5f32, marrow_core.DType.F32, dev, false) catch { _ => return 21u8 }
        let sl_loss = marrow_nn.smooth_l1_loss(mut ctx, mut tape, cw, target_t, 1.0f32) catch { _ => return 21u8 }
        tape.backward_with_runners(mut ctx, sl_loss, .None, false) catch { _ => return 22u8 }
        let _gn = marrow_nn.clip_grad_norm_(mut ctx, [w], 1.0f32) catch { _ => return 22u8 }
        let o_rms = marrow_optim.RMSprop.new(ctx, [w], 0.02f32, 0.99f32, 1e-8f32, 0.0f32, 0.0f32, false) catch { _ => return 23u8 }
        o_rms.step(mut ctx) catch { _ => return 23u8 }
        o_rms.release_device_state(mut ctx) catch { _ => return 23u8 }
        let o_ag = marrow_optim.Adagrad.new(ctx, [w], 0.02f32, 0.0f32, 0.0f32, 1e-8f32) catch { _ => return 23u8 }
        o_ag.step(mut ctx) catch { _ => return 23u8 }
        o_ag.release_device_state(mut ctx) catch { _ => return 23u8 }
        let o_af = marrow_optim.Adafactor.new(ctx, [w], 0.02f32) catch { _ => return 23u8 }
        o_af.step(mut ctx) catch { _ => return 23u8 }
        o_af.release_device_state(mut ctx) catch { _ => return 23u8 }
        ctx.zero_grad_backend(w) catch { _ => return 23u8 }
        tape.clear()

        // GPU distributions log_prob_ag + entropy_ag
        let loc_c = ctx.from_f32_slice([0.0f32, 1.0f32], [2u64], false) catch { _ => return 24u8 }
        let sc_c = ctx.from_f32_slice([1.0f32, 2.0f32], [2u64], false) catch { _ => return 24u8 }
        let v_c = ctx.from_f32_slice([0.5f32, 1.5f32], [2u64], false) catch { _ => return 24u8 }
        let loc = ctx.to_device_backend(loc_c, dev) catch { _ => return 24u8 }
        let sc = ctx.to_device_backend(sc_c, dev) catch { _ => return 24u8 }
        let dv = ctx.to_device_backend(v_c, dev) catch { _ => return 24u8 }
        ctx.set_requires_grad(loc, true) catch { _ => return 24u8 }
        ctx.set_requires_grad(sc, true) catch { _ => return 24u8 }
        let nd = marrow_distributions.Normal { loc: loc, scale: sc }
        let lp = nd.log_prob_ag(mut ctx, mut tape, dv) catch { _ => return 25u8 }
        let ent = nd.entropy_ag(mut ctx, mut tape) catch { _ => return 25u8 }
        let ds = marrow_autograd.ag_add(mut ctx, mut tape, lp, ent) catch { _ => return 25u8 }
        let dl = marrow_autograd.ag_sum_all(mut ctx, mut tape, ds) catch { _ => return 25u8 }
        tape.backward(mut ctx, dl, .None, false) catch { _ => return 25u8 }
        if (ctx.get_grad(loc) catch { _ => return 25u8 }).is_none() { return 26u8 }
        ctx.zero_grad_backend(loc) catch { _ => return 26u8 }
        ctx.zero_grad_backend(sc) catch { _ => return 26u8 }
        tape.clear()

        // All 6 LossExt GPU smoke checks
        let p_t = ctx.full_on_device([4u64], 0.4f32, marrow_core.DType.F32, dev, false) catch { _ => return 27u8 }
        let y_t = ctx.full_on_device([4u64], 0.8f32, marrow_core.DType.F32, dev, false) catch { _ => return 27u8 }
        let _hb = marrow_nn.huber_loss(mut ctx, mut tape, p_t, y_t, 1.0f32) catch { _ => return 27u8 }
        let _bc = marrow_nn.bce_loss(mut ctx, mut tape, p_t, y_t) catch { _ => return 27u8 }
        let _kl = marrow_nn.kl_div_loss(mut ctx, mut tape, marrow_core.Context.log(mut ctx, p_t) catch { _ => return 27u8 }, y_t) catch { _ => return 27u8 }
        let _cs = marrow_nn.cosine_embedding_loss(mut ctx, mut tape, p_t, y_t, ctx.full_on_device([1u64], 1.0f32, marrow_core.DType.F32, dev, false) catch { _ => return 27u8 }, 0.0f32) catch { _ => return 27u8 }
        ctx.unpin_and_release(w) catch { _ => return 28u8 }
        ctx.end_scope_backend(mark2)
        // Release pinned CNN weights & buffers + input tensors
        m.reg.to_device_backend(mut m.ctx, m.root_id, marrow_core.Device.Cpu) catch { _ => return 28u8 }
        m.ctx.unpin_and_release(images) catch { _ => return 28u8 }
        m.ctx.unpin_and_release(targets) catch { _ => return 28u8 }
        m.ctx.drain_external_frees_backend()
        let end_live = __LIVE_ALLOCS__
        let leak = end_live - base_live

        // 3. Model Zoo GPU forward check (ResNet, ConvNeXt, ViT, UNet, CausalLM.qwen3, MoELM)
        let zm = marrow_nn.ModelCtx.new(712u64, "zoo")
        let img8_c = zm.ctx.randn_f32([1u64, 3u64, 8u64, 8u64], false) catch { _ => return 30u8 }
        let img8 = zm.ctx.to_device_backend(img8_c, dev) catch { _ => return 30u8 }
        let ids_c = zm.ctx.from_i64_slice([1i64, 2i64, 3i64], [1u64, 3u64], false) catch { _ => return 30u8 }
        let ids = zm.ctx.to_device_backend(ids_c, dev) catch { _ => return 30u8 }

        let rn = marrow_nn.ResNet.new(mut zm.ctx, mut zm.reg, "rn", marrow_nn.ResNetConfig { in_channels: 3u64, base_channels: 4u64, num_classes: 3u64 }) catch { _ => return 31u8 }
        zm.reg.to_device_backend(mut zm.ctx, rn.mod_id, dev) catch { _ => return 31u8 }
        let _ry = rn.forward(mut zm.ctx, mut zm.tape, zm.reg, img8) catch { _ => return 31u8 }

        let cn = marrow_nn.ConvNeXt.new(mut zm.ctx, mut zm.reg, "cn", marrow_nn.ConvNeXtConfig { in_channels: 3u64, dim: 8u64, depth: 1u64, patch_size: 2u64, num_classes: 4u64 }) catch { _ => return 32u8 }
        zm.reg.to_device_backend(mut zm.ctx, cn.mod_id, dev) catch { _ => return 32u8 }
        let _cy = cn.forward(mut zm.ctx, mut zm.tape, img8) catch { _ => return 32u8 }

        let vit = marrow_nn.ViT.new(mut zm.ctx, mut zm.reg, "vit", marrow_nn.ViTConfig { in_channels: 3u64, image_size: 8u64, patch_size: 4u64, dim: 8u64, depth: 1u64, heads: 2u64, mlp_dim: 16u64, num_classes: 4u64 }) catch { _ => return 33u8 }
        zm.reg.to_device_backend(mut zm.ctx, vit.mod_id, dev) catch { _ => return 33u8 }
        let _vy = vit.forward(mut zm.ctx, mut zm.tape, img8) catch { _ => return 33u8 }

        let un = marrow_nn.UNet.new(mut zm.ctx, mut zm.reg, "un", marrow_nn.UNetConfig { in_channels: 3u64, base_channels: 4u64, out_channels: 2u64 }) catch { _ => return 34u8 }
        zm.reg.to_device_backend(mut zm.ctx, un.mod_id, dev) catch { _ => return 34u8 }
        let _uy = un.forward(mut zm.ctx, mut zm.tape, img8) catch { _ => return 34u8 }

        let clm = marrow_nn.CausalLM.new(mut zm.ctx, mut zm.reg, "qwen", marrow_nn.CausalLMConfig.qwen3(16u64, 8u64, 16u64, 1u64, 2u64, 1u64, 4u64)) catch { _ => return 35u8 }
        zm.reg.to_device_backend(mut zm.ctx, clm.mod_id, dev) catch { _ => return 35u8 }
        let _ly = clm.forward(mut zm.ctx, mut zm.tape, ids) catch { _ => return 35u8 }

        let moe = marrow_nn.MoELM.new(mut zm.ctx, mut zm.reg, "moe", marrow_nn.MoELMConfig { vocab: 16u64, dim: 8u64, hidden: 16u64, depth: 1u64, heads: 2u64, kv_heads: 1u64, num_experts: 2u64, top_k: 1u64, eps: 1.0e-5f32, theta: 10000.0f32 }) catch { _ => return 36u8 }
        zm.reg.to_device_backend(mut zm.ctx, moe.mod_id, dev) catch { _ => return 36u8 }
        let (_my, _aux) = moe.forward(mut zm.ctx, mut zm.tape, ids) catch { _ => return 36u8 }

        std.sys.Stdio.write_out("GPU_E1_OK cnn=${fmt_f(first_l.to_f64(), 4u8)}->${fmt_f(last_l.to_f64(), 4u8)} leak=${leak} zoo=6/6\n") catch { _ => {} }
        if leak != 0u64 { return 99u8 }
    }
    }
    0u8
}
"""


def check_skill_coverage() -> dict:
    sig_text = (ROOT / "skill" / "marrow.sig").read_text(encoding="utf-8")
    skill_text = (ROOT / "skill" / "SKILL.md").read_text(encoding="utf-8")
    required_sig = [
        "ModelCtx", "GraphBuilder", "TransformerBlockConfig", "CausalLM", "MoELM",
        "ResNet", "ConvNeXt", "ViT", "UNet", "NoGradGuard", "CheckpointRunner",
        "CustomOpRunner", "ag_detach", "log_prob_ag", "write_f32_inplace_backend",
        "clip_grad_norm_", "EMA", "RMSprop", "Adagrad", "Adafactor",
    ]
    missing = [tok for tok in required_sig if tok not in sig_text]
    assert not missing, f"skill/marrow.sig missing symbols: {missing}"
    assert "ModelCtx" in skill_text and "GraphBuilder" in skill_text and "CheckpointRunner" in skill_text
    print("SKILL_COVERAGE: OK", len(required_sig), "symbols")
    return {"required_symbols": len(required_sig), "ok": True}


def run_gpu_e1_probe(is_macos: bool, process_env: dict) -> dict:
    ws = ROOT / "build" / ("e1_metal_ws" if is_macos else "e1_cuda_ws")
    if ws.exists():
        shutil.rmtree(ws)
    (ws / "pkg").mkdir(parents=True, exist_ok=True)
    for name in ["marrow_core", "marrow_autograd", "marrow_nn", "marrow_optim", "marrow_io", "marrow_distributions"]:
        shutil.copytree(ROOT / "pkg" / name, ws / "pkg" / name)
    gpu_pkg = "marrow_metal" if is_macos else "marrow_cuda"
    shutil.copytree(
        ROOT / "pkg" / gpu_pkg,
        ws / "pkg" / gpu_pkg,
        ignore=shutil.ignore_patterns("kernels", "workspace.blood"),
    )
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
            GPU_E1_PROBE_BLOOD.replace("__BACKEND_LAYER__", "marrow_metal.MetalDevice")
            .replace("__NEEDS_SERVICES__", "marrow_metal.MetalSys, marrow_metal.MetalTrainSys, marrow_metal.MetalDevSys")
            .replace("__GPU_INIT__", "marrow_metal.MetalTrainSys.init()")
            .replace("__LIVE_ALLOCS__", "marrow_metal.MetalTrainSys.live_allocs()")
            .replace("__DEVICE_VAL__", "marrow_core.Device.Metal { index: 0u8 }")
        )
    else:
        src = (
            GPU_E1_PROBE_BLOOD.replace("__BACKEND_LAYER__", "marrow_cuda.CudaDevice")
            .replace("__NEEDS_SERVICES__", "marrow_cuda.CudaSys, marrow_cuda.CudaTrainSys, marrow_cuda.CudaDevSys")
            .replace("__GPU_INIT__", 'marrow_cuda.CudaTrainSys.init(std.bytes.of_str("build/marrow_cuda_train_ops.cubin"), 33u64)')
            .replace("__LIVE_ALLOCS__", "marrow_cuda.CudaTrainSys.live_allocs()")
            .replace("__DEVICE_VAL__", "marrow_core.Device.Cuda { index: 0u8 }")
        )
    pkg_toml = (
        'Package {\n  name: "e1_gpu_probe"\n  version: "0.1.0"\n'
        '  caps: [.Stdio, .Fs, .Env]\n'
        '  deps: [\n'
        '    Dep { name: "marrow_core" }\n'
        '    Dep { name: "marrow_autograd" }\n'
        '    Dep { name: "marrow_nn" }\n'
        '    Dep { name: "marrow_optim" }\n'
        '    Dep { name: "marrow_distributions" }\n'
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
        '    "pkg/marrow_distributions",\n'
        f'    "pkg/{gpu_pkg}",\n'
        '    "probe",\n'
        '  ]\n}\n'
    )
    (ws / "workspace.blood").write_text(ws_blood, encoding="utf-8")

    proc = subprocess.run(
        ["blood", "run", "--release", "e1_gpu_probe.main"],
        cwd=str(ws),
        env=process_env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    print("GPU_E1_PROBE:", proc.returncode, repr(proc.stdout.strip()), repr(proc.stderr.strip()[-400:]))
    assert proc.returncode == 0 and "GPU_E1_OK" in proc.stdout, f"E1 GPU probe failed rc={proc.returncode}: {proc.stdout}\n{proc.stderr}"
    return {"passed": True, "output": proc.stdout.strip()}


def main() -> int:
    is_macos = sys.platform == "darwin"
    process_env = dict(os.environ)
    if os.name == "nt":
        process_env["PATH"] = f"D:\\tools\\blood-0.0.30\\bin;D:\\tools\\llvm-21.1.8\\bin;{process_env.get('PATH', '')}"
        process_env["BLOOD_CC"] = r"D:\tools\llvm-21.1.8\bin\clang.exe"

    receipt: dict = {"platform": sys.platform}
    receipt["skill"] = check_skill_coverage()
    receipt["gpu_e1_probe"] = run_gpu_e1_probe(is_macos, process_env)
    receipt["status"] = "pass"

    out_name = "e1_authoring_dx_macos.json" if is_macos else "e1_authoring_dx_pc.json"
    out_path = ROOT / "results" / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"PASS -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
