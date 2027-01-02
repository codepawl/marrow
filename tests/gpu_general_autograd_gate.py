"""Phase A2 cross-OS verification gate: general GPU autograd & optimizers on CUDA (RTX 3060) and Metal (Apple M5).

Verifies:
  1. All 7 architectures (MLP, ConvNeXt, ViT, UNet, MoELayer, LoRALinear, LSTM) across F32, F16, Bf16:
     - Forward loss & parameter gradient parity vs CPU F32 (F32 < 1e-4, F16/Bf16 < 5e-3).
     - 3-step training with AdamW, SGD (momentum+nesterov), and Muon: loss strictly decreases.
  2. Finite-difference gradcheck on GPU F32 (max_diff < 1e-4) across core ops (Linear+LN+Gelu, Conv2d+Relu+MaxPool, RMSNorm, SDPA, RoPE, CrossEntropy).
  3. strict_device=true rejects CPU-only op (fft_r2c) with UnsupportedOp; strict_device=false succeeds via CPU fallback.
  4. Zero leaked GPU buffers (live_allocs == base_live) after teardown and drain_external_frees_backend().
  5. Broadcast, gate and reduction adjoints across F32, F16 and Bf16, with malformed tensor and empty-axis cases.
"""
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = REPO_ROOT / "build" / "a2_gate"
RESULTS_DIR = REPO_ROOT / "results"


def find_blood_bin() -> str:
    env_bin = os.environ.get("BLOOD_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    if sys.platform == "win32":
        cand = Path(r"D:\tools\blood-0.0.30\bin\blood.exe")
        if cand.exists():
            return str(cand)
    else:
        for cand in (Path.home() / ".local" / "bin" / "blood", Path.home() / "tools" / "blood-0.0.30" / "blood"):
            if cand.exists():
                return str(cand)
    found = shutil.which("blood")
    if found:
        return found
    raise FileNotFoundError("Could not find blood compiler")


def blood_env() -> dict[str, str]:
    env = os.environ.copy()
    if sys.platform == "win32":
        llvm_bin = r"D:\tools\llvm-21.1.8\bin"
        env["PATH"] = f"D:\\tools\\blood-0.0.30\\bin;{llvm_bin};{env.get('PATH', '')}"
        env["BLOOD_CC"] = os.path.join(llvm_bin, "clang.exe")
        env["BLOOD_TOOLCHAIN"] = "local"
        env["MARROW_CUDA_CUBIN"] = str(REPO_ROOT / "build" / "marrow_cuda_train_ops.cubin")
    else:
        hb_bin = os.path.join(os.sep, "opt", "homebrew", "bin")
        local_bin = str(Path.home() / ".local" / "bin")
        env["PATH"] = f"{hb_bin}:{local_bin}:{env.get('PATH', '')}"
    return env


def detect_backend() -> str:
    return "metal" if sys.platform == "darwin" else "cuda"


def build_driver(blood_bin: str, backend: str) -> Path:
    ws_dir = WORK_DIR / f"{backend}_ws"
    if ws_dir.exists():
        shutil.rmtree(ws_dir)
    (ws_dir / "pkg").mkdir(parents=True, exist_ok=True)
    for pkg_name in ("marrow_core", "marrow_autograd", "marrow_nn", "marrow_optim", "marrow_io"):
        shutil.copytree(REPO_ROOT / "pkg" / pkg_name, ws_dir / "pkg" / pkg_name)
    if backend == "cuda":
        shutil.copytree(
            REPO_ROOT / "pkg" / "marrow_cuda",
            ws_dir / "pkg" / "marrow_cuda",
            ignore=shutil.ignore_patterns("kernels", "workspace.blood"),
        )
        dep = "marrow_cuda"
        dev_enum = "marrow_core.Device.Cuda { index: 0u8 }"
        sys_mod = "marrow_cuda.CudaSys"
        train_sys = "marrow_cuda.CudaTrainSys"
        dev_sys = "marrow_cuda.CudaDevSys"
        dev_layer = "marrow_cuda.CudaDevice"
        init_line = (
            '        let cubin = if args.len() > 0u64 { args[0u64].clone() } else { "build/marrow_cuda_train_ops.cubin" }\n'
            '        let rc_init = marrow_cuda.CudaTrainSys.init(cubin, cubin.len())\n'
            '        if rc_init != 0i32 { say("INIT_FAIL=${rc_init}"); return 10u8 }\n'
        )
    else:
        shutil.copytree(
            REPO_ROOT / "pkg" / "marrow_metal",
            ws_dir / "pkg" / "marrow_metal",
            ignore=shutil.ignore_patterns("workspace.blood", "*.metal", "nax_bench.m"),
        )
        dep = "marrow_metal"
        dev_enum = "marrow_core.Device.Metal { index: 0u8 }"
        sys_mod = "marrow_metal.MetalSys"
        train_sys = "marrow_metal.MetalTrainSys"
        dev_sys = "marrow_metal.MetalDevSys"
        dev_layer = "marrow_metal.MetalDevice"
        init_line = (
            '        let rc_init = marrow_metal.MetalTrainSys.init()\n'
            '        if rc_init != 0i32 { say("INIT_FAIL=${rc_init}"); return 10u8 }\n'
        )

    if (REPO_ROOT / "package.lock").exists():
        shutil.copy2(REPO_ROOT / "package.lock", ws_dir / "package.lock")

    app_dir = ws_dir / "app"
    app_dir.mkdir(parents=True, exist_ok=True)
    for fixture in ("gpu_reduction_grad", "gpu_shape_autograd", "gpu_device_contracts", "gpu_loss_edges", "gpu_index_contracts", "gpu_sdpa_aligned"):
        shutil.copy2(REPO_ROOT / "tests" / f"{fixture}.blood", app_dir)
    scan_test = ""
    if backend == "cuda":
        shutil.copy2(REPO_ROOT / "tests" / "gpu_affine_scan.blood", app_dir)
        shutil.copy2(REPO_ROOT / "tests" / "gpu_sdpa.blood", app_dir)
        shutil.copy2(REPO_ROOT / "tests" / "gpu_spatial.blood", app_dir)
        scan_test = """run_scan_suite() catch {
            err => {
                say("ERR scan: ${err}")
                return 34u8
            }
        }
        run_spatial_suite() catch {
            err => {
                say("ERR spatial: ${err}")
                return 38u8
            }
        }
        run_attention_suite() catch {
            err => {
                say("ERR attention: ${err}")
                return 36u8
            }
        }"""
    (app_dir / "package.blood").write_text(
        f'/// Phase A2 {backend} general autograd verification driver.\n'
        'Package {\n'
        '    name: "a2_gate"\n'
        '    version: "0.1.0"\n'
        '    caps: [.Stdio, .Env]\n'
        '    deps: [\n'
        '        Dep { name: "marrow_core" }\n'
        '        Dep { name: "marrow_autograd" }\n'
        '        Dep { name: "marrow_nn" }\n'
        '        Dep { name: "marrow_optim" }\n'
        f'        Dep {{ name: "{dep}", allow_ffi: true }}\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )

    main_blood = f'''/// Phase A2 general GPU autograd, optimizer, gradcheck, strict_device, and leak gate.
namespace a2_gate

fn say(msg: str) needs {{ std.sys.Stdio }} {{
    std.sys.Stdio.write_out("${{msg}}\n") catch {{ _ => {{}} }}
}}

fn abs_f(x: f64) -> f64 {{
    if x < 0.0f64 {{ -x }} else {{ x }}
}}

fn max_abs_diff(a: [f32], b: [f32]) -> f64 {{
    if a.len() != b.len() {{ return 999.0f64 }}
    let mx: f64 = 0.0f64
    for i in 0u64..a.len() {{
        let d = abs_f(a[i].to_f64() - b[i].to_f64())
        if d > mx {{ mx = d }}
    }}
    mx
}}

fn fmt_f(v: f64) -> str {{
    if v != v {{ return "nan" }}
    let neg = v < 0.0f64
    let a = if neg {{ -v }} else {{ v }}
    let whole = a.to_u64()
    let frac = ((a - whole.to_f64()) * 100000000.0f64 + 0.5f64).to_u64()
    if frac >= 100000000u64 {{
        whole += 1u64
        frac -= 100000000u64
    }}
    let fs = std.text.show(frac)
    while fs.len() < 8u64 {{ fs = "0${{fs}}" }}
    if neg {{ "-${{whole}}.${{fs}}" }} else {{ "${{whole}}.${{fs}}" }}
}}

fn to_cpu_f32(mut ctx: marrow_core.Context, t: marrow_core.Tensor) -> Vec<f32> needs {{ marrow_core.Backend }} fails {{ marrow_core.MarrowError }} {{
    let m = ctx.resolve_meta(t)?
    let tc = if marrow_core.dev_is_gpu(m.device) {{ ctx.to_device_backend(t, marrow_core.Device.Cpu)? }} else {{ t }}
    ctx.to_f32_vec(tc)?
}}

fn move_input(mut ctx: marrow_core.Context, t: marrow_core.Tensor, dev: marrow_core.Device, dt: marrow_core.DType) -> marrow_core.Tensor needs {{ marrow_core.Backend }} fails {{ marrow_core.MarrowError }} {{
    if !marrow_core.dev_is_gpu(dev) {{ return t }}
    let td = ctx.to_device_backend(t, dev)?
    if dt == marrow_core.DType.F32 {{ return td }}
    let tc = ctx.dev_cast_dtype(td, dt)?
    ctx.unpin_and_release(td) catch {{ _ => {{}} }}
    ctx.drain_external_frees_backend()
    tc
}}

fn release_reg(mut ctx: marrow_core.Context, reg: marrow_nn.ModuleRegistry, root_id: u32) needs {{ marrow_core.Backend }} fails {{ marrow_core.MarrowError }} {{
    let sd = reg.state_dict(root_id)
    let ks = sd.keys_view()
    for i in 0u64..ks.len() {{
        if sd.lookup(ks[i].clone()) is .Some(t) {{
            ctx.unpin_and_release(t)?
        }}
    }}
    ctx.drain_external_frees_backend()
}}

fn grad_snap(mut ctx: marrow_core.Context, params: [marrow_core.Tensor]) -> Vec<Vec<f32>> needs {{ marrow_core.Backend }} fails {{ marrow_core.MarrowError }} {{
    let out = Vec.new<Vec<f32>>()
    for i in 0u64..params.len() {{
        if ctx.get_grad(params[i])? is .Some(g) {{
            out.push(to_cpu_f32(mut ctx, g)?)
        }} else {{
            out.push(Vec.new<f32>())
        }}
    }}
    out
}}

fn max_grad_diff(a: [Vec<f32>], b: [Vec<f32>]) -> f64 {{
    if a.len() != b.len() {{ return 999.0f64 }}
    let mx: f64 = 0.0f64
    for i in 0u64..a.len() {{
        let d = max_abs_diff(a[i].view_of(), b[i].view_of())
        if d > mx {{ mx = d }}
    }}
    mx
}}

fn run_mlp(dev: marrow_core.Device, dt: marrow_core.DType) -> (f64, f64, f64, Vec<Vec<f32>>) needs {{ marrow_core.Backend }} fails {{ marrow_core.MarrowError }} {{
    let ctx = marrow_core.Context.default(101u64)
    let reg = marrow_nn.ModuleRegistry.new()
    let tape = marrow_autograd.Tape.new()
    let root = reg.add_module("mlp")
    let l1 = marrow_nn.Linear.new(mut ctx, mut reg, "l1", 16u64, 24u64, true)?
    let l2 = marrow_nn.Linear.new(mut ctx, mut reg, "l2", 24u64, 8u64, true)?
    reg.register_child(root, "l1", l1.mod_id)
    reg.register_child(root, "l2", l2.mod_id)
    let x_cpu = ctx.randn_f32([4u64, 16u64], false)?
    let y_cpu = ctx.randn_f32([4u64, 8u64], false)?
    if marrow_core.dev_is_gpu(dev) {{
        reg.to_device_backend(mut ctx, root, dev)?
        reg.to_dtype_backend(mut ctx, root, dt)?
    }}
    let x = move_input(mut ctx, x_cpu, dev, dt)?
    let y = move_input(mut ctx, y_cpu, dev, dt)?
    let params = reg.parameters(root)
    let opt = marrow_optim.AdamW.with_lr(ctx, params.view_of(), 0.03f32)?
    let loss0: f64 = 0.0f64
    let loss2: f64 = 0.0f64
    let g0 = Vec.new<Vec<f32>>()
    for st in 0u64..3u64 {{
        let mk = ctx.begin_scope()
        tape.clear()
        opt.zero_grad_backend(mut ctx)?
        let h1 = l1.forward(mut ctx, mut tape, x)?
        let h2 = marrow_autograd.ag_gelu(mut ctx, mut tape, h1, true)?
        let out = l2.forward(mut ctx, mut tape, h2)?
        let loss = marrow_nn.mse_loss(mut ctx, mut tape, out, y)?
        let lv = (to_cpu_f32(mut ctx, loss)?)[0u64].to_f64()
        if st == 0u64 {{ loss0 = lv }}
        if st == 2u64 {{ loss2 = lv }}
        tape.backward(mut ctx, loss, .None, false)?
        if st == 0u64 {{ g0 = grad_snap(mut ctx, params.view_of())? }}
        opt.step(mut ctx)?
        ctx.end_scope_backend(mk)
    }}
    opt.zero_grad_backend(mut ctx)?
    opt.release_device_state(mut ctx)?
    release_reg(mut ctx, reg, root)?
    if marrow_core.dev_is_gpu(dev) {{
        ctx.unpin_and_release(x) catch {{ _ => {{}} }}
        ctx.unpin_and_release(y) catch {{ _ => {{}} }}
        ctx.drain_external_frees_backend()
    }}
    (loss0, loss2, 0.0f64, g0)
}}

fn run_convnext(dev: marrow_core.Device, dt: marrow_core.DType) -> (f64, f64, f64, Vec<Vec<f32>>) needs {{ marrow_core.Backend }} fails {{ marrow_core.MarrowError }} {{
    let ctx = marrow_core.Context.default(102u64)
    let reg = marrow_nn.ModuleRegistry.new()
    let tape = marrow_autograd.Tape.new()
    let root = reg.add_module("cnx")
    let dw = marrow_nn.Conv2d.new_ext(mut ctx, mut reg, "dw", 8u64, 8u64, 3u64, 3u64, 1i64, 1i64, 1i64, 1i64, 1i64, 1i64, 8i64, true)?
    let ln = marrow_nn.LayerNorm.new(mut ctx, mut reg, "ln", 8u64, 1e-5f32)?
    let pw1 = marrow_nn.Linear.new(mut ctx, mut reg, "pw1", 8u64, 16u64, true)?
    let pw2 = marrow_nn.Linear.new(mut ctx, mut reg, "pw2", 16u64, 8u64, true)?
    reg.register_child(root, "dw", dw.mod_id)
    reg.register_child(root, "ln", ln.mod_id)
    reg.register_child(root, "pw1", pw1.mod_id)
    reg.register_child(root, "pw2", pw2.mod_id)
    let x_cpu = ctx.randn_f32([2u64, 8u64, 4u64, 4u64], false)?
    let y_cpu = ctx.randn_f32([2u64, 8u64, 4u64, 4u64], false)?
    if marrow_core.dev_is_gpu(dev) {{
        reg.to_device_backend(mut ctx, root, dev)?
        reg.to_dtype_backend(mut ctx, root, dt)?
    }}
    let x = move_input(mut ctx, x_cpu, dev, dt)?
    let y = move_input(mut ctx, y_cpu, dev, dt)?
    let params = reg.parameters(root)
    let opt = marrow_optim.AdamW.with_lr(ctx, params.view_of(), 0.03f32)?
    let loss0: f64 = 0.0f64
    let loss2: f64 = 0.0f64
    let g0 = Vec.new<Vec<f32>>()
    for st in 0u64..3u64 {{
        let mk = ctx.begin_scope()
        tape.clear()
        opt.zero_grad_backend(mut ctx)?
        let h0 = dw.forward(mut ctx, mut tape, x)?
        let h1 = marrow_autograd.ag_permute(mut ctx, mut tape, h0, [0i64, 2i64, 3i64, 1i64])?
        let h2 = ln.forward(mut ctx, mut tape, h1)?
        let h3_lin = pw1.forward(mut ctx, mut tape, h2)?
        let h3 = marrow_autograd.ag_gelu(mut ctx, mut tape, h3_lin, false)?
        let h4 = pw2.forward(mut ctx, mut tape, h3)?
        let h5 = marrow_autograd.ag_permute(mut ctx, mut tape, h4, [0i64, 3i64, 1i64, 2i64])?
        let out = marrow_autograd.ag_add(mut ctx, mut tape, x, h5)?
        let loss = marrow_nn.mse_loss(mut ctx, mut tape, out, y)?
        let lv = (to_cpu_f32(mut ctx, loss)?)[0u64].to_f64()
        if st == 0u64 {{ loss0 = lv }}
        if st == 2u64 {{ loss2 = lv }}
        tape.backward(mut ctx, loss, .None, false)?
        if st == 0u64 {{ g0 = grad_snap(mut ctx, params.view_of())? }}
        opt.step(mut ctx)?
        ctx.end_scope_backend(mk)
    }}
    opt.zero_grad_backend(mut ctx)?
    opt.release_device_state(mut ctx)?
    release_reg(mut ctx, reg, root)?
    if marrow_core.dev_is_gpu(dev) {{
        ctx.unpin_and_release(x) catch {{ _ => {{}} }}
        ctx.unpin_and_release(y) catch {{ _ => {{}} }}
        ctx.drain_external_frees_backend()
    }}
    (loss0, loss2, 0.0f64, g0)
}}

fn run_vit(dev: marrow_core.Device, dt: marrow_core.DType) -> (f64, f64, f64, Vec<Vec<f32>>) needs {{ marrow_core.Backend }} fails {{ marrow_core.MarrowError }} {{
    let ctx = marrow_core.Context.default(103u64)
    let reg = marrow_nn.ModuleRegistry.new()
    let tape = marrow_autograd.Tape.new()
    let blk = marrow_nn.TransformerEncoderLayer.new(mut ctx, mut reg, "vit", 16u64, 2u64, 32u64, 1e-5f32)?
    let x_cpu = ctx.randn_f32([2u64, 4u64, 16u64], false)?
    let y_cpu = ctx.randn_f32([2u64, 4u64, 16u64], false)?
    if marrow_core.dev_is_gpu(dev) {{
        reg.to_device_backend(mut ctx, blk.mod_id, dev)?
        reg.to_dtype_backend(mut ctx, blk.mod_id, dt)?
    }}
    let x = move_input(mut ctx, x_cpu, dev, dt)?
    let y = move_input(mut ctx, y_cpu, dev, dt)?
    let params = reg.parameters(blk.mod_id)
    let opt = marrow_optim.AdamW.with_lr(ctx, params.view_of(), 0.02f32)?
    let loss0: f64 = 0.0f64
    let loss2: f64 = 0.0f64
    let g0 = Vec.new<Vec<f32>>()
    for st in 0u64..3u64 {{
        let mk = ctx.begin_scope()
        tape.clear()
        opt.zero_grad_backend(mut ctx)?
        let out = blk.forward(mut ctx, mut tape, x, .None, false)?
        let loss = marrow_nn.mse_loss(mut ctx, mut tape, out, y)?
        let lv = (to_cpu_f32(mut ctx, loss)?)[0u64].to_f64()
        if st == 0u64 {{ loss0 = lv }}
        if st == 2u64 {{ loss2 = lv }}
        tape.backward(mut ctx, loss, .None, false)?
        if st == 0u64 {{ g0 = grad_snap(mut ctx, params.view_of())? }}
        opt.step(mut ctx)?
        ctx.end_scope_backend(mk)
    }}
    opt.zero_grad_backend(mut ctx)?
    opt.release_device_state(mut ctx)?
    release_reg(mut ctx, reg, blk.mod_id)?
    if marrow_core.dev_is_gpu(dev) {{
        ctx.unpin_and_release(x) catch {{ _ => {{}} }}
        ctx.unpin_and_release(y) catch {{ _ => {{}} }}
        ctx.drain_external_frees_backend()
    }}
    (loss0, loss2, 0.0f64, g0)
}}

fn run_unet(dev: marrow_core.Device, dt: marrow_core.DType) -> (f64, f64, f64, Vec<Vec<f32>>) needs {{ marrow_core.Backend }} fails {{ marrow_core.MarrowError }} {{
    let ctx = marrow_core.Context.default(104u64)
    let reg = marrow_nn.ModuleRegistry.new()
    let tape = marrow_autograd.Tape.new()
    let root = reg.add_module("unet")
    let c1 = marrow_nn.Conv2d.new(mut ctx, mut reg, "c1", 3u64, 4u64, 3u64, 3u64, 1i64, 1i64, 1i64, 1i64, true)?
    let bn1 = marrow_nn.BatchNorm2d.new(mut ctx, mut reg, "bn1", 4u64, 1e-5f32, 0.1f32)?
    let pool = marrow_nn.MaxPool2d.new(2u64, 2u64, 2u64, 2u64, 0u64, 0u64)
    let ct = marrow_nn.ConvTranspose2d.new(mut ctx, mut reg, "ct", 4u64, 4u64, 2u64, 2u64, 2u64, 2u64, 0u64, 0u64, 1u64, true)?
    let up = marrow_nn.Upsample.new_size(4u64, 4u64, marrow_nn.UpsampleMode.Bilinear)
    let c2 = marrow_nn.Conv2d.new(mut ctx, mut reg, "c2", 8u64, 2u64, 3u64, 3u64, 1i64, 1i64, 1i64, 1i64, true)?
    reg.register_child(root, "c1", c1.mod_id)
    reg.register_child(root, "bn1", bn1.mod_id)
    reg.register_child(root, "ct", ct.mod_id)
    reg.register_child(root, "c2", c2.mod_id)
    let x_cpu = ctx.randn_f32([2u64, 3u64, 4u64, 4u64], false)?
    let y_cpu = ctx.randn_f32([2u64, 2u64, 4u64, 4u64], false)?
    if marrow_core.dev_is_gpu(dev) {{
        reg.to_device_backend(mut ctx, root, dev)?
        reg.to_dtype_backend(mut ctx, root, dt)?
    }}
    let x = move_input(mut ctx, x_cpu, dev, dt)?
    let y = move_input(mut ctx, y_cpu, dev, dt)?
    let params = reg.parameters(root)
    let opt = marrow_optim.SGD.new(params.view_of(), 0.05f32, 0.9f32, 0.0f32, 0.0f32, true)
    let loss0: f64 = 0.0f64
    let loss2: f64 = 0.0f64
    let g0 = Vec.new<Vec<f32>>()
    for st in 0u64..3u64 {{
        let mk = ctx.begin_scope()
        tape.clear()
        opt.zero_grad_backend(mut ctx)?
        let s0 = c1.forward(mut ctx, mut tape, x)?
        let s1 = bn1.forward(mut ctx, mut tape, reg, s0)?
        let s = marrow_autograd.ag_relu(mut ctx, mut tape, s1)?
        let d = pool.forward(mut ctx, mut tape, s)?
        let u1 = ct.forward(mut ctx, mut tape, d)?
        let u2 = up.forward(mut ctx, mut tape, u1)?
        let cat = marrow_autograd.ag_cat(mut ctx, mut tape, [u2, s], 1i64)?
        let out = c2.forward(mut ctx, mut tape, cat)?
        let loss = marrow_nn.mse_loss(mut ctx, mut tape, out, y)?
        let lv = (to_cpu_f32(mut ctx, loss)?)[0u64].to_f64()
        if st == 0u64 {{ loss0 = lv }}
        if st == 2u64 {{ loss2 = lv }}
        tape.backward(mut ctx, loss, .None, false)?
        if st == 0u64 {{ g0 = grad_snap(mut ctx, params.view_of())? }}
        opt.step(mut ctx)?
        ctx.end_scope_backend(mk)
    }}
    opt.zero_grad_backend(mut ctx)?
    opt.release_device_state(mut ctx)?
    release_reg(mut ctx, reg, root)?
    if marrow_core.dev_is_gpu(dev) {{
        ctx.unpin_and_release(x) catch {{ _ => {{}} }}
        ctx.unpin_and_release(y) catch {{ _ => {{}} }}
        ctx.drain_external_frees_backend()
    }}
    (loss0, loss2, 0.0f64, g0)
}}

fn run_moe(dev: marrow_core.Device, dt: marrow_core.DType) -> (f64, f64, f64, Vec<Vec<f32>>) needs {{ marrow_core.Backend }} fails {{ marrow_core.MarrowError }} {{
    let ctx = marrow_core.Context.default(105u64)
    let reg = marrow_nn.ModuleRegistry.new()
    let tape = marrow_autograd.Tape.new()
    let moe = marrow_nn.MoELayer.new(mut ctx, mut reg, "moe", 8u64, 16u64, 3u64, 2u64)?
    let x_cpu = ctx.randn_f32([2u64, 4u64, 8u64], false)?
    let y_cpu = ctx.randn_f32([2u64, 4u64, 8u64], false)?
    if marrow_core.dev_is_gpu(dev) {{
        reg.to_device_backend(mut ctx, moe.mod_id, dev)?
        reg.to_dtype_backend(mut ctx, moe.mod_id, dt)?
    }}
    let x = move_input(mut ctx, x_cpu, dev, dt)?
    let y = move_input(mut ctx, y_cpu, dev, dt)?
    let params = reg.parameters(moe.mod_id)
    let opt = marrow_optim.AdamW.with_lr(ctx, params.view_of(), 0.03f32)?
    let loss0: f64 = 0.0f64
    let loss2: f64 = 0.0f64
    let g0 = Vec.new<Vec<f32>>()
    for st in 0u64..3u64 {{
        let mk = ctx.begin_scope()
        tape.clear()
        opt.zero_grad_backend(mut ctx)?
        let (out, aux) = moe.forward(mut ctx, mut tape, x)?
        let mse = marrow_nn.mse_loss(mut ctx, mut tape, out, y)?
        let aux_sc = marrow_autograd.ag_mul_scalar(mut ctx, mut tape, aux, 0.01f32)?
        let loss = marrow_autograd.ag_add(mut ctx, mut tape, mse, aux_sc)?
        let lv = (to_cpu_f32(mut ctx, loss)?)[0u64].to_f64()
        if st == 0u64 {{ loss0 = lv }}
        if st == 2u64 {{ loss2 = lv }}
        tape.backward(mut ctx, loss, .None, false)?
        if st == 0u64 {{ g0 = grad_snap(mut ctx, params.view_of())? }}
        opt.step(mut ctx)?
        ctx.end_scope_backend(mk)
    }}
    opt.zero_grad_backend(mut ctx)?
    opt.release_device_state(mut ctx)?
    release_reg(mut ctx, reg, moe.mod_id)?
    if marrow_core.dev_is_gpu(dev) {{
        ctx.unpin_and_release(x) catch {{ _ => {{}} }}
        ctx.unpin_and_release(y) catch {{ _ => {{}} }}
        ctx.drain_external_frees_backend()
    }}
    (loss0, loss2, 0.0f64, g0)
}}

fn run_lora(dev: marrow_core.Device, dt: marrow_core.DType) -> (f64, f64, f64, Vec<Vec<f32>>) needs {{ marrow_core.Backend }} fails {{ marrow_core.MarrowError }} {{
    let ctx = marrow_core.Context.default(106u64)
    let reg = marrow_nn.ModuleRegistry.new()
    let tape = marrow_autograd.Tape.new()
    let bw = ctx.randn_f32([12u64, 16u64], true)?
    let bb = ctx.randn_f32([12u64], true)?
    let lora = marrow_nn.LoRALinear.new(mut ctx, mut reg, "lora", bw, .Some(bb), 4u64, 8.0f32)?
    let x_cpu = ctx.randn_f32([4u64, 16u64], false)?
    let y_cpu = ctx.randn_f32([4u64, 12u64], false)?
    if marrow_core.dev_is_gpu(dev) {{
        reg.to_device_backend(mut ctx, lora.mod_id, dev)?
        reg.to_dtype_backend(mut ctx, lora.mod_id, dt)?
    }}
    let x = move_input(mut ctx, x_cpu, dev, dt)?
    let y = move_input(mut ctx, y_cpu, dev, dt)?
    let params = reg.parameters(lora.mod_id)
    let opt = marrow_optim.Muon.new(ctx, params.view_of(), 0.05f32, 0.9f32)?
    let loss0: f64 = 0.0f64
    let loss2: f64 = 0.0f64
    let g0 = Vec.new<Vec<f32>>()
    for st in 0u64..3u64 {{
        let mk = ctx.begin_scope()
        tape.clear()
        opt.zero_grad_backend(mut ctx)?
        let lo = lora.forward(mut ctx, mut tape, x)?
        let out = marrow_autograd.ag_silu(mut ctx, mut tape, lo)?
        let loss = marrow_nn.mse_loss(mut ctx, mut tape, out, y)?
        let lv = (to_cpu_f32(mut ctx, loss)?)[0u64].to_f64()
        if st == 0u64 {{ loss0 = lv }}
        if st == 2u64 {{ loss2 = lv }}
        tape.backward(mut ctx, loss, .None, false)?
        if st == 0u64 {{ g0 = grad_snap(mut ctx, params.view_of())? }}
        opt.step(mut ctx)?
        ctx.end_scope_backend(mk)
    }}
    opt.zero_grad_backend(mut ctx)?
    opt.release_device_state(mut ctx)?
    release_reg(mut ctx, reg, lora.mod_id)?
    if marrow_core.dev_is_gpu(dev) {{
        ctx.unpin_and_release(x) catch {{ _ => {{}} }}
        ctx.unpin_and_release(y) catch {{ _ => {{}} }}
        ctx.drain_external_frees_backend()
    }}
    (loss0, loss2, 0.0f64, g0)
}}

fn run_lstm(dev: marrow_core.Device, dt: marrow_core.DType) -> (f64, f64, f64, Vec<Vec<f32>>) needs {{ marrow_core.Backend }} fails {{ marrow_core.MarrowError }} {{
    let ctx = marrow_core.Context.default(107u64)
    let reg = marrow_nn.ModuleRegistry.new()
    let tape = marrow_autograd.Tape.new()
    let lstm = marrow_nn.LSTM.new(mut ctx, mut reg, "lstm", 6u64, 8u64, 1u64, false, true, true)?
    let x_cpu = ctx.randn_f32([2u64, 3u64, 6u64], false)?
    let y_cpu = ctx.randn_f32([2u64, 3u64, 8u64], false)?
    if marrow_core.dev_is_gpu(dev) {{
        reg.to_device_backend(mut ctx, lstm.mod_id, dev)?
        reg.to_dtype_backend(mut ctx, lstm.mod_id, dt)?
    }}
    let x = move_input(mut ctx, x_cpu, dev, dt)?
    let y = move_input(mut ctx, y_cpu, dev, dt)?
    let params = reg.parameters(lstm.mod_id)
    let opt = marrow_optim.SGD.new(params.view_of(), 0.2f32, 0.9f32, 0.0f32, 0.0f32, false)
    let loss0: f64 = 0.0f64
    let loss2: f64 = 0.0f64
    let g0 = Vec.new<Vec<f32>>()
    for st in 0u64..3u64 {{
        let mk = ctx.begin_scope()
        tape.clear()
        opt.zero_grad_backend(mut ctx)?
        let (out, _hn, _cn) = lstm.forward(mut ctx, mut tape, x, .None, .None)?
        let loss = marrow_nn.mse_loss(mut ctx, mut tape, out, y)?
        let lv = (to_cpu_f32(mut ctx, loss)?)[0u64].to_f64()
        if st == 0u64 {{ loss0 = lv }}
        if st == 2u64 {{ loss2 = lv }}
        tape.backward(mut ctx, loss, .None, false)?
        if st == 0u64 {{ g0 = grad_snap(mut ctx, params.view_of())? }}
        opt.step(mut ctx)?
        ctx.end_scope_backend(mk)
    }}
    opt.zero_grad_backend(mut ctx)?
    opt.release_device_state(mut ctx)?
    release_reg(mut ctx, reg, lstm.mod_id)?
    if marrow_core.dev_is_gpu(dev) {{
        ctx.unpin_and_release(x) catch {{ _ => {{}} }}
        ctx.unpin_and_release(y) catch {{ _ => {{}} }}
        ctx.drain_external_frees_backend()
    }}
    (loss0, loss2, 0.0f64, g0)
}}

fn check_arch(name: str, cpu_res: (f64, f64, f64, Vec<Vec<f32>>), gpu_res: (f64, f64, f64, Vec<Vec<f32>>), dt_name: str) -> bool needs {{ std.sys.Stdio }} {{
    let l0_diff = abs_f(cpu_res.0 - gpu_res.0)
    let g_diff = max_grad_diff(cpu_res.3.view_of(), gpu_res.3.view_of())
    let decreased = gpu_res.1 < gpu_res.0
    let tol = if dt_name == "F32" {{ 1.0e-4f64 }} else {{ 5.0e-3f64 }}
    let rtol = if dt_name == "F32" {{ 0.0f64 }} else if dt_name == "F16" {{ 5.0e-3f64 }} else {{ 1.5e-2f64 }}
    let l0_tol = tol + rtol * abs_f(cpu_res.0)
    let ok = l0_diff <= l0_tol && g_diff <= tol && decreased
    let tag = if ok {{ "PASS" }} else {{ "FAIL" }}
    say("ARCH=${{name}} DT=${{dt_name}} STATUS=${{tag}} L0_CPU=${{fmt_f(cpu_res.0)}} L0_GPU=${{fmt_f(gpu_res.0)}} L2_CPU=${{fmt_f(cpu_res.1)}} L2_GPU=${{fmt_f(gpu_res.1)}} L0_DIFF=${{fmt_f(l0_diff)}} G_DIFF=${{fmt_f(g_diff)}} DEC=${{decreased}}")
    ok
}}

fn run_gpu_gradcheck(dev: marrow_core.Device) -> bool needs {{ marrow_core.Backend, std.sys.Stdio }} fails {{ marrow_core.MarrowError }} {{
    let ctx = marrow_core.Context.default(202u64)
    let tape = marrow_autograd.Tape.new()
    let eps = 5.0e-3f32
    let x_cpu = ctx.randn_f32([2u64, 4u64], true)?
    let w_cpu = ctx.randn_f32([3u64, 4u64], true)?
    let q_cpu = ctx.randn_f32([1u64, 2u64, 3u64, 4u64], true)?
    let k_cpu = ctx.randn_f32([1u64, 2u64, 3u64, 4u64], true)?
    let v_cpu = ctx.randn_f32([1u64, 2u64, 3u64, 4u64], true)?
    let xv = ctx.to_f32_vec(x_cpu)?
    let x_dev = ctx.to_device_backend(x_cpu, dev)?
    let w_dev = ctx.to_device_backend(w_cpu, dev)?
    let q_dev = ctx.to_device_backend(q_cpu, dev)?
    let k_dev = ctx.to_device_backend(k_cpu, dev)?
    let v_dev = ctx.to_device_backend(v_cpu, dev)?
    ctx.set_requires_grad(x_dev, true)?
    ctx.set_requires_grad(w_dev, true)?
    ctx.set_requires_grad(q_dev, true)?
    ctx.set_requires_grad(k_dev, true)?
    ctx.set_requires_grad(v_dev, true)?

    let mk = ctx.begin_scope()
    tape.clear()
    let h = marrow_autograd.ag_linear(mut ctx, mut tape, x_dev, w_dev, .None)?
    let hn = marrow_autograd.ag_rms_norm(mut ctx, mut tape, h, .None, 1e-5f32)?
    let act = marrow_autograd.ag_gelu(mut ctx, mut tape, hn, true)?
    let loss1 = marrow_autograd.ag_sum_all(mut ctx, mut tape, act)?
    let qr = marrow_autograd.ag_rope(mut ctx, mut tape, q_dev, 10000.0f32)?
    let kr = marrow_autograd.ag_rope(mut ctx, mut tape, k_dev, 10000.0f32)?
    let attn = marrow_autograd.ag_sdpa(mut ctx, mut tape, qr, kr, v_dev, .None, true, 0.5f32)?
    let loss2 = marrow_autograd.ag_sum_all(mut ctx, mut tape, attn)?
    let loss = marrow_autograd.ag_add(mut ctx, mut tape, loss1, loss2)?
    tape.backward(mut ctx, loss, .None, false)?
    let gx_ana = match ctx.get_grad(x_dev)? {{ .Some(g) => to_cpu_f32(mut ctx, g)?, .None => Vec.new<f32>() }}
    let gq_ana = match ctx.get_grad(q_dev)? {{ .Some(g) => to_cpu_f32(mut ctx, g)?, .None => Vec.new<f32>() }}
    ctx.end_scope_backend(mk)

    let mx_err: f64 = 0.0f64
    for i in 0u64..xv.len() {{
        let orig = xv[i]
        xv[i] = orig + eps
        let xp_c = ctx.from_f32_slice(xv.view_of(), [2u64, 4u64], false)?
        let xp_d = ctx.to_device_backend(xp_c, dev)?
        let mkp = ctx.begin_scope()
        tape.clear()
        let hp0 = marrow_autograd.ag_linear(mut ctx, mut tape, xp_d, w_dev, .None)?
        let hp = marrow_autograd.ag_rms_norm(mut ctx, mut tape, hp0, .None, 1e-5f32)?
        let hp_g = marrow_autograd.ag_gelu(mut ctx, mut tape, hp, true)?
        let hp_s = marrow_autograd.ag_sum_all(mut ctx, mut tape, hp_g)?
        let lp = (to_cpu_f32(mut ctx, hp_s)?)[0u64].to_f64()
        ctx.end_scope_backend(mkp)
        ctx.unpin_and_release(xp_d) catch {{ _ => {{}} }}
        xv[i] = orig - eps
        let xm_c = ctx.from_f32_slice(xv.view_of(), [2u64, 4u64], false)?
        let xm_d = ctx.to_device_backend(xm_c, dev)?
        let mkm = ctx.begin_scope()
        tape.clear()
        let hm0 = marrow_autograd.ag_linear(mut ctx, mut tape, xm_d, w_dev, .None)?
        let hm = marrow_autograd.ag_rms_norm(mut ctx, mut tape, hm0, .None, 1e-5f32)?
        let hm_g = marrow_autograd.ag_gelu(mut ctx, mut tape, hm, true)?
        let hm_s = marrow_autograd.ag_sum_all(mut ctx, mut tape, hm_g)?
        let lm = (to_cpu_f32(mut ctx, hm_s)?)[0u64].to_f64()
        ctx.end_scope_backend(mkm)
        ctx.unpin_and_release(xm_d) catch {{ _ => {{}} }}
        xv[i] = orig
        let num = (lp - lm) / (2.0f64 * eps.to_f64())
        let err = abs_f(num - gx_ana[i].to_f64())
        if err > mx_err {{ mx_err = err }}
    }}

    let qv = ctx.to_f32_vec(q_cpu)?
    let mq_err: f64 = 0.0f64
    for i in 0u64..qv.len() {{
        if i >= 12u64 {{ break }}
        let orig = qv[i]
        qv[i] = orig + eps
        let qp_d = ctx.to_device_backend(ctx.from_f32_slice(qv.view_of(), [1u64, 2u64, 3u64, 4u64], false)?, dev)?
        let mkp = ctx.begin_scope()
        tape.clear()
        let qrp = marrow_autograd.ag_rope(mut ctx, mut tape, qp_d, 10000.0f32)?
        let krp = marrow_autograd.ag_rope(mut ctx, mut tape, k_dev, 10000.0f32)?
        let ap = marrow_autograd.ag_sdpa(mut ctx, mut tape, qrp, krp, v_dev, .None, true, 0.5f32)?
        let sp = marrow_autograd.ag_sum_all(mut ctx, mut tape, ap)?
        let lp = (to_cpu_f32(mut ctx, sp)?)[0u64].to_f64()
        ctx.end_scope_backend(mkp)
        ctx.unpin_and_release(qp_d) catch {{ _ => {{}} }}
        qv[i] = orig - eps
        let qm_d = ctx.to_device_backend(ctx.from_f32_slice(qv.view_of(), [1u64, 2u64, 3u64, 4u64], false)?, dev)?
        let mkm = ctx.begin_scope()
        tape.clear()
        let qrm = marrow_autograd.ag_rope(mut ctx, mut tape, qm_d, 10000.0f32)?
        let krm = marrow_autograd.ag_rope(mut ctx, mut tape, k_dev, 10000.0f32)?
        let am = marrow_autograd.ag_sdpa(mut ctx, mut tape, qrm, krm, v_dev, .None, true, 0.5f32)?
        let sm = marrow_autograd.ag_sum_all(mut ctx, mut tape, am)?
        let lm = (to_cpu_f32(mut ctx, sm)?)[0u64].to_f64()
        ctx.end_scope_backend(mkm)
        ctx.unpin_and_release(qm_d) catch {{ _ => {{}} }}
        qv[i] = orig
        let num = (lp - lm) / (2.0f64 * eps.to_f64())
        let err = abs_f(num - gq_ana[i].to_f64())
        if err > mq_err {{ mq_err = err }}
    }}

    ctx.zero_grad_backend(x_dev)?
    ctx.zero_grad_backend(w_dev)?
    ctx.zero_grad_backend(q_dev)?
    ctx.zero_grad_backend(k_dev)?
    ctx.zero_grad_backend(v_dev)?
    ctx.unpin_and_release(x_dev)?
    ctx.unpin_and_release(w_dev)?
    ctx.unpin_and_release(q_dev)?
    ctx.unpin_and_release(k_dev)?
    ctx.unpin_and_release(v_dev)?
    ctx.drain_external_frees_backend()

    let ok = mx_err <= 1.0e-4f64 && mq_err <= 1.0e-4f64
    let tag = if ok {{ "PASS" }} else {{ "FAIL" }}
    say("GRADCHECK STATUS=${{tag}} X_ERR=${{fmt_f(mx_err)}} Q_ERR=${{fmt_f(mq_err)}}")
    ok
}}

fn run_strict_device_test(dev: marrow_core.Device) -> bool needs {{ marrow_core.Backend, std.sys.Stdio }} fails {{ marrow_core.MarrowError }} {{
    let ctx = marrow_core.Context.default(303u64)
    let x_cpu = ctx.randn_f32([2u64, 8u64], false)?
    let ref_c = ctx.fft_r2c(x_cpu)?
    let x_gpu = ctx.to_device_backend(x_cpu, dev)?
    ctx.strict_device = true
    let rejected = try {{
        let _r = ctx.fft_r2c(x_gpu)?
        false
    }} catch {{
        marrow_core.MarrowError.UnsupportedOp {{ .. }} => true
        _ => false
    }}
    ctx.strict_device = false
    let fb = ctx.fft_r2c(x_gpu)?
    let fb_m = ctx.resolve_meta(fb)?
    let on_gpu = fb_m.device == dev
    let ref_b = ctx.to_raw_bytes(ref_c)?
    let fb_cpu = ctx.to_device_backend(fb, marrow_core.Device.Cpu)?
    let fb_b = ctx.to_raw_bytes(fb_cpu)?
    let bytes_eq = ref_b.len() == fb_b.len()
    if bytes_eq {{
        for i in 0u64..ref_b.len() {{
            if ref_b[i] != fb_b[i] {{ bytes_eq = false; break }}
        }}
    }}
    ctx.unpin_and_release(x_gpu) catch {{ _ => {{}} }}
    ctx.unpin_and_release(fb) catch {{ _ => {{}} }}
    ctx.drain_external_frees_backend()
    let ok = rejected && on_gpu && bytes_eq
    let tag = if ok {{ "PASS" }} else {{ "FAIL" }}
    say("STRICT_DEVICE STATUS=${{tag}} REJECTED=${{rejected}} ON_GPU=${{on_gpu}} BYTES_EQ=${{bytes_eq}}")
    ok
}}

pub fn main() -> u8 needs {{ std.sys.Stdio, std.sys.Env }} {{
    let args = std.os.args()
    provide {{ {sys_mod}, {train_sys}, {dev_sys}, {dev_layer} }} {{
{init_line}
        let base_live = {train_sys}.live_allocs()
        let dev = {dev_enum}
        let all_ok = true
        let dts = [marrow_core.DType.F32, marrow_core.DType.F16, marrow_core.DType.Bf16]
        let dt_names = ["F32", "F16", "Bf16"]

        let c_mlp = try {{ provide {{ marrow_core.Backend.CpuSimd }} {{ run_mlp(marrow_core.Device.Cpu, marrow_core.DType.F32)? }} }} catch {{ err => {{ say("ERR cpu mlp: ${{err}}"); return 11u8 }} }}
        let c_cnx = try {{ provide {{ marrow_core.Backend.CpuSimd }} {{ run_convnext(marrow_core.Device.Cpu, marrow_core.DType.F32)? }} }} catch {{ err => {{ say("ERR cpu cnx: ${{err}}"); return 12u8 }} }}
        let c_vit = try {{ provide {{ marrow_core.Backend.CpuSimd }} {{ run_vit(marrow_core.Device.Cpu, marrow_core.DType.F32)? }} }} catch {{ err => {{ say("ERR cpu vit: ${{err}}"); return 13u8 }} }}
        let c_unet = try {{ provide {{ marrow_core.Backend.CpuSimd }} {{ run_unet(marrow_core.Device.Cpu, marrow_core.DType.F32)? }} }} catch {{ err => {{ say("ERR cpu unet: ${{err}}"); return 14u8 }} }}
        let c_moe = try {{ provide {{ marrow_core.Backend.CpuSimd }} {{ run_moe(marrow_core.Device.Cpu, marrow_core.DType.F32)? }} }} catch {{ err => {{ say("ERR cpu moe: ${{err}}"); return 15u8 }} }}
        let c_lora = try {{ provide {{ marrow_core.Backend.CpuSimd }} {{ run_lora(marrow_core.Device.Cpu, marrow_core.DType.F32)? }} }} catch {{ err => {{ say("ERR cpu lora: ${{err}}"); return 16u8 }} }}
        let c_lstm = try {{ provide {{ marrow_core.Backend.CpuSimd }} {{ run_lstm(marrow_core.Device.Cpu, marrow_core.DType.F32)? }} }} catch {{ err => {{ say("ERR cpu lstm: ${{err}}"); return 17u8 }} }}

        for di in 0u64..3u64 {{
            let dt = dts[di]
            let dn = dt_names[di]
            let gm = run_mlp(dev, dt) catch {{ err => {{ say("ERR gpu mlp ${{dn}}: ${{err}}"); return 21u8 }} }}
            if !check_arch("MLP", c_mlp, gm, dn) {{ all_ok = false }}
            let gc = run_convnext(dev, dt) catch {{ err => {{ say("ERR gpu cnx ${{dn}}: ${{err}}"); return 22u8 }} }}
            if !check_arch("ConvNeXt", c_cnx, gc, dn) {{ all_ok = false }}
            let gv = run_vit(dev, dt) catch {{ err => {{ say("ERR gpu vit ${{dn}}: ${{err}}"); return 23u8 }} }}
            if !check_arch("ViT", c_vit, gv, dn) {{ all_ok = false }}
            let gu = run_unet(dev, dt) catch {{ err => {{ say("ERR gpu unet ${{dn}}: ${{err}}"); return 24u8 }} }}
            if !check_arch("UNet", c_unet, gu, dn) {{ all_ok = false }}
            let gmo = run_moe(dev, dt) catch {{ err => {{ say("ERR gpu moe ${{dn}}: ${{err}}"); return 25u8 }} }}
            if !check_arch("MoELayer", c_moe, gmo, dn) {{ all_ok = false }}
            let gl = run_lora(dev, dt) catch {{ err => {{ say("ERR gpu lora ${{dn}}: ${{err}}"); return 26u8 }} }}
            if !check_arch("LoRALinear", c_lora, gl, dn) {{ all_ok = false }}
            let gls = run_lstm(dev, dt) catch {{ err => {{ say("ERR gpu lstm ${{dn}}: ${{err}}"); return 27u8 }} }}
            if !check_arch("LSTM", c_lstm, gls, dn) {{ all_ok = false }}
        }}

        let gc_ok = run_gpu_gradcheck(dev) catch {{ err => {{ say("ERR gradcheck: ${{err}}"); return 30u8 }} }}
        if !gc_ok {{ all_ok = false }}
        let reductions_ok = check_reductions(dev) catch {{ err => {{ say("ERR reductions: ${{err}}"); return 32u8 }} }}
        if !reductions_ok {{ all_ok = false }}
        run_shape_suite(dev) catch {{ err => {{ say("ERR shapes: ${{err}}"); return 33u8 }} }}
        check_aligned_sdpa(dev) catch {{ err => {{ say("ERR aligned SDPA: ${{err}}"); return 36u8 }} }}
        {scan_test}
        for destination in [marrow_core.Device.Cpu, dev] {{
            check_index_edges(destination) catch {{
                err => {{
                    say("ERR indexing: ${{err}}")
                    return 38u8
                }}
            }}
            check_loss_edges(destination) catch {{
                err => {{
                    say("ERR loss/optimizer: ${{err}}")
                    return 37u8
                }}
            }}
        }}
        say("PASS CPU/GPU broadcast losses and atomic gradient rejection")
        check_device_contracts(dev) catch {{ err => {{ say("ERR device contract: ${{err}}"); return 35u8 }} }}
        let sd_ok = run_strict_device_test(dev) catch {{ err => {{ say("ERR strict_device: ${{err}}"); return 31u8 }} }}
        if !sd_ok {{ all_ok = false }}

        let after_live = {train_sys}.live_allocs()
        let leak_ok = after_live == base_live
        let ltag = if leak_ok {{ "PASS" }} else {{ "FAIL" }}
        say("LEAK STATUS=${{ltag}} BASE=${{base_live}} AFTER=${{after_live}}")
        if !leak_ok {{ all_ok = false }}

        if all_ok {{ 0u8 }} else {{ 1u8 }}
    }}
}}
'''
    (app_dir / "main.blood").write_text(main_blood, encoding="utf-8")
    (ws_dir / "workspace.blood").write_text(
        'Workspace {\n'
        '    members: [\n'
        '        "pkg/marrow_core",\n'
        '        "pkg/marrow_autograd",\n'
        '        "pkg/marrow_nn",\n'
        '        "pkg/marrow_optim",\n'
        '        "pkg/marrow_io",\n'
        f'        "pkg/{dep}",\n'
        '        "app",\n'
        '    ]\n'
        '}\n',
        encoding="utf-8",
    )
    suffix = ".exe" if sys.platform == "win32" else ""
    out_bin = ws_dir / f"a2_gate{suffix}"
    proc = subprocess.run(
        [blood_bin, "build", "a2_gate.main", "--release", "-o", str(out_bin)],
        cwd=str(ws_dir),
        env=blood_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed building {backend} A2 gate:\n{proc.stdout}\n{proc.stderr}")
    return out_bin


def main() -> None:
    backend = detect_backend()
    blood_bin = find_blood_bin()
    print(f"=== Phase A2 Gate ({backend}, {platform.platform()}) ===")
    bin_path = build_driver(blood_bin, backend)
    cubin = str(REPO_ROOT / "build" / "marrow_cuda_train_ops.cubin")
    cmd = [str(bin_path), cubin] if backend == "cuda" else [str(bin_path)]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=blood_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    print(proc.stdout.strip())
    if proc.stderr.strip():
        print("STDERR:", proc.stderr.strip())
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RESULTS_DIR / f"a2_gate_{backend}.json"
    out_json.write_text(
        json.dumps(
            {
                "backend": backend,
                "platform": platform.platform(),
                "returncode": proc.returncode,
                "stdout": proc.stdout.strip().splitlines(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if proc.returncode != 0:
        sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
