"""Flagship Demo WOW 1 runner: standalone zero-Python native binary + GPU training with live telemetry and leak=0."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]

GPU_WOW1_BLOOD = r"""
namespace wow1_gpu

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

        let m = marrow_nn.ModelCtx.new(42u64, "agent_rescnn_gpu")
        let outer_mark = m.ctx.begin_scope()
        let g = marrow_nn.GraphBuilder.new()
        let x_node = g.input()
        let stem = g.conv2d(mut m, "stem", x_node, 3u64, 16u64, 3u64, 1i64, 1i64, true) catch { _ => return 11u8 }
        let h = g.group_norm(mut m, "gn1", stem, 4u64, 16u64) catch { _ => return 11u8 }
        let h = g.silu(h)
        let r1 = g.conv2d(mut m, "res1", h, 16u64, 16u64, 3u64, 1i64, 1i64, true) catch { _ => return 11u8 }
        let r1 = g.silu(r1)
        let r2 = g.conv2d(mut m, "res2", r1, 16u64, 16u64, 3u64, 1i64, 1i64, true) catch { _ => return 11u8 }
        let h = g.add(stem, r2)
        let h = g.adaptive_avg_pool2d(h, 1u64, 1u64)
        let h = g.flatten(h, 1i64, -1i64)
        let _logits_node = g.linear(mut m, "head", h, 16u64, 4u64, true) catch { _ => return 11u8 }

        m.to_device(dev) catch { _ => return 12u8 }
        let params = m.trainable_params() catch { _ => return 12u8 }
        let param_count: u64 = 0u64
        for i in 0u64..params.len() {
            let pm = m.ctx.resolve_meta(params[i]) catch { _ => return 12u8 }
            param_count += marrow_core.compute_numel(pm.shape, pm.rank)
        }
        let lr: f32 = 0.02f32
        let opt = marrow_optim.AdamW.with_lr(m.ctx, params, lr) catch { _ => return 13u8 }

        let x_cpu = m.ctx.randn_f32([4u64, 3u64, 8u64, 8u64], false) catch { _ => return 14u8 }
        let x_dev = m.ctx.to_device_backend(x_cpu, dev) catch { _ => return 14u8 }
        let t_cpu = m.ctx.from_i64_slice([0i64, 1i64, 2i64, 3i64], [4u64], false) catch { _ => return 14u8 }
        let t_dev = m.ctx.to_device_backend(t_cpu, dev) catch { _ => return 14u8 }

        let steps: u64 = 12u64
        let first_loss: f32 = 0.0f32
        let last_loss: f32 = 0.0f32
        let t0 = std.perf.now_ns()
        for step in 0u64..steps {
            let mark = m.begin_step()
            let logits = g.forward(mut m, x_dev) catch { _ => return 15u8 }
            let loss = marrow_nn.cross_entropy_loss(mut m.ctx, mut m.tape, logits, t_dev, -100i64, 0.0f32) catch { _ => return 16u8 }
            last_loss = opt.backward_step(mut m.ctx, mut m.tape, loss) catch { _ => return 17u8 }
            if step == 0u64 { first_loss = last_loss }
            std.sys.Stdio.write_out("{\"telemetry\":true,\"step\":${step},\"loss\":${fmt_f(last_loss.to_f64(), 5u8)},\"lr\":${fmt_f(lr.to_f64(), 4u8)}}\n") catch { _ => {} }
            m.end_step(mark)
        }
        let _sync = marrow_core.Backend.dev_sync(dev)
        let train_ms = (std.perf.now_ns() - t0).to_f64() / 1.0e6f64

        // Release optimizer state, gradients, and registered params before leak check
        opt.release_device_state(mut m.ctx) catch { _ => {} }
        for i in 0u64..params.len() {
            m.ctx.zero_grad_backend(params[i]) catch { _ => {} }
            m.ctx.unpin_and_release(params[i]) catch { _ => {} }
        }
        m.ctx.end_scope_backend(outer_mark)
        m.ctx.drain_external_frees_backend()
        let leak = __LIVE_ALLOCS__ - base_live
        if !(last_loss < first_loss && leak == 0u64) {
            std.sys.Stdio.write_out("ERR l0=${fmt_f(first_loss.to_f64(), 5u8)} l_end=${fmt_f(last_loss.to_f64(), 5u8)} leak=${leak}\n") catch { _ => {} }
            return 19u8
        }
        std.sys.Stdio.write_out("{\"status\":\"ok\",\"mode\":\"gpu\",\"device\":\"__DEV_NAME__\",\"steps\":${steps},\"param_count\":${param_count},\"first_loss\":${fmt_f(first_loss.to_f64(), 5u8)},\"last_loss\":${fmt_f(last_loss.to_f64(), 5u8)},\"train_ms\":${fmt_f(train_ms, 3u8)},\"leak\":${leak}}\n") catch { _ => {} }
        0u8
    }
    }
}
"""


def blood_env() -> dict[str, str]:
    env = os.environ.copy()
    if sys.platform == "win32":
        blood_dir = r"D:\tools\blood-0.0.30\bin"
        llvm_dir = r"D:\tools\llvm-21.1.8\bin"
        env["PATH"] = f"{blood_dir};{llvm_dir};{env.get('PATH', '')}"
        env["BLOOD_CC"] = rf"{llvm_dir}\clang.exe"
    return env


def run_standalone_native(is_macos: bool) -> dict[str, object]:
    workspace = ROOT / "build" / "wow1_cpu_ws"
    if workspace.exists():
        shutil.rmtree(workspace, ignore_errors=True)
    try:
        (workspace / "pkg").mkdir(parents=True, exist_ok=True)
        member_pkgs = ["marrow_core", "marrow_autograd", "marrow_nn", "marrow_optim", "marrow_io"]
        for pkg_name in member_pkgs:
            shutil.copytree(ROOT / "pkg" / pkg_name, workspace / "pkg" / pkg_name)
        ex_dst = workspace / "examples" / "demo_wow1_agent_custom_net"
        shutil.copytree(ROOT / "examples" / "demo_wow1_agent_custom_net", ex_dst)
        if (ROOT / "package.lock").exists():
            shutil.copy2(ROOT / "package.lock", workspace / "package.lock")
        member_lines = "\n".join(
            [f'        "pkg/{pkg_name}",' for pkg_name in member_pkgs]
            + ['        "examples/demo_wow1_agent_custom_net",']
        )
        (workspace / "workspace.blood").write_text(f"Workspace {{\n    members: [\n{member_lines}\n    ]\n}}\n", encoding="utf-8")

        env = blood_env()
        blood_bin = shutil.which("blood", path=env.get("PATH")) or "blood"
        t_build0 = time.perf_counter()
        build_proc = subprocess.run(
            [blood_bin, "build", "--release", "marrow_demo_wow1.main"],
            cwd=str(workspace), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240,
        )
        build_ms = (time.perf_counter() - t_build0) * 1000.0
        if build_proc.returncode != 0:
            raise RuntimeError(f"wow1 standalone build failed:\n{build_proc.stdout}\n{build_proc.stderr}")

        exe_name = "marrow_demo_wow1" if is_macos else "marrow_demo_wow1.exe"
        candidates = list(workspace.rglob(exe_name))
        if not candidates:
            # Blood may name executable after entry or package under build/
            candidates = [path for path in (workspace / "build").rglob("*") if path.is_file() and (is_macos or path.suffix == ".exe")]
        if not candidates:
            raise RuntimeError(f"could not locate built binary under {workspace / 'build'}")
        exe_path = max(candidates, key=lambda path: path.stat().st_mtime)
        bin_bytes = exe_path.stat().st_size

        t_run0 = time.perf_counter()
        run_proc = subprocess.run(
            [str(exe_path)],
            cwd=str(workspace), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
        )
        wall_ms = (time.perf_counter() - t_run0) * 1000.0
        if run_proc.returncode != 0:
            raise RuntimeError(f"wow1 standalone run failed ({run_proc.returncode}):\n{run_proc.stdout}\n{run_proc.stderr}")
        payload = json.loads(run_proc.stdout.strip().splitlines()[-1])
        payload["binary_bytes"] = bin_bytes
        payload["binary_mb"] = round(bin_bytes / (1024 * 1024), 3)
        payload["build_ms"] = round(build_ms, 1)
        payload["native_wall_ms"] = round(wall_ms, 2)
        payload["zero_python"] = True
        return payload
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


def run_gpu_wow1(is_macos: bool) -> dict[str, object]:
    workspace = ROOT / "build" / "wow1_gpu_ws"
    if workspace.exists():
        shutil.rmtree(workspace, ignore_errors=True)
    try:
        (workspace / "pkg").mkdir(parents=True, exist_ok=True)
        member_pkgs = ["marrow_core", "marrow_autograd", "marrow_nn", "marrow_optim", "marrow_io"]
        for pkg_name in member_pkgs:
            shutil.copytree(ROOT / "pkg" / pkg_name, workspace / "pkg" / pkg_name)
        gpu_pkg = "marrow_metal" if is_macos else "marrow_cuda"
        shutil.copytree(
            ROOT / "pkg" / gpu_pkg,
            workspace / "pkg" / gpu_pkg,
            ignore=shutil.ignore_patterns("kernels", "workspace.blood"),
        )
        member_pkgs.append(gpu_pkg)
        if (ROOT / "package.lock").exists():
            shutil.copy2(ROOT / "package.lock", workspace / "package.lock")

        if is_macos:
            source = (
                GPU_WOW1_BLOOD
                .replace("__NEEDS_SERVICES__", "marrow_metal.MetalSys, marrow_metal.MetalTrainSys")
                .replace("__GPU_INIT__", "marrow_metal.MetalTrainSys.init()")
                .replace("__BACKEND_LAYER__", "marrow_metal.MetalDevice")
                .replace("__LIVE_ALLOCS__", "marrow_metal.MetalTrainSys.live_allocs()")
                .replace("__DEVICE_VAL__", "marrow_core.Device.Metal { index: 0u8 }")
                .replace("__DEV_NAME__", "metal")
            )
        else:
            (workspace / "build").mkdir(exist_ok=True)
            shutil.copy2(ROOT / "build" / "marrow_cuda_train_ops.cubin", workspace / "build" / "marrow_cuda_train_ops.cubin")
            shutil.copy2(ROOT / "build" / "marrow_cuda_e4_ops.cubin", workspace / "build" / "marrow_cuda_e4_ops.cubin")
            source = (
                GPU_WOW1_BLOOD
                .replace("__NEEDS_SERVICES__", "marrow_cuda.CudaSys, marrow_cuda.CudaTrainSys")
                .replace("__GPU_INIT__", 'marrow_cuda.CudaTrainSys.init(std.bytes.of_str("build/marrow_cuda_train_ops.cubin"), 33u64)')
                .replace("__BACKEND_LAYER__", "marrow_cuda.CudaDevice")
                .replace("__LIVE_ALLOCS__", "marrow_cuda.CudaTrainSys.live_allocs()")
                .replace("__DEVICE_VAL__", "marrow_core.Device.Cuda { index: 0u8 }")
                .replace("__DEV_NAME__", "cuda")
            )

        app_dir = workspace / "wow1_gpu"
        app_dir.mkdir(parents=True, exist_ok=True)
        (app_dir / "main.blood").write_text(source, encoding="utf-8")
        (app_dir / "package.blood").write_text(
            f'Package {{\n    name: "wow1_gpu"\n    version: "0.3.10"\n    caps: [.Stdio, .Env, .Fs]\n    deps: [\n'
            f'        Dep {{ name: "marrow_core" }}\n        Dep {{ name: "marrow_autograd" }}\n'
            f'        Dep {{ name: "marrow_nn" }}\n        Dep {{ name: "marrow_optim" }}\n'
            f'        Dep {{ name: "marrow_io" }}\n        Dep {{ name: "{gpu_pkg}", allow_ffi: true }}\n    ]\n}}\n',
            encoding="utf-8",
        )
        member_lines = "\n".join([f'        "pkg/{pkg_name}",' for pkg_name in member_pkgs] + ['        "wow1_gpu",'])
        (workspace / "workspace.blood").write_text(f"Workspace {{\n    members: [\n{member_lines}\n    ]\n}}\n", encoding="utf-8")

        env = blood_env()
        blood_bin = shutil.which("blood", path=env.get("PATH")) or "blood"
        run_proc = subprocess.run(
            [blood_bin, "run", "--release", "wow1_gpu.main"],
            cwd=str(workspace), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240,
        )
        if run_proc.returncode != 0:
            raise RuntimeError(f"wow1_gpu failed ({run_proc.returncode}):\n{run_proc.stdout}\n{run_proc.stderr}")

        telemetry = []
        summary = None
        for line in run_proc.stdout.strip().splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            payload_item = json.loads(line)
            if payload_item.get("telemetry"):
                telemetry.append({"step": payload_item["step"], "loss": payload_item["loss"], "lr": payload_item["lr"]})
            elif payload_item.get("status") == "ok":
                summary = payload_item
        if summary is None:
            raise RuntimeError(f"wow1_gpu missing summary JSON:\n{run_proc.stdout}")
        summary["telemetry_steps"] = len(telemetry)
        summary["telemetry"] = telemetry
        return summary
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    is_macos = sys.platform == "darwin"

    print("[1/2] Building and running standalone zero-Python native binary (demo_wow1)...")
    native_res = run_standalone_native(is_macos)
    print("  Native OK:", json.dumps(native_res))

    print("[2/2] Training same GraphBuilder residual CNN on GPU with live telemetry + leak=0...")
    gpu_res = run_gpu_wow1(is_macos)
    print("  GPU OK:", json.dumps({k: v for k, v in gpu_res.items() if k != "telemetry"}))

    report = {
        "platform": "macos" if is_macos else "windows",
        "demo": "wow1_agent_custom_net",
        "standalone_native": native_res,
        "gpu_train": gpu_res,
    }
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
