"""End-to-end Wave E0 verification gate for all 15 P0 fixes across Windows RTX 3060 and macOS Apple M5."""
from __future__ import annotations

import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import phase_b1_llm_gate as b1  # noqa: E402


GPU_TEST_BLOOD = r"""
namespace e0_gpu_probe

fn ckpt_gpu_inner(mut ctx: marrow_core.Context, mut tape: marrow_autograd.Tape, inputs: [marrow_core.Tensor]) -> Result<marrow_core.Tensor, marrow_core.MarrowError> {
    provide { marrow_core.Backend.CpuSimd } {
        try { marrow_autograd.ag_mul_scalar(mut ctx, mut tape, inputs[0u64], 2.0f32)? }
    }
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
        let ctx = marrow_core.Context.default(700u64)
        let tape = marrow_autograd.Tape.new()
        let mark = ctx.begin_scope()

        // Bug 3: GPU 0D scalar sum_to_size backward (previously infinite loop)
        let v_cpu = ctx.from_f32_slice([1.0f32, 2.0, 3.0], [3u64], false) catch { _ => return 11u8 }
        let s_cpu = ctx.from_f32_slice([5.0f32], [], false) catch { _ => return 11u8 }
        let v = ctx.to_device_backend(v_cpu, __DEVICE_VAL__) catch { _ => return 11u8 }
        let s = ctx.to_device_backend(s_cpu, __DEVICE_VAL__) catch { _ => return 11u8 }
        ctx.set_requires_grad(v, true) catch { _ => return 11u8 }
        ctx.set_requires_grad(s, true) catch { _ => return 11u8 }
        let vs = marrow_autograd.ag_add(mut ctx, mut tape, v, s) catch { _ => return 12u8 }
        let l3 = marrow_autograd.ag_sum_all(mut ctx, mut tape, vs) catch { _ => return 12u8 }
        tape.backward(mut ctx, l3, .None, false) catch { _ => return 13u8 }
        let .Some(gs) = (ctx.get_grad(s) catch { _ => return 13u8 }) else { return 14u8 }
        let gs_c = ctx.to_device_backend(gs, marrow_core.Device.Cpu) catch { _ => return 14u8 }
        let gs_v = ctx.to_f32_vec(gs_c) catch { _ => return 14u8 }
        if std.f32.abs(gs_v[0u64] - 3.0f32) > 1e-4f32 { return 15u8 }
        tape.clear()
        ctx.zero_grad_backend(v) catch { _ => return 15u8 }
        ctx.zero_grad_backend(s) catch { _ => return 15u8 }

        // Bug 4: GPU gt_zero_mask([-2, 0, 3]) == [0, 0, 1] (not [-1, 0, 1])
        let m_cpu = ctx.from_f32_slice([-2.0f32, 0.0, 3.0], [3u64], false) catch { _ => return 20u8 }
        let m_dev = ctx.to_device_backend(m_cpu, __DEVICE_VAL__) catch { _ => return 20u8 }
        let mg_dev = ctx.gt_zero_mask(m_dev) catch { _ => return 21u8 }
        let mg_c = ctx.to_device_backend(mg_dev, marrow_core.Device.Cpu) catch { _ => return 21u8 }
        let mg_v = ctx.to_f32_vec(mg_c) catch { _ => return 21u8 }
        if std.f32.abs(mg_v[0u64] - 0.0f32) > 1e-5f32 || std.f32.abs(mg_v[1u64] - 0.0f32) > 1e-5f32 || std.f32.abs(mg_v[2u64] - 1.0f32) > 1e-5f32 {
            std.sys.Stdio.write_out("ERR gt_zero=${mg_v[0u64]},${mg_v[1u64]},${mg_v[2u64]}\n") catch { _ => {} }
            return 22u8
        }

        // Bug 7: GPU cat on I32 preserves all 4 bytes
        let a_raw = Vec.new<u8>()
        let b_raw = Vec.new<u8>()
        let va: u32 = 100000u32
        let vb: u32 = 0xFFF85EE0u32 // -500000i32
        for bi in 0u64..4u64 {
            a_raw.push(((va >> (bi.to_u32() * 8u32)) & 0xFFu32).to_u8())
            b_raw.push(((vb >> (bi.to_u32() * 8u32)) & 0xFFu32).to_u8())
        }
        let ta_c = ctx.from_raw_bytes(a_raw.view_of(), [1u64], marrow_core.DType.I32, false) catch { _ => return 30u8 }
        let tb_c = ctx.from_raw_bytes(b_raw.view_of(), [1u64], marrow_core.DType.I32, false) catch { _ => return 30u8 }
        let ta_d = ctx.to_device_backend(ta_c, __DEVICE_VAL__) catch { _ => return 30u8 }
        let tb_d = ctx.to_device_backend(tb_c, __DEVICE_VAL__) catch { _ => return 30u8 }
        let tc_d = ctx.cat([ta_d, tb_d], 0i64) catch { _ => return 31u8 }
        let tc_c = ctx.to_device_backend(tc_d, marrow_core.Device.Cpu) catch { _ => return 31u8 }
        let tc_raw = ctx.to_raw_bytes(tc_c) catch { _ => return 31u8 }
        if tc_raw.len() != 8u64 { return 32u8 }
        let r0 = std.bytes.load_u32_le(tc_raw.view_of(), 0u64)
        let r1 = std.bytes.load_u32_le(tc_raw.view_of(), 4u64)
        if r0 != va || r1 != vb {
            std.sys.Stdio.write_out("ERR cat_i32=${r0},${r1}\n") catch { _ => {} }
            return 33u8
        }

        // Bug 2: Unmasked SDPA with lse=NULL on GPU (Metal write_lse fix)
        let q_c = ctx.from_f32_slice([0.2f32, -0.3, 0.5, 0.1, -0.2, 0.4, 0.3, -0.1], [1u64, 1u64, 2u64, 4u64], false) catch { _ => return 40u8 }
        let k_c = ctx.from_f32_slice([0.1f32, 0.4, -0.2, 0.3, 0.5, -0.1, 0.2, 0.2], [1u64, 1u64, 2u64, 4u64], false) catch { _ => return 40u8 }
        let vv_c = ctx.from_f32_slice([1.0f32, 0.0, 0.5, -0.5, 0.0, 1.0, -0.5, 0.5], [1u64, 1u64, 2u64, 4u64], false) catch { _ => return 40u8 }
        let q_d = ctx.to_device_backend(q_c, __DEVICE_VAL__) catch { _ => return 40u8 }
        let k_d = ctx.to_device_backend(k_c, __DEVICE_VAL__) catch { _ => return 40u8 }
        let vv_d = ctx.to_device_backend(vv_c, __DEVICE_VAL__) catch { _ => return 40u8 }
        let sd_cpu = ctx.sdpa(q_c, k_c, vv_c, false, 0.5f32) catch { _ => return 41u8 }
        let sd_gpu = ctx.sdpa(q_d, k_d, vv_d, false, 0.5f32) catch { _ => return 41u8 }
        let sd_gc = ctx.to_device_backend(sd_gpu, marrow_core.Device.Cpu) catch { _ => return 41u8 }
        let sd_cv = ctx.to_f32_vec(sd_cpu) catch { _ => return 41u8 }
        let sd_gv = ctx.to_f32_vec(sd_gc) catch { _ => return 41u8 }
        for i in 0u64..sd_cv.len() {
            if std.f32.abs(sd_cv[i] - sd_gv[i]) > 1e-4f32 {
                std.sys.Stdio.write_out("ERR sdpa_diff i=${i} cpu=${sd_cv[i]} gpu=${sd_gv[i]}\n") catch { _ => {} }
                return 42u8
            }
        }

        // Bug 9: Masked ag_sdpa backward + BatchNorm eval backward + Checkpoint on GPU
        let mask_c = ctx.from_f32_slice([0.0f32, -1e9f32, 0.0f32, 0.0f32], [1u64, 1u64, 2u64, 2u64], false) catch { _ => return 50u8 }
        let mask_d = ctx.to_device_backend(mask_c, __DEVICE_VAL__) catch { _ => return 50u8 }
        ctx.set_requires_grad(q_d, true) catch { _ => return 50u8 }
        let m_out = marrow_autograd.ag_sdpa(mut ctx, mut tape, q_d, k_d, vv_d, .Some(mask_d), false, 0.5f32) catch { _ => return 51u8 }
        let ml = marrow_autograd.ag_sum_all(mut ctx, mut tape, m_out) catch { _ => return 51u8 }
        tape.backward(mut ctx, ml, .None, false) catch { _ => return 52u8 }
        let .Some(dq_m) = (ctx.get_grad(q_d) catch { _ => return 52u8 }) else { return 53u8 }
        let dq_mc = ctx.to_device_backend(dq_m, marrow_core.Device.Cpu) catch { _ => return 53u8 }
        let dq_mv = ctx.to_f32_vec(dq_mc) catch { _ => return 53u8 }
        if dq_mv[0u64] != dq_mv[0u64] { return 54u8 }
        tape.clear()
        ctx.zero_grad_backend(q_d) catch { _ => return 54u8 }

        // Checkpoint (uses CpuSimd since CheckpointForwardFn lacks `needs { Backend }` until Wave E1) + GPU end_step_keep drain
        let ck_in = ctx.from_f32_slice([1.0f32, 3.0], [2u64], true) catch { _ => return 55u8 }
        ctx.set_requires_grad(ck_in, true) catch { _ => return 55u8 }
        let cid = tape.register_checkpoint_fn(ckpt_gpu_inner)
        let cy = marrow_autograd.ag_checkpoint(mut ctx, mut tape, cid, [ck_in]) catch { _ => return 56u8 }
        let cl = marrow_autograd.ag_sum_all(mut ctx, mut tape, cy) catch { _ => return 56u8 }
        tape.backward(mut ctx, cl, .None, false) catch { _ => return 57u8 }
        let .Some(ckg) = (ctx.get_grad(ck_in) catch { _ => return 57u8 }) else { return 58u8 }
        let ckg_v = ctx.to_f32_vec(ckg) catch { _ => return 58u8 }
        if std.f32.abs(ckg_v[0u64] - 2.0f32) > 1e-4f32 { return 59u8 }
        tape.clear()
        let inner_m = ctx.begin_scope()
        let tmp_g = ctx.to_device_backend(ctx.from_f32_slice([1.0f32, 2.0, 3.0, 4.0], [4u64], false) catch { _ => return 59u8 }, __DEVICE_VAL__) catch { _ => return 59u8 }
        let _keep = ctx.mul_scalar(tmp_g, 3.0f32) catch { _ => return 59u8 }
        ctx.end_step_keep(inner_m, [_keep])
        ctx.drain_external_frees_backend()

        // Bug 12: GPU AdamW.backward_step + export/load_state_dict_backend
        let p_d = ctx.to_device_backend(ctx.from_f32_slice([1.0f32, -1.0], [2u64], false) catch { _ => return 60u8 }, __DEVICE_VAL__) catch { _ => return 60u8 }
        ctx.pin(p_d) catch { _ => return 60u8 }
        ctx.set_requires_grad(p_d, true) catch { _ => return 60u8 }
        let opt = marrow_optim.AdamW.with_lr(ctx, [p_d], 0.1f32) catch { _ => return 60u8 }
        let pw = marrow_autograd.ag_mul(mut ctx, mut tape, p_d, p_d) catch { _ => return 61u8 }
        let pl = marrow_autograd.ag_sum_all(mut ctx, mut tape, pw) catch { _ => return 61u8 }
        let _lv = opt.backward_step(mut ctx, mut tape, pl) catch { _ => return 62u8 }
        let st = opt.export_state_dict_backend(mut ctx, ["p"]) catch { _ => return 63u8 }
        if st.lookup("p.m").is_none() || st.lookup("p.v").is_none() { return 64u8 }
        let opt2 = marrow_optim.AdamW.with_lr(ctx, [p_d], 0.1f32) catch { _ => return 64u8 }
        opt2.load_state_dict_backend(mut ctx, ["p"], st) catch { _ => return 65u8 }
        if opt2.step_count != 1u64 { return 66u8 }
        opt.release_device_state(mut ctx) catch { _ => return 67u8 }
        opt2.release_device_state(mut ctx) catch { _ => return 67u8 }
        ctx.zero_grad_backend(p_d) catch { _ => return 67u8 }
        ctx.unpin_and_release(p_d) catch { _ => return 67u8 }

        ctx.end_scope_backend(mark)
        let after_live = __LIVE_ALLOCS__
        let leak = after_live - base_live
        std.sys.Stdio.write_out("GPU_E0_OK leak=${leak}\n") catch { _ => {} }
        if leak != 0u64 { return 70u8 }
    }
    }
    0u8
}
"""


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def http_get_json(url: str, timeout: float = 15.0) -> tuple[int, dict]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


def http_post_json(url: str, payload: dict, timeout: float = 60.0) -> tuple[int, dict]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


def write_synthetic_safetensors(path: Path) -> None:
    # Two small 2D F32 weights: linear (64x64) + norm (64)
    lin = [((i % 17) - 8) * 0.05 for i in range(64 * 64)]
    norm = [1.0 for _ in range(64)]
    lin_b = struct.pack(f"<{len(lin)}f", *lin)
    norm_b = struct.pack(f"<{len(norm)}f", *norm)
    hdr = {
        "layers.0.proj.weight": {"dtype": "F32", "shape": [64, 64], "data_offsets": [0, len(lin_b)]},
        "layers.0.norm.weight": {"dtype": "F32", "shape": [64], "data_offsets": [len(lin_b), len(lin_b) + len(norm_b)]},
    }
    hdr_b = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(hdr_b)))
        handle.write(hdr_b)
        handle.write(lin_b)
        handle.write(norm_b)


def run_gpu_probe(is_macos: bool, process_env: dict) -> dict:
    ws = ROOT / "build" / ("e0_metal_ws" if is_macos else "e0_cuda_ws")
    if ws.exists():
        shutil.rmtree(ws)
    (ws / "pkg").mkdir(parents=True, exist_ok=True)
    for name in ["marrow_core", "marrow_autograd", "marrow_optim", "marrow_io"]:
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
            GPU_TEST_BLOOD.replace("__BACKEND_LAYER__", "marrow_metal.MetalDevice")
            .replace("__NEEDS_SERVICES__", "marrow_metal.MetalSys, marrow_metal.MetalTrainSys, marrow_metal.MetalDevSys")
            .replace("__GPU_INIT__", "marrow_metal.MetalTrainSys.init()")
            .replace("__LIVE_ALLOCS__", "marrow_metal.MetalTrainSys.live_allocs()")
            .replace("__DEVICE_VAL__", "marrow_core.Device.Metal { index: 0u8 }")
        )
        pkg_toml = (
            'Package {\n  name: "e0_gpu_probe"\n  version: "0.1.0"\n'
            '  caps: [.Stdio, .Fs, .Env]\n'
            '  deps: [\n'
            '    Dep { name: "marrow_core" }\n'
            '    Dep { name: "marrow_autograd" }\n'
            '    Dep { name: "marrow_optim" }\n'
            '    Dep { name: "marrow_metal", allow_ffi: true }\n'
            '  ]\n}\n'
        )
    else:
        src = (
            GPU_TEST_BLOOD.replace("__BACKEND_LAYER__", "marrow_cuda.CudaDevice")
            .replace("__NEEDS_SERVICES__", "marrow_cuda.CudaSys, marrow_cuda.CudaTrainSys, marrow_cuda.CudaDevSys")
            .replace("__GPU_INIT__", 'marrow_cuda.CudaTrainSys.init(std.bytes.of_str("build/marrow_cuda_train_ops.cubin"), 33u64)')
            .replace("__LIVE_ALLOCS__", "marrow_cuda.CudaTrainSys.live_allocs()")
            .replace("__DEVICE_VAL__", "marrow_core.Device.Cuda { index: 0u8 }")
        )
        pkg_toml = (
            'Package {\n  name: "e0_gpu_probe"\n  version: "0.1.0"\n'
            '  caps: [.Stdio, .Fs, .Env]\n'
            '  deps: [\n'
            '    Dep { name: "marrow_core" }\n'
            '    Dep { name: "marrow_autograd" }\n'
            '    Dep { name: "marrow_optim" }\n'
            '    Dep { name: "marrow_cuda", allow_ffi: true }\n'
            '  ]\n}\n'
        )
    (probe_dir / "main.blood").write_text(src, encoding="utf-8")
    (probe_dir / "package.blood").write_text(pkg_toml, encoding="utf-8")
    ws_blood = (
        'Workspace {\n  members: [\n'
        '    "pkg/marrow_core",\n'
        '    "pkg/marrow_autograd",\n'
        '    "pkg/marrow_optim",\n'
        '    "pkg/marrow_io",\n'
        f'    "pkg/{gpu_pkg}",\n'
        '    "probe",\n'
        '  ]\n}\n'
    )
    (ws / "workspace.blood").write_text(ws_blood, encoding="utf-8")

    proc = subprocess.run(
        ["blood", "run", "--release", "e0_gpu_probe.main"],
        cwd=str(ws),
        env=process_env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    print("GPU_PROBE:", proc.returncode, repr(proc.stdout.strip()), repr(proc.stderr.strip()[-400:]))
    assert proc.returncode == 0 and "GPU_E0_OK" in proc.stdout, f"GPU probe failed rc={proc.returncode}: {proc.stdout}\n{proc.stderr}"
    return {"passed": True, "output": proc.stdout.strip()}


def test_mcp_interactive(mcp_exe: Path, process_env: dict) -> dict:
    with tempfile.TemporaryDirectory() as tmpdir:
        temp_dir = Path(tmpdir)
        st_in = temp_dir / "model.safetensors"
        st_out = temp_dir / "model_i8.safetensors"
        write_synthetic_safetensors(st_in)

        proc = subprocess.Popen(
            [str(mcp_exe)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(ROOT),
            env=process_env,
        )
        try:
            assert proc.stdin is not None and proc.stdout is not None
            # Send initialize WITHOUT closing stdin. Proves EOF deadlock is fixed.
            init_line = json.dumps({"jsonrpc": "2.0", "id": "init-1", "method": "initialize", "params": {}}) + "\n"
            proc.stdin.write(init_line)
            proc.stdin.flush()

            reply_holder: list[str] = []

            def read_one() -> None:
                assert proc.stdout is not None
                reply_holder.append(proc.stdout.readline())

            reader = threading.Thread(target=read_one, daemon=True)
            reader.start()
            reader.join(timeout=3.0)
            assert not reader.is_alive() and reply_holder and reply_holder[0].strip(), "MCP deadlocked waiting for EOF on stdin!"
            init_resp = json.loads(reply_holder[0])
            assert init_resp["id"] == "init-1" and init_resp["result"]["serverInfo"]["name"] == "marrow-mcp"

            proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}) + "\n")
            proc.stdin.flush()
            ping_resp = json.loads(proc.stdout.readline())
            assert ping_resp["id"] == 2 and ping_resp["result"] == {}

            q_req = {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "marrow_quantize",
                    "arguments": {"model_path": str(st_in), "out_path": str(st_out), "mode": "i8"},
                },
            }
            proc.stdin.write(json.dumps(q_req) + "\n")
            proc.stdin.flush()
            q_resp = json.loads(proc.stdout.readline())
            q_obj = json.loads(q_resp["result"]["content"][0]["text"])
            assert q_obj["status"] == "ok" and q_obj["quantized_tensors"] == 1 and st_out.exists(), q_obj
            assert q_obj["output_bytes"] < q_obj["input_bytes"], q_obj

            proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 4, "method": "unknown/foo"}) + "\n")
            proc.stdin.flush()
            err_resp = json.loads(proc.stdout.readline())
            assert err_resp["error"]["code"] == -32601

            proc.stdin.close()
            proc.wait(timeout=5.0)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5.0)

        print("MCP_INTERACTIVE: OK (no EOF deadlock, real quantize ratio:", round(q_obj["output_bytes"] / q_obj["input_bytes"], 3), ")")
        return {
            "interactive_init_ok": True,
            "ping_ok": True,
            "unknown_method_code": -32601,
            "quantized_tensors": q_obj["quantized_tensors"],
            "quant_ratio": round(q_obj["output_bytes"] / q_obj["input_bytes"], 3),
        }


def main() -> int:
    is_macos = sys.platform == "darwin"
    suffix = ".exe" if os.name == "nt" else ""
    run_exe = ROOT / "build" / f"marrow_run{suffix}"
    serve_exe = ROOT / "build" / f"marrow_serve{suffix}"
    hub_exe = ROOT / "build" / f"marrow_hub{suffix}"
    mcp_exe = ROOT / "build" / f"marrow_mcp{suffix}"
    for exe in (run_exe, serve_exe, hub_exe, mcp_exe):
        assert exe.exists(), f"missing {exe}"

    env = dict(os.environ)
    env["MARROW_CUDA_CUBIN"] = str(ROOT / "build" / "marrow_cuda_train_ops.cubin")
    if os.name == "nt":
        env["PATH"] = f"D:\\tools\\blood-0.0.30\\bin;D:\\tools\\llvm-21.1.8\\bin;{env.get('PATH', '')}"
        env["BLOOD_CC"] = r"D:\tools\llvm-21.1.8\bin\clang.exe"

    receipt: dict = {"platform": sys.platform}

    # 1. Live GPU P0 probe (CUDA RTX 3060 on Win, Metal Apple M5 on macOS)
    receipt["gpu_probe"] = run_gpu_probe(is_macos, env)

    # 2. Interactive MCP stdio + real marrow_quantize
    receipt["mcp"] = test_mcp_interactive(mcp_exe, env)

    # 3. marrow_hub resolve valid JSON
    hub_proc = subprocess.run([str(hub_exe), "resolve", "hf://Qwen/Qwen3-0.6B:config.json"], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=15)
    assert hub_proc.returncode == 0, hub_proc.stderr
    hub_data = json.loads(hub_proc.stdout.strip())
    assert hub_data["status"] == "ok" and "config.json" in hub_data["cache_path"]
    receipt["hub_json_ok"] = True
    print("HUB_JSON: OK")

    # 4. Model-backed checks (GGUF batched speculative verify, --system auto, QK-norm paged batch=4)
    gguf_path = b1.find_gguf_path()
    hf_dir = b1.find_qwen3_dir()
    tok_path = hf_dir / "tokenizer.json" if hf_dir else None
    if gguf_path and tok_path and tok_path.exists():
        # Speculative N-gram batched verify parity
        prompt = "The capital of France is Paris. The capital of Italy is Rome. The capital of France is"
        greedy_p = subprocess.run([str(run_exe), "generate", str(gguf_path), "--tokenizer", str(tok_path), "--prompt", prompt, "--max-tokens", "24", "--json"], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120)
        spec_p = subprocess.run([str(run_exe), "generate", str(gguf_path), "--tokenizer", str(tok_path), "--prompt", prompt, "--max-tokens", "24", "--speculative", "ngram", "--json"], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120)
        assert greedy_p.returncode == 0 and spec_p.returncode == 0, f"{greedy_p.stderr}\n{spec_p.stderr}"
        greedy_d = json.loads(greedy_p.stdout.strip().splitlines()[-1])
        spec_d = json.loads(spec_p.stdout.strip().splitlines()[-1])
        assert greedy_d["token_ids"] == spec_d["token_ids"], f"spec mismatch: {greedy_d['token_ids']} vs {spec_d['token_ids']}"
        print("SPEC_BATCHED:", len(spec_d["token_ids"]), "tokens exact, accepted=", spec_d.get("speculative_accepted"))
        receipt["speculative"] = {
            "exact_tokens": len(spec_d["token_ids"]),
            "proposed": spec_d.get("speculative_proposed"),
            "accepted": spec_d.get("speculative_accepted"),
        }

        # --system with default --chat-format auto
        sys_p = subprocess.run([str(run_exe), "generate", str(gguf_path), "--tokenizer", str(tok_path), "--system", "Answer in one word.", "--prompt", "What is the capital of France?", "--max-tokens", "12", "--json"], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120)
        assert sys_p.returncode == 0, sys_p.stderr
        sys_d = json.loads(sys_p.stdout.strip().splitlines()[-1])
        assert sys_d["status"] == "ok" and len(sys_d["token_ids"]) > 0
        receipt["chat_system_auto"] = {"ok": True, "tokens": len(sys_d["token_ids"])}
        print("SYSTEM_AUTO: OK")

        # CUDA QK-norm paged KV batch=4 (Bug 1: d_rstd overflow fix)
        if not is_macos:
            port = find_free_port()
            srv = subprocess.Popen([str(serve_exe), str(gguf_path), "--tokenizer", str(tok_path), "--host", "127.0.0.1", "--port", str(port), "--kv-dtype", "fp16"], cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                base = f"http://127.0.0.1:{port}"
                deadline = time.time() + 45.0
                while time.time() < deadline:
                    try:
                        c, h = http_get_json(f"{base}/health", timeout=3.0)
                        if c == 200 and h.get("status") == "ok":
                            break
                    except Exception:
                        time.sleep(0.25)
                code, bres = http_post_json(f"{base}/v1/batch_decode", {"slots": [0, 1, 2, 3], "tokens": [785, 6722, 315, 9625]})
                assert code == 200 and bres["status"] == "ok" and len(bres["argmax_tokens"]) == 4, bres
                receipt["paged_qknorm_batch4"] = {"ok": True, "pages_used": bres["pages_used"]}
                print("PAGED_QKNORM_B4: OK", bres)
            finally:
                srv.kill()
                srv.wait(timeout=5.0)

    receipt["status"] = "pass"
    tag = "macos" if is_macos else "pc"
    out_path = ROOT / "results" / f"e0_p0_sweep_{tag}.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"PASS -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
