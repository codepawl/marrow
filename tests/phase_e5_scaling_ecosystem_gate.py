"""End-to-end Wave E5-A gate: CPU-GPU layer offload parity, multi-GPU routing, VLM GPU train, ONNX GPU parity, real DLPack round-trip, AOT v3."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]

GPU_E5_PROBE_BLOOD = r"""
namespace e5_gpu_probe

fn format_float(value: f64, digits: u8) -> str {
    let output = ""
    std.text.push_f64(mut output, value, digits)
    output
}

pub fn main() -> u8 needs { std.sys.Stdio } {
    provide { __NEEDS_SERVICES__ } {
    let init_code = __GPU_INIT__
    if init_code != 0i32 {
        std.sys.Stdio.write_out("ERR init=${init_code}\n") catch { _ => {} }
        return 10u8
    }
    let dev_count = __DEVICE_COUNT__
    let bad_dev_rc = __SET_BAD_DEVICE__
    if dev_count < 1i32 || bad_dev_rc == 0i32 {
        std.sys.Stdio.write_out("ERR multidev count=${dev_count} bad_rc=${bad_dev_rc}\n") catch { _ => {} }
        return 11u8
    }
    provide { __BACKEND_LAYER__ } {
        let base_live = __LIVE_ALLOCS__
        let target_dev = __DEVICE_VAL__

        // 1. VLM end-to-end GPU train (3 steps, loss drops, leak == 0)
        let ctx = marrow_core.Context.default(77u64)
        let mark_vlm = ctx.begin_scope()
        let tape = marrow_autograd.Tape.new()
        let reg = marrow_nn.ModuleRegistry.new()
        let cfg = marrow_nn.VlmConfig {
            vision: marrow_nn.VisionEncoderConfig { in_channels: 3u64, image_size: 8u64, patch_size: 4u64, dim: 16u64, depth: 1u64, heads: 2u64, mlp_dim: 32u64, eps: 1.0e-5f32 },
            projector_hidden: 24u64,
            lm: marrow_nn.CausalLMConfig.llama(32u64, 16u64, 32u64, 1u64, 2u64, 2u64),
        }
        let vlm = marrow_nn.VisionLanguageModel.new(mut ctx, mut reg, "tiny_vlm", cfg) catch { _ => return 20u8 }
        reg.to_device_backend(mut ctx, vlm.mod_id, target_dev) catch { _ => return 21u8 }
        let params = reg.trainable_parameters(ctx, vlm.mod_id) catch { _ => return 21u8 }
        let imgs_cpu = ctx.randn_f32([1u64, 3u64, 8u64, 8u64], false) catch { _ => return 22u8 }
        let imgs_dev = ctx.to_device_backend(imgs_cpu, target_dev) catch { _ => return 22u8 }
        let ids_cpu = ctx.from_i64_slice([1i64, 2i64, 3i64], [1u64, 3u64], false) catch { _ => return 22u8 }
        let ids_dev = ctx.to_device_backend(ids_cpu, target_dev) catch { _ => return 22u8 }
        let tgts_cpu = ctx.from_i64_slice([2i64, 3i64, 4i64, 5i64, 6i64, 7i64, 8i64], [1u64, 7u64], false) catch { _ => return 22u8 }
        let tgts_dev = ctx.to_device_backend(tgts_cpu, target_dev) catch { _ => return 22u8 }

        let loss_first: f32 = 0.0f32
        let loss_last: f32 = 0.0f32
        for step_idx in 0u64..3u64 {
            let smark = ctx.begin_scope()
            let lg = vlm.forward(mut ctx, mut tape, ids_dev, .Some(imgs_dev)) catch { _ => return 25u8 }
            let ls = marrow_nn.token_cross_entropy(mut ctx, mut tape, lg, tgts_dev) catch { _ => return 26u8 }
            let lv = (ctx.to_f32_vec(ctx.to_device_backend(ls, marrow_core.Device.Cpu) catch { _ => return 27u8 }) catch { _ => return 27u8 })[0u64]
            if step_idx == 0u64 { loss_first = lv }
            loss_last = lv
            tape.backward(mut ctx, ls, .None, false) catch { _ => return 28u8 }
            for pi in 0u64..params.len() {
                if (ctx.get_grad(params[pi]) catch { _ => .None }) is .Some(gt) {
                    let pv = ctx.to_f32_vec(ctx.to_device_backend(params[pi], marrow_core.Device.Cpu) catch { _ => return 29u8 }) catch { _ => return 29u8 }
                    let gv = ctx.to_f32_vec(ctx.to_device_backend(gt, marrow_core.Device.Cpu) catch { _ => return 29u8 }) catch { _ => return 29u8 }
                    for elem_idx in 0u64..pv.len() { pv[elem_idx] = pv[elem_idx] - 0.05f32 * gv[elem_idx] }
                    ctx.write_f32_inplace_backend(params[pi], pv.view_of()) catch { _ => return 29u8 }
                    ctx.zero_grad_backend(params[pi]) catch { _ => return 29u8 }
                }
            }
            tape.clear()
            ctx.end_scope_backend(smark)
        }
        for pi in 0u64..params.len() {
            ctx.zero_grad_backend(params[pi]) catch { _ => return 29u8 }
            ctx.unpin_and_release(params[pi]) catch { _ => return 29u8 }
        }
        ctx.end_scope_backend(mark_vlm)
        ctx.drain_external_frees_backend()

        // 2. ONNX device vs CPU parity (Conv -> BatchNorm -> Relu -> GlobalAveragePool)
        let inits = Map.new<str, marrow_io.OnnxTensor>()
        let w_dims = Vec.new<u64>(); w_dims.push(1u64); w_dims.push(1u64); w_dims.push(2u64); w_dims.push(2u64)
        let w_data = Vec.new<f32>(); w_data.push(1.0f32); w_data.push(-0.5f32); w_data.push(0.25f32); w_data.push(1.5f32)
        inits.insert("W", marrow_io.OnnxTensor { name: "W", dims: w_dims, data: w_data })
        let d1_s = Vec.new<u64>(); d1_s.push(1u64); let v_s = Vec.new<f32>(); v_s.push(1.2f32)
        let d1_b = Vec.new<u64>(); d1_b.push(1u64); let v_b = Vec.new<f32>(); v_b.push(-0.1f32)
        let d1_m = Vec.new<u64>(); d1_m.push(1u64); let v_m = Vec.new<f32>(); v_m.push(0.5f32)
        let d1_v = Vec.new<u64>(); d1_v.push(1u64); let v_v = Vec.new<f32>(); v_v.push(2.0f32)
        inits.insert("s", marrow_io.OnnxTensor { name: "s", dims: d1_s, data: v_s })
        inits.insert("b", marrow_io.OnnxTensor { name: "b", dims: d1_b, data: v_b })
        inits.insert("m", marrow_io.OnnxTensor { name: "m", dims: d1_m, data: v_m })
        inits.insert("v", marrow_io.OnnxTensor { name: "v", dims: d1_v, data: v_v })
        let nodes = Vec.new<marrow_io.OnnxNode>()
        let ci = Vec.new<str>(); ci.push("X"); ci.push("W"); let co = Vec.new<str>(); co.push("C")
        nodes.push(marrow_io.OnnxNode { op_type: "Conv", inputs: ci, outputs: co, attrs: Vec.new<marrow_io.OnnxAttr>() })
        let bi = Vec.new<str>(); bi.push("C"); bi.push("s"); bi.push("b"); bi.push("m"); bi.push("v"); let bo = Vec.new<str>(); bo.push("B")
        nodes.push(marrow_io.OnnxNode { op_type: "BatchNormalization", inputs: bi, outputs: bo, attrs: Vec.new<marrow_io.OnnxAttr>() })
        let ri = Vec.new<str>(); ri.push("B"); let ro = Vec.new<str>(); ro.push("R")
        nodes.push(marrow_io.OnnxNode { op_type: "Relu", inputs: ri, outputs: ro, attrs: Vec.new<marrow_io.OnnxAttr>() })
        let gi = Vec.new<str>(); gi.push("R"); let go = Vec.new<str>(); go.push("Y")
        nodes.push(marrow_io.OnnxNode { op_type: "GlobalAveragePool", inputs: gi, outputs: go, attrs: Vec.new<marrow_io.OnnxAttr>() })
        let p_in = Vec.new<str>(); p_in.push("X"); let p_out = Vec.new<str>(); p_out.push("Y")
        let prog = marrow_io.OnnxProgram {
            ir_version: 9i64, opset: 18i64, input_names: p_in, output_names: p_out,
            initializers: inits, i64_initializers: Map.new<str, Vec<i64>>(), nodes: nodes,
        }
        let xd = Vec.new<u64>(); xd.push(1u64); xd.push(1u64); xd.push(4u64); xd.push(4u64)
        let xv = Vec.new<f32>(); for index in 1u64..17u64 { xv.push(index.to_f32() * 0.2f32) }
        let x_cpu_t = marrow_io.OnnxTensor { name: "X", dims: xd, data: xv }
        let x_gpu_t = marrow_io.OnnxTensor { name: "X", dims: x_cpu_t.dims.clone(), data: x_cpu_t.data.clone() }
        let out_cpu = marrow_io.run_onnx_f32(prog, [x_cpu_t]) catch { _ => return 30u8 }
        let out_gpu = marrow_io.run_onnx_device(prog, [x_gpu_t], target_dev) catch { _ => return 31u8 }
        let onnx_err = std.f32.abs(out_cpu[0u64].data[0u64] - out_gpu[0u64].data[0u64])

        // 3. ONNX MatMul + Softmax GPU vs CPU parity
        let m_inits = Map.new<str, marrow_io.OnnxTensor>()
        let mwd = Vec.new<u64>(); mwd.push(4u64); mwd.push(4u64)
        let mwv = Vec.new<f32>()
        for index in 0u64..16u64 { mwv.push(((index % 5u64).to_f32() - 2.0f32) * 0.3f32) }
        m_inits.insert("W", marrow_io.OnnxTensor { name: "W", dims: mwd, data: mwv })
        let m_nodes = Vec.new<marrow_io.OnnxNode>()
        let mmi = Vec.new<str>(); mmi.push("X"); mmi.push("W"); let mmo = Vec.new<str>(); mmo.push("MM")
        m_nodes.push(marrow_io.OnnxNode { op_type: "MatMul", inputs: mmi, outputs: mmo, attrs: Vec.new<marrow_io.OnnxAttr>() })
        let smi = Vec.new<str>(); smi.push("MM"); let smo = Vec.new<str>(); smo.push("SM")
        m_nodes.push(marrow_io.OnnxNode { op_type: "Softmax", inputs: smi, outputs: smo, attrs: Vec.new<marrow_io.OnnxAttr>() })
        let mp_in = Vec.new<str>(); mp_in.push("X"); let mp_out = Vec.new<str>(); mp_out.push("SM")
        let m_prog = marrow_io.OnnxProgram {
            ir_version: 9i64, opset: 18i64, input_names: mp_in, output_names: mp_out,
            initializers: m_inits, i64_initializers: Map.new<str, Vec<i64>>(), nodes: m_nodes,
        }
        let mxd = Vec.new<u64>(); mxd.push(2u64); mxd.push(4u64)
        let mxv = Vec.new<f32>(); for index in 0u64..8u64 { mxv.push((index.to_f32() - 3.0f32) * 0.25f32) }
        let mx_cpu = marrow_io.OnnxTensor { name: "X", dims: mxd, data: mxv }
        let mx_gpu = marrow_io.OnnxTensor { name: "X", dims: mx_cpu.dims.clone(), data: mx_cpu.data.clone() }
        let mout_cpu = marrow_io.run_onnx_f32(m_prog, [mx_cpu]) catch { _ => return 32u8 }
        let mout_gpu = marrow_io.run_onnx_device(m_prog, [mx_gpu], target_dev) catch { _ => return 33u8 }
        let mm_err: f32 = 0.0f32
        for index in 0u64..mout_cpu[0u64].data.len() {
            let diff = std.f32.abs(mout_cpu[0u64].data[index] - mout_gpu[0u64].data[index])
            if diff > mm_err { mm_err = diff }
        }

        let leak = __LIVE_ALLOCS__ - base_live
        if !(loss_last < loss_first && onnx_err < 1.0e-4f32 && mm_err < 1.0e-4f32 && leak == 0u64) {
            std.sys.Stdio.write_out("ERR dev=${dev_count} bad_rc=${bad_dev_rc} l0=${format_float(loss_first.to_f64(), 5u8)} l3=${format_float(loss_last.to_f64(), 5u8)} onnx_err=${format_float(onnx_err.to_f64(), 6u8)} mm_err=${format_float(mm_err.to_f64(), 6u8)} leak=${leak}\n") catch { _ => {} }
            return 39u8
        }
        std.sys.Stdio.write_out("GPU_E5_OK dev_count=${dev_count} bad_rc=${bad_dev_rc} vlm_l0=${format_float(loss_first.to_f64(), 5u8)} vlm_l3=${format_float(loss_last.to_f64(), 5u8)} onnx_conv_err=${format_float(onnx_err.to_f64(), 6u8)} onnx_mm_err=${format_float(mm_err.to_f64(), 6u8)} leak=${leak}\n") catch { _ => {} }
        0u8
    }
    }
}
"""


def blood_env() -> dict[str, str]:
    env = os.environ.copy()
    if sys.platform == "win32":
        env["PATH"] = r"D:\tools\blood-0.0.30\bin;D:\tools\llvm-21.1.8\bin;" + env.get("PATH", "")
        env["BLOOD_CC"] = r"D:\tools\llvm-21.1.8\bin\clang.exe"
    return env


def write_safetensors(path: Path, tensors: dict[str, tuple[list[int], list[float]]]) -> None:
    header: dict[str, object] = {}
    body = bytearray()
    for name, (shape, values) in tensors.items():
        raw = struct.pack(f"<{len(values)}f", *values)
        start = len(body)
        body.extend(raw)
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [start, len(body)]}
    header_bytes = json.dumps(header).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(body))


def make_rand(count: int, seed: int, scale: float = 0.08) -> list[float]:
    state = seed & 0xFFFFFFFF
    output: list[float] = []
    for _ in range(count):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        output.append(((state / 4294967296.0) - 0.5) * 2.0 * scale)
    return output


def write_mini_qwen3_4layer(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    depth, dim, hidden, heads, kv_heads, vocab = 4, 64, 128, 4, 2, 64
    head_dim = dim // heads
    config = {
        "model_type": "qwen3",
        "hidden_size": dim,
        "intermediate_size": hidden,
        "num_hidden_layers": depth,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "hidden_act": "silu",
        "tie_word_embeddings": True,
        "bos_token_id": 0,
        "eos_token_id": 0,
    }
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    vocab_map = {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2}
    tokens = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "hello", "world", "user", "assistant", "\n", " ", "h", "e", "l", "o", "w", "r", "d"]
    for index, token in enumerate(tokens):
        vocab_map[token] = index
    for index in range(len(vocab_map), vocab):
        vocab_map[f"t{index}"] = index
    tokenizer_obj = {
        "added_tokens": [
            {"id": 0, "content": "<|endoftext|>", "special": True},
            {"id": 1, "content": "<|im_start|>", "special": True},
            {"id": 2, "content": "<|im_end|>", "special": True},
        ],
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "decoder": {"type": "Fuse"},
        "model": {"type": "BPE", "vocab": vocab_map, "merges": []},
    }
    (model_dir / "tokenizer.json").write_text(json.dumps(tokenizer_obj), encoding="utf-8")
    tensors: dict[str, tuple[list[int], list[float]]] = {
        "model.embed_tokens.weight": ([vocab, dim], make_rand(vocab * dim, 301)),
        "model.norm.weight": ([dim], [1.0] * dim),
    }
    for layer_idx in range(depth):
        prefix = f"model.layers.{layer_idx}"
        tensors[f"{prefix}.input_layernorm.weight"] = ([dim], [1.0] * dim)
        tensors[f"{prefix}.post_attention_layernorm.weight"] = ([dim], [1.0] * dim)
        tensors[f"{prefix}.self_attn.q_norm.weight"] = ([head_dim], [1.0] * head_dim)
        tensors[f"{prefix}.self_attn.k_norm.weight"] = ([head_dim], [1.0] * head_dim)
        tensors[f"{prefix}.self_attn.q_proj.weight"] = ([dim, dim], make_rand(dim * dim, 400 + layer_idx * 10))
        tensors[f"{prefix}.self_attn.k_proj.weight"] = ([kv_heads * head_dim, dim], make_rand(kv_heads * head_dim * dim, 401 + layer_idx * 10))
        tensors[f"{prefix}.self_attn.v_proj.weight"] = ([kv_heads * head_dim, dim], make_rand(kv_heads * head_dim * dim, 402 + layer_idx * 10))
        tensors[f"{prefix}.self_attn.o_proj.weight"] = ([dim, dim], make_rand(dim * dim, 403 + layer_idx * 10))
        tensors[f"{prefix}.mlp.gate_proj.weight"] = ([hidden, dim], make_rand(hidden * dim, 404 + layer_idx * 10))
        tensors[f"{prefix}.mlp.up_proj.weight"] = ([hidden, dim], make_rand(hidden * dim, 405 + layer_idx * 10))
        tensors[f"{prefix}.mlp.down_proj.weight"] = ([dim, hidden], make_rand(dim * hidden, 406 + layer_idx * 10))
    write_safetensors(model_dir / "model.safetensors", tensors)


def run_gpu_e5_probe(is_macos: bool) -> str:
    workspace = ROOT / "build" / "e5_gpu_probe_ws"
    if workspace.exists():
        shutil.rmtree(workspace, ignore_errors=True)
    try:
        (workspace / "pkg").mkdir(parents=True, exist_ok=True)
        member_pkgs = ["marrow_core", "marrow_autograd", "marrow_nn", "marrow_optim", "marrow_io", "marrow_tokenizer", "marrow_data"]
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
                GPU_E5_PROBE_BLOOD.replace("__NEEDS_SERVICES__", "marrow_metal.MetalSys, marrow_metal.MetalTrainSys, marrow_metal.MetalDevSys")
                .replace("__GPU_INIT__", "marrow_metal.MetalTrainSys.init()")
                .replace("__DEVICE_COUNT__", "marrow_metal.MetalDevSys.device_count()")
                .replace("__SET_BAD_DEVICE__", "marrow_metal.MetalDevSys.set_device(99i32)")
                .replace("__BACKEND_LAYER__", "marrow_metal.MetalDevice")
                .replace("__LIVE_ALLOCS__", "marrow_metal.MetalTrainSys.live_allocs()")
                .replace("__DEVICE_VAL__", "marrow_core.Device.Metal { index: 0u8 }")
            )
        else:
            (workspace / "build").mkdir(exist_ok=True)
            shutil.copy2(ROOT / "build" / "marrow_cuda_train_ops.cubin", workspace / "build" / "marrow_cuda_train_ops.cubin")
            shutil.copy2(ROOT / "build" / "marrow_cuda_e4_ops.cubin", workspace / "build" / "marrow_cuda_e4_ops.cubin")
            source = (
                GPU_E5_PROBE_BLOOD.replace("__NEEDS_SERVICES__", "marrow_cuda.CudaSys, marrow_cuda.CudaTrainSys, marrow_cuda.CudaDevSys")
                .replace("__GPU_INIT__", 'marrow_cuda.CudaTrainSys.init(std.bytes.of_str("build/marrow_cuda_train_ops.cubin"), 33u64)')
                .replace("__DEVICE_COUNT__", "marrow_cuda.CudaDevSys.device_count()")
                .replace("__SET_BAD_DEVICE__", "marrow_cuda.CudaDevSys.set_device(99i32)")
                .replace("__BACKEND_LAYER__", "marrow_cuda.CudaDevice")
                .replace("__LIVE_ALLOCS__", "marrow_cuda.CudaTrainSys.live_allocs()")
                .replace("__DEVICE_VAL__", "marrow_core.Device.Cuda { index: 0u8 }")
            )
        probe_dir = workspace / "probe"
        probe_dir.mkdir(parents=True, exist_ok=True)
        (probe_dir / "main.blood").write_text(source, encoding="utf-8")
        (probe_dir / "package.blood").write_text(
            f'Package {{\n    name: "e5_gpu_probe"\n    version: "0.3.11"\n    caps: [.Stdio, .Env, .Fs]\n    deps: [\n'
            f'        Dep {{ name: "marrow_core" }}\n        Dep {{ name: "marrow_autograd" }}\n'
            f'        Dep {{ name: "marrow_nn" }}\n        Dep {{ name: "marrow_optim" }}\n'
            f'        Dep {{ name: "marrow_io" }}\n        Dep {{ name: "{gpu_pkg}", allow_ffi: true }}\n    ]\n}}\n',
            encoding="utf-8",
        )
        member_lines = "\n".join([f'        "pkg/{pkg_name}",' for pkg_name in member_pkgs] + ['        "probe",'])
        (workspace / "workspace.blood").write_text(f'Workspace {{\n    members: [\n{member_lines}\n    ]\n}}\n', encoding="utf-8")
        env = blood_env()
        blood_bin = shutil.which("blood", path=env.get("PATH")) or "blood"
        run_proc = subprocess.run(
            [blood_bin, "run", "--release", "e5_gpu_probe.main"],
            cwd=str(workspace), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240,
        )
        if run_proc.returncode != 0:
            raise RuntimeError(f"e5_gpu_probe failed rc={run_proc.returncode}:\n{run_proc.stdout}\n{run_proc.stderr}")
        return run_proc.stdout.strip()
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


def run_dlpack_roundtrip(is_macos: bool) -> dict[str, object]:
    temp_dir = Path(tempfile.mkdtemp(prefix="marrow_dlpack_"))
    try:
        lib_path = temp_dir / ("libmarrow_py.dylib" if is_macos else "marrow_py.dll")
        clang_bin = r"D:\tools\llvm-21.1.8\bin\clang.exe" if sys.platform == "win32" else (shutil.which("clang") or "clang")
        src_path = ROOT / "pkg" / "marrow_py" / "dlpack_bridge.c"
        build_proc = subprocess.run(
            [clang_bin, "-shared", "-O2", *([] if sys.platform == "win32" else ["-fPIC"]), str(src_path), "-o", str(lib_path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if build_proc.returncode != 0:
            raise RuntimeError(f"dlpack_bridge compile failed:\n{build_proc.stdout}\n{build_proc.stderr}")

        dlpack_test_script = f"""
import ctypes, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
lib = ctypes.CDLL(r"{lib_path}")
lib.marrow_py_live_handles.restype = ctypes.c_uint64
lib.marrow_py_tensor_create_f32.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int64), ctypes.c_int32]
lib.marrow_py_tensor_create_f32.restype = ctypes.c_uint64
lib.marrow_py_tensor_matmul.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
lib.marrow_py_tensor_matmul.restype = ctypes.c_uint64
lib.marrow_py_tensor_copy_f32.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_float), ctypes.c_uint64]
lib.marrow_py_tensor_copy_f32.restype = ctypes.c_int32
lib.marrow_py_tensor_free.argtypes = [ctypes.c_uint64]
lib.marrow_py_to_dlpack.argtypes = [ctypes.c_uint64]
lib.marrow_py_to_dlpack.restype = ctypes.c_void_p
lib.marrow_py_from_dlpack.argtypes = [ctypes.c_void_p]
lib.marrow_py_from_dlpack.restype = ctypes.c_uint64

try:
    import torch
    import torch.utils.dlpack as dlpack
    has_torch = True
except Exception:
    has_torch = False

if has_torch:
    python_api = ctypes.pythonapi
    python_api.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    python_api.PyCapsule_GetPointer.restype = ctypes.c_void_p
    python_api.PyCapsule_SetName.argtypes = [ctypes.py_object, ctypes.c_char_p]
    python_api.PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    python_api.PyCapsule_New.restype = ctypes.py_object

    tensor_a = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
    tensor_b = torch.tensor([[0.5, -1.0], [2.0, 1.5], [-0.5, 3.0]], dtype=torch.float32)
    expected = tensor_a @ tensor_b

    cap_a = dlpack.to_dlpack(tensor_a)
    ptr_a = python_api.PyCapsule_GetPointer(cap_a, b"dltensor")
    python_api.PyCapsule_SetName(cap_a, b"used_dltensor")
    handle_a = lib.marrow_py_from_dlpack(ptr_a)

    cap_b = dlpack.to_dlpack(tensor_b)
    ptr_b = python_api.PyCapsule_GetPointer(cap_b, b"dltensor")
    python_api.PyCapsule_SetName(cap_b, b"used_dltensor")
    handle_b = lib.marrow_py_from_dlpack(ptr_b)

    handle_out = lib.marrow_py_tensor_matmul(handle_a, handle_b)
    out_dl = lib.marrow_py_to_dlpack(handle_out)
    out_cap = python_api.PyCapsule_New(out_dl, b"dltensor", None)
    result = dlpack.from_dlpack(out_cap)
    max_diff = float((result - expected).abs().max().item())
    del result
    lib.marrow_py_tensor_free(handle_a)
    lib.marrow_py_tensor_free(handle_b)
    lib.marrow_py_tensor_free(handle_out)
    live = int(lib.marrow_py_live_handles())
    assert max_diff < 1e-5, f"dlpack diff={{max_diff}}"
    assert live == 0, f"dlpack leak={{live}}"
    print(json.dumps({{"pytorch_dlpack": True, "max_diff": round(max_diff, 8), "live_handles": live}}))
else:
    arr_a = (ctypes.c_float * 4)(1.0, 2.0, 3.0, 4.0)
    arr_b = (ctypes.c_float * 4)(2.0, 0.0, 1.0, 3.0)
    shape = (ctypes.c_int64 * 2)(2, 2)
    ha = lib.marrow_py_tensor_create_f32(arr_a, shape, 2)
    hb = lib.marrow_py_tensor_create_f32(arr_b, shape, 2)
    managed_pointer = lib.marrow_py_to_dlpack(ha)
    ha2 = lib.marrow_py_from_dlpack(managed_pointer)
    hc = lib.marrow_py_tensor_matmul(ha2, hb)
    out_arr = (ctypes.c_float * 4)()
    lib.marrow_py_tensor_copy_f32(hc, out_arr, 4)
    got = list(out_arr)
    assert got == [4.0, 6.0, 10.0, 12.0], f"bad ctypes matmul {{got}}"
    lib.marrow_py_tensor_free(ha); lib.marrow_py_tensor_free(hb); lib.marrow_py_tensor_free(ha2); lib.marrow_py_tensor_free(hc)
    live = int(lib.marrow_py_live_handles())
    assert live == 0, f"leak {{live}}"
    print(json.dumps({{"pytorch_dlpack": False, "ctypes_dlpack_ok": True, "live_handles": live}}))
"""
        dlpack_test_script = "import json\n" + dlpack_test_script
        run_proc = subprocess.run(
            [sys.executable, "-c", dlpack_test_script],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
        )
        if run_proc.returncode != 0:
            raise RuntimeError(f"dlpack test failed:\n{run_proc.stdout}\n{run_proc.stderr}")
        return json.loads(run_proc.stdout.strip().splitlines()[-1])
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def run_aot_v3_check(is_macos: bool) -> dict[str, object]:
    temp_dir = Path(tempfile.mkdtemp(prefix="marrow_aot_v3_"))
    try:
        pt2_path = temp_dir / "tiny_linear_relu.pt2"
        model_json = {
            "schema_version": {"major": 7, "minor": 6},
            "graph_module": {
                "signature": {
                    "input_specs": [
                        {"user_input": {"arg": {"as_tensor": {"name": "x"}}}},
                        {"parameter": {"arg": {"name": "w"}, "parameter_name": "fc.weight"}},
                        {"parameter": {"arg": {"name": "b"}, "parameter_name": "fc.bias"}},
                    ],
                    "output_specs": [
                        {"user_output": {"arg": {"as_tensor": {"name": "y"}}}},
                    ],
                },
                "graph": {
                    "inputs": [{"as_tensor": {"name": "x"}}, {"as_tensor": {"name": "w"}}, {"as_tensor": {"name": "b"}}],
                    "outputs": [{"as_tensor": {"name": "y"}}],
                    "tensor_values": {
                        "x": {"dtype": 6, "sizes": [{"as_int": 2}, {"as_int": 4}]},
                        "w": {"dtype": 6, "sizes": [{"as_int": 4}, {"as_int": 4}]},
                        "b": {"dtype": 6, "sizes": [{"as_int": 4}]},
                        "mm": {"dtype": 6, "sizes": [{"as_int": 2}, {"as_int": 4}]},
                        "y": {"dtype": 6, "sizes": [{"as_int": 2}, {"as_int": 4}]},
                    },
                    "nodes": [
                        {
                            "target": "torch.ops.aten.linear.default",
                            "inputs": [
                                {"name": "input", "arg": {"as_tensor": {"name": "x"}}},
                                {"name": "weight", "arg": {"as_tensor": {"name": "w"}}},
                                {"name": "bias", "arg": {"as_tensor": {"name": "b"}}},
                            ],
                            "outputs": [{"as_tensor": {"name": "mm"}}],
                        },
                        {
                            "target": "torch.ops.aten.relu.default",
                            "inputs": [
                                {"name": "self", "arg": {"as_tensor": {"name": "mm"}}},
                            ],
                            "outputs": [{"as_tensor": {"name": "y"}}],
                        },
                    ],
                },
            },
        }
        with zipfile.ZipFile(pt2_path, "w") as archive:
            archive.writestr("archive/models/model.json", json.dumps(model_json))

        gpu_target = "metal" if is_macos else "cuda"
        out_cpu = temp_dir / "aot_cpu.blood"
        out_gpu = temp_dir / "aot_gpu.blood"
        for target_name, out_file in (("cpu", out_cpu), (gpu_target, out_gpu)):
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "marrow_aot.py"), str(pt2_path), str(out_file), "--target", target_name],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"marrow_aot.py --target {target_name} failed:\n{proc.stdout}\n{proc.stderr}")
        cpu_text = out_cpu.read_text(encoding="utf-8")
        gpu_text = out_gpu.read_text(encoding="utf-8")
        for token in ("ARENA_PEAK_BYTES", "ARENA_NAIVE_BYTES", "arena_offsets()", "arena_plan_summary()"):
            assert token in cpu_text and token in gpu_text, f"missing {token} in AOT v3 output"
        expected_layer = "marrow_metal.MetalDevice" if is_macos else "marrow_cuda.CudaDevice"
        assert "pub fn forward_device(" in gpu_text and expected_layer in gpu_text and "end_scope_backend" in gpu_text
        return {
            "cpu_bytes": len(cpu_text),
            "gpu_target": gpu_target,
            "gpu_bytes": len(gpu_text),
            "arena_offsets_emitted": True,
            "forward_device_emitted": True,
        }
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    is_macos = sys.platform == "darwin"
    run_exe = ROOT / "build" / ("marrow_run" if is_macos else "marrow_run.exe")
    if not run_exe.exists():
        raise FileNotFoundError(f"missing binary: {run_exe}")

    report: dict[str, object] = {"platform": "macos" if is_macos else "windows"}

    # 1. CPU-GPU layer offload parity (4-layer Qwen3: 0 GPU vs 2 GPU+2 CPU vs 4 GPU)
    print("[1/4] Running CPU-GPU hybrid layer offload parity (4L Qwen3)...")
    model_tmp = Path(tempfile.mkdtemp(prefix="marrow_e5_offload_"))
    try:
        qwen_dir = model_tmp / "mini_qwen3_4l"
        write_mini_qwen3_4layer(qwen_dir)
        common_args = [str(run_exe), "generate", str(qwen_dir), "--prompt", "hello world", "--quant", "f32", "--deterministic", "--max-tokens", "6", "--format", "json"]
        cpu_proc = subprocess.run(common_args + ["--device", "cpu"], capture_output=True, text=True, encoding="utf-8", errors="replace", env=blood_env(), timeout=120)
        hyb_proc = subprocess.run(common_args + ["--device", "auto", "--gpu-layers", "2"], capture_output=True, text=True, encoding="utf-8", errors="replace", env=blood_env(), timeout=120)
        gpu_proc = subprocess.run(common_args + ["--device", "auto"], capture_output=True, text=True, encoding="utf-8", errors="replace", env=blood_env(), timeout=120)
        for label, proc in (("cpu", cpu_proc), ("hybrid", hyb_proc), ("gpu", gpu_proc)):
            if proc.returncode != 0:
                raise RuntimeError(f"offload {label} failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
        cpu_json = json.loads(cpu_proc.stdout.strip().splitlines()[-1])
        hyb_json = json.loads(hyb_proc.stdout.strip().splitlines()[-1])
        gpu_json = json.loads(gpu_proc.stdout.strip().splitlines()[-1])
        assert cpu_json["token_ids"] == hyb_json["token_ids"] == gpu_json["token_ids"], (
            f"offload token mismatch: cpu={cpu_json['token_ids']} hyb={hyb_json['token_ids']} gpu={gpu_json['token_ids']}"
        )
        assert hyb_json["device"] == "hybrid" and hyb_json["gpu_layers"] == 2 and hyb_json["cpu_layers"] == 2
        assert hyb_json["gpu_weight_bytes"] < gpu_json["weight_bytes"], (
            f"hybrid GPU weights not smaller: {hyb_json['gpu_weight_bytes']} vs {gpu_json['weight_bytes']}"
        )
        offload_info = {
            "token_ids": hyb_json["token_ids"],
            "text": hyb_json["text"],
            "gpu_layers": hyb_json["gpu_layers"],
            "cpu_layers": hyb_json["cpu_layers"],
            "gpu_weight_bytes": hyb_json["gpu_weight_bytes"],
            "full_gpu_weight_bytes": gpu_json["weight_bytes"],
        }
        print("  Offload parity OK:", json.dumps(offload_info))
        report["offload_parity"] = offload_info
    finally:
        shutil.rmtree(model_tmp, ignore_errors=True)

    # 2. Multi-GPU routing + VLM GPU train + ONNX GPU parity probe
    print("[2/4] Running GPU E5 probe (multi-GPU routing, VLM train, ONNX GPU parity)...")
    gpu_probe_out = run_gpu_e5_probe(is_macos)
    print(" ", gpu_probe_out)
    report["gpu_e5_probe"] = gpu_probe_out

    # 3. Real DLPack round-trip
    print("[3/4] Running stateful marrow_py DLPack round-trip...")
    dlpack_info = run_dlpack_roundtrip(is_macos)
    print("  DLPack OK:", json.dumps(dlpack_info))
    report["dlpack_roundtrip"] = dlpack_info

    # 4. AOT v3 arena offsets + GPU lowering
    print("[4/4] Running AOT v3 arena offset and GPU lowering check...")
    aot_info = run_aot_v3_check(is_macos)
    print("  AOT v3 OK:", json.dumps(aot_info))
    report["aot_v3"] = aot_info

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
