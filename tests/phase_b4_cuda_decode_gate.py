"""Phase B4 CUDA real-LLM & zero-host-sync greedy decode verification gate (RTX 3060).

Checks:
  1. Synthetic Llama decoders (4L d512, 8L d768, 12L d1024; prompt=64, gen=128) across fp16,
     int8, and int4_g64:
       - Bit-for-bit token equality between per-token sync step_greedy and single-sync
         CUDAGraph decode_greedy_steps.
       - live_allocs == 0 after every mode.
  2. Real HuggingFace Qwen3-0.6B (BF16 -> GPU FP16/F32 direct upload, tied FP16 tok_emb,
     fused QKV with decoupled head_dim=128 + qk_norm) and GGUF Q4_K_XL (prompt=5, gen=64):
       - Warmed prefill, per-token sync decode, and single-sync decode_greedy_steps timings.
       - Bit-for-bit token equality between sync and batched decode.
       - live_allocs == 0.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = REPO_ROOT / "build"
WORK_DIR = BUILD_DIR / "b4_cuda_gate"
OUT_JSON = REPO_ROOT / "results" / "b4_cuda_decode_pc.json"
CUBIN_PATH = BUILD_DIR / "marrow_cuda_train_ops.cubin"

sys.path.insert(0, str(REPO_ROOT / "tests"))
from phase_b1_llm_gate import blood_env, find_blood_bin, find_gguf_path, find_qwen3_dir


def fs_shim_source() -> str:
    return """#ifdef _WIN32
#define _CRT_SECURE_NO_WARNINGS
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static FILE* b4_open(const uint8_t* path_ptr, uint64_t path_len) {
    char buf[2048];
    if (path_len == 0 || path_len >= sizeof(buf)) return NULL;
    memcpy(buf, path_ptr, (size_t)path_len);
    buf[path_len] = '\\0';
    return fopen(buf, "rb");
}

uint64_t b4_fs_file_size(const uint8_t* path_ptr, uint64_t path_len) {
    FILE* file_ptr = b4_open(path_ptr, path_len);
    if (!file_ptr) return 0;
#ifdef _WIN32
    _fseeki64(file_ptr, 0, SEEK_END);
    int64_t file_len = _ftelli64(file_ptr);
#else
    fseeko(file_ptr, 0, SEEK_END);
    int64_t file_len = (int64_t)ftello(file_ptr);
#endif
    fclose(file_ptr);
    return file_len > 0 ? (uint64_t)file_len : 0;
}

int32_t b4_fs_pread_bytes(const uint8_t* path_ptr, uint64_t path_len, uint64_t offset, uint8_t* dst, uint64_t count) {
    if (count == 0) return 0;
    FILE* file_ptr = b4_open(path_ptr, path_len);
    if (!file_ptr) return -1;
#ifdef _WIN32
    if (_fseeki64(file_ptr, (int64_t)offset, SEEK_SET) != 0) { fclose(file_ptr); return -2; }
#else
    if (fseeko(file_ptr, (off_t)offset, SEEK_SET) != 0) { fclose(file_ptr); return -2; }
#endif
    size_t got = fread(dst, 1, (size_t)count, file_ptr);
    fclose(file_ptr);
    return got == (size_t)count ? 0 : -3;
}

int32_t b4_fs_pread_f32(const uint8_t* path_ptr, uint64_t path_len, uint64_t offset, float* dst, uint64_t numel) {
    if (numel == 0) return 0;
    FILE* file_ptr = b4_open(path_ptr, path_len);
    if (!file_ptr) return -1;
#ifdef _WIN32
    if (_fseeki64(file_ptr, (int64_t)offset, SEEK_SET) != 0) { fclose(file_ptr); return -2; }
#else
    if (fseeko(file_ptr, (off_t)offset, SEEK_SET) != 0) { fclose(file_ptr); return -2; }
#endif
    size_t got = fread(dst, sizeof(float), (size_t)numel, file_ptr);
    fclose(file_ptr);
    return got == (size_t)numel ? 0 : -3;
}
"""


def driver_source() -> str:
    return """namespace b4_cuda_gate

extern service B4FsSys {
    fn file_size(@ptr path_ptr: [u8], path_len: u64) -> u64 = "b4_fs_file_size"
    fn pread_bytes(@ptr path_ptr: [u8], path_len: u64, offset: u64, @ptr mut dst: [u8], count: u64) -> i32 = "b4_fs_pread_bytes"
    fn pread_f32(@ptr path_ptr: [u8], path_len: u64, offset: u64, @ptr mut dst: [f32], numel: u64) -> i32 = "b4_fs_pread_f32"
}

layer B4ByteSource: marrow_io.ByteSource needs { B4FsSys } {
    fn file_size(path: str) -> u64 {
        let path_bytes = std.bytes.of_str(path)
        B4FsSys.file_size(path_bytes.view_of(), path_bytes.len())
    }
    fn pread_bytes(path: str, offset: u64, mut dst: [u8]) -> bool {
        let path_bytes = std.bytes.of_str(path)
        B4FsSys.pread_bytes(path_bytes.view_of(), path_bytes.len(), offset, mut dst, dst.len()) == 0i32
    }
    fn pread_f32(path: str, offset: u64, mut dst: [f32]) -> bool {
        let path_bytes = std.bytes.of_str(path)
        B4FsSys.pread_f32(path_bytes.view_of(), path_bytes.len(), offset, mut dst, dst.len()) == 0i32
    }
}

fn say(text: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out("${text}\\n") catch { _ => {} }
}

fn parse_u64(text: str) -> u64 {
    let bytes = std.bytes.of_str(text)
    let value = 0u64
    for i in 0u64..bytes.len() {
        let ch = bytes[i]
        if ch >= 48u8 && ch <= 57u8 {
            value = value * 10u64 + (ch - 48u8).to_u64()
        }
    }
    value
}

fn bench_generator(
    label: str,
    mut gen: marrow_nn.DecoderGenerator,
    prompt_ids: [i64],
    gen_len: u64,
    warmup: u64,
    iters: u64,
) needs { std.sys.Stdio, marrow_nn.DecoderInferBackend } fails { marrow_core.MarrowError } {
    let prompt_len = prompt_ids.len()
    let single_buf = [0i64]
    let sync_tokens = Vec.with_capacity<i64>(gen_len)
    gen.reset()?
    let first_tok = gen.step_greedy(prompt_ids)?
    sync_tokens.push(first_tok)
    let current_tok = first_tok
    for _step in 1u64..gen_len {
        single_buf[0u64] = current_tok
        current_tok = gen.step_greedy(single_buf)?
        sync_tokens.push(current_tok)
    }

    let cfg = marrow_nn.GenerateConfig.greedy(gen_len)
    let batch_all = gen.generate(prompt_ids, cfg)?
    for step_idx in 0u64..gen_len {
        let sync_tok = sync_tokens[step_idx]
        let batch_tok = batch_all[prompt_len + step_idx]
        if sync_tok != batch_tok {
            fail marrow_core.MarrowError.Io { detail: "${label} mismatch at step ${step_idx}: ${sync_tok} vs ${batch_tok}" }
        }
    }

    for _warm in 0u64..warmup {
        gen.reset()?
        let warm_first = gen.step_greedy(prompt_ids)?
        let warm_cur = warm_first
        for _step in 1u64..gen_len {
            single_buf[0u64] = warm_cur
            warm_cur = gen.step_greedy(single_buf)?
        }
        let _warm_batch = gen.generate(prompt_ids, cfg)?
    }

    let prefill_ms_sum = 0.0f64
    let sync_ms_sum = 0.0f64
    let batch_ms_sum = 0.0f64
    let hash_ref = 0u64
    for iter_idx in 0u64..iters {
        gen.reset()?
        let t0 = std.perf.now_ns()
        let next_tok = gen.step_greedy(prompt_ids)?
        let t1 = std.perf.now_ns()
        let sync_hash = next_tok.to_u64() % 1000000007u64
        for _step in 1u64..gen_len {
            single_buf[0u64] = next_tok
            next_tok = gen.step_greedy(single_buf)?
            sync_hash = (sync_hash * 131u64 + next_tok.to_u64()) % 1000000007u64
        }
        let t2 = std.perf.now_ns()

        gen.reset()?
        let _b0 = std.perf.now_ns()
        let batch_first = gen.step_greedy(prompt_ids)?
        let b1 = std.perf.now_ns()
        let batch_tail = gen.decode_greedy_steps(batch_first, gen_len - 1u64)?
        let b2 = std.perf.now_ns()
        let batch_hash = batch_first.to_u64() % 1000000007u64
        for tail_idx in 0u64..batch_tail.len() {
            batch_hash = (batch_hash * 131u64 + batch_tail[tail_idx].to_u64()) % 1000000007u64
        }
        if iter_idx == 0u64 { hash_ref = sync_hash }
        if sync_hash != hash_ref || batch_hash != hash_ref {
            fail marrow_core.MarrowError.Io { detail: "${label} hash mismatch on iter ${iter_idx}" }
        }
        prefill_ms_sum += (t1 - t0).to_f64() / 1.0e6f64
        sync_ms_sum += (t2 - t1).to_f64() / 1.0e6f64
        batch_ms_sum += (b2 - b1).to_f64() / 1.0e6f64
    }
    let pre_ms = prefill_ms_sum / iters.to_f64()
    let sync_ms = sync_ms_sum / iters.to_f64()
    let batch_ms = batch_ms_sum / iters.to_f64()
    let dec_count = (gen_len - 1u64).to_f64()
    let sync_tps = dec_count * 1000.0f64 / sync_ms
    let batch_tps = dec_count * 1000.0f64 / batch_ms
    let line = "B4_ROW label="
    line.push(label)
    line.push(" weight_bytes=${gen.weight_bytes()} kv_bytes=${gen.kv_bytes()} prefill_ms=")
    std.text.push_f64(mut line, pre_ms, 3u8)
    line.push(" sync_tps=")
    std.text.push_f64(mut line, sync_tps, 2u8)
    line.push(" batch_tps=")
    std.text.push_f64(mut line, batch_tps, 2u8)
    line.push(" tokens_exact=1 hash=${hash_ref}")
    say(line)
}

fn run_synthetic(
    label: str,
    depth: u64,
    dim: u64,
    hidden: u64,
    heads: u64,
    kv_heads: u64,
    vocab: u64,
    prompt_len: u64,
    gen_len: u64,
    mode_name: str,
    group_size: u64,
) needs { std.sys.Stdio, marrow_core.Backend, marrow_nn.DecoderInferBackend } fails { marrow_core.MarrowError } {
    let ctx = marrow_core.Context.default(99u64)
    let reg = marrow_nn.ModuleRegistry.new()
    let model = marrow_nn.Sequential.build(mut ctx, mut reg, "b4_dec", dim, [
        .Embedding { vocab: vocab },
        .CausalStack { depth: depth, hidden: hidden, heads: heads, kv_heads: kv_heads },
        .RMSNorm,
        .Projection { width: vocab },
    ])?
    reg.eval(model.mod_id)
    let prompt = Vec.with_capacity<i64>(prompt_len)
    for i in 0u64..prompt_len { prompt.push(((i * 7u64 + 3u64) % vocab).to_i64()) }
    let max_seq = prompt_len + gen_len
    let gen = if mode_name == "fp16" {
        model.generator(ctx, reg, max_seq, true)?
    } else if mode_name == "int8" {
        model.generator_int8(ctx, reg, max_seq)?
    } else {
        model.generator_int4(ctx, reg, max_seq, group_size)?
    }
    bench_generator(label, mut gen, prompt.view_of(), gen_len, 3u64, 10u64)?
    gen.close()?
}

fn upload_hf_weight(
    gen: marrow_nn.DecoderGenerator,
    slot: u64,
    st_path: str,
    entries: view Vec<marrow_io.SafeTensorEntry>,
    data_start: u64,
    emap: Map<str, u64>,
    name: str,
) needs { marrow_io.ByteSource, marrow_nn.DecoderInferBackend } fails { marrow_core.MarrowError } {
    let eidx = emap.get(name.clone()) catch {
        _ => fail marrow_core.MarrowError.InvalidArchive { detail: "missing HF tensor ${name}" }
    }
    if entries.get_view(eidx) is .Some(ev) {
        let raw = marrow_io.stream_safetensors_raw_bytes(st_path, data_start, ev)?
        let rows = ev.shape[0u64]
        let cols = if ev.rank > 1u8 { ev.shape[1u64] } else { 1u64 }
        if ev.dtype == marrow_core.DType.Bf16 {
            gen.set_weight_bf16(slot, raw.view_of(), rows, cols)?
            return ()
        }
        let fvals = marrow_io.stream_safetensors_f32(st_path, data_start, ev)?
        gen.set_weight_f32(slot, fvals.view_of())?
        return ()
    }
    fail marrow_core.MarrowError.InvalidArchive { detail: "bad entry index for ${name}" }
}

fn upload_hf_aux(
    gen: marrow_nn.DecoderGenerator,
    layer: u64,
    aux_kind: u32,
    st_path: str,
    entries: view Vec<marrow_io.SafeTensorEntry>,
    data_start: u64,
    emap: Map<str, u64>,
    name: str,
) needs { marrow_io.ByteSource, marrow_nn.DecoderInferBackend } fails { marrow_core.MarrowError } {
    let eidx = emap.get(name.clone()) catch {
        _ => fail marrow_core.MarrowError.InvalidArchive { detail: "missing HF aux ${name}" }
    }
    if entries.get_view(eidx) is .Some(ev) {
        let fvals = marrow_io.stream_safetensors_f32(st_path, data_start, ev)?
        gen.set_layer_aux(layer, aux_kind, fvals.view_of())?
        return ()
    }
    fail marrow_core.MarrowError.InvalidArchive { detail: "bad aux entry for ${name}" }
}

fn run_qwen_hf(qwen_dir: str, gen_len: u64) needs { std.sys.Stdio, std.sys.Fs, marrow_io.ByteSource, marrow_nn.DecoderInferBackend } fails { marrow_core.MarrowError } {
    let cfg_bytes = std.sys.Fs.read("${qwen_dir}/config.json") catch {
        err => fail marrow_core.MarrowError.Io { detail: "read config.json failed: ${std.text.show(err)}" }
    }
    let cfg = marrow_io.parse_hf_config_json(cfg_bytes.view_of())?
    let tok_bytes = std.sys.Fs.read("${qwen_dir}/tokenizer.json") catch {
        err => fail marrow_core.MarrowError.Io { detail: "read tokenizer.json failed: ${std.text.show(err)}" }
    }
    let tok = marrow_tokenizer.Tokenizer.from_json_bytes(tok_bytes.view_of())?
    let st_path = "${qwen_dir}/model.safetensors"
    let (entries, data_start) = marrow_io.inspect_safetensors_streaming(st_path.clone())?
    let emap = Map.new<str, u64>()
    for i in 0u64..entries.len() {
        if entries.get_view(i) is .Some(ev) { emap.insert(ev.name.clone(), i) }
    }
    let prompt_u32 = tok.encode("The capital of France is", false)
    let prompt_ids = Vec.with_capacity<i64>(prompt_u32.len())
    for i in 0u64..prompt_u32.len() { prompt_ids.push(prompt_u32[i].to_i64()) }
    let shape = marrow_nn.DecoderShape {
        depth: cfg.depth, batch: 1u64, seq_len: 128u64,
        dim: cfg.dim, hidden: cfg.hidden,
        heads: cfg.heads, kv_heads: cfg.kv_heads, head_dim: cfg.head_dim,
        vocab: cfg.vocab, eps: cfg.eps, theta: cfg.rope_theta,
        has_qk_norm: cfg.has_qk_norm, has_qkv_bias: cfg.attention_bias,
        tied_lm_head: cfg.tie_word_embeddings,
        rope_scale_type: cfg.rope_scale_type, rope_factor: cfg.rope_factor,
        rope_low_freq_factor: cfg.rope_low_freq_factor, rope_high_freq_factor: cfg.rope_high_freq_factor,
        rope_orig_ctx: cfg.rope_orig_ctx,
        ffn_act: cfg.ffn_act,
        rmsnorm_unit_offset: cfg.rmsnorm_unit_offset,
        attn_logit_softcap: cfg.attn_logit_softcap,
        final_logit_softcap: cfg.final_logit_softcap,
        sliding_window: cfg.sliding_window,
        swa_pattern: cfg.swa_pattern,
        num_experts: cfg.num_experts,
        num_experts_per_tok: cfg.num_experts_per_tok,
        moe_intermediate: cfg.moe_intermediate,
        hybrid_state_dim: cfg.hybrid_state_dim,
    }
    let gen = marrow_nn.DecoderGenerator.from_shape_empty(shape, 128u64, marrow_nn.DecodeMode.Fp16, 0u64)?
    upload_hf_weight(gen, 0u64, st_path.clone(), entries, data_start, emap, "model.embed_tokens.weight")?
    for layer_idx in 0u64..cfg.depth {
        let base = 1u64 + 9u64 * layer_idx
        upload_hf_weight(gen, base, st_path.clone(), entries, data_start, emap, "model.layers.${layer_idx}.input_layernorm.weight")?
        upload_hf_weight(gen, base + 1u64, st_path.clone(), entries, data_start, emap, "model.layers.${layer_idx}.self_attn.q_proj.weight")?
        upload_hf_weight(gen, base + 2u64, st_path.clone(), entries, data_start, emap, "model.layers.${layer_idx}.self_attn.k_proj.weight")?
        upload_hf_weight(gen, base + 3u64, st_path.clone(), entries, data_start, emap, "model.layers.${layer_idx}.self_attn.v_proj.weight")?
        upload_hf_weight(gen, base + 4u64, st_path.clone(), entries, data_start, emap, "model.layers.${layer_idx}.self_attn.o_proj.weight")?
        upload_hf_weight(gen, base + 5u64, st_path.clone(), entries, data_start, emap, "model.layers.${layer_idx}.post_attention_layernorm.weight")?
        upload_hf_weight(gen, base + 6u64, st_path.clone(), entries, data_start, emap, "model.layers.${layer_idx}.mlp.gate_proj.weight")?
        upload_hf_weight(gen, base + 7u64, st_path.clone(), entries, data_start, emap, "model.layers.${layer_idx}.mlp.up_proj.weight")?
        upload_hf_weight(gen, base + 8u64, st_path.clone(), entries, data_start, emap, "model.layers.${layer_idx}.mlp.down_proj.weight")?
        if cfg.has_qk_norm {
            upload_hf_aux(gen, layer_idx, 0u32, st_path.clone(), entries, data_start, emap, "model.layers.${layer_idx}.self_attn.q_norm.weight")?
            upload_hf_aux(gen, layer_idx, 1u32, st_path.clone(), entries, data_start, emap, "model.layers.${layer_idx}.self_attn.k_norm.weight")?
        }
    }
    let last_norm_idx = 1u64 + 9u64 * cfg.depth
    upload_hf_weight(gen, last_norm_idx, st_path.clone(), entries, data_start, emap, "model.norm.weight")?
    if !cfg.tie_word_embeddings {
        upload_hf_weight(gen, last_norm_idx + 1u64, st_path.clone(), entries, data_start, emap, "lm_head.weight")?
    }
    gen.finalize()?
    bench_generator("qwen3_0_6b_hf_fp16", mut gen, prompt_ids.view_of(), gen_len, 2u64, 6u64)?
    gen.close()?
}

fn upload_gguf_weight(
    gen: marrow_nn.DecoderGenerator,
    bytes: [u8],
    info: gguf.Info,
    slot: u64,
    name: str,
    allow_q4k: bool,
) needs { marrow_nn.DecoderInferBackend } fails { marrow_core.MarrowError } {
    let .Some(ti) = gguf.find_tensor(bytes, info, name.clone()) else {
        fail marrow_core.MarrowError.InvalidArchive { detail: "GGUF missing ${name}" }
    }
    let .Some(sp) = gguf.tensor_data_span(info, ti) else {
        fail marrow_core.MarrowError.InvalidArchive { detail: "GGUF span err ${name}" }
    }
    let .Some(raw) = sp.slice(bytes) else {
        fail marrow_core.MarrowError.InvalidArchive { detail: "GGUF slice err ${name}" }
    }
    if allow_q4k && ti.n_dims == 2u32 {
        if ti.elem_type == marrow_io.GGML_TYPE_Q4_K {
            let q4 = marrow_io.gguf_q4_k_to_quant_i4(raw, ti.dims[1u64], ti.dims[0u64])?
            gen.set_weight_i4(slot, q4.packed.view_of(), q4.scales.view_of(), q4.zeros.view_of(), q4.rows, q4.cols, q4.group_size)?
            return ()
        }
        if ti.elem_type == marrow_io.GGML_TYPE_Q4_0 {
            let q4 = marrow_io.gguf_q4_0_to_quant_i4(raw, ti.dims[1u64], ti.dims[0u64])?
            gen.set_weight_i4(slot, q4.packed.view_of(), q4.scales.view_of(), q4.zeros.view_of(), q4.rows, q4.cols, q4.group_size)?
            return ()
        }
        if ti.elem_type == marrow_io.GGML_TYPE_Q8_0 {
            let q8 = marrow_io.gguf_q8_0_to_quant_i8(raw, ti.dims[1u64], ti.dims[0u64])?
            gen.set_weight_i8(slot, q8.qdata.view_of(), q8.scales.view_of(), q8.rows, q8.cols)?
            return ()
        }
        if ti.elem_type == marrow_io.GGML_TYPE_Q5_K || ti.elem_type == marrow_io.GGML_TYPE_Q6_K {
            let numel_q: u64 = ti.dims[0u64] * ti.dims[1u64]
            let fv_q = marrow_io.decode_gguf_raw_to_f32(raw, ti.elem_type, numel_q)?
            let q8 = marrow_core.quantize_int8_per_channel(fv_q.view_of(), ti.dims[1u64], ti.dims[0u64])?
            gen.set_weight_i8(slot, q8.qdata.view_of(), q8.scales.view_of(), q8.rows, q8.cols)?
            return ()
        }
    }
    let numel: u64 = 1u64
    for dim_idx in 0u64..ti.n_dims.to_u64() { numel = numel * ti.dims[dim_idx] }
    let fvals = marrow_io.decode_gguf_raw_to_f32(raw, ti.elem_type, numel)?
    gen.set_weight_f32(slot, fvals.view_of())?
}

fn upload_gguf_aux(
    gen: marrow_nn.DecoderGenerator,
    bytes: [u8],
    info: gguf.Info,
    layer: u64,
    aux_kind: u32,
    name: str,
) needs { marrow_nn.DecoderInferBackend } fails { marrow_core.MarrowError } {
    let .Some(ti) = gguf.find_tensor(bytes, info, name.clone()) else {
        fail marrow_core.MarrowError.InvalidArchive { detail: "GGUF missing aux ${name}" }
    }
    let .Some(sp) = gguf.tensor_data_span(info, ti) else {
        fail marrow_core.MarrowError.InvalidArchive { detail: "GGUF aux span err ${name}" }
    }
    let .Some(raw) = sp.slice(bytes) else {
        fail marrow_core.MarrowError.InvalidArchive { detail: "GGUF aux slice err ${name}" }
    }
    let numel: u64 = 1u64
    for dim_idx in 0u64..ti.n_dims.to_u64() { numel = numel * ti.dims[dim_idx] }
    let fvals = marrow_io.decode_gguf_raw_to_f32(raw, ti.elem_type, numel)?
    gen.set_layer_aux(layer, aux_kind, fvals.view_of())?
}

fn run_qwen_gguf(gguf_path: str, tok_path: str, gen_len: u64) needs { std.sys.Stdio, std.sys.Fs, marrow_io.ByteSource, marrow_nn.DecoderInferBackend } fails { marrow_core.MarrowError } {
    let tok_bytes = std.sys.Fs.read(tok_path) catch {
        err => fail marrow_core.MarrowError.Io { detail: "read tokenizer.json failed: ${std.text.show(err)}" }
    }
    let tok = marrow_tokenizer.Tokenizer.from_json_bytes(tok_bytes.view_of())?
    let prompt_u32 = tok.encode("The capital of France is", false)
    let prompt_ids = Vec.with_capacity<i64>(prompt_u32.len())
    for i in 0u64..prompt_u32.len() { prompt_ids.push(prompt_u32[i].to_i64()) }
    let bytes = std.sys.Fs.read(gguf_path) catch {
        err => fail marrow_core.MarrowError.Io { detail: "read gguf failed: ${std.text.show(err)}" }
    }
    let meta = marrow_io.read_gguf_metadata(bytes.view_of())?
    let info = gguf.inspect(bytes.view_of(), bytes.len())
    let shape = marrow_nn.DecoderShape {
        depth: meta.depth, batch: 1u64, seq_len: 128u64,
        dim: meta.dim, hidden: meta.hidden,
        heads: meta.heads, kv_heads: meta.kv_heads, head_dim: meta.head_dim,
        vocab: meta.vocab, eps: meta.rms_eps, theta: meta.rope_theta,
        has_qk_norm: meta.has_qk_norm, has_qkv_bias: meta.has_qkv_bias,
        tied_lm_head: meta.tied_lm_head,
        rope_scale_type: meta.rope_scale_type, rope_factor: meta.rope_factor,
        rope_low_freq_factor: meta.rope_low_freq_factor,
        rope_high_freq_factor: meta.rope_high_freq_factor, rope_orig_ctx: meta.rope_orig_ctx,
        ffn_act: meta.ffn_act,
        rmsnorm_unit_offset: meta.rmsnorm_unit_offset,
        attn_logit_softcap: meta.attn_logit_softcap,
        final_logit_softcap: meta.final_logit_softcap,
        sliding_window: meta.sliding_window,
        swa_pattern: meta.swa_pattern,
        num_experts: meta.num_experts,
        num_experts_per_tok: meta.num_experts_per_tok,
        moe_intermediate: 0u64,
        hybrid_state_dim: 0u64,
    }
    let gen = marrow_nn.DecoderGenerator.from_shape_empty(shape, 128u64, marrow_nn.DecodeMode.Fp16, 32u64)?
    upload_gguf_weight(gen, bytes.view_of(), info, 0u64, "token_embd.weight", true)?
    for layer_idx in 0u64..meta.depth {
        let base = 1u64 + 9u64 * layer_idx
        upload_gguf_weight(gen, bytes.view_of(), info, base, "blk.${layer_idx}.attn_norm.weight", false)?
        upload_gguf_weight(gen, bytes.view_of(), info, base + 1u64, "blk.${layer_idx}.attn_q.weight", true)?
        upload_gguf_weight(gen, bytes.view_of(), info, base + 2u64, "blk.${layer_idx}.attn_k.weight", true)?
        upload_gguf_weight(gen, bytes.view_of(), info, base + 3u64, "blk.${layer_idx}.attn_v.weight", true)?
        upload_gguf_weight(gen, bytes.view_of(), info, base + 4u64, "blk.${layer_idx}.attn_output.weight", true)?
        upload_gguf_weight(gen, bytes.view_of(), info, base + 5u64, "blk.${layer_idx}.ffn_norm.weight", false)?
        upload_gguf_weight(gen, bytes.view_of(), info, base + 6u64, "blk.${layer_idx}.ffn_gate.weight", true)?
        upload_gguf_weight(gen, bytes.view_of(), info, base + 7u64, "blk.${layer_idx}.ffn_up.weight", true)?
        upload_gguf_weight(gen, bytes.view_of(), info, base + 8u64, "blk.${layer_idx}.ffn_down.weight", true)?
        if meta.has_qk_norm {
            upload_gguf_aux(gen, bytes.view_of(), info, layer_idx, 0u32, "blk.${layer_idx}.attn_q_norm.weight")?
            upload_gguf_aux(gen, bytes.view_of(), info, layer_idx, 1u32, "blk.${layer_idx}.attn_k_norm.weight")?
        }
    }
    let last_norm = 1u64 + 9u64 * meta.depth
    upload_gguf_weight(gen, bytes.view_of(), info, last_norm, "output_norm.weight", false)?
    if !meta.tied_lm_head {
        upload_gguf_weight(gen, bytes.view_of(), info, last_norm + 1u64, "output.weight", true)?
    }
    gen.finalize()?
    bench_generator("qwen3_0_6b_gguf_q4kxl", mut gen, prompt_ids.view_of(), gen_len, 2u64, 6u64)?
    gen.close()?
}

pub fn main() -> u8 needs { std.sys.Stdio, std.sys.Fs, std.sys.Env } {
    let args = std.os.args()
    if args.len() < 1u64 { return 2u8 }
    let cubin = args[0u64].clone()
    provide { marrow_core.Backend.CpuSimd, marrow_cuda.CudaTrainSys, marrow_cuda_nn.DecoderInfer, B4FsSys, B4ByteSource } {
        marrow_cuda.cuda_train_init_path(cubin) catch {
            err => { say("INIT_ERR ${std.text.show(err)}"); return 2u8 }
        }
        let live_before = marrow_cuda.CudaTrainSys.live_allocs()
        let task_name = if args.len() >= 2u64 { args[1u64].clone() } else { "synthetic" }
        let ok = true
        if task_name == "qwen_hf" && args.len() >= 3u64 {
            run_qwen_hf(args[2u64].clone(), 64u64) catch {
                err => { say("ERR ${std.text.show(err)}"); ok = false }
            }
        } else if task_name == "qwen_gguf" && args.len() >= 4u64 {
            run_qwen_gguf(args[2u64].clone(), args[3u64].clone(), 64u64) catch {
                err => { say("ERR ${std.text.show(err)}"); ok = false }
            }
        } else if task_name == "synthetic" && args.len() >= 10u64 {
            run_synthetic(
                args[2u64].clone(),
                parse_u64(args[3u64]),
                parse_u64(args[4u64]),
                parse_u64(args[5u64]),
                parse_u64(args[6u64]),
                parse_u64(args[7u64]),
                parse_u64(args[8u64]),
                64u64,
                128u64,
                args[9u64].clone(),
                if args.len() >= 11u64 { parse_u64(args[10u64]) } else { 0u64 },
            ) catch {
                err => { say("ERR ${std.text.show(err)}"); ok = false }
            }
        } else {
            say("BAD_ARGS")
            return 2u8
        }
        let live_after = marrow_cuda.CudaTrainSys.live_allocs()
        say("LIVE_ALLOCS=${live_after}")
        if !ok || live_after != live_before { return 3u8 }
        0u8
    }
}
"""


def build_runner(blood_bin: str) -> Path:
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    (WORK_DIR / "pkg").mkdir(parents=True, exist_ok=True)
    packages = ["marrow_core", "marrow_autograd", "marrow_optim", "marrow_nn", "marrow_io", "marrow_tokenizer", "marrow_cuda", "marrow_cuda_nn"]
    for package in packages:
        shutil.copytree(REPO_ROOT / "pkg" / package, WORK_DIR / "pkg" / package)
    if (REPO_ROOT / "package.lock").exists():
        shutil.copy2(REPO_ROOT / "package.lock", WORK_DIR / "package.lock")
    members = ",\n".join(f'        "pkg/{package}"' for package in packages)
    (WORK_DIR / "workspace.blood").write_text(
        "Workspace {\n    members: [\n" + members + ',\n        "app",\n    ]\n}\n',
        encoding="utf-8",
    )
    app = WORK_DIR / "app"
    app.mkdir(parents=True, exist_ok=True)
    (app / "fs_shim.c").write_text(fs_shim_source(), encoding="utf-8")
    (app / "package.blood").write_text(
        """Package {
    name: "b4_cuda_gate"
    version: "0.3.12"
    caps: [.Stdio, .Fs, .Env]
    ffi: Ffi {
        symbols: ["b4_fs_*"]
        windows: Link { c_sources: ["fs_shim.c"] }
        linux: Link { c_sources: ["fs_shim.c"] }
        macos: Link { c_sources: ["fs_shim.c"] }
    }
    deps: [
        Dep { name: "marrow_core" }
        Dep { name: "marrow_autograd" }
        Dep { name: "marrow_nn" }
        Dep { name: "marrow_io" }
        Dep { name: "marrow_tokenizer" }
        Dep { name: "marrow_cuda", allow_ffi: true }
        Dep { name: "marrow_cuda_nn" }
        Dep { name: "gguf", source: .Blood }
    ]
}
""",
        encoding="utf-8",
    )
    (app / "main.blood").write_text(driver_source(), encoding="utf-8")
    exe_name = "b4_cuda_gate.exe" if sys.platform == "win32" else "b4_cuda_gate"
    executable = WORK_DIR / exe_name
    subprocess.run(
        [blood_bin, "build", "b4_cuda_gate.main", "--release", "-o", str(executable)],
        cwd=WORK_DIR,
        env=blood_env(),
        check=True,
    )
    return executable


def parse_row(stdout: str) -> dict:
    parsed = {}
    live_allocs = -1
    for line in stdout.splitlines():
        if line.startswith("B4_ROW "):
            parsed = dict(item.split("=", 1) for item in line.split()[1:])
        elif line.startswith("LIVE_ALLOCS="):
            live_allocs = int(line.split("=", 1)[1])
    if not parsed:
        raise RuntimeError(f"Missing B4_ROW in output:\n{stdout}")
    return {
        "label": parsed["label"],
        "weight_bytes": int(parsed["weight_bytes"]),
        "kv_bytes": int(parsed["kv_bytes"]),
        "prefill_ms": float(parsed["prefill_ms"]),
        "sync_tps": float(parsed["sync_tps"]),
        "batch_tps": float(parsed["batch_tps"]),
        "tokens_exact": parsed["tokens_exact"] == "1",
        "live_allocs": live_allocs,
        "hash": int(parsed["hash"]),
    }


def main() -> int:
    if sys.platform != "win32" or not CUBIN_PATH.exists():
        print("Phase B4 CUDA gate requires Windows RTX 3060 and build/marrow_cuda_train_ops.cubin.")
        return 2
    blood_bin = find_blood_bin()
    executable = build_runner(blood_bin)
    configs = [
        ("llama_4l_d512_fp16", ["synthetic", "llama_4l_d512_fp16", "4", "512", "1536", "8", "4", "8192", "fp16", "0"]),
        ("llama_8l_d768_fp16", ["synthetic", "llama_8l_d768_fp16", "8", "768", "2048", "12", "4", "8192", "fp16", "0"]),
        ("llama_12l_d1024_fp16", ["synthetic", "llama_12l_d1024_fp16", "12", "1024", "2816", "16", "4", "8192", "fp16", "0"]),
        ("llama_12l_d1024_int8", ["synthetic", "llama_12l_d1024_int8", "12", "1024", "2816", "16", "4", "8192", "int8", "0"]),
        ("llama_12l_d1024_int4_g64", ["synthetic", "llama_12l_d1024_int4_g64", "12", "1024", "2816", "16", "4", "8192", "int4", "64"]),
    ]
    qwen_dir = find_qwen3_dir()
    gguf_path = find_gguf_path()
    if qwen_dir is not None:
        configs.append(("qwen3_0_6b_hf_fp16", ["qwen_hf", str(qwen_dir)]))
        if gguf_path is not None:
            configs.append(("qwen3_0_6b_gguf_q4kxl", ["qwen_gguf", str(gguf_path), str(qwen_dir / "tokenizer.json")]))

    rows: list[dict] = []
    all_pass = True
    for name, cli_args in configs:
        completed = subprocess.run(
            [str(executable), str(CUBIN_PATH), *cli_args],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            print(f"[FAIL] {name}: rc={completed.returncode}\n{completed.stdout}\n{completed.stderr}")
            all_pass = False
            continue
        row = parse_row(completed.stdout)
        rows.append(row)
        ok = row["tokens_exact"] and row["live_allocs"] == 0
        if not ok:
            all_pass = False
        print(
            f"[{'PASS' if ok else 'FAIL'}] {row['label']:26s} | w={row['weight_bytes']/1e6:7.2f} MB | "
            f"prefill={row['prefill_ms']:6.3f} ms | sync={row['sync_tps']:7.2f} tok/s | "
            f"batch={row['batch_tps']:7.2f} tok/s | exact={row['tokens_exact']} live={row['live_allocs']}"
        )

    receipt = {
        "platform": platform.platform(),
        "gpu": "NVIDIA GeForce RTX 3060",
        "overall_pass": all_pass and len(rows) == len(configs),
        "rows": rows,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\nPhase B4 overall_pass={receipt['overall_pass']} (saved {OUT_JSON})")
    return 0 if receipt["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
