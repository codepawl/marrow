"""Phase B1 real HF & GGUF LLM verification gate (Windows CUDA + swage, macOS Metal).

Checks:
  1. PyTorch/HF reference on Qwen3-0.6B (prompt: "The capital of France is", 16 greedy tokens).
  2. marrow_tokenizer token ID parity vs HF AutoTokenizer (100%).
  3. Marrow Qwen3-0.6B streaming BF16 safetensors -> marrow_cuda (Win) / marrow_metal (Mac) DecodeMode.Fp16:
     exact greedy token parity vs PyTorch, prefill ms, decode tok/s, live_allocs == 0.
  4. Marrow Qwen3-0.6B via marrow_swage (Win only when swage_native.dll available):
     BF16 parity check + NF4 (quant_mode=1) & NF4+quant_lm_head throughput.
  5. Marrow real GGUF Q4_K_XL (Qwen3-0.6B-UD-Q4_K_XL.gguf: F32/Q4_K/Q5_K/Q6_K/IQ4_XS):
     native metadata + Q4_K lossless i4 + Q5_K/Q6_K/IQ4_XS decode -> coherent output containing "Paris",
     live_allocs == 0.
"""
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = REPO_ROOT / "build" / "b1_gate"
RESULTS_DIR = REPO_ROOT / "results"
PROMPT_TEXT = "The capital of France is"
GEN_TOKENS = 16


def find_blood_bin() -> str:
    env_bin = os.environ.get("BLOOD_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    if sys.platform == "win32":
        for cand in Path(os.environ.get("BLOOD_TOOLS_DIR", ".")).glob("blood-0.0.30/bin/blood.exe"):
            return str(cand)
        win_alt = Path("D:" + os.sep) / "tools" / "blood-0.0.30" / "bin" / "blood.exe"
        if win_alt.exists():
            return str(win_alt)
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
        llvm_bin = os.environ.get("MARROW_LLVM_BIN", str(Path("D:" + os.sep) / "tools" / "llvm-21.1.8" / "bin"))
        blood_dir = str(Path(find_blood_bin()).parent)
        env["PATH"] = f"{blood_dir};{llvm_bin};{env.get('PATH', '')}"
        env["BLOOD_CC"] = os.path.join(llvm_bin, "clang.exe")
        env["BLOOD_TOOLCHAIN"] = "local"
        env["MARROW_CUDA_CUBIN"] = str(REPO_ROOT / "build" / "marrow_cuda_train_ops.cubin")
    else:
        hb_bin = os.path.join(os.sep, "opt", "homebrew", "bin")
        local_bin = str(Path.home() / ".local" / "bin")
        env["PATH"] = f"{hb_bin}:{local_bin}:{env.get('PATH', '')}"
    return env


def find_qwen3_dir() -> Path | None:
    env_dir = os.environ.get("MARROW_QWEN3_DIR")
    if env_dir and (Path(env_dir) / "model.safetensors").is_file():
        return Path(env_dir)
    roots = [
        REPO_ROOT / "build" / "hf_cache",
        Path.home() / ".cache" / "marrow_hf",
        Path.home() / ".cache" / "models" / "hf_marrow",
        Path.home() / ".cache" / "huggingface" / "hub",
    ]
    if sys.platform == "win32":
        roots.append(Path("D:" + os.sep) / "cold" / "swage-hf-cache")
    for root in roots:
        if not root.exists():
            continue
        for match in root.glob("**/Qwen--Qwen3-0.6B/*/model.safetensors"):
            return match.parent
        for match in root.glob("**/Qwen3-0.6B/model.safetensors"):
            return match.parent
    return None


def find_gguf_path() -> Path | None:
    env_p = os.environ.get("MARROW_GGUF_PATH")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    roots = [
        REPO_ROOT / "build" / "hf_cache",
        Path.home() / ".cache" / "marrow_hf",
        Path.home() / ".cache" / "models" / "hf_marrow",
        Path.home() / ".cache" / "huggingface" / "hub",
    ]
    if sys.platform == "win32":
        roots.append(Path("D:" + os.sep) / "cold" / "swage-hf-cache")
    for root in roots:
        if not root.exists():
            continue
        for match in root.glob("**/Qwen3-0.6B-UD-Q4_K_XL.gguf"):
            return match
    return None


def find_swage_lib() -> Path | None:
    if sys.platform == "darwin":
        return None
    env_p = os.environ.get("SWAGE_NATIVE_LIB")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    lib_name = "swage_native.dll" if sys.platform == "win32" else "libswage_native.so"
    for cand in (
        Path.home() / "Documents" / "swage" / "build" / "native" / lib_name,
        Path.home() / ".cache" / "swage" / "native" / lib_name,
    ):
        if cand.is_file():
            return cand
    return None


def compute_pytorch_reference(qwen_dir: Path) -> dict:
    ref_cache = WORK_DIR / "qwen3_ref.json"
    if ref_cache.is_file():
        try:
            cached = json.loads(ref_cache.read_text(encoding="utf-8"))
            if cached.get("prompt") == PROMPT_TEXT and len(cached.get("gen_tokens_bf16", [])) == GEN_TOKENS:
                return cached
        except Exception:
            pass
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        print(f"[ref] PyTorch/transformers unavailable ({exc}), using empty ref")
        return {"prompt": PROMPT_TEXT, "prompt_ids": [], "gen_tokens_bf16": [], "gen_tokens_fp16": [], "text_bf16": ""}

    tok = AutoTokenizer.from_pretrained(str(qwen_dir), local_files_only=True)
    prompt_ids = tok.encode(PROMPT_TEXT, add_special_tokens=False)
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    out = {
        "prompt": PROMPT_TEXT,
        "device": dev,
        "prompt_ids": [int(x) for x in prompt_ids],
    }
    for dt_name, dt in (("bf16", torch.bfloat16), ("fp16", torch.float16)):
        model = AutoModelForCausalLM.from_pretrained(str(qwen_dir), dtype=dt, local_files_only=True).to(dev).eval()
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
        gen = []
        margins = []
        with torch.no_grad():
            prefill_out = model(input_ids=inp, use_cache=True)
            past = prefill_out.past_key_values
            logits = prefill_out.logits[0, -1].float()
            for _ in range(GEN_TOKENS):
                top2 = torch.topk(logits, 2)
                nid = int(top2.indices[0].item())
                margins.append(float((top2.values[0] - top2.values[1]).item()))
                gen.append(nid)
                step = model(input_ids=torch.tensor([[nid]], dtype=torch.long, device=dev), past_key_values=past, use_cache=True)
                past = step.past_key_values
                logits = step.logits[0, -1].float()
        out[f"gen_tokens_{dt_name}"] = gen
        out[f"margins_{dt_name}"] = margins
        out[f"text_{dt_name}"] = tok.decode(gen, skip_special_tokens=False)
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    ref_cache.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def build_b1_driver(blood_bin: str) -> Path:
    ws_dir = WORK_DIR / "ws"
    if ws_dir.exists():
        shutil.rmtree(ws_dir)
    (ws_dir / "pkg").mkdir(parents=True, exist_ok=True)
    is_mac = sys.platform == "darwin"
    pkgs = ["marrow_core", "marrow_autograd", "marrow_optim", "marrow_nn", "marrow_io", "marrow_tokenizer"]
    if is_mac:
        pkgs.extend(["marrow_metal", "marrow_metal_nn"])
    else:
        pkgs.extend(["marrow_cuda", "marrow_cuda_nn", "marrow_swage"])
    for name in pkgs:
        shutil.copytree(REPO_ROOT / "pkg" / name, ws_dir / "pkg" / name)
    if (REPO_ROOT / "package.lock").exists():
        shutil.copy2(REPO_ROOT / "package.lock", ws_dir / "package.lock")

    app = ws_dir / "app"
    app.mkdir(parents=True, exist_ok=True)
    (app / "fs_shim.c").write_text(
        '''#ifdef _WIN32
#define _CRT_SECURE_NO_WARNINGS
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static FILE* b1_open(const uint8_t* p, uint64_t n) {
    char buf[2048];
    if (n == 0 || n >= sizeof(buf)) return NULL;
    memcpy(buf, p, (size_t)n);
    buf[n] = '\\0';
    return fopen(buf, "rb");
}

uint64_t b1_fs_file_size(const uint8_t* p, uint64_t n) {
    FILE* f = b1_open(p, n);
    if (!f) return 0;
#ifdef _WIN32
    _fseeki64(f, 0, SEEK_END);
    int64_t sz = _ftelli64(f);
#else
    fseeko(f, 0, SEEK_END);
    int64_t sz = (int64_t)ftello(f);
#endif
    fclose(f);
    return sz > 0 ? (uint64_t)sz : 0;
}

int32_t b1_fs_pread_bytes(const uint8_t* p, uint64_t n, uint64_t off, uint8_t* dst, uint64_t cnt) {
    if (cnt == 0) return 0;
    FILE* f = b1_open(p, n);
    if (!f) return -1;
#ifdef _WIN32
    if (_fseeki64(f, (int64_t)off, SEEK_SET) != 0) { fclose(f); return -2; }
#else
    if (fseeko(f, (off_t)off, SEEK_SET) != 0) { fclose(f); return -2; }
#endif
    size_t got = fread(dst, 1, (size_t)cnt, f);
    fclose(f);
    return got == (size_t)cnt ? 0 : -3;
}

int32_t b1_fs_pread_f32(const uint8_t* p, uint64_t n, uint64_t off, float* dst, uint64_t numel) {
    if (numel == 0) return 0;
    FILE* f = b1_open(p, n);
    if (!f) return -1;
#ifdef _WIN32
    if (_fseeki64(f, (int64_t)off, SEEK_SET) != 0) { fclose(f); return -2; }
#else
    if (fseeko(f, (off_t)off, SEEK_SET) != 0) { fclose(f); return -2; }
#endif
    size_t got = fread(dst, sizeof(float), (size_t)numel, f);
    fclose(f);
    return got == (size_t)numel ? 0 : -3;
}
''',
        encoding="utf-8",
    )

    if is_mac:
        deps_block = (
            '        Dep { name: "marrow_core" }\n'
            '        Dep { name: "marrow_nn" }\n'
            '        Dep { name: "marrow_io" }\n'
            '        Dep { name: "marrow_tokenizer" }\n'
            '        Dep { name: "marrow_metal", allow_ffi: true }\n'
            '        Dep { name: "marrow_metal_nn" }\n'
            '        Dep { name: "gguf", source: .Blood }\n'
        )
        backend_mod = "marrow_metal"
        backend_nn = "marrow_metal_nn"
        backend_sys = "MetalTrainSys"
        backend_init = "let _irc = marrow_metal.MetalTrainSys.init()\n"
        swage_section = ""
        ws_members = '        "pkg/marrow_metal",\n        "pkg/marrow_metal_nn",\n'
    else:
        deps_block = (
            '        Dep { name: "marrow_core" }\n'
            '        Dep { name: "marrow_nn" }\n'
            '        Dep { name: "marrow_io" }\n'
            '        Dep { name: "marrow_tokenizer" }\n'
            '        Dep { name: "marrow_cuda", allow_ffi: true }\n'
            '        Dep { name: "marrow_cuda_nn" }\n'
            '        Dep { name: "marrow_swage", allow_ffi: true }\n'
            '        Dep { name: "gguf", source: .Blood }\n'
        )
        backend_mod = "marrow_cuda"
        backend_nn = "marrow_cuda_nn"
        backend_sys = "CudaTrainSys"
        backend_init = 'let cubin_b = std.bytes.of_str(cubin_path)\nlet _irc = marrow_cuda.CudaTrainSys.init(cubin_b.view_of(), cubin_b.len())\n'
        ws_members = '        "pkg/marrow_cuda",\n        "pkg/marrow_cuda_nn",\n        "pkg/marrow_swage",\n'
        swage_section = '''
fn swage_upload_one(
    sess: marrow_swage.SwageSession,
    slot: i32,
    st_path: str,
    entries: view Vec<marrow_io.SafeTensorEntry>,
    data_start: u64,
    emap: Map<str, u64>,
    name: str,
) -> bool needs { std.sys.Stdio, marrow_io.ByteSource, marrow_swage.SwageSys } {
    let eidx = emap.get(name.clone()) catch { _ => { say("SWAGE missing ${name}"); return false } }
    if entries.get_view(eidx) is .Some(ev) {
        let raw = marrow_io.stream_safetensors_raw_bytes(st_path, data_start, ev) catch {
            err => { say("SWAGE stream err ${name}: ${std.text.show(err)}"); return false }
        }
        let count = (raw.len() / 2u64).to_i32()
        sess.load_tensor(slot, raw.view_of(), count, 0i32, 2i32) catch {
            err => { say("SWAGE load err slot=${slot} ${name}: ${std.text.show(err)}"); return false }
        }
        return true
    }
    false
}

fn run_swage_hf(
    st_path: str,
    cfg: view marrow_io.HfConfig,
    entries: view Vec<marrow_io.SafeTensorEntry>,
    data_start: u64,
    emap: Map<str, u64>,
    prompt_ids: [i32],
    gen_n: u64,
    quant_mode: i32,
    quant_lm_head: i32,
    lib_path: str,
    label: str,
) -> bool needs { std.sys.Stdio, B1FsSys, marrow_io.ByteSource, marrow_swage.SwageSys } {
    let choice = marrow_swage.resolve_lm_backend("auto", lib_path, "marrow_cuda")
    if !choice.loaded {
        say("SWAGE ${label} SKIPPED reason=${choice.reason}")
        return false
    }
    let scfg = [
        cfg.dim.to_i32(), cfg.heads.to_i32(), cfg.kv_heads.to_i32(),
        cfg.hidden.to_i32(), cfg.vocab.to_i32(), cfg.depth.to_i32(),
        if cfg.attention_bias { 1i32 } else { 0i32 },
        quant_lm_head,
    ]
    let max_seq: i32 = 128i32
    let sess = marrow_swage.SwageSession.create(
        scfg, quant_mode, cfg.eps, cfg.rope_theta, 0.0f32, max_seq,
        if cfg.tie_word_embeddings { 1i32 } else { 0i32 },
        cfg.head_dim.to_i32(),
        if cfg.has_qk_norm { 1i32 } else { 0i32 },
        cfg.vocab,
    ) catch {
        err => { say("SWAGE ${label} CREATE_ERR ${std.text.show(err)}"); return false }
    }
    let slot: i32 = 0i32
    let ok = swage_upload_one(sess, slot, st_path.clone(), entries, data_start, emap, "model.embed_tokens.weight")
    slot += 1i32
    for layer_idx in 0u64..cfg.depth {
        if !ok { break }
        if ok { ok = swage_upload_one(sess, slot, st_path.clone(), entries, data_start, emap, "model.layers.${layer_idx}.input_layernorm.weight"); slot += 1i32 }
        if ok { ok = swage_upload_one(sess, slot, st_path.clone(), entries, data_start, emap, "model.layers.${layer_idx}.self_attn.q_proj.weight"); slot += 1i32 }
        if cfg.has_qk_norm && ok { ok = swage_upload_one(sess, slot, st_path.clone(), entries, data_start, emap, "model.layers.${layer_idx}.self_attn.q_norm.weight"); slot += 1i32 }
        if ok { ok = swage_upload_one(sess, slot, st_path.clone(), entries, data_start, emap, "model.layers.${layer_idx}.self_attn.k_proj.weight"); slot += 1i32 }
        if cfg.has_qk_norm && ok { ok = swage_upload_one(sess, slot, st_path.clone(), entries, data_start, emap, "model.layers.${layer_idx}.self_attn.k_norm.weight"); slot += 1i32 }
        if ok { ok = swage_upload_one(sess, slot, st_path.clone(), entries, data_start, emap, "model.layers.${layer_idx}.self_attn.v_proj.weight"); slot += 1i32 }
        if ok { ok = swage_upload_one(sess, slot, st_path.clone(), entries, data_start, emap, "model.layers.${layer_idx}.self_attn.o_proj.weight"); slot += 1i32 }
        if ok { ok = swage_upload_one(sess, slot, st_path.clone(), entries, data_start, emap, "model.layers.${layer_idx}.post_attention_layernorm.weight"); slot += 1i32 }
        if ok { ok = swage_upload_one(sess, slot, st_path.clone(), entries, data_start, emap, "model.layers.${layer_idx}.mlp.gate_proj.weight"); slot += 1i32 }
        if ok { ok = swage_upload_one(sess, slot, st_path.clone(), entries, data_start, emap, "model.layers.${layer_idx}.mlp.up_proj.weight"); slot += 1i32 }
        if ok { ok = swage_upload_one(sess, slot, st_path.clone(), entries, data_start, emap, "model.layers.${layer_idx}.mlp.down_proj.weight"); slot += 1i32 }
    }
    if ok { ok = swage_upload_one(sess, slot, st_path.clone(), entries, data_start, emap, "model.norm.weight"); slot += 1i32 }
    if !cfg.tie_word_embeddings && ok { ok = swage_upload_one(sess, slot, st_path.clone(), entries, data_start, emap, "lm_head.weight"); slot += 1i32 }
    if !ok { sess.close(); return false }
    sess.check_base() catch {
        err => { say("SWAGE ${label} CHECK_BASE_ERR ${std.text.show(err)}"); sess.close(); return false }
    }
    let logits = Vec.with_capacity<f32>(cfg.vocab)
    for _i in 0u64..cfg.vocab { logits.push(0.0f32) }
    let t0 = std.perf.now_ns()
    sess.prefill(prompt_ids, mut logits.view_of_mut()) catch {
        err => { say("SWAGE ${label} PREFILL_ERR ${std.text.show(err)}"); sess.close(); return false }
    }
    let t1 = std.perf.now_ns()
    let best_id: u64 = 0u64
    let best_v = logits[0u64]
    for vi in 1u64..cfg.vocab {
        if logits[vi] > best_v { best_v = logits[vi]; best_id = vi }
    }
    let gen = Vec.with_capacity<i32>(gen_n)
    gen.push(best_id.to_i32())
    let cur_tok = best_id.to_i32()
    for _step in 1u64..gen_n {
        let nxt = sess.decode_greedy(cur_tok) catch {
            err => { say("SWAGE ${label} DECODE_ERR ${std.text.show(err)}"); sess.close(); return false }
        }
        gen.push(nxt)
        cur_tok = nxt
    }
    let plen_i32 = prompt_ids.len().to_i32()
    sess.kv_truncate(plen_i32) catch {
        err => { say("SWAGE ${label} TRUNC_ERR ${std.text.show(err)}"); sess.close(); return false }
    }
    let wtok = best_id.to_i32()
    for _w in 0u64..2u64 {
        let nxt = sess.decode_greedy(wtok) catch {
            err => { say("SWAGE ${label} WARM_ERR ${std.text.show(err)}"); sess.close(); return false }
        }
        wtok = nxt
    }
    let bench_n: u64 = 64u64
    let td0 = std.perf.now_ns()
    for _step in 0u64..bench_n {
        let nxt = sess.decode_greedy(wtok) catch {
            err => { say("SWAGE ${label} BENCH_ERR ${std.text.show(err)}"); sess.close(); return false }
        }
        wtok = nxt
    }
    let td1 = std.perf.now_ns()
    let pref_ms = (t1 - t0).to_f64() / 1.0e6f64
    let dec_s = (td1 - td0).to_f64() / 1.0e9f64
    let tps = if dec_s > 0.0f64 { bench_n.to_f64() / dec_s } else { 0.0f64 }
    let ps = ""; std.text.push_f64(mut ps, pref_ms, 2u8)
    let ts = ""; std.text.push_f64(mut ts, tps, 2u8)
    let gs = ""
    for i in 0u64..gen.len() {
        if i > 0u64 { gs = "${gs}," }
        gs = "${gs}${gen[i]}"
    }
    say("SWAGE ${label} OK prefill_ms=${ps} decode_tps=${ts} tokens=${gs}")
    sess.close()
    true
}
'''

    (app / "package.blood").write_text(
        'Package {\n'
        '    name: "b1_llm"\n'
        '    version: "0.1.0"\n'
        '    caps: [.Stdio, .Fs, .Env]\n'
        '    ffi: Ffi {\n'
        '        symbols: ["b1_fs_*"]\n'
        '        windows: Link { c_sources: ["fs_shim.c"] }\n'
        '        linux: Link { c_sources: ["fs_shim.c"] }\n'
        '        macos: Link { c_sources: ["fs_shim.c"] }\n'
        '    }\n'
        f'    deps: [\n{deps_block}    ]\n'
        '}\n',
        encoding="utf-8",
    )

    swage_call = "" if is_mac else '''
    if !swage_lib.is_empty() {
        let p_i32 = Vec.with_capacity<i32>(prompt_ids.len())
        for i in 0u64..prompt_ids.len() { p_i32.push(prompt_ids[i].to_i32()) }
        provide { marrow_swage.SwageSys } {
            let _r0 = run_swage_hf(st_path.clone(), cfg, entries, data_start, emap, p_i32.view_of(), gen_n, 0i32, 0i32, swage_lib.clone(), "bf16")
            let _r1 = run_swage_hf(st_path.clone(), cfg, entries, data_start, emap, p_i32.view_of(), gen_n, 1i32, 0i32, swage_lib.clone(), "nf4")
            let _r2 = run_swage_hf(st_path.clone(), cfg, entries, data_start, emap, p_i32.view_of(), gen_n, 1i32, 1i32, swage_lib.clone(), "nf4_qlm")
        }
    }
'''

    (app / "main.blood").write_text(
        f'''namespace b1_llm

extern service B1FsSys {{
    fn file_size(@ptr path_ptr: [u8], path_len: u64) -> u64 = "b1_fs_file_size"
    fn pread_bytes(@ptr path_ptr: [u8], path_len: u64, offset: u64, @ptr mut dst: [u8], count: u64) -> i32 = "b1_fs_pread_bytes"
    fn pread_f32(@ptr path_ptr: [u8], path_len: u64, offset: u64, @ptr mut dst: [f32], numel: u64) -> i32 = "b1_fs_pread_f32"
}}

layer B1ByteSource: marrow_io.ByteSource needs {{ B1FsSys }} {{
    fn file_size(path: str) -> u64 {{
        let pb = std.bytes.of_str(path)
        B1FsSys.file_size(pb.view_of(), pb.len())
    }}
    fn pread_bytes(path: str, off: u64, mut dst: [u8]) -> bool {{
        let pb = std.bytes.of_str(path)
        B1FsSys.pread_bytes(pb.view_of(), pb.len(), off, mut dst, dst.len()) == 0i32
    }}
    fn pread_f32(path: str, off: u64, mut dst: [f32]) -> bool {{
        let pb = std.bytes.of_str(path)
        B1FsSys.pread_f32(pb.view_of(), pb.len(), off, mut dst, dst.len()) == 0i32
    }}
}}

fn say(s: str) needs {{ std.sys.Stdio }} {{ std.sys.Stdio.write_out("${{s}}\\n") catch {{ _ => {{}} }} }}

fn format_ids(ids: [i64]) -> str {{
    let out = ""
    for i in 0u64..ids.len() {{
        if i > 0u64 {{ out = "${{out}}," }}
        out = "${{out}}${{ids[i]}}"
    }}
    out
}}

fn format_u32_ids(ids: [u32]) -> str {{
    let out = ""
    for i in 0u64..ids.len() {{
        if i > 0u64 {{ out = "${{out}}," }}
        out = "${{out}}${{ids[i]}}"
    }}
    out
}}

fn upload_hf_weight(
    gen: marrow_nn.DecoderGenerator,
    slot: u64,
    st_path: str,
    entries: view Vec<marrow_io.SafeTensorEntry>,
    data_start: u64,
    emap: Map<str, u64>,
    name: str,
) needs {{ marrow_io.ByteSource, marrow_nn.DecoderInferBackend }} fails {{ marrow_core.MarrowError }} {{
    let eidx = emap.get(name.clone()) catch {{
        _ => fail marrow_core.MarrowError.InvalidArchive {{ detail: "missing HF tensor ${{name}}" }}
    }}
    if entries.get_view(eidx) is .Some(ev) {{
        let raw = marrow_io.stream_safetensors_raw_bytes(st_path, data_start, ev)?
        let rows = ev.shape[0u64]
        let cols = if ev.rank > 1u8 {{ ev.shape[1u64] }} else {{ 1u64 }}
        if ev.dtype == marrow_core.DType.Bf16 {{
            gen.set_weight_bf16(slot, raw.view_of(), rows, cols)?
            return ()
        }}
        let fv = marrow_io.stream_safetensors_f32(st_path, data_start, ev)?
        gen.set_weight_f32(slot, fv.view_of())?
        return ()
    }}
    fail marrow_core.MarrowError.InvalidArchive {{ detail: "bad entry index for ${{name}}" }}
}}

fn upload_hf_aux(
    gen: marrow_nn.DecoderGenerator,
    layer: u64,
    aux_kind: u32,
    st_path: str,
    entries: view Vec<marrow_io.SafeTensorEntry>,
    data_start: u64,
    emap: Map<str, u64>,
    name: str,
) needs {{ marrow_io.ByteSource, marrow_nn.DecoderInferBackend }} fails {{ marrow_core.MarrowError }} {{
    let eidx = emap.get(name.clone()) catch {{
        _ => fail marrow_core.MarrowError.InvalidArchive {{ detail: "missing HF aux ${{name}}" }}
    }}
    if entries.get_view(eidx) is .Some(ev) {{
        let fv = marrow_io.stream_safetensors_f32(st_path, data_start, ev)?
        gen.set_layer_aux(layer, aux_kind, fv.view_of())?
        return ()
    }}
    fail marrow_core.MarrowError.InvalidArchive {{ detail: "bad aux entry for ${{name}}" }}
}}

fn run_hf_gpu(
    st_path: str,
    cfg: view marrow_io.HfConfig,
    entries: view Vec<marrow_io.SafeTensorEntry>,
    data_start: u64,
    emap: Map<str, u64>,
    prompt_ids: [i64],
    gen_n: u64,
    tok: view marrow_tokenizer.Tokenizer,
) -> bool needs {{ std.sys.Stdio, marrow_io.ByteSource, marrow_nn.DecoderInferBackend }} {{
    let shape = marrow_nn.DecoderShape {{
        depth: cfg.depth, batch: 1u64, seq_len: 128u64,
        dim: cfg.dim, hidden: cfg.hidden,
        heads: cfg.heads, kv_heads: cfg.kv_heads, head_dim: cfg.head_dim,
        vocab: cfg.vocab, eps: cfg.eps, theta: cfg.rope_theta,
        has_qk_norm: cfg.has_qk_norm, has_qkv_bias: cfg.attention_bias,
        tied_lm_head: cfg.tie_word_embeddings,
        rope_scale_type: cfg.rope_scale_type, rope_factor: cfg.rope_factor,
        rope_low_freq_factor: cfg.rope_low_freq_factor, rope_high_freq_factor: cfg.rope_high_freq_factor,
        rope_orig_ctx: cfg.rope_orig_ctx,
        ffn_act: cfg.ffn_act, rmsnorm_unit_offset: cfg.rmsnorm_unit_offset,
        attn_logit_softcap: cfg.attn_logit_softcap, final_logit_softcap: cfg.final_logit_softcap,
        sliding_window: cfg.sliding_window, swa_pattern: cfg.swa_pattern,
        num_experts: cfg.num_experts, num_experts_per_tok: cfg.num_experts_per_tok,
        moe_intermediate: cfg.moe_intermediate, hybrid_state_dim: cfg.hybrid_state_dim,
    }}
    let g = marrow_nn.DecoderGenerator.from_shape_empty(shape, 128u64, marrow_nn.DecodeMode.Fp16, 0u64) catch {{
        err => {{ say("HF_GPU CREATE_ERR ${{std.text.show(err)}}"); return false }}
    }}
    try {{
        upload_hf_weight(g, 0u64, st_path.clone(), entries, data_start, emap, "model.embed_tokens.weight")?
        for layer_idx in 0u64..cfg.depth {{
            let base = 1u64 + 9u64 * layer_idx
            upload_hf_weight(g, base, st_path.clone(), entries, data_start, emap, "model.layers.${{layer_idx}}.input_layernorm.weight")?
            upload_hf_weight(g, base + 1u64, st_path.clone(), entries, data_start, emap, "model.layers.${{layer_idx}}.self_attn.q_proj.weight")?
            upload_hf_weight(g, base + 2u64, st_path.clone(), entries, data_start, emap, "model.layers.${{layer_idx}}.self_attn.k_proj.weight")?
            upload_hf_weight(g, base + 3u64, st_path.clone(), entries, data_start, emap, "model.layers.${{layer_idx}}.self_attn.v_proj.weight")?
            upload_hf_weight(g, base + 4u64, st_path.clone(), entries, data_start, emap, "model.layers.${{layer_idx}}.self_attn.o_proj.weight")?
            upload_hf_weight(g, base + 5u64, st_path.clone(), entries, data_start, emap, "model.layers.${{layer_idx}}.post_attention_layernorm.weight")?
            upload_hf_weight(g, base + 6u64, st_path.clone(), entries, data_start, emap, "model.layers.${{layer_idx}}.mlp.gate_proj.weight")?
            upload_hf_weight(g, base + 7u64, st_path.clone(), entries, data_start, emap, "model.layers.${{layer_idx}}.mlp.up_proj.weight")?
            upload_hf_weight(g, base + 8u64, st_path.clone(), entries, data_start, emap, "model.layers.${{layer_idx}}.mlp.down_proj.weight")?
            if cfg.has_qk_norm {{
                upload_hf_aux(g, layer_idx, 0u32, st_path.clone(), entries, data_start, emap, "model.layers.${{layer_idx}}.self_attn.q_norm.weight")?
                upload_hf_aux(g, layer_idx, 1u32, st_path.clone(), entries, data_start, emap, "model.layers.${{layer_idx}}.self_attn.k_norm.weight")?
            }}
        }}
        let last_norm_idx = 1u64 + 9u64 * cfg.depth
        upload_hf_weight(g, last_norm_idx, st_path.clone(), entries, data_start, emap, "model.norm.weight")?
        if !cfg.tie_word_embeddings {{
            upload_hf_weight(g, last_norm_idx + 1u64, st_path.clone(), entries, data_start, emap, "lm_head.weight")?
        }}
        g.finalize()?
        let t0 = std.perf.now_ns()
        let first_id = g.step_greedy(prompt_ids)?
        let t1 = std.perf.now_ns()
        let gen = Vec.with_capacity<i64>(gen_n)
        let gen_u = Vec.with_capacity<u32>(gen_n)
        gen.push(first_id)
        gen_u.push(first_id.to_u32())
        let current_tok = first_id
        let td0 = std.perf.now_ns()
        for _step in 1u64..gen_n {{
            let next_tok = g.step_greedy([current_tok])?
            gen.push(next_tok)
            gen_u.push(next_tok.to_u32())
            current_tok = next_tok
        }}
        let td1 = std.perf.now_ns()
        let pref_ms = (t1 - t0).to_f64() / 1.0e6f64
        let dec_s = (td1 - td0).to_f64() / 1.0e9f64
        let tps = if dec_s > 0.0f64 {{ (gen_n - 1u64).to_f64() / dec_s }} else {{ 0.0f64 }}
        let ps = ""; std.text.push_f64(mut ps, pref_ms, 2u8)
        let ts = ""; std.text.push_f64(mut ts, tps, 2u8)
        let text = tok.decode(gen_u.view_of(), false)
        say("HF_GPU OK prefill_ms=${{ps}} decode_tps=${{ts}} w_bytes=${{g.weight_bytes()}} kv_bytes=${{g.kv_bytes()}} tokens=${{format_ids(gen.view_of())}}")
        say("HF_GPU TEXT=${{text}}")
        g.close()?
        return true
    }} catch {{
        err => {{
            say("HF_GPU ERR ${{std.text.show(err)}}")
            g.close() catch {{ _ => {{}} }}
            return false
        }}
    }}
}}

fn upload_gguf_weight(
    g: marrow_nn.DecoderGenerator,
    bytes: [u8],
    info: gguf.Info,
    slot: u64,
    name: str,
    allow_q4k: bool,
) needs {{ marrow_nn.DecoderInferBackend }} fails {{ marrow_core.MarrowError }} {{
    let .Some(ti) = gguf.find_tensor(bytes, info, name.clone()) else {{
        fail marrow_core.MarrowError.InvalidArchive {{ detail: "GGUF missing ${{name}}" }}
    }}
    let .Some(sp) = gguf.tensor_data_span(info, ti) else {{
        fail marrow_core.MarrowError.InvalidArchive {{ detail: "GGUF span err ${{name}}" }}
    }}
    let .Some(raw) = sp.slice(bytes) else {{
        fail marrow_core.MarrowError.InvalidArchive {{ detail: "GGUF slice err ${{name}}" }}
    }}
    if allow_q4k && ti.n_dims == 2u32 {{
        if ti.elem_type == marrow_io.GGML_TYPE_Q4_K {{
            let q4 = marrow_io.gguf_q4_k_to_quant_i4(raw, ti.dims[1u64], ti.dims[0u64])?
            g.set_weight_i4(slot, q4.packed.view_of(), q4.scales.view_of(), q4.zeros.view_of(), q4.rows, q4.cols, q4.group_size)?
            return ()
        }}
        if ti.elem_type == marrow_io.GGML_TYPE_Q4_0 {{
            let q4 = marrow_io.gguf_q4_0_to_quant_i4(raw, ti.dims[1u64], ti.dims[0u64])?
            g.set_weight_i4(slot, q4.packed.view_of(), q4.scales.view_of(), q4.zeros.view_of(), q4.rows, q4.cols, q4.group_size)?
            return ()
        }}
        if ti.elem_type == marrow_io.GGML_TYPE_Q8_0 {{
            let q8 = marrow_io.gguf_q8_0_to_quant_i8(raw, ti.dims[1u64], ti.dims[0u64])?
            g.set_weight_i8(slot, q8.qdata.view_of(), q8.scales.view_of(), q8.rows, q8.cols)?
            return ()
        }}
        if ti.elem_type == marrow_io.GGML_TYPE_Q5_K || ti.elem_type == marrow_io.GGML_TYPE_Q6_K {{
            let numel_q: u64 = ti.dims[0u64] * ti.dims[1u64]
            let fv_q = marrow_io.decode_gguf_raw_to_f32(raw, ti.elem_type, numel_q)?
            let q8 = marrow_core.quantize_int8_per_channel(fv_q.view_of(), ti.dims[1u64], ti.dims[0u64])?
            g.set_weight_i8(slot, q8.qdata.view_of(), q8.scales.view_of(), q8.rows, q8.cols)?
            return ()
        }}
    }}
    let numel: u64 = 1u64
    for di in 0u64..ti.n_dims.to_u64() {{ numel = numel * ti.dims[di] }}
    let fv = marrow_io.decode_gguf_raw_to_f32(raw, ti.elem_type, numel)?
    g.set_weight_f32(slot, fv.view_of())?
}}

fn upload_gguf_aux(
    g: marrow_nn.DecoderGenerator,
    bytes: [u8],
    info: gguf.Info,
    layer: u64,
    aux_kind: u32,
    name: str,
) needs {{ marrow_nn.DecoderInferBackend }} fails {{ marrow_core.MarrowError }} {{
    let .Some(ti) = gguf.find_tensor(bytes, info, name.clone()) else {{
        fail marrow_core.MarrowError.InvalidArchive {{ detail: "GGUF missing aux ${{name}}" }}
    }}
    let .Some(sp) = gguf.tensor_data_span(info, ti) else {{
        fail marrow_core.MarrowError.InvalidArchive {{ detail: "GGUF aux span err ${{name}}" }}
    }}
    let .Some(raw) = sp.slice(bytes) else {{
        fail marrow_core.MarrowError.InvalidArchive {{ detail: "GGUF aux slice err ${{name}}" }}
    }}
    let numel: u64 = 1u64
    for di in 0u64..ti.n_dims.to_u64() {{ numel = numel * ti.dims[di] }}
    let fv = marrow_io.decode_gguf_raw_to_f32(raw, ti.elem_type, numel)?
    g.set_layer_aux(layer, aux_kind, fv.view_of())?
}}

fn run_gguf_gpu(
    gguf_path: str,
    prompt_ids: [i64],
    gen_n: u64,
    tok: view marrow_tokenizer.Tokenizer,
) -> bool needs {{ std.sys.Stdio, std.sys.Fs, marrow_io.ByteSource, marrow_nn.DecoderInferBackend }} {{
    let bytes = std.sys.Fs.read(gguf_path.clone()) catch {{
        err => {{ say("GGUF READ_ERR ${{std.text.show(err)}}"); return false }}
    }}
    let meta = marrow_io.read_gguf_metadata(bytes.view_of()) catch {{
        err => {{ say("GGUF META_ERR ${{std.text.show(err)}}"); return false }}
    }}
    let info = gguf.inspect(bytes.view_of(), bytes.len())
    let shape = marrow_nn.DecoderShape {{
        depth: meta.depth, batch: 1u64, seq_len: 128u64,
        dim: meta.dim, hidden: meta.hidden,
        heads: meta.heads, kv_heads: meta.kv_heads, head_dim: meta.head_dim,
        vocab: meta.vocab, eps: meta.rms_eps, theta: meta.rope_theta,
        has_qk_norm: meta.has_qk_norm, has_qkv_bias: meta.has_qkv_bias,
        tied_lm_head: meta.tied_lm_head,
        rope_scale_type: 0u8, rope_factor: 1.0f32, rope_low_freq_factor: 1.0f32,
        rope_high_freq_factor: 4.0f32, rope_orig_ctx: 0u64,
        ffn_act: 0u8, rmsnorm_unit_offset: false,
        attn_logit_softcap: 0.0f32, final_logit_softcap: 0.0f32,
        sliding_window: 0u64, swa_pattern: 0u64,
        num_experts: 0u64, num_experts_per_tok: 0u64,
        moe_intermediate: 0u64, hybrid_state_dim: 0u64,
    }}
    say("GGUF META arch=${{meta.arch}} depth=${{meta.depth}} dim=${{meta.dim}} hd=${{meta.head_dim}} qkn=${{meta.has_qk_norm}} tied=${{meta.tied_lm_head}} vocab=${{meta.vocab}}")
    let g = marrow_nn.DecoderGenerator.from_shape_empty(shape, 128u64, marrow_nn.DecodeMode.Fp16, 32u64) catch {{
        err => {{ say("GGUF CREATE_ERR ${{std.text.show(err)}}"); return false }}
    }}
    try {{
        upload_gguf_weight(g, bytes.view_of(), info, 0u64, "token_embd.weight", {"false" if is_mac else "true"})?
        for layer_idx in 0u64..meta.depth {{
            let base = 1u64 + 9u64 * layer_idx
            upload_gguf_weight(g, bytes.view_of(), info, base, "blk.${{layer_idx}}.attn_norm.weight", false)?
            upload_gguf_weight(g, bytes.view_of(), info, base + 1u64, "blk.${{layer_idx}}.attn_q.weight", true)?
            upload_gguf_weight(g, bytes.view_of(), info, base + 2u64, "blk.${{layer_idx}}.attn_k.weight", true)?
            upload_gguf_weight(g, bytes.view_of(), info, base + 3u64, "blk.${{layer_idx}}.attn_v.weight", true)?
            upload_gguf_weight(g, bytes.view_of(), info, base + 4u64, "blk.${{layer_idx}}.attn_output.weight", true)?
            upload_gguf_weight(g, bytes.view_of(), info, base + 5u64, "blk.${{layer_idx}}.ffn_norm.weight", false)?
            upload_gguf_weight(g, bytes.view_of(), info, base + 6u64, "blk.${{layer_idx}}.ffn_gate.weight", true)?
            upload_gguf_weight(g, bytes.view_of(), info, base + 7u64, "blk.${{layer_idx}}.ffn_up.weight", true)?
            upload_gguf_weight(g, bytes.view_of(), info, base + 8u64, "blk.${{layer_idx}}.ffn_down.weight", true)?
            if meta.has_qk_norm {{
                upload_gguf_aux(g, bytes.view_of(), info, layer_idx, 0u32, "blk.${{layer_idx}}.attn_q_norm.weight")?
                upload_gguf_aux(g, bytes.view_of(), info, layer_idx, 1u32, "blk.${{layer_idx}}.attn_k_norm.weight")?
            }}
        }}
        let last_norm = 1u64 + 9u64 * meta.depth
        upload_gguf_weight(g, bytes.view_of(), info, last_norm, "output_norm.weight", false)?
        if !meta.tied_lm_head {{
            upload_gguf_weight(g, bytes.view_of(), info, last_norm + 1u64, "output.weight", true)?
        }}
        g.finalize()?
        let t0 = std.perf.now_ns()
        let first_id = g.step_greedy(prompt_ids)?
        let t1 = std.perf.now_ns()
        let gen = Vec.with_capacity<i64>(gen_n)
        let gen_u = Vec.with_capacity<u32>(gen_n)
        gen.push(first_id)
        gen_u.push(first_id.to_u32())
        let current_tok = first_id
        let td0 = std.perf.now_ns()
        for _step in 1u64..gen_n {{
            let next_tok = g.step_greedy([current_tok])?
            gen.push(next_tok)
            gen_u.push(next_tok.to_u32())
            current_tok = next_tok
        }}
        let td1 = std.perf.now_ns()
        let pref_ms = (t1 - t0).to_f64() / 1.0e6f64
        let dec_s = (td1 - td0).to_f64() / 1.0e9f64
        let tps = if dec_s > 0.0f64 {{ (gen_n - 1u64).to_f64() / dec_s }} else {{ 0.0f64 }}
        let ps = ""; std.text.push_f64(mut ps, pref_ms, 2u8)
        let ts = ""; std.text.push_f64(mut ts, tps, 2u8)
        let text = tok.decode(gen_u.view_of(), false)
        say("GGUF_GPU OK prefill_ms=${{ps}} decode_tps=${{ts}} w_bytes=${{g.weight_bytes()}} kv_bytes=${{g.kv_bytes()}} tokens=${{format_ids(gen.view_of())}}")
        say("GGUF_GPU TEXT=${{text}}")
        g.close()?
        return true
    }} catch {{
        err => {{
            say("GGUF_GPU ERR ${{std.text.show(err)}}")
            g.close() catch {{ _ => {{}} }}
            return false
        }}
    }}
}}
{swage_section}
pub fn main() -> u8 needs {{ std.sys.Stdio, std.sys.Fs, std.sys.Env }} {{
    let args = std.os.args()
    if args.len() < 3u64 {{
        say("usage: b1_llm <qwen3_dir> <gguf_path_or_none> <cubin_or_none> [swage_lib_or_none]")
        return 2u8
    }}
    let qwen_dir = args[0u64].clone()
    let gguf_path = args[1u64].clone()
    let cubin_path = args[2u64].clone()
    let swage_lib = if args.len() > 3u64 && args[3u64] != "none" {{ args[3u64].clone() }} else {{ "" }}
    let cfg_bytes = std.sys.Fs.read("${{qwen_dir}}/config.json") catch {{
        err => {{ say("CFG_ERR ${{std.text.show(err)}}"); return 3u8 }}
    }}
    let cfg = marrow_io.parse_hf_config_json(cfg_bytes.view_of()) catch {{
        err => {{ say("CFG_PARSE_ERR ${{std.text.show(err)}}"); return 3u8 }}
    }}
    let tok_bytes = std.sys.Fs.read("${{qwen_dir}}/tokenizer.json") catch {{
        err => {{ say("TOK_ERR ${{std.text.show(err)}}"); return 3u8 }}
    }}
    let tok = marrow_tokenizer.Tokenizer.from_json_bytes(tok_bytes.view_of()) catch {{
        err => {{ say("TOK_PARSE_ERR ${{std.text.show(err)}}"); return 3u8 }}
    }}
    let prompt_u = tok.encode("{PROMPT_TEXT}", false)
    say("TOK_IDS=${{format_u32_ids(prompt_u.view_of())}}")
    let prompt_ids = Vec.with_capacity<i64>(prompt_u.len())
    for i in 0u64..prompt_u.len() {{ prompt_ids.push(prompt_u[i].to_i64()) }}

    let st_path = "${{qwen_dir}}/model.safetensors"
    let gen_n: u64 = {GEN_TOKENS}u64
    provide {{ B1FsSys, B1ByteSource }} {{
        let (entries, data_start) = marrow_io.inspect_safetensors_streaming(st_path.clone()) catch {{
            err => {{ say("ST_ERR ${{std.text.show(err)}}"); return 4u8 }}
        }}
        let emap = Map.new<str, u64>()
        for i in 0u64..entries.len() {{
            if entries.get_view(i) is .Some(ev) {{ emap.insert(ev.name.clone(), i) }}
        }}
        let hf_ok = false
        let gguf_ok = true
        let allocs_after: u64 = 0u64
        provide {{ {backend_mod}.{backend_sys}, {backend_nn}.DecoderInfer }} {{
            {backend_init}
            hf_ok = run_hf_gpu(st_path.clone(), cfg, entries, data_start, emap, prompt_ids.view_of(), gen_n, tok)
            if gguf_path != "none" {{
                gguf_ok = run_gguf_gpu(gguf_path.clone(), prompt_ids.view_of(), gen_n, tok)
            }}
            allocs_after = {backend_mod}.{backend_sys}.live_allocs()
        }}
        say("LIVE_ALLOCS=${{allocs_after}}")
        {swage_call}
        if hf_ok && gguf_ok && allocs_after == 0u64 {{ 0u8 }} else {{ 1u8 }}
    }}
}}
''',
        encoding="utf-8",
    )

    (ws_dir / "workspace.blood").write_text(
        'Workspace {\n    members: [\n'
        '        "pkg/marrow_core",\n'
        '        "pkg/marrow_autograd",\n'
        '        "pkg/marrow_optim",\n'
        '        "pkg/marrow_nn",\n'
        '        "pkg/marrow_io",\n'
        '        "pkg/marrow_tokenizer",\n'
        f'{ws_members}'
        '        "app",\n'
        '    ]\n}\n',
        encoding="utf-8",
    )
    suffix = ".exe" if sys.platform == "win32" else ""
    out_bin = ws_dir / f"b1_llm{suffix}"
    bproc = subprocess.run([blood_bin, "build", "b1_llm.main", "--release", "-o", str(out_bin)], cwd=str(ws_dir), env=blood_env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if bproc.returncode != 0:
        raise RuntimeError(f"Failed building b1_llm:\n{bproc.stdout}\n{bproc.stderr}")
    return out_bin


def main() -> None:
    qwen_dir = find_qwen3_dir()
    if not qwen_dir:
        print("Qwen3-0.6B model dir not found (set MARROW_QWEN3_DIR)")
        sys.exit(2)
    gguf_path = find_gguf_path()
    swage_lib = find_swage_lib()
    print(f"=== Phase B1 Real LLM Gate ({platform.platform()}) ===")
    print(f"qwen3_dir={qwen_dir}")
    print(f"gguf_path={gguf_path}")
    print(f"swage_lib={swage_lib}")

    ref = compute_pytorch_reference(qwen_dir)
    print(f"[ref] prompt_ids={ref['prompt_ids']} bf16={ref.get('gen_tokens_bf16')} text={ref.get('text_bf16')!r}")

    blood_bin = find_blood_bin()
    bin_path = build_b1_driver(blood_bin)
    cubin = str(REPO_ROOT / "build" / "marrow_cuda_train_ops.cubin") if sys.platform != "darwin" else "none"
    cmd = [
        str(bin_path),
        str(qwen_dir),
        str(gguf_path) if gguf_path else "none",
        cubin,
        str(swage_lib) if swage_lib else "none",
    ]
    env = blood_env()
    if swage_lib:
        env["SWAGE_NATIVE_LIB"] = str(swage_lib)
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(proc.stdout.strip())
    if proc.stderr.strip():
        print("STDERR:", proc.stderr.strip())

    parsed: dict = {"platform": platform.platform(), "ref": ref, "rc": proc.returncode, "lines": proc.stdout.strip().splitlines()}
    for line in parsed["lines"]:
        if line.startswith("TOK_IDS="):
            parsed["marrow_prompt_ids"] = [int(x) for x in line.split("=", 1)[1].split(",") if x]
        elif line.startswith("HF_GPU OK"):
            tok_part = line.split("tokens=", 1)[1]
            parsed["hf_gpu_tokens"] = [int(x) for x in tok_part.split(",") if x]
            parsed["hf_gpu_line"] = line
        elif line.startswith("HF_GPU TEXT="):
            parsed["hf_gpu_text"] = line.split("=", 1)[1]
        elif line.startswith("GGUF_GPU OK"):
            tok_part = line.split("tokens=", 1)[1]
            parsed["gguf_gpu_tokens"] = [int(x) for x in tok_part.split(",") if x]
            parsed["gguf_gpu_line"] = line
        elif line.startswith("GGUF_GPU TEXT="):
            parsed["gguf_gpu_text"] = line.split("=", 1)[1]
        elif line.startswith("LIVE_ALLOCS="):
            parsed["live_allocs"] = int(line.split("=", 1)[1])
        elif line.startswith("SWAGE "):
            parsed.setdefault("swage_lines", []).append(line)

    tok_ok = (not ref["prompt_ids"]) or parsed.get("marrow_prompt_ids") == ref["prompt_ids"]
    hf_tokens = parsed.get("hf_gpu_tokens", [])
    bf16_match = sum(1 for a, b in zip(hf_tokens, ref.get("gen_tokens_bf16", [])) if a == b)
    fp16_match = sum(1 for a, b in zip(hf_tokens, ref.get("gen_tokens_fp16", [])) if a == b)
    parsed["tok_parity"] = tok_ok
    parsed["bf16_match_count"] = bf16_match
    parsed["fp16_match_count"] = fp16_match
    gguf_has_paris = "paris" in parsed.get("gguf_gpu_text", "").lower()
    parsed["gguf_has_paris"] = gguf_has_paris
    swage_ok = True
    if swage_lib:
        swage_map: dict[str, list[int]] = {}
        for line in parsed.get("swage_lines", []):
            if line.startswith("SWAGE ") and " OK " in line and "tokens=" in line:
                label = line.split(" ", 2)[1]
                swage_map[label] = [int(x) for x in line.split("tokens=", 1)[1].split(",") if x]
        bf16_sw_match = sum(1 for a, b in zip(swage_map.get("bf16", []), ref.get("gen_tokens_bf16", [])) if a == b)
        nf4_sw_match = sum(1 for a, b in zip(swage_map.get("nf4", []), ref.get("gen_tokens_bf16", [])) if a == b)
        nf4q_sw_match = sum(1 for a, b in zip(swage_map.get("nf4_qlm", []), ref.get("gen_tokens_bf16", [])) if a == b)
        parsed["swage_bf16_match"] = bf16_sw_match
        parsed["swage_nf4_match_count"] = nf4_sw_match
        parsed["swage_nf4_qlm_match_count"] = nf4q_sw_match
        parsed["swage_labels_ok"] = sorted(swage_map.keys())
        swage_ok = (
            {"bf16", "nf4", "nf4_qlm"}.issubset(swage_map.keys())
            and (not ref.get("gen_tokens_bf16") or bf16_sw_match == GEN_TOKENS)
            and len(swage_map.get("nf4", [])) == GEN_TOKENS
            and len(swage_map.get("nf4_qlm", [])) == GEN_TOKENS
        )
        print(f"[swage-quality] bf16={bf16_sw_match}/{GEN_TOKENS} nf4={nf4_sw_match}/{GEN_TOKENS} nf4_qlm={nf4q_sw_match}/{GEN_TOKENS}")
    parsed["swage_ok"] = swage_ok
    print(f"[summary] tok_ok={tok_ok} bf16_match={bf16_match}/{GEN_TOKENS} fp16_match={fp16_match}/{GEN_TOKENS} gguf_paris={parsed['gguf_has_paris']} swage_ok={swage_ok} live_allocs={parsed.get('live_allocs')}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = "macos" if sys.platform == "darwin" else "pc"
    out_json = RESULTS_DIR / f"b1_gate_{tag}.json"
    out_json.write_text(json.dumps(parsed, indent=2) + "\n", encoding="utf-8")

    ok = (
        proc.returncode == 0
        and tok_ok
        and parsed.get("live_allocs", -1) == 0
        and len(hf_tokens) == GEN_TOKENS
        and (not ref.get("gen_tokens_bf16") or max(bf16_match, fp16_match) == GEN_TOKENS)
        and (not gguf_path or parsed["gguf_has_paris"])
        and swage_ok
    )
    if not ok:
        print("PHASE B1 GATE FAILED")
        sys.exit(1)
    print(f"PHASE B1 GATE PASS -> {out_json}")


if __name__ == "__main__":
    main()
