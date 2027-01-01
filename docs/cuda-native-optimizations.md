# Native CUDA optimizations in marrow

This document tracks high-leverage inference optimizations integrated directly into `marrow` (pure Blood plus `pkg/marrow_cuda/` native kernels), with zero `swage` wrapper layer or external DLL dependency.

## Already strong in marrow (kept as-is)

- Dense `Qwen3-0.6B HF FP16` decode on RTX 3060: `226.05 tok/s` and `6.31 ms` prefill via single-sync `CUDAGraph`
- Row-scaled `INT8` GEMV (`t_gemm_q8_f32` `4096x4096`): `54.03 us` (`310.5 GB/s`, beats `dp4a` `297.9 GB/s` on contiguous `int8` rows)
- `FP16` (`50%` VRAM) and `INT8` (`25.8%` VRAM) KV cache across CUDA and Metal, CoW paged KV, prefix caching, `cublasLt` heuristic disk cache, and `marrow_serve` HTTP/SSE
- Apple Silicon Metal 4 NAX `64x64` GEMM and `uint4` fused QKV/SwiGLU (`1473 tok/s` `int4`)
- Pure-Blood GGUF dequantizers (`Q4_0`, `Q5_0`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`)

## Pure-Blood additions

- `pkg/marrow_io/qwen35_gguf.blood` (`caps: []`, `0 unsafe`): name mapping for `qwen35`, `qwen35moe`, `qwen3moe`, `gptoss`, `gemma3`, and `gemma4`, `norm - 1`, `ssm_a -> A_log`, raw GGML and F32 V-head unpermute, and `ggml_type_geometry`
- `pkg/marrow_tokenizer/chat_template.blood` (`caps: []`, `0 unsafe`): 8 chat formats (`Llama3`, `Qwen`, `ChatML`, `Gemma`, `Phi3`, `Mistral`, `Llama2`, `Plain`), `parse_chat_format`, and `detect_chat_format` (`blood test -k chat_template_extended` PASS)
- `pkg/marrow_nn/speculative.blood` (`caps: []`, `0 unsafe`): `MtpSpecConfig`, `MtpSpecStats`, and `MtpAdaptiveGate` window auto-disable controller (`blood test -k mtp_adaptive_gate` PASS)

## Phase A: Native GGML kernels (`pkg/marrow_cuda/kernels/train_ops.cu`)

Rebuilt into `build/marrow_cuda_train_ops.cubin` (`sm_86`) and measured live on RTX 3060:

| Kernel | Latency | Bandwidth | Accuracy |
| --- | --- | --- | --- |
| `t_quantize_q8_1_f32` (`4096`) | `4.31 us` | N/A | Exact `q8_1` |
| `t_gemv_q4_k_dp4a_splitk_f32` (`4096x4096`) | `32.13 us` | `293.7 GB/s` | `L2_rel` `1.085e-07` vs `q8_1`, `2.867e-03` vs FP32 |
| `t_gemv_q4_k_swiglu_dp4a_splitk_f32` (`12288x4096` gate+up) | `169.92 us` | `333.2 GB/s` | `max_rel` `2.980e-08` |
| `t_gemv_q5_k_dp4a_splitk_f32` (`4096x4096`) | `37.43 us` | `308.2 GB/s` | `L2_rel` `2.965e-03` vs FP32 |
| `t_gemv_q6_k_dp4a_splitk_f32` (`4096x4096`) | `49.88 us` | `275.9 GB/s` | `1.25x` vs FP32 `62.20 us`, `L2_rel` `3.745e-03` vs FP32 |
| `t_gemv_q6_k_splitk_f32` (`4096x4096`, `__ldcs`) | `58.52 us` | `235.2 GB/s` | `max_rel` `1.150e-06` |
| `t_gemv_q8_0_dp4a_splitk_f32` (`4096x4096`) | `59.45 us` | `299.8 GB/s` | `L2_rel` `4.816e-03` vs FP32 |
| `t_deq_q5_k_to_f16` (`4096x4096`) | `141.35 us` | N/A | FP16 staging |
| `t_deq_q6_k_to_f16` (`4096x4096`) | `164.84 us` | N/A | FP16 staging |
| `t_deq_q8_0_to_f16` (`4096x4096`) | `255.01 us` | N/A | FP16 staging |
| `t_swiglu_fwd_vec4_f32` (`12288x512`) | `237.63 us` | `317.7 GB/s` | `max_abs` `2.384e-07` |
| `t_add_rms_norm_q8_1_f32` (`1x4096`) | `16.75 us` | N/A | Scalar baseline |

`pkg/marrow_cuda/cuda_kv_decode.h` supports `CudaKvWeight.kind` `4..7` (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`) via self-contained lazy loader `kv_ensure_ggml_fns()`, `m=1` split-K dp4a + fused `Q4_K` SwiGLU dispatch, and `m>=2` deq-to-FP16 `cublasLt` dispatch. `marrow_cuda_kv_set_weight_ggml` is now exported through `pkg/marrow_cuda/cuda_train.blood`, `tools/marrow_run/stream_shim.c`, and `tools/marrow_run/main.blood` (with a `-2` stub in `tools/marrow_run/metal_run_shim.m` for macOS parity). Reverted `t_gemm_q8_dp4a_f32` (`297.9` vs `310.5 GB/s`, `0.96x`) and `Q6_K` `__ldg` (`59.41` vs `58.52 us`).

## Phase B: Native Hybrid Gated DeltaNet engine (`marrow_run hybrid`)

Wired `pkg/marrow_cuda/kernels/hybrid_ops.cu` (`build/marrow_cuda_hybrid_ops.cubin`, `sm_86`), `pkg/marrow_cuda/marrow_hybrid_shim.c` (`MARROW_HYBRID_EMBEDDED` safe inside `stream_shim.c`, `-9` stubs in `metal_run_shim.m`), and `tools/marrow_run/hybrid_cli.blood` directly into `marrow_run.exe`:
- `h_embed_q4_k` saves `3.50 GB` VRAM on `Qwen3.5-9B` (`4.07 -> 0.57 GB`)
- Auto-convert `out_proj`, `in_proj_a`, and `in_proj_b` from `F32` to `FP16` on load (`1.61 -> 0.80 GB`)
- Register-resident `h_gated_delta_net_seq_kd128_opt` (`grid=(num_v_heads, 4)`) across all `m` prefill tokens
- Default CUDA stream (`flag 0`) plus sync before `DtoH` eliminated non-blocking stream async races
- Reverted `reuse_a16` flag after A/B showed slower `pp512` (`446.20` vs `424.41 ms`)

Verified end-to-end via `build\marrow_run.exe hybrid Qwen3.5-9B-Q4_K_M.gguf` (`5.68 GB`, `427` tensors) on RTX 3060 with zero `swage` DLL:
- `--bench`: `HYBRID_LOADED arch=qwen35 ggml=178 f32=249`, exact `16/16` parity (`11751,13,198,760,6511,314,9338,369,...`), `decode_tps=46.27`, `tg128_tps=45.96`, `pp512_ms=466.006` (`pp512_tps=1098.70`)
- `--json --mtp-draft-k 4 --max-new-tokens 4`: `status=ok`, `decode_tps=47.38`, `mtp_gate_ready=true`, `token_ids=[11751,13,198,760]`
- Full workspace checks: `blood check` PASS, `blood test` `197/197 PASS`, `tests/regression_guard.py` `8/8 PASS`, `rg swage` `0` matches across all 11 touched/added files

## Audit fixes and optimizations (post-`921a0f2`)

Fixed all P0/P1 findings from the 3-way audit across CUDA kernels, C/C++/ObjC shims, and pure-Blood CLI code:

- `pkg/marrow_cuda/kernels/train_ops.cu`: fixed NULL pointer arithmetic in `t_add_rms_norm_q8_1_f32` (plus `float4` vectorization and NaN/Inf guards), upgraded `t_quantize_q8_1_f32` to multi-warp 256-thread blocks with NaN/Inf guards, coalesced `t_gemv_q8_0_dp4a_splitk_f32` (4 lanes per block), switched `t_deq_*_to_f16` indexing to `uint64_t`, removed `__restrict__` aliasing on `t_swiglu_fwd_vec4_f32`, and removed dead `t_gemv_q6_k_splitk_f32`.
- `pkg/marrow_cuda/kernels/hybrid_ops.cu`: fixed misaligned `uint4` access in `h_gemv_f16w_f32`, eliminated warp early-return UB and expanded shared arrays in `h_gated_delta_net_seq_f32` and `h_rms_norm_gated_f32`, padded `s_acc` (`STRIDE=260`) to remove 8-way shared memory bank conflicts, added 2-stage parallel argmax (`h_argmax_stage1_f32` + `h_argmax_stage2_f32`), added `vocab` bounds guards to `h_embed_f32`/`h_embed_q4_k`, and removed duplicate `h_gated_delta_net_m1_kd128` (unified on `expf`).
- `pkg/marrow_cuda/cuda_kv_decode.h`: zeroed freed pointers in `kv_ensure_tmp_s`, preallocated `d_q8_1`/`d_row_tmp` in finalize to avoid alloc during CUDA Graph capture, rejected `index==0` raw GGML embeddings, gated SwiGLU paths on `ffn_act==0`, fixed `reuse_a16` when `s->stream == NULL`, and shared `d_q8_1` across Q/K/V and Gate/Up projections.
- `pkg/marrow_cuda/marrow_hybrid_shim.c`: added full `shape[0..14]`, `ids`, `byte_len`, NULL-weight, and CUDA call error checks, exe-relative cubin lookup (removed hardcoded user paths), `cuCtxSetCurrent` on API entry points, LRU eviction for `g_lt_cache`, clamped `marrow_hybrid_last_error`, `k_add_rms_q8` fused residual+RMSNorm+Q8_1 on `m==1` decode, `k_q8_1` skipped for FP16 weights, unified `k_gdn_seq_opt`, and 2-stage parallel argmax for `vocab > 4096`.
- `pkg/marrow_cuda/marrow_cpu_moe_avx2.cpp`: eliminated strict-aliasing UB (`memcpy`), added bounds/tail guards, changed `marrow_cpu_has_avx2_fma()` return type to `int32_t`, and added portable scalar fallbacks (`CPU_MOE_OK avx2=1 max_err=0.000000`).
- Pure-Blood & CLI (`qwen35_gguf.blood`, `speculative.blood`, `chat_template.blood`, `hybrid_cli.blood`, `llm_cli.blood`, `metal_run_shim.m`): fixed `Bf16.from_f32_rne` NaN handling, `parse_u64_ascii` overflow, `MtpAdaptiveGate` NaN/disable/reset edge cases, `Llama2`/`Mistral`/`Plain` chat formatting + CLI wiring, dynamic GGUF header expansion, embedded GGUF tokenizer `--prompt` + EOS stop + JSON escaping, strict `--tokens`/bench error checks, honest `mtp_weights_loaded: false`, and explanatory macOS `-9` error text. Added `pkg/marrow_io/qwen35_gguf_tests.blood`.
- Build scripts (`tools/build_cuda_train.py`, `tools/build_cuda_hybrid.py`): fixed `NVCC_CCBIN` to pass `["-ccbin", path]` and guarded missing `ProgramFiles(x86)`.

Verified A/B on RTX 3060 `Qwen3.5-9B-Q4_K_M.gguf` ([swage_audit_opt_pc.json](../results/swage_audit_opt_pc.json)):
- Exact `16/16` parity: `[11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369]`
- `decode_tps`: `46.27 -> 49.96 tok/s` (`+8.0%`)
- `tg128_tps`: `45.96 -> 48.28 tok/s` (`+5.0%`)
- `pp512_ms`: `466.006 -> 424.856 ms` (`1098.70 -> 1205.11 tok/s`, `+9.7%`)
- `--prompt "Explain gravity in one sentence." --max-tokens 24 --json`: coherent output via embedded GGUF tokenizer (`48.47 tok/s`), negative tests (`--tokens -1`, `--tokens 9999999`) return clean JSON exit code `2`
- Full workspace checks: `blood check` PASS, `blood test` `198/198 PASS` (Win)

## Hybrid backlog items (completed and verified)

All three follow-up items are implemented and verified end-to-end across synthetic GGUFs, unit tests, real `Qwen3.5-9B-Q4_K_M.gguf`, and real `Qwen3.5-35B-A3B-Q4_K_M.gguf` (`22.02 GB`, `256` experts, zero expert VRAM, note that no real MTP-bearing GGUF is cached locally yet, so MTP rollback parity used a valid synthetic GGUF):

1. **Batched `m=2..8` split-K `dp4a` GEMM (`train_ops.cu`, `cuda_kv_decode.h`, `marrow_hybrid_shim.c`)**: added `t_gemm_q4_k_dp4a_f32`, `t_gemm_q5_k_dp4a_f32`, `t_gemm_q6_k_dp4a_f32`, and `t_gemm_q8_0_dp4a_f32` (`__launch_bounds__(128, 4)`, reads weights once across up to 8 rows). `mh_linear` routes `F32` weights (`m <= 8`) directly to `h_gemv_f32` and small `F16` weights (`m <= 8 && n <= 64`) to `h_gemv_f16w_f32`, while `m > 8` always uses `cublasLt`.
2. **Hybrid CPU+GPU MoE routing with AVX2+FMA and multithreaded expert pool (`marrow_cpu_moe.h`, `marrow_cpu_moe_avx2.cpp`, `marrow_hybrid_shim.c`, `hybrid_cli.blood`)**: zero-C++-dep pure-C header with runtime AVX2+FMA dispatch, strict-aliasing-safe `memcpy` reads, scalar fallbacks, AVX2+FMA GGML `Q8_0`/`Q4_K`/`Q5_K`/`Q6_K` GEMV kernels, and a lazy zero-`<windows.h>` SRWLOCK/pthread worker pool (up to 8 workers, deterministic ordered accumulation). Fixed `sh_gate_scalar` to read post-RMSNorm `s->d_norm` before `sh_down_proj` overwrites it, matching HuggingFace `Qwen3_5MoeSparseMoeBlock`.
3. **MTP draft-head loading, DeltaNet snapshot/rollback, and multi-token verify (`qwen35_gguf.blood`, `marrow_hybrid_shim.c`, `stream_shim.c`, `metal_run_shim.m`, `main.blood`, `hybrid_cli.blood`)**: mapped `mtp.{enorm,hnorm,eh_proj,norm,lm_head}.weight` (plus `nextn.*` and `pre_fc_norm_*` aliases), added lazy `conv_snap`/`gdn_snap`/`d_last_hidden_snap` buffers, exported `marrow_hybrid_{has_mtp,draft_mtp,verify_greedy,rollback}`, refreshed `out_tokens[accepted]` from the replayed `d_logits` after mismatch rollback, and wired `MtpAdaptiveGate` in `hybrid_cli.blood`.

Verified on Windows RTX 3060 ([hybrid_backlog_pc.json](../results/hybrid_backlog_pc.json)) and `tests/phase_hybrid_backlog_gate.py`:
- C++ CPU MoE unit test (`clang++ -O2 -std=c++17 -Wall -Wextra`): `0` warnings, `avx2_fma=1`, `15/15` PASS across `cols=256/512/2048` (`q8_0`, `q4_k`, `q5_k`, `q6_k`, `f32`, `bf16`, `max_err <= 0.000065`) and `moe_st_vs_mt` (`max_err=0.000000`).
- Gate 1 (synthetic `qwen35` + MTP `k=3` + DeltaNet rollback): `mtp_weights_loaded=true`, `mtp_proposed=24`, `mtp_accepted=0`, `mtp_auto_disabled=true`, exact `12/12` parity `[32,38,14,19,28,24,35,16,16,23,36,60]`.
- Gate 2 (synthetic `qwen35moe`, `num_experts=4`, `top_k=2`): deterministic `[47,10,7,30,31,53,34,34]`, `prefill_ms=1.24`, `decode_tps=1720.37`.
- Gate 3 (batched `m=2..8` `dp4a` vs sequential `m=1` reference): `7/7` exact parity `[8,15,57,36,34,29,31,14]`.
- Gate 4 (real `Qwen3.5-9B-Q4_K_M.gguf`, 2 back-to-back `--bench` runs, both `16/16` parity vs `1deb78d`):
  - `prefill_ms` (5-token prompt): `161.182 -> 89.685 ms` (warm run 2, `-71.497 ms`, `1.80x` faster)
  - `pp512_ms`: `424.856 -> 423.492 ms` (`1205.11 -> 1208.99 tok/s`, faster than baseline)
  - `tg128_tps`: `48.28 -> 48.32 tok/s` (run 2, `+0.04`)
  - `decode_tps`: `49.96 -> 49.90 tok/s` (run 2, `-0.06`)
- Gate 5 (real `Qwen3.5-35B-A3B-Q4_K_M.gguf`, `20.50 GiB` / `22.02 GB`, `256` experts, `top_k=8` on CPU RAM + shared expert, DeltaNet, and direct GPU `Q8_0` embeddings via `h_embed_q8_0` on RTX 3060, saving `1.50 GB` VRAM):
  - Scalar baseline (1 thread, after `sh_gate_scalar` fix): `prefill_ms=3966.446`, `decode_tps=1.12 tok/s`
  - Vector-accum AVX2+FMA + `_mm_prefetch` + worker pool (`MCM_MAX_WORKERS=16`): `prefill_ms=334.809 ms`, `decode_tps=22.84 tok/s` (`20.4x` speedup), exact output `' Paris.\nThe capital of France is Paris.\nThe'` (`[11751,13,198,760,6511,314,9338,369,11751,13,198,760]`)
  - Live multi-turn `marrow_run chat qwen3.5-35b-a3b --no-think`: `done in 18.02s (342q/391f)`, Turn 1 `"Paris"` (`20.93 tok/s`), Turn 2 `"Seine"` (`25.28 tok/s`), `vram=7.57 GB free/12.00 GB`
- Daily CLI UX (`marrow_run doctor`, `marrow_run models`, short-name resolution, `qwen35`/`qwen35moe` auto-routing, native Qwen3.5 special token IDs `248045`/`248046`/`248068`/`248069` with clean stop-marker holdback, global install via `scripts/install.ps1 -Global`, modular `skill/SKILL.md` + `skill/recipes/`).
- All Wave E0-E5 gates (`6/6` PASS, `SKILL_COVERAGE: OK 20 symbols`, `GPU_E5_OK leak=0`), the standalone zero-Python native training demo (`status=ok`, `leak=0`), and all 4 workspace examples pass on Windows.
- Full workspace checks: `blood check --all-errors` PASS, `blood test` `198/198 PASS` (Win + Mac M5), release builds `marrow_run`, `marrow_serve`, `marrow_bench` (Win + Mac M5) and `marrow_mcp` (Win) PASS, `./marrow_run doctor --json`, `./marrow_run models --json`, `./marrow_run hybrid --help`, and `--version` PASS (Mac M5).

## Wave 1 to 4 and Swarm CUDA optimizations (`v0.3.7`)

- **Paged Tensor Core prefill and 8-warp split-KV decode (`pkg/marrow_cuda/kernels/e4_ops.cu`, `cuda_kv_paged.h`)**: added `m16n8k16` Tensor Core paged flash prefill (`e4_kv_paged_flash_tc_f16`, `e4_kv_paged_flash_tc_i8`, `head_dim` 64 or 128) and 8-warp split-KV paged decode (`e4_kv_paged_gqa_sdpa_f32`/`f16`/`i8`, zero per-token `__syncthreads()` and 1 final merge barrier). Added `paged_only` scratch capping (`marrow_cuda_kv_set_default_paged_only`, `act_seq = min(max_seq, 512)` in `cuda_kv_decode.h`) to avoid duplicate non-paged KV allocations in `marrow_serve`.
- **`cuBLASLt` epilogues, W8A16, `IQ4_XS` GPU GEMV, and symmetric `q4_0` KV**: wired `cuBLASLt` `GELU_BIAS` (`36`) and `RELU_BIAS` (`6`) epilogue fusion with automatic bias-only fallback (`mg_build_lt_gemm` in `cuda_shim.c`), W8A16 small-batch Tensor Core GEMM (`t_gemm_q8_w8a16_f32` for `seq_q = 2..32`), native `IQ4_XS` GPU GEMV (`t_gemv_iq4_xs_f32` and `t_deq_iq4_xs_to_f16` in `train_ops.cu`, routed in `decoder_loader.blood` and `--mode iq4_xs`), and symmetric `--kv-dtype q4_0` CUDA kernels (`t_kv_rope_append_freq_q4_sym`, `t_kv_rope_append_devpos_freq_q4_sym`, `t_kv_gqa_sdpa_q4_sym`, `t_kv_gqa_sdpa_devpos_q4_sym`).
- **`.pt2` and `hybrid` CUDA Graph capture**: added `skip_checked_classes` (`pkg/marrow_core/context.blood`, `device_backend.blood`, `tools/marrow_run/main.blood`) and `graph_capturing` guards in `cuda_shim.c` for `.pt2` embedding models (`bge_small`, `llama_85m`, `resnet18`), and added `devpos` CUDA Graph decode (`mh_forward_decode1_devpos_graph`) with pinned `h_id_pin`/`h_argmax_pin` and async `cuMemcpyHtoDAsync_v2`/`cuMemcpyDtoDAsync_v2` in `marrow_hybrid_shim.c`. Fixed the ONNX GPU execution bottleneck (`run_onnx_device`) and `Softmax4D` accuracy.
- **Dynamic NVTX, P0 to P2 hardening, and shared-memory barrier guards**: added dynamic NVTX loading (`nvToolsExt64_1.dll` / `libnvToolsExt.so` with no-op fallback) across `prefill`, `decode_step`, `paged_prefill`, `paged_decode`, `hybrid_step`, and `qlora_dequant`. Added `empty_device_cache` (`DEV_OP_EMPTY_CACHE=65`), portable multi-arch CUDA fatbins (`compute_75` PTX + `sm_75..90`), `ag_sdpa_window`, `ag_causal_conv1d`, `ag_gated_delta_rule_ext`, `ag_momentum_delta_rule_ext`, `ag_sparse_bank_gdn`, `CudaTrainGraph`, WY sparse/momentum barrier optimizations, `O(D^3)` to `O(D^2)` backward fixes, `dev_scratch_reserve` OOM recovery, and slot-0 WAR `__syncthreads()` fixes (`device_ops.inc.cu`, `e4_ops.cu`) guarded across all `pkg/marrow_cuda/kernels/*.cu` files by `check_cuda_smem_barriers()` in `tests/regression_guard.py`.

Verified on an idle RTX 3060 (`decisions.tsv` row `idle-rtx3060-post-swarm-bench`, `4` to `11%` util, `gpu-lock`, `blood test --frozen` `475/475` PASS):
- `marrow_serve` `Qwen3-4B-Q4_K_M` (`--kv-dtype int8`, `paged_only`): 4K paged prefill `2.657 s` (`1,531.4 tok/s`, `5.77x` faster than Wave 2 `15.330 s`, `28.7x` faster than Wave 1 `76.35 s`), `C=16` uncached decode `150.30` to `153.14 tok/s` (`+34.6%` over Wave 2 `113.77 tok/s`, `155.15 tok/s` at `max-seq 2048`), `C=16` warm prefix-cached decode `202.53 tok/s` Run 1 / `181.73 tok/s` Run 2 (`nsys` step median `75.99 ms` = `210.5 tok/s`), and `paged_only` VRAM at `max-seq 4608` down `903 MiB` (`10,843 -> 9,940 MiB`).
- `.pt2` CUDA Graph (`cuda_graph=true`, `cos=1.0000000`): `bge_small` `4.402 ms` median (`3.889 ms` min), `llama_85m` `7.428 ms` median (`6.998 ms` min), `resnet18` `1.691 ms` median (`1.668 ms` min).
- ONNX CUDA `bge_small`: `198.034 ms` idle (`37.2x` faster than Wave 1 `7,371.734 ms`, `100.38 ms` under P0 boost, `max_abs=1.825e-7`, `cos=1.0000000`).
- `marrow_run hybrid` `Qwen3.5-9B-Q4_K_M`: `tg128` `49.49` to `49.66 tok/s`, `pp512` `1,150.75 tok/s` (exact Paris answer, parity with Wave 2 `50.24 tok/s`).

## v0.3.8 bottleneck and completeness wave

- **ONNX persistent GPU session and CUDA Graph (`pkg/marrow_io/onnx_session.blood`, `tools/marrow_run/main.blood`)**: pre-uploads weights, constants, and `Gather(axis=0)` indices once, evaluates shape metadata on CPU with zero GPU syncs, keeps embedding `Gather`, `MaxPool`, `ReduceSum`, and F32 `Cast` on device, and replays a captured `CUgraphExec` on static graphs. On RTX 3060, `resnet18_224_f32.onnx` dropped from `182.859 ms` to `1.876 ms` (`97.5x`, `max_abs=3.725e-09`, `cos=1.00000000`) and `bge_small_en_v1_5_f32.onnx` dropped from `221.429 ms` to `4.338 ms` (`51.0x`, `max_abs=2.086e-07`, `cos=1.00000000`).
- **Batched `dp4a` GEMM `M=2..32` and scratch pre-allocation (`train_ops.cu`, `cuda_kv_decode.h`, `cuda_kv_paged.h`)**: tiled `t_gemm_{q4_k,q5_k,q6_k,q8_0}_dp4a_f32` across `blockIdx.y` (tile width 8, `0` register spills, identical signature), extended `kv_paged_can_reuse_act` to `seq_q <= 32`, and pre-allocated `d_q8_1`/`d_row_tmp` for `max_batch` during `marrow_cuda_kv_batch_create`.
- **Symmetric paged `q4_0` KV cache (`e4_ops.cu`, `cuda_shim.c`, `cuda_kv_paged.h`)**: added `e4_kv_paged_rope_append_q4`, `e4_kv_paged_rope_chunk_q4`, `e4_kv_paged_gqa_sdpa_q4`, `e4_kv_paged_causal_sdpa_q4`, and Tensor Core `e4_kv_paged_flash_tc_q4` (`__launch_bounds__(128, 2)`, `0` spills across `sm_75..90`). On Qwen3-4B-Instruct-2507-Q4_K_M (`4608x16`), `q4_0` cut VRAM delta from `8,998 MiB` (`int8`) to `6,887 MiB` (`-2,111 MiB`), raised 4K prefill from `1,540.1` to `1,663.2 tok/s` (`+8.0%`), held `C=16` at `113.1 tok/s` (`int8` `118.9 tok/s`), scaled `512x32` `q4_0` to `221.0 tok/s` at `C=32`, and matched `fp16` and `int8` at `cos=1.000000` (`'Paris'`).
- **Zero-overhead multi-LoRA hot-swap (`cuda_kv_paged.h`, `stream_shim.c`, `metal_run_shim.m`, `tools/marrow_serve/main.blood`)**: lazy per-pool adapter table (up to 8 adapters, 7 projections `q/k/v/o/gate/up/down`) reusing `t_gemv_f32` and isolating LoRA slots from the shared radix prefix cache. Base steps retain full CUDA Graph replay when no active slot binds an adapter.

## Unreleased (post-`v0.3.8`, Blood `0.0.30`)

- **Fatbin-to-cubin auto-sync (`tools/cuda_build.py`)**: validates magic `50ed55ba` after building `build/cuda/*.fatbin` and copies each module to `build/marrow_cuda_<stem>.cubin` so runtime executables never load stale kernels.
- **Automatic VRAM page budgeting (`pkg/marrow_cuda/cuda_kv_paged.h`)**: `marrow_cuda_kv_batch_create` resolves `eff_dt` early and queries `cuMemGetInfo_v2` when `total_pages == 0`, reserving `max(10% free, 256 MiB)` headroom when `total >= 1 GiB` and accounting for pool activations plus `d_q8_1`/`d_row_tmp`. On RTX 3060, `Qwen3-4B-Instruct-2507-Q4_K_M --kv-dtype int8 --max-seq 4608 --max-batch 32` auto-clamps `9,216 -> 6,002` pages (`11,689 / 12,288 MiB` VRAM, 3.6K prefill `1,749.6 tok/s`, zero WDDM paging).
- **Native Qwen3.5 hybrid serving (`tools/marrow_serve/hybrid_serve.blood`)**: routes `qwen35`/`qwen35moe` GGUF models directly in `marrow_serve` over `/health`, `/v1/models`, `/metrics`, `/v1/tokenize`, `/v1/detokenize`, `/v1/chat/completions`, `/v1/completions`, and `/v1/messages` (sync and SSE, ChatML special token IDs, `enable_thinking: false`, reasoning stream parser, and CUDA Graph greedy decode). Live RTX 3060 `Qwen3.5-9B-Q4_K_M --max-seq 2048` returned `'Paris'` (`0.431 s`, TTFT `409.53 ms`), 14 SSE events with `[DONE]` (`0.383 s`), Anthropic `'4'` (`0.142 s`), and `/v1/completions` `' Tokyo.\nA. True\nB'` (`0.188 s`).
