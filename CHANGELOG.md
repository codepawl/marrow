# Changelog

This file records notable changes to `marrow` for human readers. Dates follow ISO format (`YYYY-MM-DD`).

## [Unreleased]

## [0.3.12] - 2027-01-03

### Muse Glimmer 1.5 on Apple Silicon Metal

- Add native Apple Silicon Metal inference (`marrow_run glimmer`), MRW1 v3 `.marrow` packing (`Q4_G256` + `output.head1b`), DFlash-2 speculative decoding (`--draft`), and OpenAI HTTP/SSE serving (`marrow_serve`) for Muse Glimmer 1.5. Bundle `marrow_metal_glimmer.metallib` (Metal 4.0 with Metal 3.2 fallback) in the `macos-arm64` release archive. [#29](https://github.com/codepawl/marrow/pull/29)
- Accelerate Muse Glimmer on Apple M5 with `MAP_SHARED` zero-copy weight wiring, Metal 4 NAX Q4_G256 prefill GEMM (`64x64`/`32x64` + register-direct `16x16x32`) and GQA-16 FlashAttention, FlashDecoding Split-K decode attention, fused `M=1` QKV+Gate/Gate+Up+SwiGLU/RMSNorm kernels, coalesced/NAX `head1b`, and NAX FP16 DFlash-2 `conv_proj`. On a clean-boot 24 GB M5 (0 MB swap added), `pp512` rises from `66.7` to `190.6-196.7 tok/s`, `tg128@pos512` rises from `5.88` to `8.99-9.17 tok/s` (`137.3 GB/s`), and `fib-64` DFlash-2 reaches `51.64 tok/s` (`1.57 s` E2E, `64/64` exact parity). [#34](https://github.com/codepawl/marrow/pull/34)

### Metal, ONNX, and ROCm

- Rescale Metal prefill FlashAttention accumulators directly in registers to eliminate nondeterministic shared-memory handoffs on Apple Silicon, with an 8-variant repeatability and scalar softmax regression test. [#30](https://github.com/codepawl/marrow/pull/30)
- Grow automatic Metal paged KV pools on demand (starting at most 8,192 shared tokens), reject invalid paged serving limits before listening, and batch Metal prefill dispatches. [#25](https://github.com/codepawl/marrow/issues/25), [#28](https://github.com/codepawl/marrow/pull/28)
- Run 8-bit quantization (`QuantizeLinear`/`DequantizeLinear`, dynamic UINT8), `MatMulInteger`/`QLinearMatMul`, and 2D `ConvInteger`/`QLinearConv` on the host in supported ONNX graphs. Fix NCHW `Resize` output dimensions and nearest-neighbor half-pixel tie rounding, and test adjacent FP32 Resize scale boundaries against ONNX Runtime. [#17](https://github.com/codepawl/marrow/issues/17), [#28](https://github.com/codepawl/marrow/pull/28), [#32](https://github.com/codepawl/marrow/pull/32)
- Add experimental `--device rocm` for dense floating-point Hugging Face `generate` and `chat` (FP32 projection weights cached on GPU via rocBLAS, attention and KV cache on CPU). AMD hardware verification is pending. [#18](https://github.com/codepawl/marrow/issues/18), [#28](https://github.com/codepawl/marrow/pull/28)

## [0.3.11] - 2027-01-02

### Agent tools

- [Agent skill](skill/SKILL.md) recipes now cover bundle upgrades, CPU weight memory, ONNX session reuse and streamed tool calls. The quickstart checks the packaged demo, CLI, Python and MCP versions.

### Execution

- Reset the decoder prefix when clearing a chat. Reuse aligned attention tiles on CUDA and Metal and load CUDA BF16 weights directly into half storage.
- Add an opt-in Q4_0 matrix multiply in `marrow_cpu_mt`. Its Q8 activation rounding can change outputs. The FP32 activation path remains available.

### Inference and serving

- Keep BF16 safetensors weights in BF16 for CPU generation with `--quant auto` or `--quant f16`. Both modes widen values during computation. The i8 and i4 paths also keep BF16 embeddings. Use `--quant f32` for fully expanded weights. [#22](https://github.com/codepawl/marrow/issues/22)
- Use tiled attention for paged Metal prefill with FP16 KV and 128-wide heads on full-context layers without logit softcapping. Report stream failures as SSE errors, distinguish GPU memory exhaustion, roll back failed KV page copies, bound write waits and recognize declared Qwen tool calls. [#25](https://github.com/codepawl/marrow/issues/25)
- Match the CUDA GGUF session workspace to the cuBLASLt selection budget. This allocates up to 28 MiB more per session. [#24](https://github.com/codepawl/marrow/pull/24)
- Round ONNX FP16 and BF16 casts, refresh feed-dependent tensors between runs and support scalar and per-axis `DequantizeLinear` with 8-bit data. [#17](https://github.com/codepawl/marrow/issues/17)
- Inherit BERT lowercase settings for null `strip_accents` and retain JSON Schema enum choices after whitespace. [#21](https://github.com/codepawl/marrow/pull/21) and [#23](https://github.com/codepawl/marrow/pull/23)

### Benchmarks

- Check first-token parity across CUDA benchmark sessions. Preserve FP16 casts in both compiled Torch peers. Keep results from different compiler settings separate.

## [0.3.10] - 2027-01-02

- The portable `marrow` launcher checks GitHub for new stable releases in the background during interactive use. Set `MARROW_NO_UPDATE_CHECK=1` to disable reminders.
- Run `marrow update --check` to check now or `marrow update` to install the full bundle. The updater verifies SHA-256 and the runner and Hub versions before switching. It keeps the previous installation next to the new one.
- Users on v0.3.9 or earlier need to [install a new bundle once](docs/getting-started.md#upgrade-an-existing-installation) to get these commands.

## [0.3.9] - 2027-01-02

### Model loading and inference

- Pack Qwen3.5 MoE models from GGUF with `marrow_run pack`. Existing version 1 packs remain readable. Repack from GGUF to get version 2 or use `--planar` for version 1.
- Add [launch to token 128 measurements](results/marrow_stream_qwen35_hdd128.json) on a SATA hard drive and [a second prompt](results/marrow_stream_qwen35_hdd128_ice.json). These runs compare the two CLIs on fresh files, including time spent reading weights during generation.
- Group each MoE expert's gate, up and down projections in version 2 packs. Read untied embedding rows on demand. Limit the Windows worker pool to the number of active experts.
- Read raw BOOL and typed or raw INT8 and UINT8 ONNX initializers. Order nodes by dependency before execution and reject cycles. Add ReduceMax, Mod and spatial nearest or linear Resize for NCHW images.
- Accept `--device accelerate` for ONNX on macOS. Add an experimental `--device rocm` option for FP32 matrix multiplication with host tensors. Hardware validation on AMD is pending.

### Toolchain, CUDA, and Serving

- Upgraded the Blood toolchain, CI workflows, lockfile, scripts, and active docs from `0.0.28` to `0.0.30`, adding explicit `std.os.Libc` capabilities in `tools/marrow_serve/main.blood` where raw socket handles are used (`477/477` tests passing).
- Updated `tools/cuda_build.py` to validate fatbin magic (`50ed55ba`) and auto-sync `build/cuda/*.fatbin` to `build/marrow_cuda_<name>.cubin` so runtime binaries never load stale kernels.
- Added VRAM-aware auto-budgeting in `marrow_cuda_kv_batch_create` (`pkg/marrow_cuda/cuda_kv_paged.h`) using `cuMemGetInfo_v2` with 10% (min 256 MiB) headroom so large `--max-seq`/`--max-batch` configs clamp `total_pages` cleanly inside VRAM (`Qwen3-4B` `4608x32 int8` on RTX 3060 auto-budgets `9216 -> 6002` pages, `11,689 / 12,288 MiB` VRAM, 3.6K prefill `1,749.6 tok/s`, zero WDDM paging).
- Added native `qwen35`/`qwen35moe` hybrid DeltaNet/MoE GGUF serving in `tools/marrow_serve/hybrid_serve.blood`, supporting `/health`, `/v1/models`, `/metrics`, `/v1/tokenize`, `/v1/detokenize`, `/v1/chat/completions`, `/v1/completions`, and `/v1/messages` (sync JSON and SSE streaming with Qwen3.5 ChatML special tokens, `enable_thinking: false`, reasoning separation, and CUDA graph greedy decode).
- Eliminated the remaining 4 `sm_90` register spills in `e4_kv_paged_flash_tc_{f16,i8}` (`__launch_bounds__(128, 2)` in `pkg/marrow_cuda/kernels/e4_ops.cu`), reaching `0 register spills` across all 4 CUDA fatbins (`e4_ops`, `graph_ops`, `hybrid_ops`, `train_ops`, `sm_75..90`).
- Added fused batched `Q4_K` Gate+Up+SwiGLU `dp4a` GEMM (`t_gemm_q4_k_swiglu_dp4a_f32` for `M=2..32` in `train_ops.cu`, wired in `cuda_kv_decode.h` and `cuda_kv_paged.h` with `fn_swiglu_vec4` fallback and LoRA bypass), lifting Qwen3-4B RTX 3060 decode (`q4_0 512x32` `C=1`: `63.5 -> 67.6 tok/s`, `+6.4%`, `C=32`: `265.4 -> 277.9 tok/s`, `+4.7%`, `int8 2048x16` `C=16`: `179.0 -> 183.0 tok/s`, `+2.3%`, `q4_0 512x32` `C=16`: `214.6 -> 213.8 tok/s`).
- Wired `MtpAdaptiveGate` speculative decode and exact multi-turn prefix reuse (`fed_tokens` tracking plus matching `<think>\n\n</think>\n` on historical assistant messages when `enable_thinking: false`) into `tools/marrow_serve/hybrid_serve.blood`, cutting Qwen3.5-9B multi-turn TTFT by 3.8x (`T2`: `434.87 -> 114.49 ms`, `cached=447/468`, `T3`: `442.13 -> 114.69 ms`, `cached=478/498`, `prefix_cache_hits=2`).
- Unlocked native `Q4_K` block uploads (`GgufBlockUpload.try_upload` first in `pkg/marrow_nn/decoder_loader.blood`, `Q4_K` in `packed_gguf_value`, and tied `lm_head` `dp4a` activation for `index == 0` in `pkg/marrow_cuda/cuda_kv_decode.h`), rewrote `t_deq_q{4,5,6}_k_to_f16` with contiguous 512B `uint4` warp stores and register-only `marrow_get_scale_min_k4_u32` (cutting `t_deq_q4_k_to_f16` `330.2 -> 230.7 us` at `0` register spills across `sm_75..90`), added `t_gemm_q{4,6}_k_dp4a_m16_f32` (`m_tile=16`), and tuned the `M=16` `dp4a`-to-`cuBLASLt` crossover (`kv_ggml_use_dp4a`, keeping huge `lm_head` on `dp4a` and pre-allocating layer-only `d_a16`/`d_b16` in `marrow_cuda_kv_batch_create`). Verified on RTX 3060 `Qwen3-4B`: `q4_0 512x32` `C=1`: `67.6 -> 95.80/96.50 tok/s` (`+42.2%`), `C=16`: `213.8 -> 240.55/233.26 tok/s` (`+10.8%`), `C=32`: `277.9 -> 293.88/315.39 tok/s` (`+9.6%`), `int8 2048x16` `C=16`: `183.0 -> 225.36/229.49 tok/s` (`+24.3%`), 4K prefill (`3,641` tok): `1,749.6 -> 1,807.9 tok/s` (`+3.3%`), free VRAM before KV pool: `7,784 -> 8,612 MiB` (`+828 MiB`, `6,002 -> 6,618` pages).

### Native .marrow pack (MRW1), CPU SIMD, and CLI/Dashboard

- Added the `MRW1` `.marrow` pack format (`pkg/marrow_io/marrow_pack.blood`, `tools/marrow_run/pack_cli.blood`, `tools/marrow_run/pack_writer.h`, `tools/marrow_run/mrw_reader.blood`) with embedded tokenizer, 4096-byte alignment, contiguous GPU-first layout, and `marrow_run inspect` support.
- Kept quantized `linear_attn.out_proj.weight` in native GGML format (`pkg/marrow_io/qwen35_gguf.blood`) and permuted activation heads on GPU inside `h_rms_norm_gated_f32` (`pkg/marrow_cuda/kernels/hybrid_ops.cu`), shrinking `Qwen3.5-9B` `.marrow` from `6.21 GB` to `5.69 GB` (`4.54 s` vs `10.25 s` median pack time on NVMe) and keeping `Qwen3.5-35B-A3B` pack overhead to `+3.1 MB` over the `22.02 GB` GGUF source.
- Mapped host MoE experts directly from disk for both GGUF and MRW1 with Windows route-batched prefetching (`pkg/marrow_cuda/marrow_hybrid_shim.c`, `pkg/marrow_cuda/marrow_cpu_moe.h`). On paired `Qwen3.5-35B-A3B` RTX 3060 trials (identical 12/12 output IDs), median launch-to-exit improved from `4.56 s` to `3.62 s` fresh and `3.14 s` to `2.41 s` rerun on NVMe (`results/marrow_startup_qwen35_pc.json`), and `83.74 s` to `74.55 s` on a WD10EZEX SATA hard drive (`results/marrow_startup_qwen35_hdd.json`).
- Added pure Blood `f32x8` CPU SIMD unary kernels (`results/cpu_simd_unary_pc.json`), hitting `2.66x` on RMSNorm, `2.33x` on GELU tanh, and `1.62x` on Tanh vs PyTorch 1T (`512x512` F32).
- Hardened `.gitignore`, `marrow` CLI/dashboard tracking, `tests/marrow_pack_regression.py`, `tests/benchmark_marrow_startup.py`, and paired startup checks inside `tests/regression_guard.py`.

## [0.3.8] - 2027-01-01

### Performance and CUDA

- Added `OnnxDeviceSession` (`pkg/marrow_io/onnx_session.blood`, `caps: []`, `0 unsafe`) and CUDA Graph replay in `marrow_run` for static ONNX graphs (`resnet18_224_f32.onnx` `182.859 -> 1.876 ms`, `97.5x` faster, `bge_small_en_v1_5_f32.onnx` `221.429 -> 4.338 ms`, `51.0x` faster, both `cos=1.00000000` on RTX 3060).
- Extended `t_gemm_{q4_k,q5_k,q6_k,q8_0}_dp4a_f32` from `M<=8` to `M=2..32` via `blockIdx.y` tiling (zero register spills, backwards-compatible signature) and pre-allocated `d_q8_1`/`d_row_tmp` for `max_batch` inside `marrow_cuda_kv_batch_create` so paged CUDA Graph capture never reallocates.
- Implemented real symmetric paged `q4_0` KV cache (`kv_dtype == 3`, `e4_kv_paged_rope_append_q4`, `e4_kv_paged_rope_chunk_q4`, `e4_kv_paged_gqa_sdpa_q4`, `e4_kv_paged_causal_sdpa_q4`, `e4_kv_paged_flash_tc_q4` at `0` spills across `sm_75..90`), saving `2,111 MiB` VRAM on Qwen3-4B (`4608x16`: `8,998 -> 6,887 MiB`), lifting 4K prefill to `1,663.2 tok/s` (`+8.0%`), and reaching `221.0 tok/s` at `C=32` (`512x32`) with `cos(fp16, q4_0) = 1.000000`.

### Serving, grammar, and packaging

- Eliminated both `501 Not Implemented` stubs in `marrow_serve` by wiring live streaming GBNF prefix/EOS logit masking (`gbnf_accepts_prefix`, `gbnf_allowed_next_bytes`, `mask_logits_gbnf` in `pkg/marrow_grammar/gbnf.blood`) and live `--lora name=dir` PEFT multi-adapter hot-swap across `marrow_serve`, CUDA (`cuda_kv_paged.h`), `stream_shim.c`, and Metal link stubs (`metal_run_shim.m`), preserving CUDA Graph replay on base steps and isolating LoRA slots from the shared radix prefix cache.
- Bundled and verified the `marrow_dlpack` shared library (`marrow_dlpack.dll` / `libmarrow_dlpack.so` / `libmarrow_dlpack.dylib`) in `scripts/package_release.py`, checking unpacked Python `Tensor`, matmul, DLPack round-trip, and `live_handles()==0`.
- Expanded workspace test coverage to `477/477` passing tests under `blood test --frozen`.

## [0.3.7] - 2027-01-01

### Pure core, runtime, and CLI

- Switched all 8 README and benchmark SVG charts plus the `--view` HTML visualizer to OpenMono (subsetted WOFF2 embedded per SVG), with updated RTX 3060 serving and CUDA Graph visuals.
- Highlighted the 8 pure core packages at `caps: []` and `0 unsafe` (`marrow_core`, `marrow_autograd`, `marrow_nn`, `marrow_optim`, `marrow_io`, `marrow_tokenizer`, `marrow_grammar`, `marrow_prof`) alongside `marrow_distributions`, `marrow_test`, and `marrow_cblas` in `workspace.blood`, expanding workspace coverage to `475/475` passing tests under `blood test --frozen`.
- Added `--trace <FILE>` Perfetto JSON span and `gpu_mem_info` VRAM counter recording (`allocated_bytes`, `reserved_bytes`, `peak_bytes`) across `.pt2`, `.onnx`, `generate`, `hybrid`, `train`, and `finetune`.
- Added `--view <FILE>` self-contained 3-level semantic HTML visualizer (`pkg/marrow_prof/visualizer.blood`, `caps: []`, `0 unsafe`) across `.pt2`, `.onnx`, `generate`, `hybrid`, `fit`, and `--inspect --view` (`marrow_run model.pt2 --inspect --view report.html` and `marrow_run model.onnx --inspect --view report.html`).
- Added cross-context tensor `ctx_id` aliasing checks in `pkg/marrow_core/context.blood`, `graph_builder.blood`, and `parallel.blood`, ONNX `Constant` folding and `.npy` input loading fixes, `Softmax4D` accuracy fixes, and `CpuMt` SIMD speedups.
- Added `--mode iq4_xs` native `IQ4_XS` GPU GEMV quantization and GGUF tokenizer KV preservation, plus `marrow_run finetune` help wrapping under 80 columns.

### CUDA and Metal optimizations

- Added paged Tensor Core `m16n8k16` flash prefill (`e4_kv_paged_flash_tc_f16`, `e4_kv_paged_flash_tc_i8`) and 8-warp split-KV paged decode (`e4_kv_paged_gqa_sdpa_f32`/`f16`/`i8`), cutting Qwen3-4B 4K paged prefill on idle RTX 3060 to `2.657 s` (`1,531.4 tok/s`, `5.77x` faster than Wave 2 and `28.7x` faster than Wave 1) and raising `C=16` uncached decode to `150.30` to `153.14 tok/s` (`+34.6%`) and warm prefix-cached decode up to `202.53 tok/s`.
- Added `paged_only` scratch capping (`act_seq = min(max_seq, 512)`) in `pkg/marrow_cuda/cuda_kv_decode.h`, saving `903 MiB` VRAM on Qwen3-4B at `max-seq 4608` (`10,843 -> 9,940 MiB`).
- Added dynamic NVTX range instrumentation (`nvToolsExt64_1.dll` / `libnvToolsExt.so` with no-op fallback), `cuBLASLt` `GELU_BIAS` (`36`) and `RELU_BIAS` (`6`) epilogue fusion with automatic bias-only fallback, W8A16 small-batch Tensor Core GEMM (`t_gemm_q8_w8a16_f32`), native `IQ4_XS` GPU GEMV (`t_gemv_iq4_xs_f32` / `t_deq_iq4_xs_to_f16`), and symmetric `--kv-dtype q4_0` CUDA kernels (`t_kv_*_q4_sym`).
- Enabled `.pt2` CUDA Graph capture across embedding-based models via `skip_checked_classes` and `graph_capturing` guards (`bge_small` `4.402 ms`, `llama_85m` `7.428 ms`, `resnet18` `1.691 ms` median at `cos=1.0000000`), added `hybrid` `devpos` CUDA Graph capture with pinned host buffers and async `H2D`/`DtoD` copies (`Qwen3.5-9B` `49.49` to `49.66 tok/s` `tg128`), and fixed the ONNX GPU execution bottleneck (`bge_small` CUDA `7,371.734 -> 198.034 ms` idle / `100.38 ms` boosted, `37.2x` to `73.4x` speedup at `cos=1.0000000`).
- Resolved CUDA shared-memory slot-0 WAR hazards in `device_ops.inc.cu` and `e4_ops.cu` (`e4_block_sum_256`), resolved Metal/CUDA P0 hazards, and extended `check_cuda_smem_barriers()` in `tests/regression_guard.py` across all `pkg/marrow_cuda/kernels/*.cu` files (plus fatbin magic `0xba55ed50` checks in `tests/windows_cuda_build.py`).
- Hardened GPU runtime and linear-attention kernels (`1ee49d8..496bdce`): added `empty_device_cache` (`DEV_OP_EMPTY_CACHE = 65`) with anti-slab-pinning pool guards, portable multi-arch CUDA fatbins (`compute_75` PTX + `sm_75..90`), `ag_sdpa_window` (0-byte-mask Sliding Window Attention), `ag_causal_conv1d`, `ag_gated_delta_rule_ext`, `ag_momentum_delta_rule_ext`, `ag_sparse_bank_gdn`, Metal ops `70` to `73` parity, `CudaTrainGraph`, WY sparse/momentum barrier optimizations, `O(D^3)` to `O(D^2)` backward fixes, and `dev_scratch_reserve` OOM recovery.

### Serving, Hub, MCP, and Python DLPack

- Expanded `marrow_serve` `GET /metrics` with `LatencyHistogram` Prometheus histograms (`marrow_ttft_seconds`, `marrow_tpot_seconds`, `marrow_e2e_seconds`), `marrow_queue_depth`, `marrow_http_errors_total`, and live VRAM gauges (`marrow_vram_allocated_bytes`, `marrow_vram_total_bytes`).
- Added strict HTTP/1.1 framing validation (`400 Bad Request` / `413 Payload Too Large` with `Connection: close`), OpenAI SDK explicit `null` field tolerance across chat and text completions, and `StreamDetokenizer.flush()` / `ReasoningStreamParser.flush()` SSE flushing fixes.
- Upgraded `python/marrow/__init__.py` and `pkg/marrow_py/dlpack_bridge.c` with DLPack v1 CUDA zero-copy (`K_DL_CUDA` import/export, `cuMemcpyDtoH_v2` host copy, `_require_open()`, `__dlpack_device__()`, DLPack v1 `__dlpack__`), pure-C capsule destructor (`marrow_py_dlpack_capsule_destructor`), dynamic slot table with 32-bit generation tags, and cache-blocked `64x64` `ikj` CPU matmul.
- Added `@commit` (`@<40-hex-sha>`) revision parsing, cache key preservation, and `HF_ENDPOINT` HTTPS validation in `marrow_hub`, and expanded `marrow_mcp` to 7 tools (`marrow_info`, `marrow_doctor`, `marrow_models`, `marrow_fit`, `marrow_inspect`, `marrow_generate`, `marrow_quantize`) with JSON-RPC `arguments: null` handling for zero-arg tools and `q4_0` KV fit estimation.

### Training, autograd, and reductions

- Auto-synced direct `opt.lr` edits on `.step()` across all optimizers alongside `AdamW8bit` per-group LR scaling.
- Preserved small CPU BCE-with-logits losses and gradients for confident predictions using `std.f64.log1p(std.f64.exp(-std.f64.abs(x)))` and tail-last subtraction (#10).
- Honored `keepdim=true` on global `Context.argmax` and `Context.argmin` reductions across both CPU and GPU (#11).

### Community and repository hygiene

- Added `CONTRIBUTING.md`, `SECURITY.md`, `.github/ISSUE_TEMPLATE/{bug_report.yml,feature_request.yml,config.yml}`, `.github/PULL_REQUEST_TEMPLATE.md`, `.github/dependabot.yml`, read-only `permissions: contents: read` in CI workflows, and updated GitHub Actions versions (paired with the `Protect main` GitHub repository ruleset, which is a GitHub-side setting with no local file in `.github/`).

## [0.3.6] - 2026-12-30

### Installation and benchmarks

- Added portable archives with the five native tools, project launcher, Hybrid 25M trainer, agent skill and examples. Windows and Linux archives include multi-architecture CUDA modules. The macOS package uses Metal.
- Added a release check that extracts each archive into a new directory, runs the native quickstart, checks MCP and resumes a project through the packaged launcher.

- Added verified download commands for Windows, Linux and macOS. The [quickstart](README.md#quickstart) trains and resumes a checkpoint on CPU.
- Linked the [agent skill](skill/SKILL.md) to the project CLI, model recipes and MCP tool schemas. Updated CLI help for GGUF and KV cache options.
- Fixed `marrow_bench --help` writing a file instead of showing usage.
- Published [T4 latency and M5 operation tables](docs/benchmarks.md). The [T4 chart](README.md#qwen3-06b-on-one-nvidia-t4) separates time to first token from total time for 16 tokens.
- Corrected the M5 diagnostic. Three of four isolated attention kernels took less time than the corresponding MLX operations. The dispatch comparison remains 13 of 16.

### Toolchain and packaging

- Upgraded Blood workspace, lockfile (`blas`, `csv`, `gguf`, `zip`), CI workflows, scripts, and docs from `0.0.25` to `0.0.28`.
- Fixed stricter `0.0.28` checker and lint findings: `GrammarState.is_complete(schema)` in `marrow_grammar`, `shard.entries()` cloning in `marrow_io`, explicit `marrow_autograd` dependency in `tools/marrow_run/package.blood`, dead `g_u` local in `pkg/marrow_core/ops_math.blood`, and end-to-end `--kv-quant-start` wiring across `marrow_run` and `marrow_serve` (`marrow_run_kv_set_default_quant_start` applied before `kv_finalize` on Metal and CUDA).

### Apple Metal and CUDA

- Added Apple10 Metal 4 register-only `16x16` SDPA forward and stacked/tile-packed MPS blocked VJP backward, lazy Metal pipeline compilation, opt-in `MARROW_METAL_ARCHIVE=1` binary archive caching, and vectorized BF16/tail Cross-Entropy.
- Added double-buffered `smB[2]` NAX prefill tiles (`q8`, `q4`, GGUF `64x64`), `M=32` NAX prefill kernels (`f16`, `f16_acc`, `q8`, `q4`, `gguf`) for `16 <= seq_q <= 32`, `mt_kv_rmsnorm_f32_and_f16` (removing redundant FP32 to FP16 prefill casts), vectorized `float4->half4` `mt_kv_f32_to_f16`, fused `mt_kv_swiglu_f32_and_f16`, `mt_kv_rope_append_tab_i8`, and GPU `Q4_0` KIVI KV cache (`--kv-dtype q4_0`, optional `--kv-quant-start <N>` FP16 sink preservation).
- Vectorized Metal NAX SDPA loads/stores (`vec<T,4>`), eliminated redundant FP32 P register copies, added aligned `BQ=32, BK=32` two-phase causal NAX SDPA kernels (`*_a`) with exact `skip_hi` tail elimination, `function_constant` specialization for `causal`/`write_lse`, `cooperative_tensor`-resident FP16 `O` accumulators (`hd64`/`hd128`), `metal::uniform<float>` scaling, branchless row-level `nm_safe` softmax, `id == 4` V register-pressure split on `hd128`, pre-scaled `Q` on `hd64_f32`, vectorized `md_sdpa_bwd_delta` (`float4`), causal early-out plus vectorized lower-triangle quads in `md_sdpa_vjp_ds4`, direct `float4`/`half4` fast paths in norm forward kernels, and fused single-pass multi-row `md_rmsnorm_bwd_fused`/`md_layernorm_bwd_fused` plus `md_norm_reduce_partial`.
- Removed `simd_shuffle` leader overhead across Metal INT4 `g64` decode kernels and switched `mt_kv_gemm_q4_h`, `mt_kv_qkv_q4_rms`, and `mt_kv_gemv_q4_rms_h` to `2 rows/sg` (`8 rows/TG`) direct L1 `half` reads for higher occupancy.
- Wired `cublasLt` epilogue activation modes (`RELU_BIAS`, `GELU_BIAS` with bias-only fallback), raised CUDA Graph workspace cap from 4 MB to 32 MB, wired Ozaki exact INT8 split GEMM (`MARROW_DETERMINISTIC=2`), and added CUDA `t_fused_qk_norm_rope_f16`, `t_marlin_w4a16_prefill`, `t_kv_rope_append_freq_q4`, and `t_kv_gqa_sdpa_q4` kernels with `kv_dtype == 3` and `marrow_cuda_kv_set_quant_start`.
- Added `GROUP_N=8` L2 swizzle and native GGUF prefill kernels (`Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`), byte-safe `Q8_0` loads, `FA256`, M-invariant split-KV decode, 0-barrier paged chunk SDPA, single `F32 -> F16` projection casting per layer, async CoW fork blit, batched `forward_raw_hidden`, and GPU argmax.
- Added Metal `im2col`/`col2im` MPS Conv2D fast paths, simdgroup-parallel BN2D/GroupNorm, batched BF16 BMM, activation ops in `mmg_prepare_conv_stack`, and `--device metal`/`cuda` routing for `.onnx` in `marrow_run`.
- Added `cublasLt` epilogue constants (`RELU_BIAS`, `GELU_BIAS`), raised CUDA Graph projection autotuning cap from 8 to 24, added `cuda_build.py --all --check-spills` register-spill verification (0 spills across all 4 fatbins), and added 2-tier determinism primitives (batch-invariant fixed-order GEMM/RMSNorm, Ozaki 3-pass exact INT8 dot, and polynomial `exp_det_f32`).

### Training, precision, and quantization

- Fixed double averaging during gradient accumulation in `marrow_run train` and `finetune`. The trainer now averages gradients once before clipping.
- Added `DType.F8E5M2`, `dtype_code_i64` FP8 codes, `dev_moe_topk_router`/`dev_fp8_gemv`/`dev_ssm_step` wrappers, NF4 SIMD GEMM, NF4 double-quant scales, and fake-quant STE helpers.
- Added `ag_linear_cross_entropy_fwd_bwd` (online LSE, softcap, gradient filtering, Kahan `dW`) with a GPU-resident chunked Cut CE fast path, fused GPU `AdamW8bit` step kernel (`DEV_OP_ADAMW8BIT_STEP = 64`) with pinned device-resident moments/quant maps on Metal and CUDA, `ag_tiled_mlp`, `ag_affine_scan_with_state`, `ag_gated_delta_rule`, `MultiStep4`/`CosineWarmRestarts`/`OneCycle` schedulers, `selective_log_softmax`, `grpo_loss`, `dpo_loss`, `rsLoRA`, and `UnifiedTrainer.finish_micro_step_adamw8bit`.
- Extended GGUF decoding to `Q4_1`, `Q5_1`, `Q8_1`, `Q8_K`, `TQ1_0`, `TQ2_0`, repacked `Q4_0`, IQ byte-len metadata, and multiplication-free `ternary_lut15_gemv_f32`. Added safetensors adapters for GPTQ, AWQ, bitsandbytes NF4, and FP8 blockwise scaling.
- Added native GGUF v3 quantizers (`Q8_0`, `Q4_0`, `Q4_K`, `IQ4_XS`) with `--imatrix` importance weighting in `marrow_run quantize`, asymmetric `KiviQ4KvCache` with sink preservation and learnable sink logits, `CpuMt` 2D `(M, N)` GEMM tiling with SIMD `f32x8` RMSNorm/softmax, and ARM64 NEON `SDOT` `Q8_0` plus BF16/FP16 GEMV fast paths.

### Grammar, tokenizer, serving, Hub, and Python

- Added pure-Blood GBNF parser/matcher, `StructuralTagMatcher`, `AdaptiveTokenMask`, `compute_fast_forward_tokens`, 2-tier Hot/Cold BPE merge queue, `O(1)` `StreamDetokenizer`, and `render_chat_with_tools_and_thinking`.
- Added `ReasoningStreamParser` with reasoning budget auto-close, `MultiLoraRegistry`, `HiCacheTierTable` (`Gpu`/`Cpu`/`Disk`), EAGLE `build_tree_attention_mask`, and exact `speculative_rejection_sample`. Wired live `marrow_serve` HTTP routes (`POST /v1/messages`, `POST /v1/responses`, `POST /v1/tokenize`, `POST /v1/detokenize`), CLI flags (`--reasoning-budget <N>`, `--lora <name>=<path>`, `--kv-dtype q4_0`, `--kv-quant-start <N>`), `StreamDetokenizer` SSE output, and `typical_p`/`xtc`/`dry`/`MirostatV2`/`logit_bias` samplers.
- Added GPU-resident `run_onnx_device` with 15 additional ONNX operators (`Constant`, `Cast`, `Shape`, `ConstantOfShape`, `Range`, `Expand`, `Where`, `Equal`, `Less`, `Greater`, `Clip`, `Split`, `ReduceSum`, `ArgMax`, `TopK`) and fixed Blood 0.0.25 strict-build issues across `onnx.blood`, `llm_cli.blood`, and `marrow_serve/main.blood`.
- Added `@revision` and `HF_ENDPOINT` support plus `parse_safetensors_index_shards` in `marrow_hub`, and a zero-copy `marrow.Tensor` DLPack wrapper in `python/marrow/__init__.py`.

## [0.3.5] - 2026-12-29

### Training and inference

- Train a [local project](docs/project-cli.md), resume it, generate text, compare checkpoints and export weights with `marrow`. The Linux and Windows source installers also build the Hybrid trainer.
- Watch loss, speed and progress in the terminal or compare runs in [the dashboard](docs/dashboard.md). Stream JSONL metrics with `--live-telemetry` and export to TensorBoard, offline W&B and MLflow SQLite with `--track`.
- [Fit CPU models in Blood](docs/model-api.md) with `Model.sequential`, save weights in memory and diagnose mismatched input shapes.
- Use the CPU SSD decoder for Hybrid 25M generation. Unsupported paths now reject the model before decoding. Version 0.3.4 could silently treat SSD layers as attention.
- Reject quantization output paths that point to the source weights, including hard links.

### Performance and numerics

- [Benchmark prefill separately from decode](docs/benchmark-methodology.md#comparing-resident-cuda-engines). FP16 CUDA prefill groups projections, reuses scratch space and caches up to eight graphs. Every replay processes all prompt tokens.
- Fuse gate/up with SwiGLU and QKV with normalization and RoPE for eligible short prompts on NVIDIA Turing. Older CUDA modules retain the previous path. Long-context decode can split 128-wide attention heads across blocks.
- Parallelize CPU attention over prompt rows and reuse packed inputs. Batch supported prompts during partial CUDA offload and skip intermediate vocabulary projections on the paged path.
- [Group gradients](examples/ddp/README.md#measure-hybrid-25m-across-two-hosts) for distributed training. Two ranks can exchange the 74 gradients of Hybrid 25M in one FP32 payload each and compute means in double precision.
- Preserve small probabilities when summing over large vocabularies in CPU softmax and log-softmax.

## [0.3.4] - 2026-12-29

- Download `marrow_hub` alongside `marrow_run` on Windows, Linux and macOS. Both tools report their version and include SHA-256 checksums.
- Resume [Hybrid 25M](examples/hybrid25/README.md) from a `.mckpt` file with AdamW moments, parameter counters, scheduler position, random state and token offset.
- Compare full-batch and two-rank training with `tests/gpu_ddp.py --scale`. The check compares gradients, final weights and validation loss before reporting throughput.
- Test each release with a new project, distributed training and Hub inspection. The Linux checks also cover inference and resuming a checkpoint on Ubuntu 24.04.

- Train user-defined graphs with `AdamWTrainer` and a differentiable affine recurrence on CPU or CUDA. The Hybrid 25M example keeps the architecture in the application.
- Fix reused tapes, stale labels, broadcast loss gradients, masked attention, integer views, CPU half casts and transposed convolution output padding. Reject invalid shapes and non-finite training gradients before an update.
- Compile GraphBuilder plans, inspect training statistics and run DDP or sharded training with a shared directory.
- Import supported Keras 3 inference graphs through ONNX. Fix batched ONNX normalization. Pin Hub downloads and inspect local safetensors.
- Load paired PNG and PCM WAV samples. Export static classifiers for WebGPU or freestanding C, with an Android JNI example.
- Preserve shared gradients until the last parameter releases them. Count AdamW and Adagrad updates per parameter so intermittent branches resume at the correct step.
- Keep 64-bit IDs intact during indexing and CSV loading. Handle partial gather and scatter shapes on CPU and CUDA, including repeated indices in backward.
- Check safetensors headers and shard assignments before inference. Preserve existing Hybrid 25M checkpoints if another process writes to the same path.
- Match CPU bias order in C and WebGPU exports. Re-export existing WebGPU bundles together so the loader can check the shader against its manifest.

- Update and free shared decoder weights once per allocation on CUDA and Metal. This covers tied embeddings and blocks used at multiple depths.
- Load tied Llama weights saved under either `model.embed_tokens.weight` or `lm_head.weight`. Reject incomplete untied checkpoints during evaluation and fine-tuning.
- Handle literal replacements and byte fallback in tokenizer decoder sequences. Split Unicode punctuation separately from words in byte-level BPE.
- Accept `response` as an alias for `completion` in prompt pairs. Skip SFT rows that have no target after truncation and report an error if none remain.
- Keep test-only scheduler bindings out of the `marrow_cpu_mt` dependency when Blood fetches it from Git.

## [0.3.3] - 2026-12-28

- Build the Linux x86-64 runner on Ubuntu 24.04. Check its glibc requirements and run a training step in a clean Ubuntu 24.04 container before publishing.
- Fix Windows CUDA builds when temporary paths contain spaces. CI and release builds now compile the kernels with those paths using NVIDIA's compiler.

## [0.3.2] - 2026-12-28

- Keep quantized GGUF weights packed on CPU and CUDA. The `fit` command now accounts for packed weights, projection biases and normalization weights.
- Validate tensor shapes and honor all end tokens during CPU and hybrid generation. Keep CUDA workspaces and caches on the GPU that owns them.
- Reuse prompt prefixes on CUDA and Metal servers. Keep queued requests in order, stop work after a disconnect and return token bytes with log probabilities.
- Preserve chat history after an invalid turn, withhold stop strings during streaming and report tool errors to MCP clients.
- Resume training when JSONL formatting changes but the tokens stay the same. Report checkpoint and telemetry failures separately.
- Fix ONNX Gemm bias broadcasting and read NumPy v1 files in either byte order and memory layout.
- Build with [Blood 0.0.25](https://github.com/anomalyco/blood/releases/tag/v0.0.25). Rebuild CUDA kernels with the new runner. Blood 0.0.24 users need no source rewrite.

## [0.3.1] - 2026-12-28

- Prevent training and fine-tuning logs from overwriting datasets, model files or checkpoints. Explain how to recover after an interrupted checkpoint write.
- Fix batched ONNX MatMul with shared weights, including empty batches. Check fixed and shared input dimensions in ONNX and enforce direct symbol bounds and equality in PyTorch exports.
- Stream complete UTF-8 characters, hide matched stop strings and emit the finish reason before the final server event.
- Read the Qwen2 pre-tokenizer from GGUF metadata so code and numbers split like the original tokenizer.

## [0.3.0] - 2026-12-28

- Restore Llama Q/K row order in GGUF and preserve per-block scales in mixed Q4, Q5, Q6 and Q8 models. Some models need more device memory because the decoder expands blocks whose scales cannot fit a per-row INT8 layout.
- Keep split UTF-8 characters intact during generation and streaming. Token counts and IDs still include an unfinished final character.
- Train on JSONL, resume AdamW with validated v2 checkpoints and count optimizer updates across gradient accumulation. Report trainable elements separately from tensor counts and distinguish allocator usage from device usage.
- Preserve dynamic batch sizes in exported graphs, accept FP16 inputs, handle integer indexing and HardSwish, and report unsupported nodes and invalid outputs.
- Load embedded GGUF tokenizers and packed INT4/INT8 projections. Support CPU chat, Qwen3 thinking controls, model names in the server and bounded metadata reads in `fit`.
- Build the hub and CUDA kernel files during setup. Generate an independent Blood workspace with `scripts/new_project.py` and try the handwritten digits example.

- Added Wave E0 through E5 upgrades: resolved 15 P0 correctness/memory/ABI bugs, added `GraphBuilder` DSL and Model Zoo (`ResNet`, `ConvNeXt`, `ViT`, `UNet`, `CausalLM`, `MoELM`), GPU QLoRA with gradient checkpointing and `mckpt` v2, trie grammar and continuous-batching `marrow_serve`, CPU-GPU layer offload (`--gpu-layers`), DDP/TP/VLM seams, extended ONNX/DLPack/AOT v3, and Demo WOW 1 & 2 (`6/6` E0-E5 gates PASS, `GPU_E5_OK leak=0`).
- Added native `marrow_run hybrid` Qwen3.5 Gated DeltaNet and Qwen3.5-MoE engine (`caps: []` mapping/template/MTP gate in pure Blood, CUDA `dp4a` + batched `m=2..8` GEMM, embedded GGUF tokenizer `--prompt`, EOS stop, and macOS `-9` stubs). Fixed `sh_gate_scalar` to read post-RMSNorm activations, added pure-C AVX2+FMA GGML `Q8_0`/`Q4_K`/`Q5_K`/`Q6_K` kernels with an 8-worker SRWLOCK/pthread pool (`moe_st_vs_mt max_err=0.000000`), and added MTP draft-head loading with true DeltaNet snapshot/rollback.
- Verified real `Qwen3.5-9B-Q4_K_M.gguf` (`16/16` parity, `prefill_ms` `161.182 -> 89.685 ms`, `decode_tps` `49.90 tok/s`, `tg128_tps` `48.32 tok/s`, `pp512_ms` `423.492 ms` / `1208.99 tok/s`) and real `22.02 GB` `Qwen3.5-35B-A3B-Q4_K_M.gguf` (`256` experts, direct GPU `Q8_0` embeddings via `h_embed_q8_0`, vector-accum AVX2+FMA + worker pool up to `16` threads: `decode_tps` `1.12 -> 22.84 tok/s` [`20.4x`], up to `25.28 tok/s` in multi-turn chat with `7.57 GB` free VRAM on RTX 3060 12 GB). Added daily UX commands (`marrow_run doctor`, `marrow_run models`/`ls`, short-name resolution, `qwen35`/`qwen35moe` auto-routing, live streaming, multi-turn `--chat` with native Qwen3.5 special token IDs and `--no-think`, `scripts/install.ps1 -Global`), plus modular `skill/SKILL.md` and `skill/recipes/`. Cleaned unused locals in `ops_vision_ext.blood`, `cpu_kv_backend.blood`, and `llm_cli.blood`. Cross-OS verified `198/198` tests on Windows and macOS Apple M5.

- Upgraded the toolchain to Blood `v0.0.24` on Windows and macOS (`148/148` tests, `8/8` regression checks).
- Fixed tokenizer parity (`25/25`), streaming `.pt2` memory growth, and CUDA quantized prefill Tensor Core dispatch. Also fixed two-stage argmax, GPU sampling, in-place optimizer updates, pool cap enforcement, and Metal session isolation.
- Added unified GPU `Backend` device dispatch across `marrow_autograd`, `marrow_nn`, and `marrow_optim` (`21/21` architecture and dtype parity checks across Windows and macOS, zero leaks). Core packages remain at `caps: []` and `0 unsafe`.
- Added opt-in `marrow_swage` dynamic CUDA loader, opt-in `marrow_cpu_mt` multithreaded CPU kernels (`5.82x` to `15.37x` on Windows, `5.80x` to `13.68x` on macOS), and `marrow_run --device` (`cuda`, `metal`, `accelerate`, `cpu`).
- Added real HuggingFace `Qwen3-0.6B` BF16 streaming and `GGUF Q4_K_XL` loading across CUDA and Metal (`16/16` greedy token parity against PyTorch on both OS, `LIVE_ALLOCS=0`). Through `marrow_swage`, Qwen3-0.6B reached `199.67 tok/s` in BF16, `364.09 tok/s` in NF4, and `469.99 tok/s` in NF4 with quantized LM head on RTX 3060.
- Added native BF16 `CUDAGraph` replay (`2.42x` to `3.44x` speedup) and tiled FlashAttention-2 Tensor Core attention (`head_dim` `32` to `256`, `8/8` parity) on RTX 3060. Kept FP16 weight VRAM at `1.00x` to `1.03x` of theoretical size and lifted `long_seq_decoder` (`6.819 ms` BF16, `1.09x` vs PyTorch) and `mha_rotary_256` (`1.980 ms` FP16, `1.07x`, and `2.161 ms` BF16, `1.14x`).
- Added CUDA quantized bandwidth, prefill, and mixed-quant GGUF optimizations (Phase B5) on RTX 3060. Added `t_embedding_fwd_q8` and `t_embedding_fwd_q4` for quantized tied embeddings. Added 2D `uint4` dequant kernels (`t_deq_q8_to_f16_v16`, `t_deq_q4_to_f16_v32`) and `uint4` INT8 GEMV kernels (`t_gemm_q8_f32`, `t_gemv_qkv_q8_f32`, `t_gemv_swiglu_q8_f32`). Lowered the Tensor Core prefill threshold from `seq_q >= 16` to `seq_q >= 4`. Added `Q4_0`, `Q8_0`, `Q5_K`, and `Q6_K` mixed-quant GGUF uploads in the LLM gates. Kept low-register `r2` `uint32_t` INT4 GEMV after rejecting regressed `r4` shared-memory kernels. On `Qwen3-0.6B` (`results/b1_gate_pc.json`, `results/b4_cuda_decode_pc.json`), GGUF Q4_K_XL weight VRAM fell from `867 MB` to `579.37 MB` (`-50.8%` from `1,178 MB`). GGUF decode reached `358.33 tok/s` (`16/16` parity, beating `swage nf4` at `354.47 tok/s`). HF FP16 prefill dropped from `14.395 ms` to `6.313 ms` and decode reached `226.05 tok/s`. Synthetic `llama_8l_d768` INT4 hit `1,991.08 tok/s`, `llama_12l_d1024` INT8 hit `1,020.35 tok/s`, and `llama_12l_d1024` INT4 hit `1,083.70 tok/s` (`live_allocs=0`).
- Added real-LLM and zero-host-sync CUDA KV decode optimizations (Phase B4) on RTX 3060. Added `t_embedding_fwd_f16` for FP16 tied embeddings, direct GPU BF16 conversion (`t_bf16_to_f16`, `t_bf16_to_f32`), fused QKV with decoupled `head_dim` and bias support, and single-sync `CUDAGraph` greedy decode (`t_kv_step_chain`, `marrow_cuda_kv_decode_greedy_steps`). On real `Qwen3-0.6B` (`results/b1_gate_pc.json`, `results/b4_cuda_decode_pc.json`), tied FP16 embeddings cut weight VRAM by `311 MB` (`1,503 -> 1,192 MB` HF FP16 and `1,178 -> 867 MB` GGUF Q4_K_XL). HF FP16 decode rose from `172.87` to `217.80 tok/s` (`14.395 ms` prefill) and GGUF Q4_K_XL rose from `166.63` to `263.38 tok/s` (`9.394 ms` prefill). All seven Phase B4 checks and Phase B1 (`16/16` HF, `16/16` GGUF) passed with `tokens_exact=True` and `live_allocs=0`.
- Upgraded Apple Silicon Metal 4 NAX GEMM (`14.43 TFLOPS` at `4096^3`, `max_diff_vs_mps = 0.00000`). Added K-split FP16 and branchless Q4 decode GEMVs and deduplicated `f32_to_f16` prefill casts. Kept encoder tiles at `16x16 sg=1` and `32x16 sg=1` with FP16-only `kRelaxed` and `fast::exp`. Added five fused RMSNorm plus decode GEMV kernels (`mt_kv_*_rms`). Added single-command-buffer multi-token greedy decode (`kv_decode_greedy_steps`). Verified `metal_decoder_parity` (100% PASS), `metal_transformer_parity` (`8/8` PASS), and `tokens_exact=True` with `live_allocs=0` on `phase_b3_metal_gate.py`. Idle Mac M5 `b3_gate_macos.json` receipt is queued for a quiet Mac GPU window.
- Accelerated GPU KV-cache decode with `CUDAGraph` replay, 4-warp FlashDecoding, fused QKV/SwiGLU, 4-row Metal GEMV, and `simdgroup_float8x8` tiled prefill. On RTX 3060, FP16 decode hit `3,502`, `1,416`, and `699 tok/s` (`1.59x` to `2.00x` PyTorch `CUDAGraph`), and `1,091 tok/s` on 12L INT4. On Apple M5, marrow beat PyTorch MPS on every size (`1,728 tok/s` 4L FP16, `1,054 tok/s` 8L INT4) and cut prefill by `2.0x` to `3.75x`.
- Replaced full-archive ZIP copies in `Pt2Program.load` with a zero-copy central-directory reader. This cut `marrow_run` Peak RSS by `32%` on Windows (`96 MiB` ResNet-18, `263 MiB` BGE-small). Added fast `Pt2Program.inspect_only`, `marrow_run --info`, and `marrow_run --format json`.
- Added direct quantized `safetensors` GPU save and load (`pack_quantized_state`, `from_quantized_state`). Added the unified CLI (`tools/marrow_cli.py`), rival decode benchmarks (`tools/bench_decode_rivals.py`), and `docs/agent-quickstart.md`.
- Added GPU-resident KV-cache decoding for `Sequential` causal decoders on CUDA and Metal (`model.generator`, `model.generate_gpu`). Sessions preallocate `[kv_heads, max_seq, head_dim]` buffers, write rotated KV in place, attend directly over grouped heads, and run argmax on device.
- Added weight-only INT8 per-channel and INT4 group-wise GEMM across CPU SIMD, CUDA, and Metal. Exposed `QuantLinearInt8`, `QuantLinearInt4`, `model.generator_int8`, and `model.generator_int4`.
- Added `safetensors` pack/unpack adapters (`I8`/`U8` plus `F32` scales and zeros) and lossless GGUF `Q4_0`/`Q4_K` and `Q8_0` quantized weight loaders in `marrow_io`.
- Extended `tests/regression_guard.py` and `examples/decoder_gpu` to verify GPU KV-cache decode, quantized weight memory reduction, and zero-leak lifecycle across CUDA and Metal.

- The CUDA TF32 decoder combines residual addition with RMS normalization. It can tune wide projections without allocating a second output buffer.
- The `--steady` inference benchmarks report variation between launches alongside individual request timings.

- CUDA now shares frozen Q, K and V storage across separate and combined projections in F32 and TF32. The F32 encoder reuses value loads across pairs of queries for 32-channel heads.

- Keep AdamW state on the device between token streams with `trainer.fit_tokens`. Each call reports its own updates. The trainer tracks the total.
- CUDA combines the head permutation and rotary embedding for compatible batch-one F32 and TF32 decoders.
- CUDA packs compatible FP16 rotary projections and gated feed-forward layers. It keeps the separate operations for shared intermediates.
- Train a causal decoder from one token stream with `model.fit_tokens`. The method shifts labels, keeps AdamW state across epochs and reports any incomplete batch.
- CUDA convolution writes patches directly in the input precision of the matrix multiply. Compatible bias, residual and ReLU operations share one kernel.
- CUDA packs compatible encoder projections directly from device weights. Batch-one F32 and TF32 encoders can read packed attention inputs without permuting the heads. CUDA tests cuBLASLt algorithms for repeated projections before graph capture.
- Metal 4 keeps short attention scores in threadgroup memory for compatible encoders and causal decoders. It writes the result in token order.
- Set the decoder depth with `.CausalStack` inside `Sequential.build`. Each block keeps its own parameters and numeric checkpoint keys.
- Train compatible `Sequential` decoders on Metal or CUDA with `model.trainer`. Use `train_next` for token windows, `train_batch` for explicit labels and `sync_weights` before CPU evaluation.
- Metal 4 accelerates compatible Transformer inference and decoder training on Apple GPU family 10 and newer. Set `MARROW_METAL_MPP=0` to run the previous path.
- Metal reuses normalized activations and accelerates RGB filter gradients during MiniResNet training and packs compatible FP16 decoder projections during inference. Set `MARROW_METAL_PACK_QKV=0` to save memory.
- The GPU decoder example builds missing CUDA kernels and checks the resulting model against CPU AdamW.

- Define a model with `Sequential.build`, train with `AdamW.backward_step` or `SGD.backward_step`, and run cached decoding with `generate`. The language model example uses token cross-entropy.
- The CPU decoder grows KV storage geometrically and shares key/value heads across grouped queries.
- Metal can compile Transformer inference stacks and the Llama and MiniResNet training passes. The native attention path uses SIMD reductions.
- CUDA graph inference shares grouped KV heads and fuses split-half rotary embeddings. Short FP16 attention runs on Tensor Cores. Compatible normalization and activation kernels prepare the next FP16 projection and keep F32 outputs for other branches.
- Benchmark protocol 2 checks optimizer updates, loss trajectories and inference error. The comparison report separates precision modes, flags close or noisy timings and excludes provider fallbacks.

- Run the five examples directly from the workspace. The quickstart trains a Sequential model and reloads its weights.
- Inspect exported inputs and outputs with `marrow_run model.pt2 --inspect`.
- Shared layers now contribute one optimizer slot per tensor. Select unfrozen weights with `trainable_parameters` and use `AdamW.with_lr` for standard defaults.
- Checkpoint loading checks names and shapes before changing model weights.
- The optional Accelerate runner uses native BLAS on Apple Silicon. Metal can compile compatible convolution stacks together.
- CUDA uses warp reductions for short attention rows. Optional cuDNN 9 convolutions support TF32 and FP16 MiniResNet training.

- CPU inference now reuses SIMD vectors across matrix rows and columns. Loading F32 weights skips a redundant pass over pooled memory.
- CUDA global average pooling now unrolls spatial reads while preserving the order of addition.
- The cold-start comparison checks each saved output against the PyTorch F32 reference. A separate tool compares two CPU runner builds on the same exports.
- The capsule now aligns with the wordmark in both logo variants.

## [0.2.1] - 2026-12-26

### Added

- Light and dark `README.md` logo and hero assets under `assets/` matching the CodePawl achromatic system.

### Performance

- Added native FP16 Metal graph arena, `MPSGraphExecutable` Conv2D, and single-command-buffer training with accurate GPU completion timing (removing the `commitAndContinue` timer skew).
- Added CUDA NHWC `MiniResNet` training (multi-block Welford BatchNorm and gather `col2im`) plus fused `bias+act` and `SiLU*Mul` kernels.
- Reconciled `nax_bench` and cross-OS benchmark receipts under `results/`, adding `check_docs_and_benchmark_consistency()` to `tests/regression_guard.py`.

### Fixed

- Added bounds and view checks in `Context.conv2d`, `ag_group_norm`, `ag_instance_norm2d`, `linalg_solve`, and `replace_f32_data`.
- Fixed `.pt2` `aten.sub.Tensor` and `add.Tensor` `alpha` scaling in the interpreter, compiled runner, and `tools/marrow_aot.py`.
- Split large graphs (`> 40` nodes) into `<= 32`-node helpers in `tools/marrow_aot.py` so `llama_85m_prefill.pt2` passes `blood check`.
- Added single-pass ZIP parsing, dead weight filtering, FP16 fold guards, and symbolic-dim warnings in `tools/marrow_aot.py`.
- Fixed `CachingAllocator` split-block base tracking, coalescing, byte accounting, and stream event cleanup in `marrow_cuda`.
- Fixed `to_device`, `to_cpu`, and `ModuleRegistry.to_device` to preserve raw bytes across `F32`, `I64`, `F16`, `Bf16`, `Bool`, and `C64`.
- Fixed `TransformerBlock.forward_cached` causal masking on chunked prefill (`past_len > 0`). Added `Context.unpin` and fixed `KVCache` and cross-scope `grad_key` leaks.
- Fixed `tape.grad_enabled` error recovery, leaf multi-hook chaining, `Tape.clear` cleanup, and `ag_rope` odd `head_dim` validation.
- Fixed numerical and error-variant edge cases in `special`, `linalg`, `distributions`, `ReduceLROnPlateau`, and `RMSprop`.
- Shared RFC 8259 JSON escaping across `safetensors`, `.mckpt`, and `marrow_prof`. Added `TokenSample` `i64` batching and error propagation in `marrow_data`.
- Hardened `marrow_run` CLI parsing, `examples/` stderr reporting, and `scripts/install.ps1` `BLOOD_CC` precedence.
- Fixed `cuda_shim.c` and `metal_shim.m` `cuGetErrorString` logs, CUDA 12 fallback, dynamic pool growth, and descriptor eviction.

### Changed

- Updated `docs/` and `examples/` guides with `workspace.blood` snippets, Windows `.exe` commands, and an index at `examples/README.md`.
- Tightened `README.md` benchmark tables to same-precision highlights linking full receipts in `docs/benchmarks.md`.
- Bumped package manifests, `marrow_run`, CI checks, and pinned install docs from `0.2.0` to `0.2.1`.

## [0.2.0] - 2026-12-25

### Added

- Scientific math primitives in `marrow_core` (`linalg`, `fft`, `special`) and a new `marrow_distributions` package verified against PyTorch `float64` (`15/15` checks, max diff `2.45e-07`).
- Expanded `marrow_nn` with `Sequential`, `Conv1d`/`2d`/`3d`, `BatchNorm2d`, `RNN`/`LSTM`/`GRU`, `KVCache`, `MoELayer`, `EMA`, and `einops`.
- Expanded optimizer, data, tokenizer, and IO utilities across `marrow_optim`, `marrow_data`, `marrow_tokenizer`, and `marrow_io` (`22/22` parity checks across six architectures).
- Mapped all `197/197` Core ATen ops in the `.pt2` interpreter. Added grouped Conv+BN folding and dtype-preserving `safetensors` output in `marrow-aot` v2.
- Full `tools/marrow_export.py` CLI supporting built-in models (`resnet18`, `vit`, `unet`, `convnext`, `transformer`, `audio_conv1d`, `moe_topk`, `padded_bert`, `bf16_mlp`) and custom PyTorch module files.
- Persistent `CudaGraphSession` and `MetalGraphSession` APIs for compile-once, run-many device-resident `.pt2` inference.
- Device-resident external `Storage` reclamation, pure `DeviceTransfer` service, `Context.to_device`, `Context.to_cpu`, and `ModuleRegistry.to_device`.
- Added native CUDA and Metal training engines with backward kernels, `AdamW`, and AMP FP16 `GradScaler` infinity-skip checks.
- Cross-framework benchmark suite (`tools/bench_competitors.py`, `tools/candle_bench`, and `docs/benchmark-methodology.md`) comparing `marrow` against PyTorch, ONNX Runtime, MLX, and Candle on RTX 3060 and Apple M5.
- Permanent regression suite (`tests/regression_guard.py`, new unit tests across core/autograd/nn/io, `gqa_sdpa` and `resnet_s1_fold` GPU session checks, and `HD=64` determinism + roofline checks in `tests/phase10_gpu_train_gate.py`).
- CLI flags `--version`/`-V`, `--help`/`-h`, and unknown-option rejection in `marrow_run`.
- Five runnable examples under `examples/`: `quickstart`, `cnn_resnet`, `rnn_sequence`, `transformer_lm`, and `pt2_inference`.
- User guides under `docs/` covering setup, PyTorch migration, architectures, GPU backends, and benchmarks.
- Cross-OS GitHub Actions workflows for CI (`.github/workflows/ci.yml`) and tagged binary releases (`.github/workflows/release.yml`).

### Changed

- Updated `package.blood` versions across all workspace, opt-in, tool, and example manifests from `0.1.0` to `0.2.0`.
- Rewrote `README.md` for quick onboarding and moved detailed benchmark tables and caveats into `docs/benchmarks.md`.

### Fixed

- Fixed CI and release workflows to download the real `blood-0.0.22-<os>-<arch>` archives while keeping the `bin/` and `share/blood/std-store` layout intact.
- Added missing `__syncthreads()` barriers before shared-memory reuse in CUDA training and graph kernels (`train_ops.cu`, `graph_ops.cu`). This fixed non-deterministic `llama_4l` training losses (`7.307083`, spread `4.8e-07`).
- Fixed CUDA SDPA precision selection so FP16 mode uses TF32 Tensor Cores instead of falling back to exact F32.
- Enabled FP16 weight uploads for 3D and 4D convolution tensors on Metal.
- Guarded Conv2D plus BatchNorm folding against `PT2_NO_SLOT` overflow and enabled safe-alias folding on stride-1 `batch=1` blocks.
- Fixed autograd tape leaks, hook dispatch, tape-generation checks, and missing backward rules for core activations and reductions.
- Fixed `Context.sdpa` to default non-positive scale factors to `1 / sqrt(head_dim)`.
- Fixed `conv2d` GPU channel-bias indexing to add `bias[c]` per row instead of per column.
- Fixed `write_folded_safetensors` in `tools/marrow_aot.py` to preserve non-`F32` tensor dtypes such as `I64`.
- Removed silent wrong-output fallbacks across both CUDA and Metal `.pt2` graph runners for core tensor, convolution, and attention ops.
- Fixed `StorageBuf.External` reclamation inside `recycle_storage` so unpinned GPU buffers are queued before pool bucket filtering.

### Performance

- Replaced per-head attention loops with GQA-folded batched `cublasLt` and `MPSMatrixMultiplication` SDPA. This removed per-call Objective-C matrix allocations on Apple M5.
- Added mixed-precision `cublasLt` GEMM (`FP16` inputs to `F32` output) and cached `MPSMatrix` and `MPSMatrixMultiplication` descriptors for training.
- Added a roofline `min(m, n, k) >= 64` and `m*n*k >= 4M` gate so tall-skinny training GEMMs skip slow FP16 casts.
- Upgraded CUDA SDPA kernels to 64-thread block-parallel row reductions. `llama_4l` dropped from `45.75 ms` to `5.77 ms` TF32 on RTX 3060.
- Replaced global CAS contention in Metal `mt_grad_norm_sq_check_f32` with a 64-block reduction. `llama_4l` dropped from `3,165.16 ms` to `8.55 ms` FP16 on Apple M5.
- `bge_small_en_v1_5` FP16 dropped from `2.73` to `1.29 ms` on RTX 3060 (`-52.8%`) and `8.34` to `6.17 ms` on Apple M5 (`-26.0%`).
- `llama_85m_prefill` FP16 dropped from `5.06` to `3.57 ms` on RTX 3060 (`-29.5%`) and `13.04` to `9.33 ms` on Apple M5 (`-28.4%`).
- `MiniResNet` FP16 training dropped from `5.26` to `4.16 ms` on RTX 3060 (`-20.9%`) and `8.01` to `6.50 ms` on Apple M5 (`-18.8%`).

## [0.1.0] - 2026-12-25

### Added

- Initial pure-Blood ML stack with `caps: []` and `0 unsafe` across core packages (`marrow_core`, `marrow_autograd`, `marrow_nn`, `marrow_optim`, `marrow_io`, `marrow_tokenizer`, `marrow_prof`, `marrow_test`, `marrow_cblas`).
- Dual bucket storage pool achieving zero steady-state heap allocations inside `begin_scope`/`end_scope`.
- `safetensors`, `GGUF`, `.mckpt`, `.npy`, and `.pt2` zero-CPython inference runtime (`marrow_run`).
- Opt-in `marrow_cuda` (`cublasLt`, `CUDAGraph`, 6 Blood-to-NVPTX kernels) and `marrow_metal` (`MPS`, `MPSGraph`, MSL kernels, Metal 4 NAX probe).
- Install scripts (`scripts/install.sh`, `scripts/install.ps1`) and `examples/quickstart`.
