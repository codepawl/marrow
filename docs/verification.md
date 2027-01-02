# Verification checklist

Use this checklist for the source tree. A checked box records a run on the named target. It does not certify the published binaries or every model that uses the same file format. Reopen affected rows when a kernel, model, dependency or test input changes.

For each rerun, record the commit or source tree hash, toolchain, device, input revision, command, exit status and raw output. Keep failed attempts alongside the passing rerun. Link public results from the relevant row after removing local paths and credentials. Compare timings only under the [benchmark protocol](benchmark-methodology.md).

## Start with the CPU checks

Use Blood 0.0.30, a C toolchain and uv. Run these commands from the source root. Fetching dependencies needs network access on a fresh machine. The versions in the [original specifications](../specs/README.md) describe the initial implementation.

~~~sh
blood --version
blood pkg fetch
blood check --frozen
blood test --frozen
uv run --no-project python tests/regression_guard.py
uv run --no-project python tests/new_project.py
uv run --no-project python tests/hybrid25_consumer.py
uv run --no-project python tests/ddp_processes.py
~~~

- [x] The [Apple M5 measurements](../results/frontier-ops-macos.json) show lower marrow medians in **16/16** cases against PyTorch 2.16.0 MPS and **13/16** against MLX 0.33.0. The separate kernel diagnostic falls below MLX operation times in **3/4** cases. F32 at head width 64 took 0.0904 ms versus 0.0869 ms. All 22 CPU-reference SDPA parity checks passed across `dt` (`F32`/`F16`), `hd` (`64`/`128`), `causal` (`0`/`1`), `write_lse` (`0`/`1`), and non-square lengths (`max_o <= 0.00029` FP32, `<= 0.00022` FP16), with `gpu_general_autograd_gate.py` 21/21 PASS (`LEAK STATUS=PASS BASE=0 AFTER=0`) and `phase_e4_serve_grammar_gate.py` 4/4 PASS (`sse_8_concurrent_ms=20.93`).
- [x] Blood `0.0.28` upgrade audit passed on Windows PC (`blood check --frozen --all-errors`, 432/432 fresh uncached native tests in 37.0s, all 5 release binaries built cleanly, `regression_guard.py` 9/9, `mcp_client_regression.py` 23/23, `new_project.py`, `hybrid25_consumer.py`, and `onnx_axis_gate.py`) and Apple M5 Metal (all 5 release binaries in 36s, `gpu_general_autograd_gate.py` 21/21 with `LEAK STATUS=PASS BASE=0 AFTER=0`, `phase_e4_serve_grammar_gate.py` 4/4, and `bench_quant.py` parity OK with `live_allocs=0` at 1271.80 tok/s for 8-layer and 714.49 tok/s for 12-layer `int4_g64`).
- [x] Windows ran the [workspace suite](../README.md#quickstart) with zero skipped, refused or failed under Blood `0.0.30`. All ten checks in the regression guard passed. Update the count in the [quickstart](../README.md#quickstart) when adding tests.
- [x] `v0.3.8` Release workflow (`53108191784`) succeeded 4/4 across `build-windows-latest` (`14m37s`), `build-macos-latest` (`6m0s`), `build-ubuntu-24.04` (`8m32s`), and `publish` (`21s`). Post-`v0.3.8` Blood `0.0.30` upgrade, `tools/cuda_build.py` fatbin-to-cubin auto-sync, `marrow_cuda_kv_batch_create` VRAM auto-budget (`Qwen3-4B` `4608x32 int8` clamped `9,216 -> 6,002` pages, 3.6K prefill `1,749.6 tok/s`, zero WDDM paging), `phase_e4_serve_grammar_gate.py` (`4/4`, `leak=0`), and live `Qwen3.5-9B-Q4_K_M` hybrid HTTP/SSE serving all passed on Windows RTX 3060.
- [x] CUDA fatbin build (`uv run --no-project python tools/cuda_build.py --all --check-spills`) passed with 0 register spills across `e4_ops`, `graph_ops`, `hybrid_ops`, and `train_ops`.
- [x] Apple M5 Metal (`tests/gpu_general_autograd_gate.py`) passed 21/21 checks across F32, F16, and Bf16 with `LEAK STATUS=PASS BASE=0 AFTER=0`, and ARM64 NEON `SDOT` syntax check passed on `pkg/marrow_cuda/marrow_cpu_moe.h`.
- [x] A new project built and generated tokens. The standalone [Hybrid 25M example](../examples/hybrid25/README.md) passed its small CPU fixture on Windows and Linux. The fixture checks reload, invalid input, output preservation and unchanged sources.
- [x] [Distributed training](../examples/ddp/README.md) passed with two and three CPU processes on Windows and Linux. Include the root `workspace.blood` when packaging this test.

## Project command and generation

Use the [release bundle](getting-started.md#run-a-prebuilt-executable) for native tools, the project command and dashboard. To test source changes, run the [source installer](getting-started.md#build-from-source). Omit `.exe` on Linux and macOS.

~~~sh
uv run --no-project python tests/ssd_route.py --runner build/marrow_run.exe
uv run --no-project python tests/train_cli_regression.py build/marrow_run.exe
uv run --no-project python tests/train_flow.py build/marrow_run.exe
uv run --no-project python tests/project_cli.py --runner build/marrow_run.exe --hub build/marrow_hub.exe
uv run --no-project python tests/dashboard_server.py --runner build/marrow_run.exe
uv run --no-project python tests/dashboard_tracking.py --runner build/marrow_run.exe
~~~

- [x] Windows ran the reference SSD recurrence, cached decoding, BOS handling and unsupported configuration checks. The small fixture runs without downloading weights.
- [x] Compare 48 greedy token IDs and decoded text for five prompts per model on Windows CPU. Both Hybrid 25M checkpoints matched with implicit and explicit BOS. Dense 25M matched with explicit BOS.
- [x] Create a [text project](project-cli.md), reproduce each sample sentence, resume with a custom data path, inspect two runs, compare aliases and export weights. Reject damaged checkpoints and input paths shared with quantization output.
- [x] Test the terminal at 48 columns with `NO_COLOR=1`, check light and dark colors, and pause, save, stop and resume a run. Check redirected JSON separately.
- [x] Train the full Hybrid 25M for one update and resume for one more on Windows CPU and RTX 3060. Check the exported weights and generate on CPU.
- [x] Watch [Hybrid 25M training](dashboard.md) in Chrome on Windows with an RTX 3060. Check 192 updates, resume to 288, compare runs, inspect a step, copy a command and verify both downloads byte for byte.
- [x] Read back all 288 steps from TensorBoard, offline W&B and MLflow SQLite against the project logs. The tracking test uses uv to load optional SDKs.
- [x] Verify CPU prefill with strided FP32 matrices, partial tiles and grouped quantization. Compare greedy IDs for Dense, both Hybrid 25M models, a small Qwen3 fixture and converted GGUF Q4_0 and Q8_0 files.
- [x] Verify SSD recurrence for prompts of 15, 16, 17, 31, 33 and 119 tokens. Include cached generation after the last partial panel.
- [x] Check CUDA prompt projections against NumPy FP64 on RTX 3060 with `uv run --no-project --with numpy python tests/cuda_prefill_tiles.py build/marrow_cuda_train_ops.cubin`. Check residual addition and guard rows for each shape. The FP16 kernel requires SM80 or newer.
- [x] [Compare resident generation](benchmark-methodology.md#9-autoregressive-prefill-and-decode) with eager PyTorch on RTX 3060 and Tesla T4. Check Dense 25M with FP32 and FP16 weights and KV. Verify the greedy IDs and ensure all layers stay on the GPU.
- [x] Run `uv run --no-project --with numpy python tests/cuda_kv_prefill.py build/marrow_cuda_train_ops.cubin` on RTX 3060 and Tesla T4. Check 171 cases per GPU covering attention, packed QKV, fused gate/up, RMSNorm conversion and single-token decode with split KV reads.
- [x] Run 252 FP16 kernel cases on Tesla T4, including 36 decode projection checks, gate/up against an FP32 reference and bitwise comparisons of packed and fused QKV. Run [graph replay](../tests/cuda_kv_replay.py) with the default head width and `--head-dim 128` using the current and previous CUDA modules. Check both sides of the RoPE table capacity limit.
- [x] On Tesla T4, compare FP32 results from the old and new CUDA modules bit for bit on 36 GEMV and 20 attention cases. Verify the greedy outputs on 52 additional prompts. The two load orders gave 161 decode wins across 192 pairs and a median throughput increase of 0.49% over the preceding development build. Two copies of the same release candidate differed by 0.11% across 96 pairs.
- [x] Match the previous build on 52 additional Qwen3 prompts up to 4096 tokens. Match both compiled PyTorch variants and the previous marrow build on eight more 512-token prompts covering English, Vietnamese, code and structured output.
- [x] Compare resident FP16 Qwen3 0.6B on T4 with two torch.compile configurations, llama.cpp and vLLM. Verify the output IDs of 960 measured and 252 warm-up requests. Repeat the separate marrow and PyTorch runs in reverse order.
- [x] Compare short prompts before and after fusing QKV and gate/up on T4. With the two load orders combined, 512-token prefill took 2.99% less time in 40 fixed-length pairs. Decode throughput fell 0.28%. The same binary in two sessions differed by 0.27% on decode.
- [x] Verify [paired KV decode on T4](../results/t4-clock.json). The kernel shares a KV row across two 128-wide query heads in the eight-split path. All 272 numerical cases passed. Duplicating the KV rows to exercise the single-head path exposed a rounding difference in the first version. The corrected version matched v0.3.5 bit for bit in 80 attention and 36 projection cases.
- [x] Repeat the uninterrupted comparison against v0.3.5 in both load orders. In 48 pairs per length, median prefill latency at 512 after 4096 fell 4.17%. Decode throughput rose 0.86%, 1.79%, 3.05% and 4.75% at 512, 1024, 2048 and 4096 respectively. The same-build control differed by 0.04% in 512-token prefill.
- [x] [Measure the clock between requests](benchmark-methodology.md#measure-the-gpu-clock-between-requests). After a marrow request at 4096, the two engines started 512 near 1020 MHz. After compiled PyTorch, both started near 1350 MHz. In the separate diagnostic with the corrected kernel, NVML flagged power limits in 1785 of 1904 samples and thermal slowdown in none. Waiting 50 ms on v0.3.5 reduced prefill alone but increased the gap plus prefill from 27 to 73 ms.
- [x] [Measure T4 decode energy](../results/t4-energy.json) using [replayed CUDA work](benchmark-methodology.md#measure-decode-energy-on-t4). In a fresh comparison with v0.3.5, sharing KV across paired heads cut median energy per step by 4.72%. Assigning each query a half warp and loading four FP16 values at a time then cut isolated attention energy by 8.51% in eight paired measurements. The full step changed by only -0.40% and the two orders disagreed. None of the GEMV variants consistently improved both speed and energy.
- [x] Compare the new kernel with paired KV. It passed 272 CUDA cases and matched 80 attention and 54 projection configurations bit for bit. In 48 pairs per length, decode throughput changed by -0.02%, +0.57%, +0.94% and +1.20% at 512, 1024, 2048 and 4096. It won all 48 decode pairs at both 2048 and 4096. The 0.54% reduction in 512-token prefill after 4096 was close to the 0.49% difference in a same-build control.
- [ ] Close the 512-token prefill gap to torch.compile when lengths change. The [half-warp build](../results/t4-energy.json) won 20 of 20 fixed-length pairs against each compiled variant and 60 of 64 pairs on eight additional prompts. In rotating pairs, it won 5 of 10 against GQA and 4 of 10 against expanded SDPA.
- [ ] Beat both compiled PyTorch variants in at least 20 of 24 prefill pairs at 512 immediately after 4096 on the same engine. marrow won none against either variant, including when PyTorch skipped clearing KV. Paired prefill latency rose 21.51% against GQA and 18.59% against expanded SDPA. Total time for 16 tokens fell 22.16% and 22.88% respectively. In the separate crossover test, either engine started 512 at 900 MHz after marrow and 1275 MHz after PyTorch. Profile the first 512-token prefill at the lower clock next.
- [x] Verify [FP16-output QKV and gate/up prefill on T4](../results/t4-prefill-900mhz.json) (`f2f2`). Switching QKV and gate/up to FP16 output with vectorized `t_kv_packed_angles_h16`, `t_kv_packed_swiglu_h16`, the one-barrier `cols == 1024` fast path in `t_kv_norm_cast_f16`, and coalesced shared writeback in `t_kv_flash_q16_halfout` cut locked 900 MHz CUPTI 512-token GPU time to 25.317 ms (25.43 ms wall, 260 launches). Keeping O+D in FP32 accumulation (`beta=1`) avoided the L2 regression seen with `t_kv_add_norm_cast_f16`. All 284 CUDA prefill cases, exact FP32 decode parity (36 GEMV and 20 attention), graph replay at head widths 64 and 128, and SM86 cubin compilation passed. Both `holdout.json[0]` and `fresh.json[30]` matched eager PyTorch FP16 and FP32 references identically (the prior build diverged on those two).
- [x] Compare `f2f2` against torch.compile GQA, torch.compile expanded SDPA, llama.cpp and vLLM across 512, 1024, 2048 and 4096 tokens on T4 ([raw results](../results/t4-prefill-900mhz.json)). At default clocks (eight rotating passes), `f2f2` beat `before` at every length (-12.11%, -13.48%, -11.22% and -7.07% prefill, +1.01% to +1.31% decode) and beat every peer at 1024, 2048 and 4096. At 512, default-clock prefill was 22.715 ms versus 22.385 ms for GQA and 22.486 ms for expanded SDPA, with total time 27.47% to 47.97% lower than all peers. In paired interleaved checks against `before` (10 pairs per length), prefill changed by -4.36% (7/10), -10.29% (10/10), -7.79% (9/10) and -3.85% (10/10) with decode between -0.09% and +0.63%.
- [x] Repeat the rotating T4 comparison locked at 900 MHz ([raw results](../results/t4-prefill-900mhz.json)) for `f2f2`, `before`, both torch.compile variants and llama.cpp. At 512, `f2f2` tied torch.compile GQA (28.265 vs 28.266 ms), beat expanded SDPA (28.935 ms, -2.32%) and llama.cpp (50.557 ms, -44.09%), and delivered 44.25% to 81.12% faster decode. At 1024, 2048 and 4096, `f2f2` beat every measured peer on prefill (-8.32%, -7.84% and -8.53% vs GQA), decode (+60.79%, +88.74% and +136.41% vs GQA) and total latency.
- [ ] Beat both compiled PyTorch variants in at least 20 of 24 uninterrupted 4K-to-512 prefill pairs at default T4 clocks. Under the 70 W power cap, `f2f2` started 512 at 622 MHz versus 1245 MHz for GQA (+34.73% prefill, 0/24 wins, +49.18% decode) and at 682 MHz versus 1320 MHz for expanded SDPA (+27.56% prefill, 0/24 wins, +49.64% decode) because marrow's 2x faster 4K decode drains power headroom before 512 begins. At 4096 in the same uninterrupted runs, clocks matched (900 vs 915 MHz and 952 vs 952 MHz) and `f2f2` won 24/24 prefill pairs (-12.00% vs GQA, -12.94% vs SDPA) with +99.90% and +97.30% decode throughput.
- [x] Confirm 1024-token prefill beats torch.compile GQA and expanded SDPA on T4 in both default-clock rotating (46.995 vs 59.003 and 67.406 ms) and locked 900 MHz rotating (57.715 vs 62.956 and 69.470 ms) runs.
- [ ] Repeat the expanded suite, output checks and four-length comparison with torch.compile, llama.cpp and vLLM on an idle RTX 3060. Verify the fallback when the Turing kernels are absent.
- [x] Compare [resident FP16 engines](benchmark-methodology.md#comparing-resident-cuda-engines) on Dense 25M and Qwen3 0.6B using torch.compile, llama.cpp and vLLM. Check greedy tokens after changing the prompt and resetting the cache. Use a community vLLM build for native Windows.
- [x] Verify Qwen3 0.6B with 512, 1024, 2048 and 4096 input tokens, plus 16 generated tokens. Check all 20 additional prompts against the previous build on RTX 3060 and Tesla T4. Test the old cubin with the new Windows runner.
- [x] Test short CUDA prompts on Windows using the new executable with the previous cubin. Compare the output with the previous executable and the new cubin at 4, 17 and 96 tokens.
- [x] Compare CUDA partial offload on Dense 25M with FP32, FP16 and INT8 KV caches and on Qwen3 0.6B with 26 layers on the GPU. Check the sliding-window route with a Gemma 2 fixture.
- [ ] Verify these changes on hosted Linux, Windows and macOS CI, then repeat the download checks on the next tagged build.
- [ ] Implement and validate Hybrid 25M generation on CUDA in the general runner. Keep rejecting unsupported routes until they match the reference.

## Contracts to preserve

Keep the core, autograd, neural network, optimizer, I/O and tokenizer packages at `caps: []` with zero unsafe blocks. Keep host access and foreign calls in the opt-in packages. The [roadmap](../ROADMAP.md) tracks implementation milestones.

| Area | Required behavior | Regression entry points |
| --- | --- | --- |
| [Storage and dtype](../specs/01-core-memory-and-tensor.md) | Preserve integer IDs above 2²⁴. Clearing a gradient must leave other owners valid. | [Gradient lifetime](../pkg/marrow_core/grad_lifetime_tests.blood), [typed indices](../pkg/marrow_core/index_contract_tests.blood) |
| [Tensor operations](../specs/02-core-aten-197-op-matrix.md) | Use the index extent for partial gather and scatter. Reject out-of-range indices before writing. Check masks, padding, empty axes and backward shapes. | [GPU indexing](../tests/gpu_index_contracts.blood), [attention](../tests/gpu_sdpa.blood), [spatial operators](../tests/gpu_spatial.blood) |
| [Autograd and training](../specs/03-autograd-nn-optim-data.md) | Reject stale handles, preserve accumulated gradients and advance each optimizer clock only when its parameter updates. A failed forward releases temporaries and truncates its tape. BatchNorm statistics and random number state can still advance. | [Tape](../pkg/marrow_autograd/tape_tests.blood), [optimizer](../pkg/marrow_optim/step_contract_tests.blood), [graph](../pkg/marrow_nn/graph_contract_tests.blood), [debugging](debug-training.md) |
| [Paired media](paired-media.md) | Preserve PNG and PCM16 WAV pairing, label precision and row order. Release pinned buffers on a failed batch. | [Media](../pkg/marrow_data/media_contract_tests.blood), [datasets](../pkg/marrow_data/dataset_contract_tests.blood) |
| [Serialization and devices](../specs/04-serialization-pt2-interop-and-gpu.md) | Validate tensor headers and shard ownership. Reject unsupported operations in strict device mode. Treat a missing GPU module as a load failure. | [Safetensors](../pkg/marrow_io/safetensors_contract_tests.blood), [decoder](../pkg/marrow_nn/decoder_loader_tests.blood), [device checks](../tests/gpu_device_contracts.blood) |

## GPU training and evaluation

With nvcc and an NVIDIA driver, build for the installed device. The RTX 3060 run used `sm_86`. On macOS skip the CUDA build and run the general GPU test to select Metal. Use a disposable checkout for tests that write to `results/`.

~~~sh
uv run --no-project python tools/build_cuda_train.py --arch sm_86
uv run --no-project python tests/gpu_general_autograd_gate.py
~~~

- [x] RTX 3060 passed all 21 combinations of seven architectures and FP32, FP16 or BF16. Check the per-case results, strict placement and allocation counters in the [GPU test](../tests/gpu_general_autograd_gate.py).
- [x] The full [custom model](../examples/hybrid25/app/model.blood) alternates four attention blocks and four gated recurrent blocks. Each update covers 74 tensors and 25,174,528 parameters. Use little-endian uint16 IDs below 8,192. For batch 1 and sequence length 128, 256 updates require at least 32,769 IDs.
- [x] On the same 8,192 held-out TinyStories targets, cross-entropy fell from 8.305085 after four updates to 4.853247 after 256. Two CPU builds produced identical weights after four updates. The largest CPU to CUDA absolute difference was 0.000102. These observations apply to that input stream and seed.
- [x] A Windows RTX 3060 and a Linux T4 matched a full-batch CPU reference within 0.000001 over eight SGD and eight sharded AdamW steps. A test relay transferred files between hosts. This checks correctness on a small network. It gives no estimate of scaling or NCCL throughput.

To resume training, use [the Hybrid checkpoint workflow](../examples/hybrid25/README.md#continue-training). A `.mckpt` file includes the AdamW moments, global and per-parameter steps, constant learning rate, schedule position, Philox state and token cursor. The example checks the batch shape, token count and stream checksum. `--weights` still starts a fresh optimizer at the beginning of the stream.

Use the same tokenizer and recurrent layout for scoring. Compare different tokenizers on the same UTF-8 bytes. Divide the total negative log likelihood in nats by the byte count and ln(2).

## Import, serving and deployment

Create `build/` first. These commands use Unix executable names. On Windows add `.exe` to both output names and their arguments. The Hub online test fetches pinned public files. Omit `--online` for local fixtures.

~~~sh
blood build marrow_run.main --release --frozen -o build/marrow_run
blood build marrow_hub_bin.main --release --frozen -o build/marrow_hub
uv run --no-project python tests/train_cli_regression.py build/marrow_run
uv run --no-project python tests/hub_cli.py --hub build/marrow_hub --online
uv run --no-project --with numpy --with onnx python tests/onnx_axis_gate.py --runner build/marrow_run
uv run --no-project --with keras --with jax --with scipy --with h5py --with onnx --with numpy python tests/keras_import_gate.py --runner build/marrow_run
~~~

- [x] [Hub](model-hub.md) pinned downloads and offline reload passed. Single-file and two-shard Llama checkpoints generated the same seven token IDs. CLI training, queued chat, streaming stop conditions and MCP error handling passed.
- [x] ONNX passed 27 output comparisons and 16 rejection cases. The [Keras importer](keras.md) matched 20 CPU outputs within 0.00000024 and rejected seven invalid or unsupported models.

## Wave 1 and Wave 2 serving, grammar, training and Metal decode

- [x] Verified Wave 1 serving and client updates across Windows PC (CPU and build) and Apple M5 (live Metal GPU). `marrow_serve` added chunked paged prefill (128 tokens/chunk), CoW shared-prefix cache lookup, persistent embedding pool reuse, strict HTTP 400 validation for malformed `json_schema` and `tools`, `tool_choice` (`none`, `auto`, `required`) handling and buffered SSE `delta.tool_calls` streaming. `tests/phase_e4_serve_grammar_gate.py` passed 4/4 on Apple M5 Metal (`GPU_E4_OK` with `leak=0`, 151,936-vocab grammar `63.98x` cold / `58.15x` warm, Gemma 2 1/32-token parity, 8 concurrent SSE clients in 41.4 ms, `batch_decode=200`, `batch_fork=200`, `tool_calls_ok=true`, embeddings norm 1.0).
- [x] Verified `marrow_mcp` resident model cache (`max_seq=4096` default) with `tests/mcp_client_regression.py build/marrow_mcp.exe` (23 error cases, ping and Unicode read PASS).
- [x] Hardened `marrow_grammar.compile_json_schema` to reject non-object roots, invalid tokens and trailing bytes (added `compile_json_schema_rejects_invalid` unit test, workspace total 392/392 PASS on Windows). Wired `--json-schema` and `--grammar` through `marrow_run` CPU and hybrid offload paths (listed in `generate --help`) and verified valid constrained JSON output (`{"":"",""`) plus exit code 2 rejection on `not-json`. Verified `marrow_serve` HTTP 400 on invalid `json_schema` and invalid `tools` plus `tool_choice: "none"` suppression on Apple M5 Metal.
- [x] Verified Wave 2A autograd updates (saved `rstd` on `GradNode.RmsNorm` and `(out, lse)` on `GradNode.Sdpa`, keeping core packages at `caps: []` and `0 unsafe`) via `tests/gpu_general_autograd_gate.py` on Apple M5 Metal: 21/21 architectures and dtypes (F32, F16, Bf16) passed with gradcheck `X_ERR=0.00000855`, `Q_ERR=0.00004798`, `STRICT_DEVICE=PASS` and `LEAK BASE=0 AFTER=0`.
- [x] Verified Wave 2B Metal decode updates (dynamic `threadgroup float4* sh_x`, `simd_shuffle` leader broadcast for INT4 `g64`, 8-row/TG FP16 `*_rms` kernels) on Apple M5 via `tools/bench_quant.py` ([raw receipt](../results/quant-decode-macos.json), `QUANT_VERIFY_OK live_allocs=0`). Updated `tests/gpu_quant_verify.blood` for `needs { marrow_core.Backend }` and FP16 scale/zero rounding tolerance (`1.5e-3`, exact token IDs still checked by `check_ids_eq`). Paired `HEAD` vs Wave 2B on Apple M5: `llama_8l_d768` FP16 698.15 to 723.41 tok/s (+3.6%), INT8 828.05 to 1021.35 (+23.3%), INT4 g64 1152.01 to 1136.34 (-1.4%). `llama_12l_d1024` F32 162.77 to 184.21 (+13.2%), FP16 294.54 to 319.46 (+8.5%), INT8 409.78 to 535.95 (+30.8%), INT4 g64 458.02 to 679.23 (+48.3%, 2.13x FP16, prefill 10.14 to 6.92 ms). One intermediate back-to-back rerun showed thermal throttling (`12l_d1024` INT4 381.03 tok/s) before recovering cleanly on cool silicon.
- [ ] Run live RTX 3060 verification for Wave 1 CUDA DP4A/prompt-graph-tail/chunked-paged-prefill and Wave 2A CUDA checkpointing/coalesced `t_rmsnorm_bwd_dw`/`t_rope` kernels once the GPU is idle. Both `build/marrow_cuda_e4_ops.cubin` and `build/marrow_cuda_train_ops.cubin` (`sm_86`) compiled with zero warnings and all 6 new chunked paged symbols verified via `cuobjdump`, while live execution remained deferred because `llama-server.exe` occupied 9,420 of 12,288 MiB at 98% utilization.
- [x] [C and JNI](../examples/edge/README.md) ran on the host. Android ARM64 and Cortex-M4F ran in emulation. iOS ARM64 compiled to an object file.
- [x] [WebGPU](../examples/webgpu/README.md) in Chrome matched CPU predictions for 357 of 357 digits. Of those, 341 matched the labels. Also check seven residual inputs and the bias cancellation case. Export shader, manifest and weights together.

To repeat the browser comparison, use a fresh output directory and open the local address printed by the second command in a WebGPU browser. Record the adapter, errors, class agreement and label accuracy separately.

~~~sh
uv run --no-project python tests/edge_deploy.py --webgpu-dir build/browser-check
uv run --no-project python tests/webgpu_parity.py build/browser-check --extra
~~~

## Release checks

- [x] Compare continuous and resumed [Hybrid training](../tests/hybrid25_consumer.py). A full-size CPU run reproduced every byte after one update, save, reload and one more update. The test suite also checks split training, incompatible inputs and damaged state on a smaller model.
- [x] Validate both members of a training checkpoint before allocating weights. The [ZIP tests](../pkg/marrow_io/mckpt_regression_tests.blood) cover invalid optimizer data with pinned and unpinned memory. Directory metadata uses a separate format.
- [x] Exercise the [fixed-batch measurement](../tests/ddp_scaling.py) against an independent double-precision reference. The [distributed example](../examples/ddp/README.md) describes the model, clock boundaries and device setup.
- [x] Add runner and Hub checks to [CI](../.github/workflows/ci.yml) and the [release workflow](../.github/workflows/release.yml). Both jobs check the reported versions, train, inspect a checkpoint and exercise standalone projects. The release job verifies 15 individual executables, three complete archives and their checksums before publishing.

### Measured training checks

The [training results](../results/training-continuity-v034.json) include raw times, sampled device memory and numerical errors. Hybrid 25M ran four updates on an RTX 3060 using 128 tokens per update. Saving and reloading halfway changed individual weights by at most 0.000000373 compared with continuous training. Two independent continuous runs differed by up to 0.000000393. The optimizer counters, random state and stream position matched.

The distributed test used a small linear model, 256 examples per batch and 64 validation examples. Each process warmed up for three steps and timed twelve more. A test relay copied gradient files over SSH between Windows and Linux. The table reports medians over three trials.

| Configuration | Examples per second | Peak device usage, MiB |
| --- | ---: | ---: |
| RTX 3060 | 2,849,986 | 9647 |
| T4 | 3,307,764 | 588 |
| RTX 3060 and T4 | 506 | 9660 and 588 |

Memory samples include other applications. The RTX 3060 was shared. Validation mean squared error fell from 0.718548 to 0.012866. Differences between one and two GPUs stayed below 0.000001 for gradients, weights and loss. Synchronization took over 97% of each worker's timed interval. For this workload a single GPU was faster. These numbers cannot predict the speed of training a large model with a local GPU interconnect.

### Verify a published build

For the published build, match the tag to the merged commit and check [the Actions runs](https://github.com/codepawl/marrow/actions). Download [the bundle](https://github.com/codepawl/marrow/releases/tag/v0.3.11) in an empty directory. Follow the [installation and checkpoint steps](getting-started.md#run-a-prebuilt-executable), then generate text from a compatible language model. Record the commit, run URLs, checksums, device and generated token IDs in the release notes.

## Hybrid 25M synchronization

- [x] Compare legacy and bucketed updates on two real CUDA workers. The [benchmark guide](../examples/ddp/README.md#measure-hybrid-25m-across-two-hosts) covers model initialization, data, timing and validation.
- [x] Check identical distributed weights on a tiny CPU fixture. CI and release jobs run this check on Windows and Linux.
- [x] Verify strided views, offsets, unused parameters, mixed dtypes and ranks that disagree about the reduction mode.
- [x] Check CPU softmax and log-softmax against a 32,000-class distribution with a long tail.
- [ ] Repeat on an idle pair of GPUs with a local interconnect and compare different bucket sizes. The numbers below include an internet link.

Each update used four sequences of 128 targets. Each GPU trained alone on the whole batch.
Together they split the same batch equally and exchanged all 25,174,528 FP32 gradients over SSH.
Both distributed runs used the updated Files backend and the same binary relay.

| Configuration | Collectives per update | Global tokens/s | Rank synchronization time, % |
| --- | ---: | ---: | ---: |
| RTX 3060 | 0 | 6,854 | 0 |
| T4 | 0 | 5,635 | 0 |
| RTX 3060 and T4, per tensor | 75 | 12.56 | 99.73 / 99.80 |
| RTX 3060 and T4, bucketed | 2 | 19.04 | 99.05 / 99.69 |

The [raw results](../results/hybrid-sync.json) include per-step clocks, input and weight hashes, and validation losses.
Each single-GPU rate is the median of three trials. Each distributed mode ran once, bucketed first, with one warmup and three measured updates.
The RTX 3060 was shared. Timing includes device synchronization and optimizer work.
The slowest worker averaged 40.76 seconds per update without grouping and 26.89 seconds with grouping.
Each worker still sent 100,698,112 gradient bytes per update.

Within each distributed run the ranks saved byte-identical weights. Between the two modes the largest absolute weight difference was 0.000000138.
Across all runs the validation loss range was below 0.0000024. These short runs measure step time and numerical agreement.
Use a trained checkpoint to measure language quality.

The 32-weight regression control isolated the change in relay behavior.
With the same worker binaries, simultaneous binary exchange increased median throughput from 536 to 1,041 examples per second over three trials per relay.
The largest error relative to the double-precision reference was below 0.000000052.

## Wave 4 competitor-gap closure (PC + Apple M5 Metal)

- [x] **Wave 4A (Metal paged prefill & persistent aux pools):** Vectorized `mp_linear_any` (`float4`/`half4`/`char4`/`uchar2`), added chunked paged prefill (`128` tok/chunk, single command buffer reusing `mt_kv_encode_linear` NAX/`simdgroup_half8x8` for `m >= 8`), persistent `g_mt_embed_pools` (freed in `marrow_metal_kv_close`), and zero-copy chunk KV append/SDPA in `pkg/marrow_metal/metal_kv_paged.h`. Verified on Apple M5 Metal via `tests/phase_e4_serve_grammar_gate.py` 4/4 PASS (`sse_8_concurrent_ms` dropped from `41.4` to `14.88 ms`, 2.78x faster, `leak=0`) and repeated `/v1/embeddings` bitwise identical.
- [x] **Wave 4B (Autograd, Metal train parity & MT CPU CLI):** Removed duplicate `dev_linear` + `dev_ce_fwd_bwd` recompute and per-chunk D2H syncs in `ChunkedCrossEntropy`, switched `clip_grad_norm_p_` to a single GPU-to-CPU sync, added Metal MSL `affine_scan` (`case 56`, `57`), `flag_nonfinite` (`case 63`), parallel 128-thread norm/softmax backward, and `grad_checkpoint` in `marrow_metal`/`marrow_metal_nn`, removed redundant `repeat_kv_heads` in `lora.blood`, and enabled `marrow_cpu_mt.CpuMt` in `marrow_run` CPU train/finetune. Verified on PC (`394/394` Blood tests, `blood check --all-errors` clean) and Apple M5 Metal (`gpu_general_autograd_gate.py` 21/21 arch/dtype PASS, live parity probe `affine_scan stride=1 fwd=7.45e-8`, `stride=width fwd=5.96e-8`, `chunked_ce dl=4.77e-7 dh=1.40e-9 dw=6.29e-9`, `clip_grad_norm_p_ diff=0.0`, `grad_checkpoint dl=4.77e-7 max_gd=3.35e-8`).
- [x] **Wave 4C (OpenAI API parity, fair scheduler & prefix cache reuse):** Added `response_format: {"type":"json_object"}`, `max_completion_tokens`, `stream_options.include_usage`, `POST /v1/completions` (sync + stream), batch `POST /v1/embeddings`, non-blocking `tool_choice: "auto"` SSE streaming, fair prefill/decode interleaving (cap 1 prefill chunk per tick when decoders are active), and multi-turn `prepare_prefix_cache` reuse in `marrow_run chat` and `marrow_mcp`. Verified on PC (`394/394` tests, `mcp_client_regression.py` 23 error cases PASS) and Apple M5 Metal (`phase_e4_serve_grammar_gate.py` 4/4 PASS at `sse_8_concurrent_ms=28.1 ms`, live HTTP smoke PASS for `json_object`, `stream_options.include_usage` with `cached_tokens=5`, `/v1/completions` sync+stream, batch `/v1/embeddings` norm `1.0`, `tool_choice: "auto"` stream, and `marrow_run chat` multi-turn).
- [ ] Live RTX 3060 timing reruns remain deferred while the desktop GPU is occupied by a live inference server (`9973/12288 MiB` at `96 %` utilization).

## Wave 5 deep competitor-gap closure (PC + Apple M5 Metal)

- [x] **Wave 5A (Metal packed GGUF & streaming GGUF loader):** Added native GGML block kernels (`Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) and `marrow_metal_kv_set_weight_ggml` in `pkg/marrow_metal/metal_kv_decode.h`, wired `kind == 4` into `pkg/marrow_metal/metal_kv_paged.h`, enabled `marrow_run_has_packed_gguf() -> 1` in `tools/marrow_run/metal_run_shim.m`, added `read_gguf_header_streaming` (`pkg/marrow_io/gguf_adapter.blood`) and `load_gguf_generator_streaming` (`pkg/marrow_nn/decoder_loader.blood`), and switched `marrow_run`, `marrow_serve`, and `marrow_mcp` off full-file GGUF RAM reads. Verified live on Apple M5 Metal with exact CPU==Metal greedy token parity across all 5 formats (`q8_0` 510976 B, `q5_0` 332800 B, `q4_k` 303104 B, `q5_k` 332800 B, `q6_k` 395904 B vs 1900544 B FP32) and `marrow_serve` HTTP 200 on `q8_0` and `q6_k`.
- [x] **Wave 5B (Metal FP16 FlashAttention & NAX K_STEP=64 prefill):** Added `mt_kv_flash_attn_{32,64,128}_f16` (direct `half4` loads into threadgroup half) and upgraded `mt_kv_nax_prefill_{q8,q4}_32x64` to `K_STEP=64` (halved threadgroup barriers, single scale/zero load for `gs >= 64`). Verified live on Apple M5 Metal via `tools/bench_quant.py`: `GEMM_PARITY_OK` (`max_diff_i8=1.4e-6`, `max_diff_i4=1.4e-6`), `DECODE_PARITY_OK`, `QUANT_VERIFY_OK live_allocs=0`, `llama_8l_d768` INT8 `1039.40 tok/s` (`2.49 ms` prefill), `llama_12l_d1024` FP16 `320.98 tok/s` (`5.35 ms` prefill), INT4 g64 `6.89 ms` prefill (kept `results/quant-decode-macos.json` unchanged after back-to-back warmth).
- [x] **Wave 5C (Non-atomic parallel SDPA backward, CUDA warp-shuffle & AdamW FP32 master weights):** Replaced atomic `md_sdpa_bwd` with 3 non-atomic simdgroup kernels (`md_sdpa_bwd_delta`, `md_sdpa_bwd_dq`, `md_sdpa_bwd_dkv` with `hd <= 128` register caching) in `pkg/marrow_metal/metal_device_ops.h`, upgraded `mt_sdpa_bwd` register caching to `hd <= 128` in `pkg/marrow_metal/metal_shim.m`, switched CUDA `t_sdpa_bwd_dq`/`dkv` to warp-shuffle reductions (`sm_86` 5/5 cubins built cleanly with 0 warnings in touched files), and added lazy `dev_master` FP32 master weights to `AdamW` for F16/BF16 GPU params. Verified on PC (`394/394` tests, `mcp_client_regression.py` 23/23 PASS) and Apple M5 Metal (`phase_e4_serve_grammar_gate.py` 4/4 PASS at `sse_8_concurrent_ms=20.63 ms`, `mcp_client_regression.py` 23/23 PASS, `gpu_general_autograd_gate.py` 21/21 PASS `leak=0`, live SDPA probe `hd=64/128` causal/masked F32 max err `1.79e-7` and F16 max err `2.86e-4`, `adamw_fp16_master` 100 steps at `lr=1e-4` reached `1.9902344` vs `1.990`, `leak base=0 after=0`).

## Frontier closure verification (Mac M5 and CUDA compile gates)

- [x] **Mac M5 general autograd ops (earlier per-call run at `0d03ba1`):** After vectorizing NAX SDPA (`0d03ba1`), adding single-pass vectorized RMSNorm/LayerNorm forward, zero-atomic 2D `vec4` `dw/db` backward, parallel `md_bn2d_bwd`/`md_gn_bwd`, and `md_sdpa_vjp_ds4`, same-session warm medians (cold run 1 discarded, 20 timed iterations, `LoginItems` daemon ~95% CPU untouched) beat PyTorch 2.16.0 MPS on **16/16 cells** and beat MLX 0.33.0 on **11/16 cells with 1 tie** (`layernorm:f32` tied at 0.3665 ms, **7/8 FP16 cells win**, wins up to 4.31x F32 and 4.94x FP16 on `adamw_16m`, 2.94x F32 and 2.44x FP16 on `ce_1024x32000_fwdbwd`). Notably, `sdpa_hd64_fwd:f32` improved 0.5830 to 0.3120 ms (2.11x MLX), `rmsnorm:fp16` 0.3780 to 0.2835 ms (1.21x MLX), `layernorm:fp16` 0.4350 to 0.2950 ms (1.07x MLX), `sdpa_hd128_fwd:fp16` 0.3805 to 0.3735 ms (beats MLX 0.3744 ms), `sdpa_hd64_fwdbwd:fp16` 1.6035 to 1.1990 ms (1.49x MLX), and `sdpa_hd128_fwdbwd:fp16` 1.7080 to 1.4405 ms (1.70x MLX). Remaining gaps vs MLX are `sdpa_hd128_fwd:f32` (0.7825 vs 0.4865 ms, still 1.15x faster than PyTorch MPS), `sdpa_hd128_fwdbwd:f32` (3.2560 vs 2.9942 ms), `rmsnorm:f32` (0.3610 vs 0.3051 ms), and `sdpa_hd64_fwd:fp16` (0.2740 vs 0.2718 ms, within 0.8%).
- [x] **Metal prefill, INT4 decode, and GPU `Q4_0` KV cache ([quant-decode-macos.json](../results/quant-decode-macos.json)):** Added `M=32` NAX prefill tiles and `mt_kv_rmsnorm_f32_and_f16` (`454d7d2`), then removed `simd_shuffle` leader overhead and switched INT4 `g64` decode kernels to `2 rows/sg` (`8 rows/TG`) direct L1 `half` reads (`d3eb7ff`, net -112 lines). On M5, the eight-layer decoder reached 709.41 tok/s in FP16, 1030.09 in INT8 and 1237.94 in INT4. The twelve-layer decoder reached 337.03, 520.79 and 706.32 tok/s respectively. These measurements cover marrow alone. All parity checks passed (`GEMM_PARITY_OK max_diff_i8=1.4e-6 max_diff_i4=1.4e-6`, `i8_cos=0.999990`, `i4_cos=0.998026`, `QUANT_VERIFY_OK live_allocs=0`).
- [x] **Final Mac M5 serving and autograd gates (`d3eb7ff`):** Rebuilt `build/marrow_run`, `build/marrow_serve`, and `build/marrow_mcp` cleanly on Mac M5. `tests/gpu_general_autograd_gate.py --device metal` passed **21/21** (`GRADCHECK X_ERR=0.00000855 Q_ERR=0.00004801`, `STRICT_DEVICE=PASS`, `LEAK STATUS=PASS BASE=0 AFTER=0`). `tests/phase_e4_serve_grammar_gate.py` passed **4/4** (`GPU_E4_OK leak=0`, 151,936-vocab grammar 122.72x cold / 48.18x warm, Gemma 2 matched at 1 and 32 prompt tokens, 8-client SSE in 31.64 ms). PC `blood test --frozen` passed **432/432** and `tests/regression_guard.py` passed **9/9**.
- [x] **Fused GPU `AdamW8bit`, chunked Cut CE, ONNX, and live `marrow_serve`:** Verified GPU `AdamW8bit` (op 64) and GPU-resident chunked Cut CE live on Mac M5 (`adamw8_sq=12.516509`, `ce_ldiff=4.77e-7`, `ce_dh=3.49e-10`, `ce_dw=5.82e-10`). Expanded `run_onnx_device` with 15 operators (`432/432` native tests pass on PC, `regression_guard.py` 9/9 pass, `mcp_client_regression.py` 23/23 pass). Rebuilt `build/marrow_run`, `build/marrow_serve`, and `build/marrow_mcp` cleanly on Mac M5 after fixing Blood 0.0.25 strict-build issues (`7b90ce0`). Final Mac M5 `tests/gpu_general_autograd_gate.py --device metal` passed **21/21** (`GRADCHECK X_ERR=0.00000855 Q_ERR=0.00004801`, `STRICT_DEVICE=PASS`, `LEAK STATUS=PASS BASE=0 AFTER=0`).
- [x] **CUDA frontier kernels (compile verified, live timing deferred):** Wired `cublasLt` `RELU_BIAS`/`GELU_BIAS` epilogues, 32 MB workspace cap, Ozaki GEMM (`MARROW_DETERMINISTIC=2`), `t_fused_qk_norm_rope_f16`, `t_marlin_w4a16_prefill`, and `Q4_0` KV cache kernels (`kv_dtype == 3`, `marrow_cuda_kv_set_quant_start`). `tools/cuda_build.py --all --check-spills` passed with 0 register spills across all 4 fatbins (`e4_ops`, `graph_ops`, `hybrid_ops`, `train_ops`). Live RTX 3060 benchmarks remain deferred while `llama-server.exe` occupies 8,123 of 12,288 MiB on the desktop GPU.

## Open hardware checks

- [ ] Run the modified partial gather and scatter kernels on Apple hardware. Compare repeated indices, invalid bounds and gradients against CPU. Check allocation counts after teardown. (Metal `affine_scan` is now implemented and verified against CPU on Apple M5 for `stride=1` and `stride=width`, forward and backward.)
- [ ] On physical Android and iOS devices, run the digit, residual and cancellation fixtures. Save logits, memory use, latency and device details. Keep object compilation and emulation results separate.
