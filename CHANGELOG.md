# Changelog

This file records notable changes to `marrow` for human readers. Dates follow ISO format (`YYYY-MM-DD`).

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
