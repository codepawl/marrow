# Changelog

This file records notable changes to `marrow` for human readers. Dates follow ISO format (`YYYY-MM-DD`).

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
- Five runnable examples under `examples/`: `quickstart`, `cnn_resnet`, `rnn_sequence`, `transformer_lm`, and `pt2_inference`.
- User guides under `docs/` covering setup, PyTorch migration, architectures, GPU backends, and benchmarks.
- Cross-OS GitHub Actions workflows for CI (`.github/workflows/ci.yml`) and tagged binary releases (`.github/workflows/release.yml`).

### Changed

- Updated `package.blood` versions across all workspace, opt-in, tool, and example manifests from `0.1.0` to `0.2.0`.
- Rewrote `README.md` for quick onboarding and moved detailed benchmark tables and caveats into `docs/benchmarks.md`.

### Fixed

- Fixed autograd tape leaks, hook dispatch, tape-generation checks, and missing backward rules for core activations and reductions.
- Fixed `Context.sdpa` to default non-positive scale factors to `1 / sqrt(head_dim)`.
- Fixed `conv2d` GPU channel-bias indexing to add `bias[c]` per row instead of per column.
- Fixed `write_folded_safetensors` in `tools/marrow_aot.py` to preserve non-`F32` tensor dtypes such as `I64`.
- Removed silent wrong-output fallbacks across both CUDA and Metal `.pt2` graph runners for core tensor, convolution, and attention ops.
- Fixed `StorageBuf.External` reclamation inside `recycle_storage` so unpinned GPU buffers are queued before pool bucket filtering.

### Performance

- Upgraded CUDA SDPA kernels to 64-thread block-parallel row reductions. `llama_4l` dropped from `45.75 ms` to `6.15 ms` TF32 on RTX 3060.
- Replaced global CAS contention in Metal `mt_grad_norm_sq_check_f32` with a 64-block reduction. `llama_4l` dropped from `3,165.16 ms` to `7.49 ms` FP16 on Apple M5.
- Switched Metal conv and BatchNorm kernels to 32-bit `uint` math, gather `col2im`, and coalesced loops. `MiniResNet` dropped from `43.61 ms` to `5.94 ms` on Apple M5.

## [0.1.0] - 2026-12-25

### Added

- Initial pure-Blood ML stack with `caps: []` and `0 unsafe` across core packages (`marrow_core`, `marrow_autograd`, `marrow_nn`, `marrow_optim`, `marrow_io`, `marrow_tokenizer`, `marrow_prof`, `marrow_test`, `marrow_cblas`).
- Dual bucket storage pool achieving zero steady-state heap allocations inside `begin_scope`/`end_scope`.
- `safetensors`, `GGUF`, `.mckpt`, `.npy`, and `.pt2` zero-CPython inference runtime (`marrow_run`).
- Opt-in `marrow_cuda` (`cublasLt`, `CUDAGraph`, 6 Blood-to-NVPTX kernels) and `marrow_metal` (`MPS`, `MPSGraph`, MSL kernels, Metal 4 NAX probe).
- Install scripts (`scripts/install.sh`, `scripts/install.ps1`) and `examples/quickstart`.
