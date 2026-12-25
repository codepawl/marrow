# Master Checklist: What to Port from PyTorch and What to Build New for Blood

This document closes every gap identified after auditing all `51` public top-level `torch 2.16.0+cpu` submodules and real CPython-to-Blood training workflows. Use it as the single scope ledger across Phases 0 to 5.

## 1. Must Port or Replace from PyTorch and CPython

### 1A. Complete Mapping of All `51` Top-Level `torch.*` Submodules

| Submodule | Decision | Target Phase | `marrow` Equivalent / Notes |
| --- | --- | --- | --- |
| `accelerator` | Replace idiomatically | Phase 4 | Unified `Device` enum and stateless `service Backend` |
| `amp` | Port core subset | Phase 4 | `f16`/`bf16` autocast policy plus `GradScaler` |
| `ao` | Defer | Post-Phase 4 | INT8/INT4 quantization and pruning after core FP16/BF16 |
| `autograd` | Port core subset | Phase 2 | Enum `GradNode`, `GradNode.Custom`, hooks, `gradcheck`, `no_grad` |
| `backends` | Replace idiomatically | Phase 1 to 4 | Compile-time package split (`marrow_cblas`, `marrow_cuda`, `marrow_metal`) |
| `compiler` | Replace idiomatically | Phase 3 | `marrow-aot` static `.blood` codegen over `.pt2` graphs |
| `contrib` | Drop | None | Legacy experimental helpers |
| `cpu` | Port core subset | Phase 1 | `CpuSimd` (`std.simd`) plus spin-barrier pool |
| `cuda` | Port core subset | Phase 4 | `nvcuda`, `cublasLt`, `CachingAllocator`, Streams/Events, CUDA Graphs |
| `distributed` | Defer | Post-Phase 5 | Wait until Blood networking and TLS are audited |
| `distributions` | Port core subset | Phase 2 to 3 | `Normal`, `Uniform`, `Categorical`, `Bernoulli`, `Gumbel`, `Beta`, `Gamma` |
| `export` | Replace idiomatically | Phase 3 | Python exporter calling `ep.run_decompositions(decomp_table=...)` |
| `fft` | Port core subset | Phase 3 | `marrow_fft` (`rfft`, `irfft`, `fft`, `ifft`, `stft` for audio/spectral models) |
| `foreach` | Replace idiomatically | Phase 2 | Batched optimizer kernel fusion (`AdamW`, `SGD`, `Muon`) |
| `func` | Defer | Post-Phase 3 | `vmap`/`jvp`/`vjp` only after core reverse-mode AD stabilizes |
| `functional` | Port core subset | Phase 1 to 3 | Covered via `marrow_core` plus `marrow_nn` functional ops |
| `futures` | Replace idiomatically | Phase 4 | Use Blood `std.tasks` and CUDA stream events |
| `fx` | Replace idiomatically | Phase 3 | `.pt2` JSON graph IR parsed via `std.json.Doc` |
| `hub` | Replace idiomatically | Phase 2 | Local pre-fetch CLI or OS TLS (never unaudited `pkg/tls`) |
| `jit` | Drop | None | Deprecated TorchScript replaced by `.pt2` |
| `library` | Replace idiomatically | Phase 2 | `GradNode.Custom(CustomOpId)` user backward registry |
| `linalg` | Port core subset | Phase 2 to 3 | `norm`, `vector_norm`, `matrix_norm`, `polar` (for `Muon`), `solve`, `cholesky`, `qr`, `svd`, `eigh` |
| `masked` | Defer | Post-Phase 3 | `where.self` covers core masking in Phase 1 |
| `monitor` | Drop | None | Internal runtime telemetry |
| `mps` | Port core subset | Phase 4 | `marrow_metal` via PR `#274` or thin Objective-C `MPS` shim |
| `mtia` | Drop | None | Meta-specific hardware |
| `multiprocessing` | Replace idiomatically | Phase 2 | GIL-free `std.tasks` threads inside `marrow_data` |
| `nativert` | Replace idiomatically | Phase 3 | `marrow_io` `.pt2` interpreter plus `marrow-aot` |
| `nested` | Defer | Post-Phase 4 | Add ragged tensors when unpadded LLM batching demands it |
| `nn` | Port core subset | Phase 2 to 3 | Explicit LibTorch-style modules, `nn.utils`, `nn.attention` SDPA |
| `numa` | Defer | Post-Phase 4 | Relevant only on multi-socket CPU servers |
| `onnx` | Drop | None | Use `.pt2` and `safetensors`/`GGUF` instead |
| `optim` | Port core subset | Phase 2 | `SGD`, `Adam`, `AdamW`, `Adafactor`, `Muon`, `3+` LR schedulers |
| `overrides` | Drop | None | Python `__torch_function__` protocol unnecessary in Blood |
| `package` | Drop | None | Python zip-import packaging replaced by Git-native `blood pkg` |
| `profiler` | Port core subset | Phase 3 | `marrow_prof` emitting Perfetto/Chrome JSON traces |
| `quantization` | Defer | Post-Phase 4 | Legacy eager quantization superseded by `torch.ao` and GGUF/FP8 |
| `quasirandom` | Defer | Post-Phase 3 | Sobol sequences only if requested |
| `random` | Port 1:1 | Phase 1 | Deterministic `Philox4x32-10` PRNG with save/restore/fork state |
| `return_types` | Replace idiomatically | Phase 1 | Typed Blood structs (for `topk`, `sort`, `max_dim`, `svd`) |
| `serialization` | Replace idiomatically | Phase 1 to 3 | `safetensors`, `GGUF`, `.mckpt`, plus offline `marrow-convert` for `.pt`/`.pth` |
| `signal` | Defer | Phase 3 | Window functions (`hann`, `hamming`) alongside `marrow_fft` |
| `sparse` | Defer | Post-Phase 4 | Add CSR/2:4 sparsity after dense training hits parity |
| `special` | Port core subset | Phase 2 to 3 | `erf`, `erfc`, `erfinv`, `gammaln`, `digamma`, `logsumexp`, `logit`, `expit`, `ndtr` |
| `storage` | Port 1:1 | Phase 1 | `Storage` slab pool inside `Context` (`std.SlotMap<Storage>`) |
| `testing` | Port 1:1 | Phase 1 to 2 | `marrow_test` (`assert_close`, `make_tensor`, finite-diff `gradcheck`) |
| `torch_version` | Replace idiomatically | Phase 0 | Manifest `version` in `package.blood` |
| `types` | Replace idiomatically | Phase 1 | Native Blood structs and enums |
| `utils` | Port core subset | Phase 2 | `data`, `checkpoint`, `hooks`, `dlpack`, `benchmark`, `flop_counter` |
| `version` | Replace idiomatically | Phase 0 | Manifest `version` in `package.blood` |
| `xpu` | Drop | None | Out of scope for `v0.1` to `v1.0` |

### 1B. Non-`torch` CPython ML Dependencies and Language Idioms

| CPython Item | Why It Matters | `marrow` Strategy |
| --- | --- | --- |
| `numpy` | Preprocessing, arrays, metrics, oracle fixtures | Direct `marrow_core` buffers plus `npy`/`npz` helper inside `marrow_io` (via `pkg/zip`) |
| `einops` | Tensor shape clarity in Transformer/vision code | Named-axis `rearrange`/`reduce` helper functions in `marrow_nn` |
| HuggingFace `transformers` + `tokenizer.json` | Real LLM weights and tokenizers (community `bpe` covers tiktoken only) | Pure-Blood `marrow_tokenizer` reading `tokenizer.json` (BPE, Unigram, WordPiece, added tokens, chat templates) |
| `peft` (LoRA / DoRA / QLoRA) | Common fine-tuning workflow | Native `LoRALinear` wrapper in `marrow_nn` (`Phase 2` or `3`) |
| Legacy `.pt` / `.pth` checkpoints | Many open models and resumes still ship `.pt`/`.pth` | Offline Python `marrow-convert` using `weights_only=True` into `safetensors`/`.mckpt` (never parse pickle in Blood) |
| `datasets` / `torchvision` / `torchaudio` | Batch loading, image resize, audio decode | `marrow_data` composing `pkg/parquet`, `pkg/arrow`, `pkg/csv`, `pkg/image`, `pkg/audio`, `pkg/flac` |
| HuggingFace Hub HTTPS downloads | Fetching checkpoints and tokenizer files | Keep unaudited Blood `pkg/tls` out of Hub pulls. Use local pre-fetch CLI, system `curl`, or OS native TLS |
| TensorBoard / W&B experiment logging | Monitoring loss, grad norms, LR | Structured JSONL/CSV metrics writer plus `pkg/metrics` Prometheus adapter |
| Python slice/ellipsis syntax (`x[:, 1:-1:2, None, ...]`) | Blood has no slice-step/ellipsis indexing syntax | Ergonomic `Slice`/`Index` builder struct (`S::all()`, `S::range(...)`, `S::new_axis()`) |
| Dynamic `nn.Module` reflection | Python discovers submodules via `__setattr__` | Explicit LibTorch-style `register_module`, `register_param`, `register_buffer`, `params()`, `buffers()`, `train()`/`eval()` |
| `multiprocessing` `DataLoader` workers | Python forks processes to bypass the GIL | Blood has no GIL. Use `std.tasks` thread pool with prefetch ring buffer |

## 2. Must Build New Specifically for `marrow` and Blood (`10` Systems)

1. **Scoped Tensor Reclamation and Storage Buffer Pool in `Context` (Phase 1, critical)**: `Tensor` wraps a `Copy` `std.SlotMap.Key<TensorMeta>`, so Blood never runs automatic destructors on intermediate activations. Add `ctx.with_scope(...)` and `ctx.end_step(keep)` plus a size-bucketed `Storage` free-list inside `Context` to prevent OOM leaks in training loops.
2. **Extensible Autograd (`GradNode.Custom`) and Hooks (Phase 2)**: Blood closures cannot live inside heap structs, so the core tape uses a closed enum. Add `GradNode.Custom(CustomOpId)` backed by a user backward registry table plus `register_hook`, `register_forward_hook`, and `register_full_backward_hook` so users can add FlashAttention, STE quantization, or fused losses without editing `marrow_autograd`.
3. **Pure-Blood `marrow_tokenizer` for HuggingFace `tokenizer.json` (Phase 2)**: Community `superintelligenceco/bpe` targets OpenAI tiktoken tables only. Build a pure-Blood loader for HuggingFace `tokenizer.json` covering BPE, Unigram/SentencePiece, WordPiece, special/added tokens, and basic chat-template formatting.
4. **Native Zero-Pickle Checkpoint Bundle (`.mckpt`) and Conversion CLIs (Phase 2 to 3)**: Define `.mckpt` containing `weights.safetensors`, `optim.safetensors`, and `meta.json` (step, epoch, scheduler state, `Philox` RNG state). Ship `marrow-convert` (safe `.pt`/`.pth` converter), `marrow-export` (`.pt2` + parity fixtures), and `marrow-aot` (static `.blood` codegen plus `nn.Module` skeleton generator).
5. **Safe Model Hub Download Boundary (Phase 2)**: Blood's `pkg/tls` and `pkg/http.tls` remain unaudited and unsuitable for production. Keep Hub downloads outside core packages via a thin CLI invoking system `curl` or OS native TLS.
6. **Deterministic `Philox4x32-10` PRNG (Phase 1)**: Required for reproducible initialization, `get_rng_state`/`set_rng_state`/`fork_rng`, and exact dropout mask replay during activation checkpointing backward passes.
7. **Missing Numerics and Math Packages (Phase 1 to 3)**: Add `@repr(transparent) Bf16`, `Complex64` (FFT and RoPE), SIMD polynomial approximations (`exp`, `log`, `tanh`, `sin`, `cos`, `erf` on `f32x4`/`f32x8`), `marrow_linalg` (LAPACK subset including `polar`/Newton-Schulz for `Muon`), and `marrow_fft` (`rfft`, `irfft`, `stft`).
8. **Phase 4 GPU Runtime Infrastructure (Phase 4)**: Build `CachingAllocator` (block splitting, `record_stream`, OOM retry), pinned host memory with async H2D/D2H copies, Streams/Events, CUDA Graphs capture/replay, and FlashAttention / FlexAttention block-sparse masks.
9. **Testing and Profiling Suite (`marrow_test` and `marrow_prof`, Phase 1 to 3)**: Implement `assert_close` with PyTorch per-dtype `atol`/`rtol`, finite-difference `gradcheck`, `@budget(max_heap_allocs: 0)` kernel guards, Perfetto Chrome trace JSON output, and FLOP/bandwidth/peak-RSS reporting.
10. **Ergonomic Blood Idioms (Phase 1 to 2)**: Provide `Slice`/`Index` builders, named-axis `einops`-style helpers, typed return structs (`TopKOut`, `SortOut`, `MaxDimOut`), explicit `Module` lifecycle helpers (`to_device`, `to_dtype`, `train`, `eval`), and GIL-free `marrow_data` prefetch pipelines.

## 3. Upstream Blood Features and Fixes to Track

- **`anomalyco/blood#267`**: Native NVPTX and AMDGCN GPU targets (replaces `--emit ir -> llc -march=nvptx64` pipeline).
- **`anomalyco/blood#274`**: `pkg/gpu/metal` and `pkg/gpu/mps` Objective-C FFI (`2,123` LOC).
- **`anomalyco/blood#2509`**: AVX-512 `f32x16` and `f64x8` float SIMD namespaces.
- **Windows `blood toolchain install/default`**: Currently unsupported on Windows.
- **`pkg/blas` enhancements**: `shareable` trait compatibility for `par_for`, strided batched GEMM, and `f16`/`bf16` entries.
- **`std.simd` enhancements**: `bf16` vectors and SIMD transcendentals.
- **Audited TLS / cryptography**: Prerequisite for native HTTPS Hub clients and distributed training.

## 4. Explicit Non-Goals (`v0.1` to `v1.0`)

- Deprecated `torch.jit` / TorchScript runtime.
- Unsafe arbitrary Python `pickle` deserialization inside Blood.
- `torch.package` Python archive format.
- `torch.distributed` (`DDP`, `FSDP2`, `DTensor`, `c10d`) before Blood networking and TLS are production-ready.
- Legacy `torch.onnx` exporter (`.pt2` is the single graph interchange format).
- Exotic `DeviceType`s: `FPGA`, `MAIA`, `HPU`, `VE`, `IPU`, `MTIA`, `OPENGL`, `OPENCL`, `Vulkan`, `XLA`, `MKLDNN`, `IDEEP`, `Lazy`, `PrivateUse1`.
- Sub-byte `ScalarType`s (`Bits1x8`, `Bits2x4`, `Bits4x2`, `Bits8`, `Bits16`, `UInt1..7`, `Int1..7`) and complex autograd until a concrete workload demands them.
