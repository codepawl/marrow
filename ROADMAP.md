# marrow Roadmap (Phases 1 to 5, Phase 0 Complete)

All Phase 0 audits, empirical verification spikes, and zero-TBD specifications are complete. Every phase below implements locked contracts from [specs/](specs/README.md) with zero unresolved design decisions.

## Phase Overview

| Phase | Spec Contracts Implemented | Primary Gate |
| --- | --- | --- |
| **Phase 0 (COMPLETE)** | [VERIFICATION.md](VERIFICATION.md), [specs/01..04](specs/README.md) | `4/4` spikes green on Blood `v0.0.22` + `torch 2.16.0+cpu` |
| Phase 1 (COMPLETE) | [Spec 01](specs/01-core-memory-and-tensor.md), [Spec 02](specs/02-core-aten-197-op-matrix.md) (Tier-0), [Spec 04](specs/04-serialization-pt2-interop-and-gpu.md) (`safetensors`/`GGUF`/`marrow_py`) | Win + macOS `13/13` tests (`0` steady heap allocs), `26/26` PyTorch parity, `0` lint findings, macOS A/A `7/7` PASS (`0.38%` to `1.27%` CV), Apple Accelerate `1/1` PASS |
| Phase 2 (COMPLETE) | [Spec 03](specs/03-autograd-nn-optim-data.md), [Spec 04](specs/04-serialization-pt2-interop-and-gpu.md) (`.mckpt`) | Win + macOS `37/37` tests (`0` warnings, `0` unsafe), `12/12` training/AdamW/Muon parity, `9/9` HF `tokenizers` parity, `.mckpt` resume determinism |
| Phase 3 (COMPLETE) | [Spec 02](specs/02-core-aten-197-op-matrix.md) (all `197` ops), [Spec 04](specs/04-serialization-pt2-interop-and-gpu.md) (`.pt2`/`marrow-aot`) | Win + macOS `47/47` tests (`0` warnings, `0` unsafe), `6/6` real `.pt2` models zero-CPython (`2.98e-08` to `2.38e-07`), `marrow_convert` + `marrow_aot` PASS |
| Phase 4 | [Spec 04](specs/04-serialization-pt2-interop-and-gpu.md) (`marrow_cuda`, `marrow_metal`), [Spec 03](specs/03-autograd-nn-optim-data.md) (AMP) | Competitive GPU train and infer throughput vs PyTorch CUDA/MPS |
| Phase 5 | Publishing rules in [blood-ecosystem-audit.md](literature/blood-ecosystem-audit.md) | `blood pkg add` install verified on macOS and Linux, `v0.1.0` tagged |

## Phase Details

### Phase 0: Audit, Empirical Verification, and Specs (COMPLETE)

- Installed and SHA-256-verified Blood `v0.0.22` on Windows (`D:\tools\blood-0.0.22\bin\blood.exe`).
- Verified LLVM `21.1.8`, CUDA `13.5` (`cublasLt 131000`, `ptxas V13.5.37`), and `torch 2.16.0+cpu` on `an-2`.
- Passed all `4` spikes recorded in [VERIFICATION.md](VERIFICATION.md) and [results/preliminary-verification.json](results/preliminary-verification.json).
- Locked all `4` zero-TBD specs under [specs/](specs/README.md), including the complete `197`-op matrix.

### Phase 1: Core Tensor, Memory Pool, BLAS, and Zero-Copy Oracle (COMPLETE)

1. Scaffolded standalone `marrow` multi-package workspace (`workspace.blood`) keeping `marrow_core`, `marrow_io`, and `marrow_test` at `caps: []` with `0 unsafe`. Removed `license` from `package.blood` because Blood `v0.0.22` rejects that field.
2. Implemented [Spec 01](specs/01-core-memory-and-tensor.md): `DType`, `Device`, `Bf16` (RNE + canonical quiet NaN `0x7FC0`), `Complex64`, `SliceArg`, `Philox4x32-10`, and dual `CpuF32`/`CpuBytes` `Storage` bucket pools (`Vec<Vec<Vec<f32>>>`, `Vec<Vec<Vec<u8>>>`).
3. Implemented `Context` with `key_raw: u64` handles, `begin_scope`, `end_scope`, `end_step_keep`, and `pin`.
4. Verified `1,000` steady-state Tier-0 steps (`mm` + `add` + `rms_norm` + `end_scope`) pass `@budget(max_heap_allocs: 0)` inside `blood test`.
5. Implemented Tier-0 ops from [Spec 02](specs/02-core-aten-197-op-matrix.md) (`add`/`sub`/`mul`/`div` + scalars + `relu`/`silu`, `mm`/`bmm`/`addmm`/`linear`, `rms_norm`, `layer_norm`, `softmax`, views/`SliceArg`, `embedding`).
6. Implemented `marrow_io` `safetensors` reader/writer (100 MiB header limit, overlap checks) and `pkg/gguf` adapter (`F32`, `F16`, `Q8_0`).
7. Implemented zero-`unsafe` `marrow_py` `cdylib` (`build/marrow_py.dll`, `build/marrow_py.h`) and `DLPack` structs. Verified `26/26` zero-copy parity cases green against `torch 2.16.0+cpu` in [results/phase1-oracle-parity.json](results/phase1-oracle-parity.json).
8. Implemented `marrow_test.assert_close` using exact `_DTYPE_PRECISIONS` from [Spec 01](specs/01-core-memory-and-tensor.md).
9. Kept `marrow_cblas` (`blas.Ref`) in the default workspace. `blas.cblas` fails linking on Windows `an-2` (`undefined symbol: cblas_sgemm`). Added opt-in `pkg/marrow_cblas_sys` for macOS/Linux LP64 Accelerate/OpenBLAS.
10. Built `tools/marrow_bench` (`0` lint findings, `heap_allocs_delta: 0` on all `7` kernels). macOS ARM64 receipt [results/phase1-bench-aa-macos.json](results/phase1-bench-aa-macos.json) passes `7/7` (`cv_pct` `0.38%` to `1.27%`, `all_gates_pass: true`). Windows receipt [results/phase1-bench-aa.json](results/phase1-bench-aa.json) ran under ~49% desktop load (`cv_pct` `9.6%` to `30.5%`). Native Apple Accelerate (`pkg/marrow_cblas_sys`) also passed `1/1` on macOS ARM64 (`cblas_sgemm` parity `< 1e-4`).

### Phase 2: Autograd, Native `nn`, Optimizers, Data, and Tokenizer (COMPLETE)

1. Implemented `marrow_autograd` per [Spec 03](specs/03-autograd-nn-optim-data.md): `GradNode` enum, `CustomBackwardFn` registry (using `Result` return values because Blood `v0.0.22` rejects `needs`/`fails` in struct `fn(...)` fields), `compute_dependencies`, eager release.
2. Added `version_counter` traps, `no_grad`, `checkpoint` with `Philox` replay, tensor/module hooks, and `marrow_test.gradcheck`.
3. Implemented `marrow_nn` explicit `ModuleRegistry`, dotted `StateDict`, core layers (`Linear`, `LoRALinear`, `Embedding`, `RMSNorm`, `LayerNorm`, `GroupNorm`, `BatchNorm2d`, `Conv2d`, `Dropout`, `TransformerBlock`), losses (`cross_entropy`, `nll`, `mse`, `l1`, `smooth_l1`, `huber`, `bce`, `bce_with_logits`, `kl_div`), `15` inits, and `nn.utils` (`clip_grad_norm_`, `clip_grad_value_`, `parameters_to_vector`, `vector_to_parameters`, `pad_sequence`).
4. Implemented `marrow_optim`: `SGD`, `AdamW` (decoupled/coupled), `Adafactor`, `Muon` (`5`-step Newton-Schulz), state dict export/load, `GradScaler`, and LR schedulers (`cosine_annealing_lr`, `step_lr`, `linear_warmup_lr`, `exponential_lr`, `multi_step_lr`, `cosine_annealing_warm_restarts_lr`, `one_cycle_lr`, `ReduceLROnPlateau`). Verified `12/12` PyTorch parity in [results/phase2-training-parity.json](results/phase2-training-parity.json).
5. Implemented `marrow_data` (`caps: [.Fs, .Scheduler]`, `0` unsafe): `TensorDataset`, `CsvDataset` (`pkg/csv`), `IterableSampleStream`, `Philox` `Random`/`Distributed` samplers, parallel `DataLoader` (`std.tasks.par_map` under both `Tasks.Deterministic` and `PoolTasks`), and atomic `.mckpt` file IO.
6. Implemented pure-Blood `marrow_tokenizer` (`caps: []`, `0` unsafe) reading HuggingFace `tokenizer.json` (BPE string and array merges, Unigram Viterbi, WordPiece, `added_tokens`, normalizers, pre-tokenizers, `TemplateProcessing`, decoders, and Llama 3/Qwen/ChatML/Gemma chat templates). Verified `9/9` exact `encode`/`decode` parity against HuggingFace `tokenizers==0.22.2` in [results/phase2-tokenizer-parity.json](results/phase2-tokenizer-parity.json).
7. Implemented `.mckpt` resume bundles (`weights.safetensors`, `optim.safetensors`, `meta.json` over `pkg/zip`) and `.npy` v1.0 `<f4` IO in `marrow_io` (`caps: []`, `0` unsafe). Verified end-to-end 6-step uninterrupted vs 3+3 resume determinism (`< 1e-6` loss and weight match with `AdamW` + `Philox` dropout).
8. Cleared `blood check`, `blood lint` (`0` warnings), `blood test` (`37/37` PASS), `26/26` oracle parity, `12/12` training parity, `9/9` HF tokenizer parity, and `0` `unsafe` uses.

### Phase 3: Full `197`-Op `.pt2` Runtime, `marrow-aot`, and Profiling (COMPLETE)

1. Implemented the remaining operators in [Spec 02](specs/02-core-aten-197-op-matrix.md) across `ops_unary.blood`, `ops_binary.blood`, `ops_reduce.blood`, `ops_shape.blood`, `ops_vision.blood`, and `ops_vision_ext.blood`, plus canonical `op_registry.blood` (`197` names verified).
2. Implemented `.pt2` archive reader, `PyTree` protocol `1` parser (`children_spec`), `use_pickle == true` rejection, and ATen graph interpreter in `pkg/marrow_io/pt2.blood` (`caps: []`, `0` unsafe). Extended `npy.blood` for `<f4`, `<i8`, and 0-D scalar tensors.
3. Shipped Python tooling under `tools/`: `marrow_export.py` (selective `marrow_decomp_table`), `marrow_convert.py` (`weights_only=True` `.pt`/`.pth` to `.safetensors`/`.mckpt`), and `marrow_aot.py` (static `.blood` codegen).
4. Built pure-Blood `pkg/marrow_prof` (Perfetto Chrome Trace JSON) and native zero-CPython CLI `tools/marrow_run`.
5. Verified `6/6` real exported PyTorch models (`tiny_mlp`, `mini_transformer`, `mini_resnet`, `nested_pytree`, `layernorm_gelu_mlp`, `conv1d_audio_net`) executing zero-CPython in `build/marrow_run.exe` (`max_abs_diff` `2.98e-08` to `2.38e-07`), plus `marrow_convert` and `marrow_aot` (`--release --opt 3 --lto full`, `max_abs_diff` `5.96e-08`) in [results/phase3-pt2-parity.json](results/phase3-pt2-parity.json).
6. Cleared `blood check`, `blood lint` (`0` warnings), `blood test` (`47/47` PASS), and `0` `unsafe` uses.

### Phase 4: CUDA, Metal, Mixed Precision, and FlashAttention

1. Build `marrow_cuda` per [Spec 04](specs/04-serialization-pt2-interop-and-gpu.md): link `cublasLt64_13.dll` for GEMMs and `conv2d`.
2. Lower fused elementwise, norm, RoPE, and softmax kernels via `blood --emit ir -> opt -> llc -march=nvptx64` (Spike D).
3. Implement `CachingAllocator` (`record_stream`, OOM retry), pinned host buffers, Streams/Events, and `CUDAGraph` replay.
4. Implement online-softmax FlashAttention and block-sparse FlexAttention kernels.
5. Build `marrow_metal` following `anomalyco/blood#274` Objective-C `c_sources` shim (`MPS` `F32`/`F16`/`Bf16` GEMM).
6. Enable AMP autocast and dynamic `GradScaler` per [Spec 03](specs/03-autograd-nn-optim-data.md).

### Phase 5: Ecosystem Packaging and Public Release

1. Install Blood `v0.0.22` on Mac (`ans-macbook-air`) and run full cross-OS test and benchmark gates.
2. Separate examples, benchmarks, and CLIs outside library packages.
3. Add literal `Package { ... }`, `license`, and `///` descriptions matching tag `v0.1.0`.
4. Submit to `blood.supply/registry` and `neiii/awesome-blood`, add GitHub topic `blood-lang`.
5. Publish A/A-gated benchmark tables with exact hardware specs and negative results.

## Near-Term Path vs Long-Term Seam

| Seam | Near-Term Path | Upgrade Trigger and Long-Term Path |
| --- | --- | --- |
| Mutable context | Explicit `mut ctx: Context` (`key_raw: u64`) | Re-evaluate if Blood adds borrow-capturing `layer` blocks without `Mutex` |
| CUDA kernels | `cublasLt` FFI + `--emit ir -> llc -march=nvptx64` | Switch to native `--target nvptx64` when `anomalyco/blood#267` merges |
| Metal/MPS | Thin Objective-C `c_sources` shim (`#274` pattern) | Depend directly on `pkg/gpu/metal` and `pkg/gpu/mps` once `#274` merges |
| SIMD width | `f32x4`/`f32x8` + polynomial transcendentals | Adopt `f32x16`/`f64x8` when `anomalyco/blood#2509` merges |
| Autograd views | Functional-first + `version_counter` trap | Add `CopySlices` rebasing when models require in-place slice grads |
| Windows CPU BLAS | Pure-Blood AVX2 + RTX 3060 `cublasLt` | Add Windows-only LP64 OpenBLAS runner manifest if CPU GEMM blocks users |

## Pause and Reopen Criteria

- **Pause** CPU-only tuning once `marrow_cblas` hits `>= 90%` of standalone OpenBLAS/Accelerate GEMM.
- **Pause** op expansion past Phase 3 if fewer than `3` target models demand missing ops.
- **Reopen** `CopySlices` or `create_graph=True` only for concrete workloads needing them.
- **Reopen** `torch.distributed` only after Blood networking and TLS receive security audits.
