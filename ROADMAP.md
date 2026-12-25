# marrow Roadmap (Phases 1 to 5, Phase 0 Complete)

All Phase 0 audits, empirical verification spikes, and zero-TBD specifications are complete. Every phase below implements locked contracts from [specs/](specs/README.md) with zero unresolved design decisions.

## Phase Overview

| Phase | Spec Contracts Implemented | Primary Gate |
| --- | --- | --- |
| **Phase 0 (COMPLETE)** | [VERIFICATION.md](VERIFICATION.md), [specs/01..04](specs/README.md) | `4/4` spikes green on Blood `v0.0.22` + `torch 2.16.0+cpu` |
| Phase 1 (COMPLETE) | [Spec 01](specs/01-core-memory-and-tensor.md), [Spec 02](specs/02-core-aten-197-op-matrix.md) (Tier-0), [Spec 04](specs/04-serialization-pt2-interop-and-gpu.md) (`safetensors`/`GGUF`/`marrow_py`) | Win + macOS `13/13` tests (`0` steady heap allocs), `26/26` PyTorch parity, `0` lint findings, macOS A/A `7/7` PASS (`0.38%` to `1.27%` CV), Apple Accelerate `1/1` PASS |
| Phase 2 | [Spec 03](specs/03-autograd-nn-optim-data.md), [Spec 04](specs/04-serialization-pt2-interop-and-gpu.md) (`.mckpt`) | End-to-end training parity, `gradcheck` green, HF `tokenizer.json` parity |
| Phase 3 | [Spec 02](specs/02-core-aten-197-op-matrix.md) (all `197` ops), [Spec 04](specs/04-serialization-pt2-interop-and-gpu.md) (`.pt2`/`marrow-aot`) | `5+` real `.pt2` models running zero-CPython at parity |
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

### Phase 2: Autograd, Native `nn`, Optimizers, Data, and Tokenizer

1. Implement `marrow_autograd` per [Spec 03](specs/03-autograd-nn-optim-data.md): `GradNode` enum, `CustomBackwardFn` registry, `compute_dependencies`, eager release.
2. Add `version_counter` traps, `no_grad`, `checkpoint` with `Philox` replay, tensor/module hooks, and `gradcheck`.
3. Implement `marrow_nn` explicit `ModuleRegistry`, dotted `StateDict`, core layers, `LoRALinear`, losses, `15` inits, and `nn.utils`.
4. Implement `marrow_optim`: `SGD`, `Adam`, `AdamW`, `Adafactor`, `Muon` (`5`-step Newton-Schulz), and LR schedulers.
5. Implement `marrow_data` (`std.tasks` over `pkg/parquet`, `arrow`, `csv`, `image`, `audio`).
6. Implement pure-Blood `marrow_tokenizer` reading HuggingFace `tokenizer.json` (BPE, Unigram, WordPiece, chat templates).
7. Implement `.mckpt` resume bundles (`weights`, `optim`, `meta.json`) per [Spec 04](specs/04-serialization-pt2-interop-and-gpu.md).

### Phase 3: Full `197`-Op `.pt2` Runtime, `marrow-aot`, and Profiling

1. Implement remaining operators in [Spec 02](specs/02-core-aten-197-op-matrix.md) so all `197` ops pass `assert_close` and `gradcheck`.
2. Implement `.pt2` reader using dynamic `<stem>/` prefix, `std.json.Doc`, and `PyTree` protocol `1` per [Spec 04](specs/04-serialization-pt2-interop-and-gpu.md).
3. Ship Python `marrow-export` (`marrow_decomp_table`) and `marrow-convert` (`weights_only=True` `.pt`/`.pth` to `safetensors`/`.mckpt`).
4. Handle dynamic control flow via per-step graphs (`prefill.pt2`, `decode_step.pt2`) or `torch.cond`/`torch.while_loop`.
5. Ship `marrow-aot` static `.blood` codegen (`--opt 3 --lto full`) and `marrow_prof` Perfetto JSON traces.
6. Verify `5+` real exported PyTorch models execute zero-CPython at parity.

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
