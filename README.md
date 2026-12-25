# marrow

A focused PyTorch-compatible tensor, autograd, neural network, optimizer, tokenizer, `.pt2` runtime, and GPU kernel stack written in **Blood** (`v0.0.22`).

**Status**: `v0.1.0` (Phases 0 through 5 complete, MIT licensed, verified on Windows x64 + RTX 3060 and macOS ARM64 + Apple M5 Metal 4)

## Highlights

- **Pure, sandboxed core**: `marrow_core`, `marrow_autograd`, `marrow_nn`, `marrow_optim`, `marrow_io`, `marrow_tokenizer`, `marrow_prof`, `marrow_test`, and `marrow_cblas` all declare `caps: []` with `0 unsafe`.
- **Full 197-op Core ATen + fused matrix**: covers unary, binary, reductions, views, convs, pooling, padding, upsampling, and FFT. Includes `grid_sampler`, `cdist`/`pdist`, and analytic norm/conv/pool backwards.
- **Zero steady-state heap allocations**: explicit `mut ctx: Context` backed by `std.SlotMap` and dual bucket pools (`begin_scope`/`end_scope`). `1,000` steady-state Tier-0 steps pass `@budget(max_heap_allocs: 0)`.
- **Verified parity**: `26/26` PyTorch oracle, `12/12` training/AdamW/Muon, and `9/9` HuggingFace `tokenizers==0.22.2` exact parity. Runs `6/6` real `.pt2` models zero-CPython (`2.98e-08` to `2.38e-07` max abs diff).
- **Real GPU backends (isolated opt-in FFI)**:
  - `marrow_cuda`: `cublasLt` F32/F16/BF16 GEMM, `CachingAllocator`, Streams/Events, `CUDAGraph`, and **6 pure-Blood kernels lowered to NVPTX** (`vec_add`, `silu`, `rmsnorm`, `rope`, `softmax`, online-softmax causal + GQA + block-sparse `FlashAttention`).
  - `marrow_metal`: `MPSMatrixMultiplication` (F32/F16), `MPSGraph` (BF16), and runtime-compiled MSL compute kernels (`add`, `rmsnorm`, `softmax`, `rope`, `flash_attn`) on Apple Silicon unified memory.

## Quick Install

Requires **Blood `v0.0.22+`** and **Clang / LLVM** (`BLOOD_CC` on Windows).

### Clone and run setup

macOS / Linux:

```bash
git clone https://github.com/codepawl/marrow.git
cd marrow
./scripts/install.sh
```

Windows (PowerShell 5.1+):

```powershell
git clone https://github.com/codepawl/marrow.git
cd marrow
powershell -ExecutionPolicy Bypass -File scripts/install.ps1
```

Both scripts run `blood check` and `blood test`, build release binaries (`build/marrow_run` and `build/marrow_bench`), detect CUDA or Apple Silicon Metal, and print the exact opt-in GPU verification command.

### Add packages to an existing Blood project

Pull individual `marrow` packages directly from GitHub pinned to `v0.1.0`:

```bash
blood pkg add github:codepawl/marrow --name=marrow_core --path=pkg/marrow_core --tag=v0.1.0
blood pkg add github:codepawl/marrow --name=marrow_autograd --path=pkg/marrow_autograd --tag=v0.1.0
blood pkg add github:codepawl/marrow --name=marrow_nn --path=pkg/marrow_nn --tag=v0.1.0
blood pkg add github:codepawl/marrow --name=marrow_optim --path=pkg/marrow_optim --tag=v0.1.0
blood pkg add github:codepawl/marrow --name=marrow_io --path=pkg/marrow_io --tag=v0.1.0
blood pkg add github:codepawl/marrow --name=marrow_tokenizer --path=pkg/marrow_tokenizer --tag=v0.1.0
```

See [examples/quickstart/README.md](examples/quickstart/README.md) for a minimal runnable MLP training + `safetensors` export example.

## Package Matrix

Platform-specific FFI packages sit outside root `workspace.blood` so cross-OS builds stay clean and authority never leaks into core packages.

| Package | Default Workspace | `caps` | `unsafe` | Purpose |
| --- | --- | --- | --- | --- |
| `marrow_core` | Yes | `[]` | `0` | Tensor metadata, `StoragePool`, `Context`, `Bf16`/`Complex64`, `Philox4x32-10`, `AmpPolicy`, `197` ops |
| `marrow_autograd` | Yes | `[]` | `0` | Topological reverse-mode tape, `CustomBackwardFn`, hooks, version checks, `Philox` checkpointing |
| `marrow_nn` | Yes | `[]` | `0` | `ModuleRegistry`, dotted `StateDict`, `Linear`, `LoRALinear`, `Conv2d`, norms, `TransformerBlock`, losses, 15 inits |
| `marrow_optim` | Yes | `[]` | `0` | `SGD`, `AdamW`, `Adafactor`, `Muon` (5-step Newton-Schulz), `GradScaler`, LR schedulers, state dicts |
| `marrow_io` | Yes | `[]` | `0` | `safetensors`, `GGUF` (`F32`/`F16`/`Q8_0`), `.mckpt` resume bundles, `.npy`, `.pt2` reader & interpreter |
| `marrow_tokenizer` | Yes | `[]` | `0` | HuggingFace `tokenizer.json` (BPE, Unigram Viterbi, WordPiece, chat templates) |
| `marrow_prof` | Yes | `[]` | `0` | Perfetto / Chrome Trace JSON exporter |
| `marrow_test` | Yes | `[]` | `0` | `assert_close` (exact PyTorch dtype tolerances) and `gradcheck` |
| `marrow_cblas` | Yes | `[]` | `0` | Pure-Blood `blas.Ref` backend adapter |
| `marrow_data` | Yes | `[.Fs, .Scheduler]` | `0` | `TensorDataset`, `CsvDataset`, `Philox` samplers, parallel `DataLoader`, atomic `.mckpt` file IO |
| `marrow_py` | Yes | `[]` (cdylib FFI) | `0` | Zero-copy C ABI + `DLPack` oracle library for PyTorch/HF differential testing |
| `marrow_cblas_sys` | Opt-in | `[]` (FFI) | `0` | Native LP64 CBLAS (`Accelerate` on macOS, `OpenBLAS` on Linux) |
| `marrow_cuda` | Opt-in | `[]` (FFI) | `0` | `cublasLt` F32/F16/BF16, `CachingAllocator`, Streams/Events, `CUDAGraph`, Blood-to-NVPTX kernels |
| `marrow_metal` | Opt-in | `[]` (FFI) | `0` | Apple Silicon `MPS` (F32/F16), `MPSGraph` (BF16), runtime MSL compute & FlashAttention |

## Verification Receipts

All numbers come directly from committed JSON receipts in [results/](results/).

| Suite | Receipt | Result |
| --- | --- | --- |
| Workspace unit & integration tests | `blood test` (Windows x64 + macOS ARM64) | `48/48` PASS, `0` lint warnings, `0` unsafe |
| PyTorch numerical oracle (`torch 2.16.0+cpu`) | [phase1-oracle-parity.json](results/phase1-oracle-parity.json) | `26/26` PASS (`bf16` RNE bit-exact on non-NaN) |
| Training, `AdamW`, and `Muon` Newton-Schulz parity | [phase2-training-parity.json](results/phase2-training-parity.json) | `12/12` PASS (`2.98e-08` to `1.31e-06` max abs diff) |
| HuggingFace `tokenizers==0.22.2` parity | [phase2-tokenizer-parity.json](results/phase2-tokenizer-parity.json) | `9/9` PASS exact `encode()` and `decode()` |
| Real `.pt2` zero-CPython execution + `marrow_convert` + `marrow_aot` | [phase3-pt2-parity.json](results/phase3-pt2-parity.json) | `6/6` models PASS (`2.98e-08` to `2.38e-07`), AOT `5.96e-08` |
| Live CUDA (`cublasLt` + NVPTX + `CUDAGraph`) | [phase4-cuda-bench.json](results/phase4-cuda-bench.json) | `3/3` PASS on RTX 3060 (SM `8.6`, CUDA `13.5`) |
| Live Metal (`MPS` + `MPSGraph` + MSL FlashAttention) | [phase4-metal-bench.json](results/phase4-metal-bench.json) | `2/2` PASS on Apple M5 (macOS `27.3.1`, Metal 4) |

## Benchmarks

### CPU A/A-Gated Microbenchmarks (Apple M5, macOS 27.3.1, ARM64)

Gate: `25` samples, raw `CV < 5.0%`, `heap_allocs_delta == 0`. Source: [phase1-bench-aa-macos.json](results/phase1-bench-aa-macos.json) (`all_gates_pass: true`).

| Kernel | Median A (ns) | Raw CV (%) | A/A Ratio | Heap Allocs | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| `add_f32_64k_cpusimd` | `5,955.2` | `0.79` | `1.002` | `0` | PASS |
| `rmsnorm_f32_128x768_cpusimd` | `15,391.1` | `0.71` | `0.961` | `0` | PASS |
| `softmax_f32_128x512_cpusimd` | `101,927.1` | `1.19` | `0.998` | `0` | PASS |
| `gemm_f32_128x128x128_cpusimd` | `217,833.4` | `0.73` | `0.997` | `0` | PASS |
| `gemm_f32_128x128x128_blasref` | `935,203.1` | `1.14` | `0.993` | `0` | PASS |
| `gemm_f32_256x256x256_cpusimd` | `1,876,166.8` | `0.38` | `0.998` | `0` | PASS |
| `steady_scope_100_steps` | `366.8` | `1.27` | `0.998` | `0` | PASS |

### GPU Device-Resident GEMM Throughput

Device-resident buffers with warmup, measured via CUDA Events (RTX 3060) and Metal GPU timestamps (Apple M5).

| Hardware | Shape | F32 ms (TFLOP/s) | F16 ms (TFLOP/s) | BF16 ms (TFLOP/s) |
| --- | --- | ---: | ---: | ---: |
| NVIDIA RTX 3060 12 GB (SM `8.6`, CUDA `13.5`, `cublasLt`) | `1024^3` | `0.3275` (`6.56`) | `0.1342` (`16.01`) | `0.1260` (`17.05`) |
| NVIDIA RTX 3060 12 GB (SM `8.6`, CUDA `13.5`, `cublasLt`) | `2048^3` | `2.4150` (`7.11`) | `0.8273` (`20.77`) | `0.8236` (`20.86`) |
| Apple M5 (`18,186 MB` unified working set, macOS `27.3.1`, Metal 4) | `1024^3` | `0.8219` (`2.61`) | `0.1693` (`12.68`) | `0.2290` (`9.38`) |
| Apple M5 (`18,186 MB` unified working set, macOS `27.3.1`, Metal 4) | `2048^3` | `5.1349` (`3.35`) | `1.2088` (`14.21`) | `1.2462` (`13.79`) |

### Real-World End-to-End Model Benchmarks (`warmup=2`, `iters=5`, F32)

All four models run zero-CPython from `.pt2` (or native `marrow_nn` for training) and match PyTorch `2.16.0` at `cosine_sim = 1.0000000` (`max_abs_diff` `2.98e-08` to `4.77e-06`). Sources: [real-model-benchmarks-macos.json](results/real-model-benchmarks-macos.json) (idle Apple M5) and [real-model-benchmarks-pc.json](results/real-model-benchmarks-pc.json) (Windows desktop with RTX 3060).

**Apple M5 (macOS 27.3.1, ARM64, idle host)**. Median latency in `ms` (lower is better):

| Model | Params (Weights) | PyTorch 1T | PyTorch 4T | PyTorch MPS | `marrow CpuSimd` | `marrow_cblas_sys` (Accelerate) | `marrow_metal` (Metal 4) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bge_small_en_v1_5` (`seq=128`) | `33.2M` (HF pretrained) | `10.11` | `8.73` | `6.63` | `407.56` | `103.60` (`3.9x` vs SIMD) | `82.24` (`5.0x` vs SIMD) |
| `llama_85m_prefill` (`seq=128`, 476.6 MB `.pt2`) | `124.7M` (untied synthetic) | `28.68` | `28.26` | `10.63` | `1,567.89` | `108.26` (`14.5x` vs SIMD) | `932.03` (host-sync bound) |
| `resnet18_224` (`1x3x224x224`) | `11.7M` (synthetic) | `9.64` | `6.28` | `2.34` | `236.67` | `38.31` (`6.2x` vs SIMD) | `51.20` (`4.6x` vs SIMD) |
| `llama_4l_train_step` (`4L`, `d=256`, `seq=128`) | fwd+bwd+`AdamW` | `6.67` | `8.33` | `4.49` | `157.59` | `31.06` (`5.1x` vs SIMD) | `309.92` (host-sync bound) |

**Windows x64 + RTX 3060 12 GB (CUDA 13.5, `cublasLt`)**. Median latency in `ms` (desktop load fluctuates, so compare `marrow` backends directly):

| Model | `marrow CpuSimd` | `marrow_cuda` (`cublasLt`) | Speedup vs SIMD | Max Abs Diff | Cosine Sim |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bge_small_en_v1_5` (`33.2M`, HF pretrained) | `865.32` | `188.63` | `4.6x` | `2.00e-07` | `1.0000000` |
| `llama_85m_prefill` (`124.7M`, untied) | `1,758.68` | `212.05` | `8.3x` | `4.05e-06` | `1.0000000` |
| `resnet18_224` (`11.7M`, `1x3x224x224`) | `310.25` | `75.83` | `4.1x` | `4.47e-08` | `1.0000000` |
| `llama_4l_train_step` (`4L`, `d=256`, `seq=128`) | `191.26` | `67.63` | `2.8x` | loss `2.0323 -> 0.1103` | match (`2.0475 -> 0.1143`) |

**Key scientific takeaway**: swapping only `Backend` for Apple Accelerate (`marrow_cblas_sys`) cuts latency by `3.9x` to `14.5x`. That brings `Llama 124.7M` within `3.8x` of PyTorch CPU 1T (`108.3 ms` vs `28.7 ms`). Offloading tiny non-GEMM ops synchronously to Metal hurts `Llama 124.7M` (`932.0 ms`) and training (`309.9 ms`). Per-op buffer creation and `waitUntilCompleted` round-trips dominate runtime. Device-resident graph execution and vectorized `sdpa`/`LayerNorm`/`im2col` are the clear next targets.

## CLI Tooling & Migration Workflows

- **Export a PyTorch model to `.pt2`**: `uv run --no-project --with torch python tools/marrow_export.py` (selective `marrow_decomp_table` preserving fused ops).
- **Run `.pt2` zero-CPython with Perfetto trace**: `build/marrow_run <model.pt2> <inputs_dir> <outputs_dir> <trace.json>`.
- **Convert legacy `.pt`/`.pth` safely**: `uv run --no-project --with torch python tools/marrow_convert.py` (`weights_only=True` to `.safetensors`/`.mckpt`).
- **AOT compile `.pt2` to native Blood**: `uv run --no-project --with torch python tools/marrow_aot.py`.
- **Compile pure-Blood kernels to SM `8.6` cubin**: `uv run --no-project python tools/marrow_nvptx.py` then `uv run --no-project python tools/run_cuda_checks.py`.
- **Run live Apple Silicon Metal checks**: `/usr/bin/python3 tools/run_metal_checks.py`.

## Negative Results and Known Caveats

- **Windows CPU A/A noise**: [phase1-bench-aa.json](results/phase1-bench-aa.json) ran under ~49% desktop load and failed the `5.0%` CV gate (`9.6%` to `30.5%` CV). All `7` kernels kept `heap_allocs_delta: 0`. We kept the `5.0%` gate intact and use idle Apple Silicon for qualified CPU A/A numbers.
- **Windows LP64 OpenBLAS missing**: `pkg/blas/cblas` fails to link on Windows with `undefined symbol: cblas_sgemm`. The default workspace uses pure-Blood `marrow_cblas` (`blas.Ref`), while `marrow_cblas_sys` stays opt-in (verified `1/1` PASS with Apple Accelerate on macOS ARM64).
- **`MPSMatrixMultiplication` BF16 assertion**: on macOS `27.3.1`, `MPSMatrixMultiplication` aborts when given `MPSDataTypeBFloat16`. `marrow_metal` routes BF16 GEMM through `MPSGraph` (`matrixMultiplicationWithPrimaryTensor:secondaryTensor:name:`) while keeping F32/F16 on `MPSMatrixMultiplication`.
- **`bf16` NaN bit pattern**: `marrow_core.Bf16` canonicalizes quiet NaN to `0x7FC0`, whereas PyTorch `2.16.0+cpu` on x86 emits `0xFFFF` (`270/270` non-NaN test values are bit-exact).
- **Blood `v0.0.22` struct `fn(...)` rows**: Blood rejects `needs`/`fails` inside struct `fn(...)` fields, so `CustomBackwardFn` returns `Result` values directly.
- **Ecosystem registry submission**: `blood.supply/registry` and `awesome-blood` PRs are intentionally not auto-submitted until reviewed by the maintainer.

## Documentation and Design Records

- [ROADMAP.md](ROADMAP.md): Phase 0 through Phase 5 status and long-term upgrade seams
- [VERIFICATION.md](VERIFICATION.md): Phase 0 empirical spike receipts
- [specs/README.md](specs/README.md): Locked specifications (`01` through `04`, including the full `197`-op matrix)
- [literature/README.md](literature/README.md): Primary-source Blood and PyTorch audits
- [decisions.tsv](decisions.tsv): Append-only architectural and experimental decision log
- [LICENSE](LICENSE): MIT
