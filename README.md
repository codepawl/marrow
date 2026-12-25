# marrow

A focused PyTorch-compatible tensor, autograd, neural network, optimizer, tokenizer, `.pt2` runtime, and GPU kernel stack written in **Blood** (`v0.0.22`).

**Status**: `v0.1.0` + Phase 6 device-resident GPU/AOT optimization complete (MIT licensed, verified on Windows x64 + RTX 3060 and macOS ARM64 + Apple M5 Metal 4)

## Highlights

- **Pure, sandboxed core**: `marrow_core`, `marrow_autograd`, `marrow_nn`, `marrow_optim`, `marrow_io`, `marrow_tokenizer`, `marrow_prof`, `marrow_test`, and `marrow_cblas` all declare `caps: []` with `0 unsafe`.
- **Full 197-op Core ATen + fused matrix**: covers unary, binary, reductions, views, convs, pooling, padding, upsampling, and FFT. Includes `grid_sampler`, `cdist`/`pdist`, and analytic norm/conv/pool backwards.
- **Zero steady-state heap allocations**: explicit `mut ctx: Context` backed by `std.SlotMap` and dual bucket pools (`begin_scope`/`end_scope`). `1,000` steady-state Tier-0 steps pass `@budget(max_heap_allocs: 0)`.
- **Verified parity**: `26/26` PyTorch oracle, `12/12` training/AdamW/Muon, and `9/9` HuggingFace `tokenizers==0.22.2` exact parity. Runs `6/6` real `.pt2` models zero-CPython (`2.98e-08` to `2.38e-07` max abs diff).
- **Real GPU backends (isolated opt-in FFI)**:
  - `marrow_cuda`: `cublasLt` F32/F16/BF16 GEMM, `CachingAllocator`, Streams/Events, **device-resident static-arena `CUDAGraph` executor** (`F32`/`TF32`/`FP16` with `CUBLASLT_EPILOGUE_BIAS` and 20+ warp-shuffle fused CUDA kernels), and **6 pure-Blood kernels lowered to NVPTX** (`vec_add`, `silu`, `rmsnorm`, `rope`, `softmax`, online-softmax causal + GQA + block-sparse `FlashAttention`).
  - `marrow_metal`: `MPSMatrixMultiplication` (F32/F16), `MPSGraph` (BF16), and single-command-buffer Metal (`F32`/`FP16`). Includes MSL compute kernels and an audited Metal 4 NAX `matmul2d` benchmark harness.
- **Tiny native deployment**: `marrow_run` is `0.90 MB` on macOS and `0.98 MB` on Windows. Cold start is `3.9x` to `7.5x` faster with up to `2.49x` less peak RSS than PyTorch `2.16.0`.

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
| Workspace unit & integration tests | `blood test` (Windows x64 + macOS ARM64) | `50/50` PASS, `0` lint warnings, `0` unsafe |
| PyTorch numerical oracle (`torch 2.16.0+cpu`) | [phase1-oracle-parity.json](results/phase1-oracle-parity.json) | `26/26` PASS (`bf16` RNE bit-exact on non-NaN) |
| Training, `AdamW`, and `Muon` Newton-Schulz parity | [phase2-training-parity.json](results/phase2-training-parity.json) | `12/12` PASS (`2.98e-08` to `1.31e-06` max abs diff) |
| HuggingFace `tokenizers==0.22.2` parity | [phase2-tokenizer-parity.json](results/phase2-tokenizer-parity.json) | `9/9` PASS exact `encode()` and `decode()` |
| Real `.pt2` zero-CPython execution + `marrow_convert` + `marrow_aot` | [phase3-pt2-parity.json](results/phase3-pt2-parity.json) | `6/6` models PASS (`2.98e-08` to `2.38e-07`), AOT `5.96e-08` |
| Live CUDA (`cublasLt` + NVPTX + `CUDAGraph`) | [phase4-cuda-bench.json](results/phase4-cuda-bench.json) | `3/3` PASS on RTX 3060 (SM `8.6`, CUDA `13.5`) |
| Live Metal (`MPS` + `MPSGraph` + MSL FlashAttention) | [phase4-metal-bench.json](results/phase4-metal-bench.json) | `2/2` PASS on Apple M5 (macOS `27.3.1`, Metal 4) |
| Device-resident `CUDAGraph` (RTX 3060 `F32`/`TF32`/`FP16`) | [real-model-benchmarks-pc.json](results/real-model-benchmarks-pc.json) | `9/9` PASS (`graph=1`, `cos >= 0.9999997`) |
| Single-CB Metal + Metal 4 NAX probe (Apple M5 `F32`/`FP16`) | [real-model-benchmarks-macos.json](results/real-model-benchmarks-macos.json), [phase6-metal4-nax-bench.json](results/phase6-metal4-nax-bench.json) | `6/6` PASS (`cos >= 0.9999998`), NAX `max_diff_vs_cpu <= 0.00002` |
| `marrow-aot` v2 Conv+BN folding & static arena | [phase6-aot-resnet18.json](results/phase6-aot-resnet18.json) | ResNet-18 `20/20` BN folded to `0`, `80.61%` arena saved |
| Cold-start & peak RSS vs PyTorch `2.16.0` | [phase6-cold-start-pc.json](results/phase6-cold-start-pc.json), [phase6-cold-start-macos.json](results/phase6-cold-start-macos.json) | `3.9x` to `7.48x` faster start, up to `2.49x` less RAM |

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

### Real-World End-to-End Model Benchmarks (Phase 6)

All models run zero-CPython from `.pt2` (or native `marrow_nn` for training) and match PyTorch `2.16.0` (`cosine_sim = 1.0000000` for F32, `>= 0.9999997` for TF32/FP16). Device-resident graph runs use `warmup=5`, `iters=20`. Sources: [real-model-benchmarks-macos.json](results/real-model-benchmarks-macos.json) (idle Apple M5) and [real-model-benchmarks-pc.json](results/real-model-benchmarks-pc.json) (Windows desktop with RTX 3060).

**Apple M5 (macOS 27.3.1, ARM64, idle host)**. Median latency in `ms` (lower is better):

| Model | PyTorch 1T | PyTorch MPS F32 | PyTorch MPS FP16 | `marrow CpuSimd` | `marrow_cblas_sys` (6A) | `marrow_metal` 1-CB F32 (6B-2) | `marrow_metal` 1-CB FP16 (6B-2) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bge_small_en_v1_5` (`33.2M` HF pretrained) | `10.19` | `6.73` | `2.32` | `366.67` | `43.05` | **`6.41`** (`19,972 tok/s`) | **`3.66`** (`34,970 tok/s`) |
| `llama_85m_prefill` (`124.7M`, `476.6 MB .pt2`) | `28.99` | `10.65` | n/a | `1,566.43` | `67.05` | **`12.07`** (`10,602 tok/s`) | **`7.28`** (`17,577 tok/s`) |
| `resnet18_224` (`11.7M`, `1x3x224x224`) | `9.59` | `2.36` | `2.51` | `218.60` | `24.33` | `5.38` (`186 img/s`) | `5.38` (`186 img/s`, conv F32) |
| `llama_4l_train_step` (`4L`, `d=256`, `seq=128`) | `6.72` | `4.16` | n/a | `162.07` | `16.10` (`7,948 tok/s`) | n/a (eager `42.42`) | n/a |

On Apple M5, `marrow_metal` 1-CB F32 beats PyTorch MPS F32 on `bge_small_en_v1_5` (`6.41 ms` vs `6.73 ms`, `1.05x`). `marrow_metal` 1-CB FP16 beats PyTorch MPS F32 by `1.46x` on `llama_85m_prefill` (`7.28 ms` vs `10.65 ms`, `215x` faster than `CpuSimd`).

**Windows x64 + RTX 3060 12 GB (CUDA 13.5, `cublasLt` + `CUDAGraph`)**. Median latency in `ms` (`graph=1` on all `9/9` runs):

| Model (Arena) | `marrow CpuSimd` | `marrow_cuda` eager (6A) | `CUDAGraph` F32 (6B-1) | `CUDAGraph` TF32 (6B-1) | `CUDAGraph` FP16 (6B-1) | Max Speedup vs SIMD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bge_small_en_v1_5` (`1.69 MB`) | `865.32` (pre-6A) / `354.10` | `98.67` | **`7.03`** (`min=6.66`, `18,203 tok/s`) | **`5.70`** (`min=5.36`) | **`4.98`** (`min=2.95`, `25,683 tok/s`) | `173.6x` |
| `llama_85m_prefill` (`16.00 MB`) | `1,758.68` (pre-6A) / `1,651.19` | `174.24` | **`17.74`** (`min=12.64`, `7,215 tok/s`) | **`12.66`** (`min=11.94`) | **`10.15`** (`min=5.90`, `12,607 tok/s`) | `173.2x` |
| `resnet18_224` (`6.13 MB`) | `310.25` (pre-6A) / `288.39` | `50.49` | **`2.78`** (`min=2.74`, `360 img/s`) | **`2.49`** (`min=1.45`, `402 img/s`) | **`2.62`** (`min=2.45`, `382 img/s`) | `124.8x` |
| `llama_4l_train_step` (`4L`, `d=256`) | `193.08` | `43.08` | n/a | n/a | n/a | `4.5x` |

Note: `marrow_metal` and `marrow_cuda` `resnet18_224` FP16 runs keep `conv2d` weights in F32 (falling back to F32/TF32 GEMM when `d_b16 == 0`).

### Apple M5 Metal 4 NAX vs `MPSMatrixMultiplication` (F16 GEMM)

Audited against both `MPS` (`max_diff_vs_mps = 0.00000`) and CPU double-precision dot products (`max_diff_vs_cpu <= 0.00002`). Batched inside a single command buffer. Source: [phase6-metal4-nax-bench.json](results/phase6-metal4-nax-bench.json).

| Shape | `MPSMatrixMultiplication` F16 ms (TFLOP/s) | Metal 4 NAX `matmul2d` `64x32` ms (TFLOP/s) | Ratio vs MPS | Max Diff vs CPU |
| --- | ---: | ---: | ---: | ---: |
| `1024^3` | `0.5316` (`4.04`) | **`0.2644`** (**`8.12`**) | **`2.01x` faster** | `0.00002` |
| `2048^3` | `1.7970` (`9.56`) | `2.0413` (`8.42`) | `0.88x` | `0.00002` |
| `4096^3` | `9.7178` (`14.14`) | `23.5483` (`5.84`) | `0.41x` | `0.00001` |

### Cold-Start Latency & Peak RSS vs PyTorch `2.16.0`

Fresh-process median across `5` runs (`marrow_run` runs on `CpuSimd` directly from `.pt2`). Sources: [phase6-cold-start-pc.json](results/phase6-cold-start-pc.json) and [phase6-cold-start-macos.json](results/phase6-cold-start-macos.json).

| Platform (`marrow_run` size) | Model | `marrow` Cold ms (RSS MB) | PyTorch Cold ms (RSS MB) | Start Speedup | RAM Savings |
| --- | --- | ---: | ---: | ---: | ---: |
| Windows x64 (`0.98 MB`) | `resnet18_224` | **`371.86`** (`148.68`) | `2,733.35` (`370.51`) | **`7.35x`** | **`2.49x`** |
| Windows x64 (`0.98 MB`) | `bge_small_en_v1_5` | **`542.81`** (`392.27`) | `4,061.31` (`502.07`) | **`7.48x`** | **`1.28x`** |
| macOS ARM64 (`0.90 MB`) | `resnet18_224` | **`242.41`** (`184.36`) | `944.48` (`382.88`) | **`3.90x`** | **`2.08x`** |
| macOS ARM64 (`0.90 MB`) | `bge_small_en_v1_5` | **`431.35`** (`468.28`) | `1,917.68` (`476.89`) | **`4.45x`** | `1.02x` |

## CLI Tooling & Migration Workflows

- **Export a PyTorch model to `.pt2`**: `uv run --no-project --with torch python tools/marrow_export.py` (selective `marrow_decomp_table` preserving fused ops).
- **Run `.pt2` zero-CPython with Perfetto trace**: `build/marrow_run <model.pt2> <inputs_dir> <outputs_dir> <trace.json>`.
- **Convert legacy `.pt`/`.pth` safely**: `uv run --no-project --with torch python tools/marrow_convert.py` (`weights_only=True` to `.safetensors`/`.mckpt`).
- **AOT compile `.pt2` to native Blood (v2, Conv+BN folding & arena report)**: `uv run --no-project python tools/marrow_aot.py <model.pt2> <out.blood> --fold-weights <out.safetensors> --report-json <report.json>`.
- **Benchmark device-resident `CUDAGraph` (RTX 3060)**: `uv run --no-project --with numpy python tools/run_cuda_graph_bench.py`.
- **Benchmark single-CB Metal + Metal 4 NAX (Apple M5)**: `uv run --no-project --with numpy python tools/run_metal_graph_bench.py`.
- **Benchmark cold-start & peak RSS vs PyTorch**: `uv run --no-project --with numpy --with torch --with torchvision --with transformers python tools/bench_cold_start.py`.
- **Compile pure-Blood kernels to SM `8.6` cubin**: `uv run --no-project python tools/marrow_nvptx.py` then `uv run --no-project python tools/run_cuda_checks.py`.
- **Run live Apple Silicon Metal checks**: `/usr/bin/python3 tools/run_metal_checks.py`.

## Negative Results and Known Caveats

- **Windows CPU A/A noise**: [phase1-bench-aa.json](results/phase1-bench-aa.json) ran under ~49% desktop load and failed the `5.0%` CV gate (`9.6%` to `30.5%` CV). All `7` kernels kept `heap_allocs_delta: 0`. We kept the `5.0%` gate intact and use idle Apple Silicon for qualified CPU A/A numbers.
- **Windows LP64 OpenBLAS missing**: `pkg/blas/cblas` fails to link on Windows with `undefined symbol: cblas_sgemm`. The default workspace uses pure-Blood `marrow_cblas` (`blas.Ref`), while `marrow_cblas_sys` stays opt-in (verified `1/1` PASS with Apple Accelerate on macOS ARM64).
- **`MPSMatrixMultiplication` BF16 assertion**: on macOS `27.3.1`, `MPSMatrixMultiplication` aborts when given `MPSDataTypeBFloat16`. `marrow_metal` routes BF16 GEMM through `MPSGraph` (`matrixMultiplicationWithPrimaryTensor:secondaryTensor:name:`) while keeping F32/F16 on `MPSMatrixMultiplication`.
- **`bf16` NaN bit pattern**: `marrow_core.Bf16` canonicalizes quiet NaN to `0x7FC0`, whereas PyTorch `2.16.0+cpu` on x86 emits `0xFFFF` (`270/270` non-NaN test values are bit-exact).
- **Blood `v0.0.22` struct `fn(...)` rows**: Blood rejects `needs`/`fails` inside struct `fn(...)` fields, so `CustomBackwardFn` returns `Result` values directly.
- **Ecosystem registry submission**: `blood.supply/registry` and `awesome-blood` PRs are intentionally not auto-submitted until reviewed by the maintainer.
- **Metal 4 NAX tiling at large shapes**: our un-tiled `64x32` `tensor_inline` kernel beats `MPS` by `2.01x` at `1024^3` (`8.12` vs `4.04 TFLOP/s`). It trails at `2048^3` (`8.42` vs `9.56 TFLOP/s`) and drops to `5.84` vs `14.14 TFLOP/s` at `4096^3`. Our CPU dot-product audit also caught and fixed an early `MTLTensor` binding bug that reported bogus `592 TFLOP/s`.
- **Windows `uv` launcher RSS**: querying `PeakWorkingSetSize` on `uv`'s shim returned `4.59 MB` instead of the child Python RSS. `tools/bench_cold_start.py` reads `K32GetProcessMemoryInfo(GetCurrentProcess())` inside the child on Windows and `/usr/bin/time -l` on macOS.

## Documentation and Design Records

- [ROADMAP.md](ROADMAP.md): Phase 0 through Phase 6 status and long-term upgrade seams
- [VERIFICATION.md](VERIFICATION.md): Phase 0 empirical spike receipts
- [specs/README.md](specs/README.md): Locked specifications (`01` through `04`, including the full `197`-op matrix)
- [literature/README.md](literature/README.md): Primary-source Blood and PyTorch audits
- [decisions.tsv](decisions.tsv): Append-only architectural and experimental decision log
- [LICENSE](LICENSE): MIT
