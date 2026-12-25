# marrow

A PyTorch-compatible tensor, autograd, neural network, optimizer, tokenizer, `.pt2` runtime, and GPU training stack written in **Blood** (`v0.0.22`).

[Install](#install) | [Quickstart](#quickstart) | [PyTorch Migration](docs/pytorch-migration.md) | [Benchmarks](docs/benchmarks.md) | [Docs](#documentation)

## Install

Requirements: **Blood `v0.0.22+`** and **Clang / LLVM** (`BLOOD_CC` on Windows).

### Clone and build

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

Both scripts run `blood check` and `blood test` and build the CPU CLIs (`build/marrow_run` and `build/marrow_bench`). They print GPU check commands when CUDA or Metal is present.

### Add packages to a Blood project

Pin packages to `v0.2.0` from GitHub. `--tag=v0.2.0` pins the tagged release, while `main` includes subsequent bugfixes, docs updates, and GPU improvements:

```bash
blood pkg add github:codepawl/marrow --name=marrow_core --path=pkg/marrow_core --tag=v0.2.0
blood pkg add github:codepawl/marrow --name=marrow_autograd --path=pkg/marrow_autograd --tag=v0.2.0
blood pkg add github:codepawl/marrow --name=marrow_nn --path=pkg/marrow_nn --tag=v0.2.0
blood pkg add github:codepawl/marrow --name=marrow_optim --path=pkg/marrow_optim --tag=v0.2.0
blood pkg add github:codepawl/marrow --name=marrow_io --path=pkg/marrow_io --tag=v0.2.0
blood pkg add github:codepawl/marrow --name=marrow_tokenizer --path=pkg/marrow_tokenizer --tag=v0.2.0
```

## Quickstart

1. Run the test suite in the repository root. It prints `114` passing tests.

```bash
blood test
```

Blood prints `ok listed=0 picked=114 executed=... passed=114 failed=0 skipped=0 refused=0 cached=...`. `picked` and `passed` equal the workspace test count, while `cached` shows unchanged suites reused from cache.

2. Export a PyTorch model and sample input to `.pt2` and `.npy`.

```bash
uv run --no-project --with torch --with numpy python tools/marrow_export.py --builtin convnext --out model.pt2 --save-input input.npy
```

3. Run the exported model without Python using `marrow_run`. It writes `output.npy` and prints `--bench` JSON (`load_ms`, `warmup`, `iters`, `median_ms`, `mean_ms`, `min_ms`, `nodes`).

```bash
./build/marrow_run model.pt2 --in input.npy --out output.npy --warmup 3 --iters 10 --bench
```

See [examples/](examples/README.md) for five runnable programs covering MLP, ResNet, LSTM, Transformer LM with KV cache, and `.pt2` inference.

## Benchmarks

All numbers come from committed JSON receipts under [results/](results/) using the shared rules in [docs/benchmark-methodology.md](docs/benchmark-methodology.md) (`warmup=10`, `iters=30`, `cold-runs=5`). Full tables and remaining gaps live in [docs/benchmarks.md](docs/benchmarks.md).

### Inference (warm latency, `host_med_ms`)

| Hardware | Model | Precision | `marrow` | PyTorch | ORT | MLX / Candle |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| RTX 3060 12 GB | `bge_small_en_v1_5` (`33.2M`) | F32 | `2.48 ms` | `2.16 ms` graph | `1.91 ms` graph | n/a |
| RTX 3060 12 GB | `bge_small_en_v1_5` (`33.2M`) | TF32 | `1.76 ms` | `1.52 ms` graph | n/a | n/a |
| RTX 3060 12 GB | `bge_small_en_v1_5` (`33.2M`) | FP16 | `1.26 ms` | `0.75 ms` graph | `1.17 ms` graph | n/a |
| RTX 3060 12 GB | `llama_85m_prefill` (`124.7M`) | F32 | `7.00 ms` | `5.92 ms` graph | `4.71 ms` graph | n/a |
| RTX 3060 12 GB | `llama_85m_prefill` (`124.7M`) | TF32 | `5.12 ms` | `4.45 ms` graph | n/a | n/a |
| RTX 3060 12 GB | `llama_85m_prefill` (`124.7M`) | FP16 | `3.53 ms` | `2.41 ms` graph | `2.90 ms` graph | n/a |
| RTX 3060 12 GB | `resnet18_224` (`11.7M`) | F32 | `1.62 ms` | `1.59 ms` graph | `7.50 ms` (`1.20` min) | n/a |
| RTX 3060 12 GB | `resnet18_224` (`11.7M`) | TF32 | `1.22 ms` | `1.24 ms` graph | n/a | n/a |
| RTX 3060 12 GB | `resnet18_224` (`11.7M`) | FP16 | `1.34 ms` | `1.03 ms` graph | `0.94 ms` graph | n/a |
| Apple M5 | `bge_small_en_v1_5` (`33.2M`) | F32 | `7.30 ms` | `3.06 ms` MPS | `6.74 ms` CoreML | `6.45 ms` MLX / `10.54 ms` Candle |
| Apple M5 | `bge_small_en_v1_5` (`33.2M`) | FP16 | `5.99 ms` | `2.31 ms` MPS | `1.26 ms` CoreML | `7.95 ms` MLX / `11.04 ms` Candle |
| Apple M5 | `llama_85m_prefill` (`124.7M`) | F32 | `20.65 ms` | `14.58 ms` MPS | `22.75 ms` CoreML | `8.57 ms` MLX / `51.64 ms` Candle |
| Apple M5 | `llama_85m_prefill` (`124.7M`) | FP16 | `9.88 ms` | `5.06 ms` MPS | `12.99 ms` CoreML | `11.07 ms` MLX / `39.52 ms` Candle |
| Apple M5 | `resnet18_224` (`11.7M`) | F32 | `4.75 ms` | `2.39 ms` MPS | `3.87 ms` CoreML | `6.93 ms` MLX / `18.58 ms` Candle |
| Apple M5 | `resnet18_224` (`11.7M`) | FP16 | `3.63 ms` | `2.75 ms` MPS | `0.59 ms` CoreML | `6.70 ms` MLX / `25.21 ms` Candle |

### Device-resident GPU training (`ms/step`, forward + backward + AdamW)

| Hardware | Model | Precision | `marrow` GPU | PyTorch Eager | MLX Compiled | Effective Precision |
| --- | --- | --- | ---: | ---: | ---: | --- |
| RTX 3060 12 GB | `llama_4l` (`B=4, S=64, D=256`) | F32 | `5.97 ms` | `10.18 ms` | n/a | `f32` |
| RTX 3060 12 GB | `llama_4l` (`B=4, S=64, D=256`) | TF32 | `4.84 ms` | `9.34 ms` | n/a | `tf32` |
| RTX 3060 12 GB | `llama_4l` (`B=4, S=64, D=256`) | AMP FP16 | `6.05 ms` | `11.47 ms` | n/a | `fp16` |
| RTX 3060 12 GB | `MiniResNet` (`N=16, C=32, 32x32`) | F32 | `3.02 ms` | `1.94 ms` | n/a | `f32` |
| RTX 3060 12 GB | `MiniResNet` (`N=16, C=32, 32x32`) | TF32 | `2.81 ms` | `1.84 ms` | n/a | `tf32` |
| RTX 3060 12 GB | `MiniResNet` (`N=16, C=32, 32x32`) | FP16 | `2.79 ms` | `2.39 ms` | n/a | `f32_routed` |
| Apple M5 | `llama_4l` (`B=4, S=64, D=256`) | F32 | `9.34 ms` | `6.75 ms` | `4.40 ms` | `f32` |
| Apple M5 | `llama_4l` (`B=4, S=64, D=256`) | FP16 | `11.20 ms` | n/a | `2.74 ms` | `fp16` |
| Apple M5 | `llama_4l` (`B=4, S=64, D=256`) | AMP FP16 | `13.07 ms` | `9.29 ms` | n/a | `fp16` |
| Apple M5 | `MiniResNet` (`N=16, C=32, 32x32`) | F32 | `8.13 ms` | `2.83 ms` | `5.91 ms` | `f32` |
| Apple M5 | `MiniResNet` (`N=16, C=32, 32x32`) | FP16 | `9.16 ms` | `2.96 ms` | `5.16 ms` | `f32_routed` |

On cold start for `bge_small_en_v1_5` (CPU-only `marrow_run`, `1.34 MB` on Windows and `1.20 MB` on macOS), `marrow_run` finishes in `497 ms` on Windows (`ort_cpu` `322 ms`, `pytorch_cpu` `1,450 ms`) and `615 ms` on macOS (`candle_metal` `85 ms`, `ort_cpu` `164 ms`, `pytorch_cpu` `828 ms`).

PyTorch CUDA Graph, ONNX Runtime, and compiled MLX remain faster on several workloads. On Apple M5, `marrow_metal_graph` device-min latency hits `2.66 ms` on `bge_small_en_v1_5` FP16 and `2.65 ms` on `resnet18_224` FP16. See [docs/benchmarks.md](docs/benchmarks.md) for every gap and reproduction command.

## Coverage

- **Core and math**: `197` Core ATen ops, `Bf16`/`Complex64`, `Philox4x32-10`, `linalg`, `fft`, `special`, and `distributions`. Core packages keep `caps: []` and `0 unsafe`.
- **Modules**: `Sequential`, `Conv1d`/`2d`/`3d`, `BatchNorm2d`, `RNN`/`LSTM`/`GRU`, `TransformerBlock`, `KVCache`, `MoELayer`, `LoRALinear`, `EMA`, and `einops`.
- **Training and IO**: `SGD`, `AdamW`, `Adafactor`, `Muon`, `GradScaler`, `safetensors`, `GGUF`, `.mckpt`, and HuggingFace `tokenizer.json`.
- **Export and GPU**: `197/197` `.pt2` ops, `marrow-aot` v2, persistent `CudaGraphSession` and `MetalGraphSession`, and native CUDA/Metal training.

## Package Matrix

Platform FFI packages live outside `workspace.blood` so default cross-OS builds stay clean and core packages stay sandboxed.

| Package | Workspace | `caps` | `unsafe` | Role |
| --- | --- | --- | --- | --- |
| `marrow_core` | Default | `[]` | `0` | Tensor pool, `Context`, `DeviceTransfer`, `197` ops, `linalg`, `fft`, `special` |
| `marrow_autograd` | Default | `[]` | `0` | Reverse-mode tape, `CustomBackwardFn`, hooks, version traps |
| `marrow_distributions` | Default | `[]` | `0` | Probability distributions and log-probability ops |
| `marrow_nn` | Default | `[]` | `0` | Containers, vision, recurrent, transformer, `KVCache`, losses, `EMA`, `einops` |
| `marrow_optim` | Default | `[]` | `0` | `SGD`, `AdamW`, `Adafactor`, `Muon`, schedulers, `GradScaler` |
| `marrow_io` | Default | `[]` | `0` | `safetensors`, `GGUF`, `.mckpt`, `.npy`, `.pt2` runtime |
| `marrow_tokenizer` | Default | `[]` | `0` | HuggingFace `tokenizer.json` (BPE, Unigram, WordPiece, chat templates) |
| `marrow_data` | Default | `[.Fs, .Scheduler]` | `0` | Datasets, samplers, parallel `DataLoader`, atomic `.mckpt` IO |
| `marrow_prof` | Default | `[]` | `0` | Perfetto / Chrome Trace JSON exporter |
| `marrow_test` | Default | `[]` | `0` | `assert_close` and `gradcheck` |
| `marrow_cblas` | Default | `[]` | `0` | Pure-Blood `blas.Ref` backend |
| `marrow_py` | Default | `[]` (FFI) | `0` | Zero-copy C ABI oracle library for PyTorch parity tests |
| `marrow_cblas_sys` | Opt-in | `[]` (FFI) | `0` | Native Accelerate (macOS) or OpenBLAS (Linux) |
| `marrow_cuda` | Opt-in | `[]` (FFI) | `0` | `cublasLt`, `CUDAGraph`, NVPTX kernels, native CUDA training |
| `marrow_metal` | Opt-in | `[]` (FFI) | `0` | `MPS`, `MPSGraph`, MSL kernels, native Metal training |

<!-- CODEPAWL-SPONSORS:START -->
## Sponsors

CodePawl open-source tools and datasets stay free under permissive licenses. Sponsors fund GPU compute, hardware testing, and engineering time across GitHub, Hugging Face, and web.

<p align="center">
  <a href="https://codepawl.com/sponsorship-deck.pdf">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/codepawl/.github/main/sponsors/ecosystem-sponsors-dark.svg">
      <img alt="CodePawl Ecosystem Sponsors" src="https://raw.githubusercontent.com/codepawl/.github/main/sponsors/ecosystem-sponsors.svg" width="840">
    </picture>
  </a>
</p>

Company sponsorships start at $100/month across all active CodePawl repos and 30 Hugging Face datasets. [View the sponsorship deck (PDF)](https://codepawl.com/sponsorship-deck.pdf) or [sponsor on GitHub](https://github.com/sponsors/codepawl).
<!-- CODEPAWL-SPONSORS:END -->

## Documentation

- [Getting Started](docs/getting-started.md): install steps, `marrow_run` flags, and all five examples.
- [PyTorch Migration](docs/pytorch-migration.md): module mapping table, export workflow, and intentional non-goals.
- [Architectures](docs/architectures.md): CNN, RNN, Transformer, ViT, U-Net, ConvNeXt, and MoE recipes.
- [GPU and Backends](docs/gpu-and-backends.md): `DeviceTransfer`, graph sessions, native GPU training, and AMP FP16.
- [Benchmarks](docs/benchmarks.md): full verified tables, reproduction commands, and known caveats.
- [Benchmark Methodology](docs/benchmark-methodology.md): fairness rules, accuracy gates, and dual timers.
- [Changelog](CHANGELOG.md): release notes for `v0.2.0` and `v0.1.0`.
- [Roadmap](ROADMAP.md): milestone history and long-term upgrade triggers.
- [License](LICENSE): MIT.
