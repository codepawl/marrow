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

Both scripts run `blood check` and `blood test`, build `build/marrow_run` and `build/marrow_bench`, and detect CUDA or Metal.

### Add packages to a Blood project

Pin packages to `v0.2.0` from GitHub:

```bash
blood pkg add github:codepawl/marrow --name=marrow_core --path=pkg/marrow_core --tag=v0.2.0
blood pkg add github:codepawl/marrow --name=marrow_autograd --path=pkg/marrow_autograd --tag=v0.2.0
blood pkg add github:codepawl/marrow --name=marrow_nn --path=pkg/marrow_nn --tag=v0.2.0
blood pkg add github:codepawl/marrow --name=marrow_optim --path=pkg/marrow_optim --tag=v0.2.0
blood pkg add github:codepawl/marrow --name=marrow_io --path=pkg/marrow_io --tag=v0.2.0
blood pkg add github:codepawl/marrow --name=marrow_tokenizer --path=pkg/marrow_tokenizer --tag=v0.2.0
```

## Quickstart

1. Run the test suite in the repository root. It prints `67` passing tests.

```bash
blood test
```

2. Export a PyTorch model and sample input to `.pt2` and `.npy`.

```bash
uv run --no-project --with torch --with numpy python tools/marrow_export.py --builtin convnext --out model.pt2 --save-input input.npy
```

3. Run the exported model without Python using `marrow_run`. It writes `output.npy` and prints latency stats.

```bash
./build/marrow_run model.pt2 --in input.npy --out output.npy --warmup 3 --iters 10 --bench
```

See [examples/](examples/quickstart/README.md) for five runnable programs covering MLP, ResNet, LSTM, Transformer LM with KV cache, and `.pt2` inference.

## Benchmarks

All results come from committed JSON receipts under [results/](results/). Full tables and reproduction commands live in [docs/benchmarks.md](docs/benchmarks.md).

### Inference and cold start (zero-CPython `.pt2`)

| Hardware | Model | `marrow` Latency | PyTorch Reference | Key Comparison |
| --- | --- | ---: | ---: | --- |
| RTX 3060 12 GB (`CUDAGraph` FP16) | `bge_small_en_v1_5` (`33.2M`) | `4.98 ms` | `354.10 ms` (`marrow CpuSimd`) | `71.1x` vs SIMD |
| RTX 3060 12 GB (`CUDAGraph` FP16) | `llama_85m_prefill` (`124.7M`) | `10.15 ms` | `1,651.19 ms` (`marrow CpuSimd`) | `162.7x` vs SIMD |
| RTX 3060 12 GB (`CUDAGraph` TF32) | `resnet18_224` (`11.7M`) | `2.49 ms` | `288.39 ms` (`marrow CpuSimd`) | `115.8x` vs SIMD |
| Apple M5 (Metal 1-CB F32) | `bge_small_en_v1_5` (`33.2M`) | `6.41 ms` | `6.73 ms` (PyTorch MPS F32) | `1.05x` faster |
| Apple M5 (Metal 1-CB FP16) | `llama_85m_prefill` (`124.7M`) | `7.28 ms` | `10.65 ms` (PyTorch MPS F32) | `1.46x` faster |
| Windows x64 (`0.98 MB` binary) | `bge_small_en_v1_5` cold start | `542.81 ms` | `4,061.31 ms` (PyTorch) | `7.48x` faster |
| macOS ARM64 (`0.90 MB` binary) | `resnet18_224` cold start | `242.41 ms` | `944.48 ms` (PyTorch) | `3.90x` faster |

### Native device-resident GPU training (forward, backward, AdamW)

| Hardware | Model | `marrow` GPU (ms/step) | PyTorch CPU (ms/step) | Max Grad Diff |
| --- | --- | ---: | ---: | ---: |
| RTX 3060 12 GB (`CUDA` TF32) | `llama_4l` (`B=4, S=64, D=256`) | `6.15` | `70.15` | `1.04e-07` |
| RTX 3060 12 GB (`CUDA` TF32) | `MiniResNet` (`N=16, C=32, 32x32`) | `4.27` | `23.50` | `8.20e-08` |
| Apple M5 (`Metal` FP16) | `llama_4l` (`B=4, S=64, D=256`) | `7.49` | `13.35` | `1.19e-07` |
| Apple M5 (`Metal` F32) | `MiniResNet` (`N=16, C=32, 32x32`) | `5.94` | `11.09` | `7.45e-08` |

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
- [Changelog](CHANGELOG.md): release notes for `v0.2.0` and `v0.1.0`.
- [Roadmap](ROADMAP.md): milestone history and long-term upgrade triggers.
- [License](LICENSE): MIT.
