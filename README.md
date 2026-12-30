[![BloodPkg](https://bloodpkg.org/badge/codepawl/marrow.svg)](https://bloodpkg.org/pkg/codepawl/marrow/)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/marrow-logo-dark.png">
    <img alt="marrow" src="assets/marrow-logo-light.png" height="60">
  </picture>
</p>

<h3 align="center">An AI-agent-native ML and inference runtime in Blood (<code>v0.0.25</code>): <code>caps: []</code>, <code>0 unsafe</code>, zero-CPython native binaries.</h3>

<div align="center">

[Install](#install) | [Quickstart](#quickstart) | [Agent Skill](skill/SKILL.md) | [PyTorch Migration](docs/pytorch-migration.md) | [Benchmarks](docs/benchmarks.md)

</div>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/marrow-hero-dark.png">
    <img alt="marrow code sample and verified benchmark highlights" src="assets/marrow-hero-light.png" width="880">
  </picture>
</p>

## For AI Coding Agents

Paste this prompt into your coding agent:

```text
Set up marrow in this repo, run `blood test`, and read skill/SKILL.md and skill/marrow.sig before editing or invoking CLI tools.
```

All 7 pure core packages (`marrow_core`, `marrow_autograd`, `marrow_nn`, `marrow_optim`, `marrow_io`, `marrow_tokenizer`, `marrow_grammar`) declare `caps: []` with `0 unsafe` in `.blood` code. Networking stays isolated in `marrow_serve`, Hub downloads stay isolated in `marrow_hub`, and `tools/marrow_mcp` exposes native JSON-RPC 2.0 MCP tools without Python, `.Net`, or `.Process`.

## Install

Download [v0.3.5](https://github.com/codepawl/marrow/releases/tag/v0.3.5) for Windows x64, Linux x64 or macOS arm64. Choose `marrow_run` for training and inference or [`marrow_hub`](docs/model-hub.md) to download and inspect weights. Each executable has a matching `.sha256` file. [Verify and install a download](docs/getting-started.md#run-a-prebuilt-executable).

The standard Linux x86-64 download now runs on Ubuntu 24.04. You no longer need a separate compatibility build.

For CUDA and the full CLI, build from source with [Blood 0.0.25](https://github.com/anomalyco/blood/releases/tag/v0.0.25) and Clang. On Windows, set `BLOOD_CC` to the path to `clang.exe`.

### Clone and build

Use `marrow_run` v0.3.5 or later for [Hybrid 25M inference on CPU](docs/project-cli.md#train-hybrid-25m). Version 0.3.4 can silently run Hybrid weights as a dense decoder. Build from source for `marrow new` and the dashboard.

macOS / Linux:

```bash
git clone --depth 1 https://github.com/codepawl/marrow.git
cd marrow
./scripts/install.sh
```

Windows (PowerShell 5.1+):

```powershell
git clone --depth 1 https://github.com/codepawl/marrow.git
cd marrow
powershell -ExecutionPolicy Bypass -File scripts/install.ps1 -Global
```

The current source installer builds the five native tools and the [`marrow` project command](docs/project-cli.md) in `build/`. On Linux and Windows it also builds the Hybrid trainer. Keep this checkout in place. The launcher uses Python 3.10+ (via uv on Windows). On Windows, `-Global` copies the tools to `~/.local/bin`. Pass `-InstallDir` with `-Global` to choose another destination.

On a machine with `nvidia-smi`, install the CUDA toolkit, LLVM with `llc` and `opt`, a host C++ compiler and `uv`. The installer builds five CUDA kernel files for the first GPU. Set `MARROW_GPU_ARCH` to override the target (for example `sm_86`). To skip the CUDA build, use `-CpuOnly` on Windows or set `MARROW_CPU_ONLY=1` on Linux. To build just the kernels later, run `uv run --no-project python tools/build_cuda_train.py --all` and keep the five `.cubin` files beside the executables.

Run the commands below from a shell with the tools on `PATH`. On Linux and macOS, run `export PATH="$PWD/build:$PATH"` from the checkout. The examples use local model names.

```powershell
marrow_run doctor
marrow_run models
marrow_run generate qwen3.5-9b --prompt "Explain gravity in one sentence." --no-think
marrow_run chat qwen3.5-35b-a3b --no-think
```

### Train your first text model

With the source build on `PATH`, run these commands from a writable directory.

```sh
marrow new birds
cd birds
marrow train
marrow generate "A red bird"
marrow resume --steps 5
marrow inspect
```

Run [`marrow dashboard`](docs/dashboard.md) in a second terminal in the project directory to watch loss and throughput, compare runs and download weights. Add `--track tensorboard,wandb,mlflow` to `marrow train` for local exports.

The sample model memorizes three sentences. Check that the prompt completes with ` built a little nest.` Read the [project guide](docs/project-cli.md) to use your own data or [define a model in Blood](docs/model-api.md).

### Create a standalone project

Use Blood `0.0.25` with marrow `v0.3.5`. If you import the six core packages individually, pin each one to `--tag=v0.3.5`.

```bash
uv run --no-project python scripts/new_project.py ../my-model
cd ../my-model
blood run --release marrow_transformer_lm.main
```

The script copies the six core packages and their manifests into an empty project, creates `package.lock`, fetches the Blood dependencies and runs `blood check`. Edit `app/main.blood` in that project. Keep the copied packages and lockfile together. The app can build independently of the source checkout.

To train a CNN on handwritten digits, pass `--example digits` with a different destination and follow [the digits guide](examples/digits/README.md). It includes the data preparation script and a PyTorch check of the reloaded model.

## Train and deploy

These examples ship with the source archive. The [verification checklist](docs/verification.md) lists tested devices, reproduction steps and open checks.

- [Train a 25M hybrid model](examples/hybrid25/README.md) and [resume with its optimizer and token position](examples/hybrid25/README.md#continue-training).
- [Compile a graph or debug a gradient](docs/custom-training.md) and [train across processes](examples/ddp/README.md).
- [Import a Keras model](docs/keras.md), [inspect a model from the Hub](docs/model-hub.md) or [load paired images and audio](docs/paired-media.md).
- Export a trained network to [WebGPU](examples/webgpu/README.md) or [freestanding C and Android JNI](examples/edge/README.md).

## Quickstart

1. Run the test suite in the repository root. It prints `391` passing tests.

```bash
blood test
```

Check that `failed` and `refused` are zero.

2. Train a small MLP and reload its weights from memory. This example runs in the source workspace.

```bash
blood run --release marrow_quickstart.main
```

3. [Train a causal language model](examples/transformer_lm/main.blood) and generate tokens with a KV cache.

```bash
blood run --release marrow_transformer_lm.main
```

The builder infers the input width of each layer. This example uses four query heads and two key/value heads.

```blood
let model = marrow_nn.Sequential.build(mut ctx, mut reg, "tiny_lm", 16u64, [
    .Embedding { vocab: 16u64 },
    .CausalBlock { hidden: 32u64, heads: 4u64, kv_heads: 2u64 },
    .RMSNorm,
    .Projection { width: 16u64 },
])?
let params = reg.trainable_parameters(ctx, model.mod_id)?
let opt = marrow_optim.AdamW.with_lr(ctx, params, 0.05f32)?
```

With a batch of token IDs and next-token targets, the training loop can use one optimizer call per loss.

```blood
let mark = ctx.begin_scope()
let logits = model.forward(mut ctx, mut tape, reg, tokens)?
let loss = marrow_nn.token_cross_entropy(mut ctx, mut tape, logits, targets)?
let last = opt.backward_step(mut ctx, mut tape, loss)?
ctx.end_scope(mark)
```

`backward_step` clears old gradients, runs backward, clears the tape and applies one update. Use the individual calls for gradient accumulation. The [CPU example](examples/transformer_lm/README.md) also generates tokens.

The [GPU example](examples/decoder_gpu/README.md) uses the same `Sequential` architecture on Metal and CUDA. Use `.CausalStack` to set the number of independent blocks. For a continuous stream of token IDs, one call trains the model and copies the updated weights back.

```blood
let opt = marrow_nn.DecoderAdamW.with_lr(0.001f32)
let fit = model.fit_tokens(mut ctx, reg, ids, batch, seq_len, epochs, opt)?
```

Each call starts a new AdamW optimizer. Check `fit.unused_pairs` for an incomplete final batch. Use [the trainer API](examples/decoder_gpu/README.md#control-individual-updates) for separate documents, custom labels or a learning rate schedule.

4. Export a PyTorch model and sample input to `.pt2` and `.npy`. The CLI reads NumPy v1 arrays in C or Fortran order with either byte order.

```bash
uv run --no-project --with torch --with numpy python tools/marrow_export.py --builtin convnext --out model.pt2 --save-input input.npy
```

5. Inspect the input signature (metadata-only, zero weight load) and run the exported model without Python using `marrow_run`. Pass `--format json` or `--info` for structured JSON output, or run `tools/marrow_cli.py doctor --json` to detect CPU and GPU backends.

```bash
./build/marrow_run --info
./build/marrow_run model.pt2 --inspect
./build/marrow_run model.pt2 --in input.npy --out output.npy --warmup 3 --iters 10 --bench
```

See [examples/](examples/README.md) for runnable programs covering MLP, ResNet, LSTM, Transformer LM with KV cache, GPU training and `.pt2` inference.

## Benchmarks

The tables use 10 warmups and 30 measured iterations per process. Times are host medians in milliseconds. The [RTX 3060 run](results/audit-pc.json) and [initial Apple M5 run](results/audit-macos.json) include every available execution tier. [Measurement rules](docs/benchmark-methodology.md) cover output checks, loss trajectories, precision and retries. [Detailed results](docs/benchmarks.md) include paired tests against earlier execution paths.

### FP16 Transformer inference

On the RTX 3060, the [BGE run](results/cuda-encoder-lazy-pc.json) used four launch orders and the [Llama run](results/cuda-prefill-pc.json) used six. The table compares CUDA Graph replay. On the M5, [BGE](results/metal-encoder-six-macos.json) and [Llama prefill](results/metal-fused-prefill-macos.json) each used six orders with six implementations. Each cell reports the median of the process medians in milliseconds.

| Device | Model | Precision | marrow | PyTorch | ONNX Runtime | MLX eager | Candle |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| RTX 3060 | BGE | FP16 | 0.78475 | 0.80065 | 1.19415 | n/a | n/a |
| RTX 3060 | Llama prefill | FP16 | 1.9791 | 2.59545 | 3.30545 | n/a | n/a |
| M5 | BGE | FP16 | 1.16675 | 2.11135 | 1.17905 | 2.5977 | 8.497 |
| M5 | Llama prefill | FP16 | 3.701 | 5.02885 | n/a | 5.86045 | 35.14145 |

On the M5, marrow led FP16 prefill. On BGE the gap between marrow and ONNX Runtime CoreML fell within timing variation. PyTorch uses eager MPS. CoreML accepts host arrays and can mix compute units.

The [encoder run](docs/benchmarks.md#tiled-encoder-on-the-m5) includes compiled MLX. The [prefill run](docs/benchmarks.md#causal-prefill-on-the-m5) includes the previous marrow binary. See the [earlier comparison](docs/benchmarks.md#six-runtimes-on-the-m5) for ONNX Runtime prefill.

On the RTX 3060, marrow had a lower BGE median than PyTorch in seven of eight orders across [two sessions](docs/benchmarks.md#same-binaries-in-a-second-cuda-session). The gap was small relative to timing variation. The previous marrow binary loaded BGE faster. See the [startup measurements and input checks](docs/benchmarks.md#packed-encoder-projections-on-cuda).

On [RTX 3060 Llama prefill](docs/benchmarks.md#packed-decoder-projections-on-cuda), marrow measured 1.9791 ms against 2.2963 ms for `torch.compile`. Marrow led all six orders, with high timing variation and slower startup than the previous build.

In [two BGE F32 runs](docs/benchmarks.md#long-cuda-runs) on the RTX 3060, marrow finished ahead of PyTorch CUDA Graph in all eight launch orders. Individual timings varied. Sharing Q, K and V storage saved [45 MiB of peak device allocations](results/cuda-weight-memory-pc.json) on Llama F32. The [updated Llama TF32 decoder](docs/benchmarks.md#steady-replay-and-timing-variation) kept the memory saving. In a paired run it took 3.3675 ms against 3.4764 ms for the older build. The wider algorithm search added startup time.

### GPU-resident KV-cache and quantized decode

`Sequential` causal decoders run greedy and sampled generation on CUDA (`CUDAGraph` single-launch replay, 4-warp FlashDecoding, fused QKV/SwiGLU) or Metal (4-row register-blocked GEMV, `simdgroup_float8x8` tiled prefill, FlashDecoding) with preallocated static KV buffers. Weight-only INT8 per-channel and INT4 group-wise (`group_size=64`) modes quantize projections while keeping embeddings and norms in F32. Each row reports median decode throughput in tokens per second for 128 generated tokens after a 64-token prompt ([RTX 3060 KV](results/gpu-kv-decode-pc.json), [M5 KV](results/gpu-kv-decode-macos.json), [RTX 3060 quant](results/quant-decode-pc.json), [M5 quant](results/quant-decode-macos.json)).

| Device | Model | Precision | marrow (tok/s) | PyTorch eager (tok/s) | Weight memory (MB) |
| --- | --- | --- | ---: | ---: | ---: |
| RTX 3060 | Llama 4L d512 | FP16 | 3595.72 | 340.05 | 34.75 |
| RTX 3060 | Llama 8L d768 | FP16 | 1468.07 | 214.21 | 138.46 |
| RTX 3060 | Llama 12L d1024 | FP16 | 727.70 | n/a | 320.97 |
| RTX 3060 | Llama 12L d1024 | INT8 | 1020.35 | n/a | 177.79 |
| RTX 3060 | Llama 12L d1024 | INT4 g64 | 1083.70 | n/a | 123.44 |
| M5 | Llama 4L d512 | FP16 | 1727.69 | 1427.18 | 34.75 |
| M5 | Llama 8L d768 | FP16 | 684.18 | 648.85 | 138.46 |
| M5 | Llama 12L d1024 | FP16 | 338.56 | n/a | 320.97 |
| M5 | Llama 12L d1024 | INT8 | 519.10 | n/a | 177.79 |
| M5 | Llama 12L d1024 | INT4 g64 | 613.50 | n/a | 123.44 |

In separate rival runs ([RTX 3060 rivals](results/decode-rivals-pc.json), [M5 rivals](results/decode-rivals-macos.json)), marrow FP16 decode ran `1.59x` to `2.00x` faster than PyTorch `CUDAGraph` FP16 on the RTX 3060 (`3502.26` vs `1753.73` tok/s on 4L, `1415.88` vs `760.25` tok/s on 8L, `698.51` vs `439.86` tok/s on 12L). On the Apple M5, marrow beat PyTorch MPS across every tested decoder size and reached `90%` to `94%` of MLX FP16 throughput. See [detailed decode and rival tables](docs/benchmarks.md#gpu-resident-kv-cache-and-quantized-decode).

### Training with device-resident weights

Each step includes forward, backward and bias-corrected AdamW. All rows use F32 master weights. AMP adds loss scaling and overflow checks. The M5 F32 and FP16 rows use [six launch orders](results/metal4-final-training-macos.json) on Metal 4. The [M5 AMP run](results/metal4-amp-macos.json) compares the two implementations with loss scaling and overflow checks.

| Device | Model | Precision | marrow | PyTorch eager | MLX compiled |
| --- | --- | --- | ---: | ---: | ---: |
| RTX 3060 | Llama 4L | F32 | 5.9812 | 23.0784 | n/a |
| RTX 3060 | Llama 4L | TF32 | 5.4018 | 21.8597 | n/a |
| RTX 3060 | Llama 4L | FP16 | 5.7821 | 26.2548 | n/a |
| RTX 3060 | Llama 4L | AMP FP16 | 6.0747 | 25.5805 | n/a |
| RTX 3060 | MiniResNet | F32 | 3.0388 | 3.2382 | n/a |
| RTX 3060 | MiniResNet | TF32 | 2.5581 | 3.8704 | n/a |
| RTX 3060 | MiniResNet | FP16 | 2.2056 | 6.3003 | n/a |
| M5 | Llama 4L | F32 | 3.58885 | 5.5129 | 3.9577 |
| M5 | Llama 4L | FP16 | 2.4104 | 5.37535 | 2.85415 |
| M5 | Llama 4L | AMP FP16 | 2.9126 | 11.32035 | n/a |
| M5 | MiniResNet | F32 | 2.26665 | 2.5855 | 5.8214 |
| M5 | MiniResNet | FP16 | 1.9193 | 2.5982 | 5.1437 |

On this M5, marrow had the lowest median in all six orders for both models in F32 and FP16. One or more MLX processes exceeded 10% variation on Llama FP16. [Decoder checks](results/metal-decoder-parity-macos.json) compare gradients and updated weights with PyTorch F32. [MiniResNet checks](results/phase10-gpu-train-macos.json) also cover BatchNorm state.

Windows used the [optional cuDNN path](docs/gpu-and-backends.md) for TF32 and FP16 convolutions. Every Windows training pair exceeded the variation threshold on at least one side.

The default CPU runner occupies `1.4 MiB` on Windows and `1.25 MiB` on macOS. The optional Accelerate runner occupies `1.27 MiB` and uses system libraries. These sizes exclude model weights and external dependencies.

## Coverage

- **Core and math**: `197` Core ATen ops, `Bf16`/`Complex64`, `Philox4x32-10`, `linalg`, `fft`, `special`, and `distributions`. Core packages keep `caps: []` and `0 unsafe`.
- **Modules**: `Sequential`, `Conv1d`/`2d`/`3d`, `BatchNorm2d`, `RNN`/`LSTM`/`GRU`, `TransformerBlock`, `KVCache`. Also includes `QuantLinearInt8`, `QuantLinearInt4`, `MoELayer`, `LoRALinear`, `EMA`, and `einops`.
- **Training and IO**: `SGD`, `AdamW`, `Adafactor`, `Muon`, `GradScaler`, `safetensors` (including packed `I8`/`U8` quant weights), `GGUF` (including lossless `Q4_0`/`Q4_K` repack and per-block scales for `Q5_0`, `Q5_K`, `Q6_K` and `Q8_0`), `.mckpt`, and HuggingFace `tokenizer.json`.
- **Export and GPU**: `197/197` `.pt2` ops, `marrow-aot` v2, and persistent `CudaGraphSession` and `MetalGraphSession` runners. Supports FP16 and BF16 with FlashAttention-2 TC, unified GPU `Backend` dispatch, KV-cache decode, and native training. Also loads real HuggingFace `Qwen3-0.6B` and `GGUF Q4_K_XL` checkpoints.
- **Serving, grammar, and modern architectures**: continuous-batching `marrow_serve` with paged KV (`F32`/`FP16`/`INT8`) and `RadixPrefixCache` across CUDA and Metal, HTTP/1.1 keep-alive, `GET /metrics`, `OPTIONS` CORS, bearer tokens, normalized vectors at `/v1/embeddings`, structured `tool_calls`, and `CompiledVocabMask` (`19x` to `40x` warm speedup on a `151,936`-token vocab). Paged kernels honor `GeGLU`, unit-offset `RMSNorm`, attention/final softcap, and sliding window attention, with standalone device ops for MoE top-k routing, FP8 E4M3 GEMV, and DeltaNet SSM steps.
- **Scaling, multimodal, and ecosystem (Wave E5)**: CPU-GPU layer offload (`OffloadPlan`, `--gpu-layers <N|auto>`, `forward_raw_hidden`), multi-GPU device enumeration/switching and DDP/TP primitives (`Collective`, `ColumnParallelLinear`, `RowParallelLinear`, `ddp_sync_grads`), `VisionLanguageModel` multimodal seam, ONNX vision/transformer device execution (`run_onnx_device`), real DLPack C ABI PyTorch zero-copy exchange (`dlpack_bridge.c`), and `marrow_aot.py` v3 (`--target cpu|cuda|metal` with static arena offset tables). Verified flagship demos cover a `0.85 MiB` zero-Python agent-authored residual CNN (`examples/demo_wow1_agent_custom_net`, `tests/demo_wow1_runner.py`) and one-command `Qwen3-0.6B` QLoRA fine-tune + `merge-lora` + 8-client `marrow_serve` (`tests/demo_wow2_qlora_serve_bench.py`, `loss: 6.5868 -> 0.48233`, `196` merged layers, `179.02 tok/s` serve on RTX 3060).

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
| `marrow_metal` | Opt-in | `[]` (FFI) | `0` | `MPS`, `MPSGraph`, MSL kernels, Metal 4 NAX prefill and GEMM, native Metal training |
| `marrow_swage` | Opt-in | `[]` (FFI) | `0` | Dynamic loader for optional CUDA LLM inference through `swage_native` |
| `marrow_cpu_mt` | Opt-in | `[]` (FFI) | `0` | Multithreaded CPU kernels for GEMM, depthwise Conv2D, SDPA, and INT8 quant |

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
- [Agent Quickstart](docs/agent-quickstart.md): `tools/marrow_cli.py`, JSON CLI schemas, direct quantized GPU load, and invariants.
- [PyTorch Migration](docs/pytorch-migration.md): module mapping table, export workflow, and intentional non-goals.
- [Architectures](docs/architectures.md): CNN, RNN, Transformer, ViT, U-Net, ConvNeXt, and MoE recipes.
- [GPU and Backends](docs/gpu-and-backends.md): `DeviceTransfer`, graph sessions, native GPU training, and AMP FP16.
- [Benchmarks](docs/benchmarks.md): full verified tables, reproduction commands, and known caveats.
- [Benchmark Methodology](docs/benchmark-methodology.md): fairness rules, accuracy gates, and dual timers.
- [Changelog](CHANGELOG.md): release notes for `v0.3.5` and earlier versions.
- [Roadmap](ROADMAP.md): milestone history and long-term upgrade triggers.
- [License](LICENSE): MIT.
