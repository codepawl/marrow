<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/marrow-logo-dark.png">
    <img alt="marrow" src="assets/marrow-logo-light.png" height="60">
  </picture>
</p>

<h3 align="center">Train and run models on CPU, CUDA and Apple Metal with a native runtime written in Blood.</h3>

<div align="center">

[Install](#install) | [Quickstart](#quickstart) | [Agent Skill](skill/SKILL.md) | [PyTorch Migration](docs/pytorch-migration.md) | [Benchmarks](#benchmarks)

</div>

<a href="#qwen3-06b-on-one-nvidia-t4">
  <picture>
    <source media="(max-width: 640px)" srcset="assets/t4-latency-mobile.svg">
    <img src="assets/t4-latency.svg" alt="Qwen3-0.6B on one T4, FP16, batch 1. For 4,096 input tokens and 16 output tokens, marrow took 427.8 ms. vLLM took 3,278.3 ms, or 7.66 times as long.">
  </picture>
</a>

## Install

Download the **[v0.3.8 bundle](https://github.com/codepawl/marrow/releases/tag/v0.3.8)** for your machine. Extract it and add the included `build` directory to your PATH. No compiler required.

| Platform | Full download | Setup and checksum |
| --- | --- | --- |
| Windows x64 | [ZIP](https://github.com/codepawl/marrow/releases/download/v0.3.8/marrow-0.3.8-windows-x86_64.zip) | [PowerShell](docs/getting-started.md#windows-x64-powershell) |
| Linux x64 | [tar.gz](https://github.com/codepawl/marrow/releases/download/v0.3.8/marrow-0.3.8-linux-x86_64.tar.gz) | [Bash](docs/getting-started.md#macos-arm64-and-linux-x64-bash) |
| macOS Apple Silicon | [tar.gz](https://github.com/codepawl/marrow/releases/download/v0.3.8/marrow-0.3.8-macos-arm64.tar.gz) | [Bash](docs/getting-started.md#macos-arm64-and-linux-x64-bash) |

The runner, Hub, HTTP server, MCP server and CPU benchmark run without Python. Windows and Linux bundles include CUDA kernels. For NVIDIA acceleration, install a compatible driver and cuBLASLt. The macOS build includes Metal support.

The optional `marrow` project command and dashboard use Python 3.10+. Keep the extracted folder together. [Individual tools](https://github.com/codepawl/marrow/releases/tag/v0.3.8) are also available without the CUDA modules or project files.

## Quickstart

1. Check which devices the runner sees.

   ```sh
   marrow_run doctor --json
   ```

2. Train one CPU step in a fresh directory. The demo uses synthetic data and needs no model download.

   ```sh
   marrow_run train --demo --device cpu --steps 1 --save-ckpt first-run --json
   ```

3. Inspect the checkpoint and resume. The step counter advances from 1 to 2.

   ```sh
   marrow_run inspect first-run --json
   marrow_run train --demo --device cpu --steps 1 --resume first-run --json
   ```

To generate text, use the [text project below](#train-a-text-model) or [load your own model](docs/getting-started.md#find-and-run-a-model).

## For AI coding agents

Open [the marrow skill](skill/SKILL.md) in the extracted folder or repository. It maps tasks to commands, [Blood signatures](skill/marrow.sig) and runnable examples. The [agent guide](docs/agent-quickstart.md) covers JSON output, MCP and error handling.

```text
Read AGENTS.md and skill/SKILL.md inside the marrow folder. Use the tools
in its build directory. Check marrow_run --info and marrow_run doctor --json.
Pick the recipe for my task and verify a small example before scaling up.
```

<details>
<summary>Seven MCP tools (marrow_info, marrow_doctor, marrow_models, marrow_fit, marrow_inspect, marrow_generate, marrow_quantize) and a Qwen3 quantization example</summary>

`marrow_mcp` exposes seven tools: `marrow_info`, `marrow_doctor`, `marrow_models`, `marrow_fit` (with `q4_0` KV estimates), `marrow_inspect`, `marrow_generate`, and `marrow_quantize`. The chart below captures the v0.3.6 five-tool baseline quantization run.

![A single marrow_quantize call converted 197 Qwen3-0.6B tensors to INT4. The file shrank from 1.50 GB to 995 MB.](assets/mcp-tools.svg)

[Connect your agent](docs/agent-quickstart.md#connect-an-mcp-client) or [check the file sizes and tool list](results/mcp-qwen3-i4.json).

</details>

## Benchmarks

### Qwen3-0.6B on one NVIDIA T4

In the [development benchmark](results/t4-prefill-900mhz.json), marrow had the lowest median time to generate 16 tokens at all four prompt lengths. With 4,096 input tokens, marrow took **427.8 ms** and vLLM took **3,278.3 ms**, or **7.66x** as long. Compared with the fastest alternative, `torch.compile` with GQA at **630.2 ms**, marrow took **32.1%** less time.

![Median latency by input length. Both axes double at each tick. At 512 tokens the medians range from 112 to 215 ms. At 4,096 tokens they range from 428 to 3,278 ms.](assets/t4-prompt-lengths.svg)

Each runtime handled one request at a time with weights on the GPU. vLLM includes scheduling. llama.cpp excludes HTTP.

<details>
<summary>Exact medians in milliseconds at default GPU clocks</summary>

Each median covers eight passes after three warmups. Timing starts after tokenization and includes prefill and 15 decode steps.

| Input tokens | Precision | marrow | torch.compile GQA | torch.compile SDPA | llama.cpp | vLLM |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 512 | FP16 | 111.818 | 154.162 | 166.935 | 209.228 | 214.896 |
| 1024 | FP16 | 141.877 | 209.558 | 226.325 | 269.983 | 399.376 |
| 2048 | FP16 | 224.052 | 333.883 | 358.725 | 416.454 | 1017.946 |
| 4096 | FP16 | 427.771 | 630.212 | 682.442 | 795.206 | 3278.326 |

</details>

At 512 input tokens, both PyTorch variants returned the first token sooner. [Compare prefill and decode](docs/benchmarks.md#default-clocks) or [see the 900 MHz control](docs/benchmarks.md#fixed-clock-at-900-mhz). The [v0.3.5 CUDA run](results/t4-035.json) used an earlier release and separate CUDA kernels.

### Apple M5

In [16 operation benchmarks](results/frontier-ops-macos.json), marrow recorded a lower median than PyTorch MPS in **16/16** cases and MLX in **13/16**. MLX led three attention forward passes. [See the exact shapes and timing limits](docs/benchmarks.md#apple-m5-operation-timings).

In a separate [training run](results/metal4-final-training-macos.json), marrow led PyTorch MPS eager and compiled MLX in all six launch orders for each row. Times are milliseconds per step including backward and AdamW. MLX timing varied by over 10% in one or more FP16 Llama processes.

| Device | Model | Precision | marrow | PyTorch eager | MLX compiled |
| --- | --- | --- | ---: | ---: | ---: |
| M5 | Llama 4L | F32 | 3.58885 | 5.5129 | 3.9577 |
| M5 | Llama 4L | FP16 | 2.4104 | 5.37535 | 2.85415 |
| M5 | MiniResNet | F32 | 2.26665 | 2.5855 | 5.8214 |
| M5 | MiniResNet | FP16 | 1.9193 | 2.5982 | 5.1437 |

<details>
<summary>More measurements on RTX 3060 and Apple M5</summary>

### FP16 Transformer inference

Synchronized host medians in milliseconds. CUDA uses graph replay. Apple uses eager MPS and MLX. CoreML may use multiple compute units. Small BGE differences fall within timing variation.

| Device | Model | Precision | marrow | PyTorch | ONNX Runtime | MLX eager | Candle |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| RTX 3060 | BGE | FP16 | 0.78475 | 0.80065 | 1.19415 | n/a | n/a |
| RTX 3060 | Llama prefill | FP16 | 1.9791 | 2.59545 | 3.30545 | n/a | n/a |
| M5 | BGE | FP16 | 1.16675 | 2.11135 | 1.17905 | 2.5977 | 8.497 |
| M5 | Llama prefill | FP16 | 3.701 | 5.02885 | n/a | 5.86045 | 35.14145 |

### GPU-resident KV-cache and quantized decode

Synthetic decoders generate 128 tokens after a 64-token prompt. The four-layer measurements and PyTorch values come from the [CUDA](results/gpu-kv-decode-pc.json) and [Metal](results/gpu-kv-decode-macos.json) eager comparisons. Larger marrow results come from separate [CUDA](results/quant-decode-pc.json) and [Metal](results/quant-decode-macos.json) quantization runs.

| Device | Model | Precision | marrow (tok/s) | PyTorch eager (tok/s) | Weight memory (MB) |
| --- | --- | --- | ---: | ---: | ---: |
| RTX 3060 | Llama 4L d512 | FP16 | 3595.72 | 340.05 | 34.75 |
| RTX 3060 | Llama 8L d768 | FP16 | 1473.12 | 214.21 | 138.46 |
| RTX 3060 | Llama 12L d1024 | FP16 | 727.61 | n/a | 320.97 |
| RTX 3060 | Llama 12L d1024 | INT8 | 972.46 | n/a | 177.79 |
| RTX 3060 | Llama 12L d1024 | INT4 g64 | 1066.10 | n/a | 123.44 |
| M5 | Llama 4L d512 | FP16 | 1727.69 | 1427.18 | 34.75 |
| M5 | Llama 8L d768 | FP16 | 709.41 | 648.85 | 138.46 |
| M5 | Llama 12L d1024 | FP16 | 337.03 | n/a | 320.97 |
| M5 | Llama 12L d1024 | INT8 | 520.79 | n/a | 177.79 |
| M5 | Llama 12L d1024 | INT4 g64 | 706.32 | n/a | 114.46 |

### Training with device-resident weights

The [RTX 3060 runs](results/audit-pc.json) showed over 10% variation in at least one implementation per pair. The [M5 AMP test](results/metal4-amp-macos.json) includes overflow checks.

| Device | Model | Precision | marrow | PyTorch eager | MLX compiled |
| --- | --- | --- | ---: | ---: | ---: |
| RTX 3060 | Llama 4L | F32 | 5.9812 | 23.0784 | n/a |
| RTX 3060 | Llama 4L | TF32 | 5.4018 | 21.8597 | n/a |
| RTX 3060 | Llama 4L | FP16 | 5.7821 | 26.2548 | n/a |
| RTX 3060 | Llama 4L | AMP FP16 | 6.0747 | 25.5805 | n/a |
| RTX 3060 | MiniResNet | F32 | 3.0388 | 3.2382 | n/a |
| RTX 3060 | MiniResNet | TF32 | 2.5581 | 3.8704 | n/a |
| RTX 3060 | MiniResNet | FP16 | 2.2056 | 6.3003 | n/a |
| M5 | Llama 4L | AMP FP16 | 2.9126 | 11.32035 | n/a |

</details>

[Full comparisons](docs/benchmarks.md) include repeat runs, accuracy checks and cases where other runtimes led. Read the [measurement protocol](docs/benchmark-methodology.md) before comparing devices or precision modes.

### RTX 3060 CUDA Graph, ONNX, and serving

On RTX 3060 (`sm_86`), `OnnxDeviceSession` with CUDA Graph replay (`v0.3.8`) cut `resnet18_224_f32.onnx` from `182.859 ms` to **1.876 ms** (`min 1.744 ms`, **97.5x** faster, `max_abs=3.725e-09`) and `bge_small_en_v1_5_f32.onnx` from `221.429 ms` to **4.338 ms** (`min 3.909 ms`, **51.0x** vs eager, **1,699x** vs Wave 1 `7,371.7 ms`, `max_abs=2.086e-07`), both at `cos=1.00000000` vs CPU. `.pt2` CUDA Graph replay (`cuda_graph=true`, `cos=1.0000000`) ran at **4.402 ms** median (`3.889 ms` min) on `bge_small`, **7.428 ms** median (`6.998 ms` min) on `llama_85m`, and **1.691 ms** median (`1.668 ms` min) on `resnet18`.

In `marrow_serve`, symmetric paged `q4_0` KV (`--kv-dtype q4_0`) cut `Qwen3-4B-Instruct-2507-Q4_K_M` VRAM at `4608x16` from `8,998 MiB` (`int8`) to **6,887 MiB** (**-2,111 MiB**, **-23.5%**), lifted 4K paged prefill to **1,663.2 tok/s** (`+8.0%` over `int8` `1,540.1 tok/s`, **6.22x** vs Wave 2 `15.330 s`, `cos(fp16, q4_0)=1.000000`), and batched `M=2..32` `dp4a` tiling reached **221.0 tok/s** at `C=32` (`512x32 q4_0`), while warm prefix-cached `C=16` hit **202.53 tok/s** (`nsys` step median `75.99 ms`). On unreleased `main` (Blood `0.0.30`), `marrow_cuda_kv_batch_create` auto-budgets KV pages to free VRAM (`4608x32 int8` clamped `9,216 -> 6,002` pages inside 12 GB, 3.6K prefill **1,749.6 tok/s**, zero WDDM paging).

`marrow_serve` now supports live streaming GBNF grammar masking, multi-LoRA PEFT hot-swap (`--lora name=dir`, up to 8 adapters), and native `Qwen3.5`/`Qwen3.5-MoE` hybrid DeltaNet GGUF serving (`qwen35`/`qwen35moe` on `/v1/chat/completions`, `/v1/completions`, and `/v1/messages`, sync and SSE). `marrow_run hybrid` on `Qwen3.5-9B-Q4_K_M` sustained **49.49 to 49.66 tok/s** (`tg128`) and **1,150.75 tok/s** (`pp512`), and release bundles now include and verify `marrow_dlpack`.

![marrow serving on RTX 3060 with Qwen3-4B Q4_K_M, paged q4_0 and INT8 KV cache. Paged q4_0 cut KV VRAM by 2,111 MiB (-23.5%, 6,887 vs 8,998 MiB int8 at 4608x16), raised 4K paged prefill to 1,663.2 tok/s (+8.0% over int8, 6.22x vs Wave 2), hit 221.0 tok/s at C=32 with M=2..32 dp4a tiling, and auto-budgeted 4608x32 int8 from 9,216 down to 6,002 pages with zero WDDM paging.](assets/rtx3060-serve-4k.svg)

![marrow CUDA Graph and ONNX on RTX 3060. ONNX persistent GPU session with CUDA Graph replay cut resnet18.onnx from 182.9 ms to 1.876 ms (97.5x) and bge_small.onnx from 221.4 ms to 4.338 ms (51.0x vs eager, 1,699x vs Wave 1), both cos=1.00000000. .pt2 CUDA Graph replay ran at 4.402 ms median for bge_small, 7.428 ms for llama_85m, and 1.691 ms for resnet18, while Hybrid Qwen3.5-9B Q4_K_M hit 49.66 tok/s tg128 and 1,150.8 tok/s pp512 with native HTTP+SSE serving.](assets/rtx3060-graph-speedups.svg)

### Native .marrow pack (MRW1) and pure Blood CPU SIMD

`marrow_run pack` converts GGUF models into the native `MRW1` `.marrow` format. It pre-bakes hot weights to `FP16`, embeds the tokenizer, and aligns tensors to 4096-byte OS `mmap` pages so hybrid MoE runs map host weights directly without copying.

```sh
marrow_run pack model.gguf -o model.marrow
marrow_run hybrid model.marrow --prompt "The capital of France is" --max-tokens 16
```

Measured on RTX 3060 12 GB ([`results/marrow_pack_qwen35_pc.json`](results/marrow_pack_qwen35_pc.json)):

| Model | Warm load (.gguf to .marrow) | Cold load | Parity | Disk size |
| --- | ---: | ---: | --- | ---: |
| `Qwen3.5-9B-Q4_K_M` | `5.53 s` to `2.45 s` (`2.25x`) | n/a | `16/16` exact tokens | `5.68 GB` to `6.21 GB` (`+534 MB`, 72 `FP16` baked) |
| `Qwen3.5-35B-A3B-Q4_K_M` (256 experts, `4.43 GB` VRAM used / `7.57 GB` free) | `114.6 s` to `0.99 s` (`116x`) | `189.0 s` to `18.6 s` (`10.1x`) | `12/12` exact tokens | `22.02 GB` to `22.26 GB` |

In pure Blood `f32x8` CPU SIMD (`caps: []`, `0 unsafe`, Windows 1T, `512x512` F32, [`results/cpu_simd_unary_pc.json`](results/cpu_simd_unary_pc.json)), `marrow` hits **2.66x** vs PyTorch 1T on RMSNorm (`44.95` vs `119.70 us`), **2.33x** on GELU tanh (`239.40` vs `558.50 us`), and **1.62x** on Tanh (`169.20` vs `273.50 us`).

## Build from source

Install [Blood 0.0.30](https://github.com/anomalyco/blood/releases/tag/v0.0.30), Clang and Python 3.10 or later. Windows also needs [uv](https://docs.astral.sh/uv/). See [GPU prerequisites](docs/getting-started.md#build-from-source) before building on NVIDIA.

```sh
git clone --depth 1 https://github.com/codepawl/marrow.git
cd marrow
```

**macOS and Linux**

```sh
./scripts/install.sh
export PATH="$PWD/build:$PATH"
```

**Windows PowerShell**

```powershell
powershell -ExecutionPolicy Bypass -File scripts/install.ps1
$env:Path = "$PWD\build;$env:Path"
```

On NVIDIA machines, you can skip CUDA compilation with `-CpuOnly` on Windows or `MARROW_CPU_ONLY=1 ./scripts/install.sh` on Linux. The PATH change lasts for this shell. Keep the checkout for the Python project launcher.

The installer builds five native tools and the `marrow` launcher. It runs `blood test`, which prints `479` passing tests. Check for `failed=0` and `refused=0`.

### Train a text model

Run these commands in a writable directory outside the checkout. [The tiny project](docs/project-cli.md) learns three sentences. Expect the completion ` built a little nest.` for the prompt `A red bird`. After resume, inspection reports step 125.

```sh
marrow new birds
cd birds
marrow train --json
marrow generate "A red bird" --max-tokens 24
marrow resume --steps 5 --json
marrow inspect --json
```

## Documentation

- [Build a model in Blood](docs/model-api.md), [create a standalone project](docs/getting-started.md#create-a-standalone-project) or [run the examples](examples/README.md).
- [Train a transformer](examples/transformer_lm/README.md), [train on GPU](examples/decoder_gpu/README.md), [use distributed training](examples/ddp/README.md) or [resume Hybrid 25M](examples/hybrid25/README.md).
- [Choose an architecture](docs/architectures.md), [write a custom loop](docs/custom-training.md), [debug gradients](docs/debug-training.md) or [track runs](docs/dashboard.md).
- [Migrate from PyTorch](docs/pytorch-migration.md), [import Keras](docs/keras.md), [use the Hub](docs/model-hub.md) or [load paired media](docs/paired-media.md).
- [Choose a backend](docs/gpu-and-backends.md), [inspect CUDA optimizations](docs/cuda-native-optimizations.md), [serve models](skill/recipes/inference-hybrid-and-serving.md) or export to [WebGPU](examples/webgpu/README.md) and [C or Android](examples/edge/README.md).
- [Verification](docs/verification.md) | [Changelog](CHANGELOG.md) | [Roadmap](ROADMAP.md) | [MIT license](LICENSE)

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
