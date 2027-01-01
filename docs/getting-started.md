# Getting Started

For training, inference and serving, [install the bundle](#run-a-prebuilt-executable). To edit Blood packages or compile your own project, [build from source](#build-from-source).

## Prerequisites

Only source builds need the following tools.

- [Blood `v0.0.30`](https://github.com/anomalyco/blood/releases/tag/v0.0.30) on `PATH`.
- **Clang / LLVM** (`BLOOD_CC` on Windows).
- Python 3.10+ to run `marrow`. Install uv on Windows.
- Optional: **CUDA toolkit** for `marrow_cuda` on Windows or Linux.
- Optional: **Xcode Command Line Tools** for `marrow_metal` on Apple Silicon macOS.
- Optional: **uv** and Python with `torch` and `numpy` to export `.pt2` models.

## Upgrade from Blood 0.0.25

1. On Windows, rerun the [Blood installer](https://github.com/anomalyco/blood/blob/v0.0.30/docs/windows-bootstrap.md) for `0.0.30` and open a new terminal. On macOS or Linux, install the pinned release or run `blood update`.
2. Check that `blood --version` reports `0.0.30`.
3. Rerun the setup script below to fetch the locked dependencies and rebuild the executables and CUDA kernels.

Updated `package.lock`, `marrow_grammar`, `marrow_io`, and `marrow_run` direct dependencies for `0.0.30`.

## Run a prebuilt executable

The [v0.3.10 bundles](https://github.com/codepawl/marrow/releases/tag/v0.3.10) include the five native tools, a project launcher, the Hybrid 25M trainer, examples, docs and the agent skill. Start in a writable directory. The commands check SHA-256 before extraction and set PATH for this shell.

### Upgrade an existing installation

**On v0.3.9 or earlier**, [download a full bundle](https://github.com/codepawl/marrow/releases/latest)
once using the platform instructions below. Put its `build` directory first on PATH.
Check `marrow --version` and `marrow_run doctor --json`.

**From v0.3.10 onward**, close any running servers or training jobs and run this
from outside the installation directory.

```sh
marrow update
```

The command gets the latest stable bundle for your platform, checks the SHA-256
file and tests the runner and Hub versions before switching folders. Your PATH
stays the same. The original folder stays next to it with a `.previous-VERSION`
suffix. To roll back, move the new folder aside and rename the backup to the
original path. Keep models and projects outside these folders. Any extra files
inside the old installation stay in the backup.

Run `marrow update --check` to see what's available without installing it. Both
commands accept `--json`. A source build can check for updates, but only the
full release bundle can replace itself. Individual native tools such as
`marrow_run` do not check for updates.

The interactive launcher checks GitHub in the background once a day and shows
a reminder on a later invocation. It only downloads a bundle when you run
`marrow update`. Checks use `MARROW_HOME` (default `~/.marrow`) for a small cache.
Set `MARROW_NO_UPDATE_CHECK=1` to skip background checks and reminders, or
`MARROW_OFFLINE=1` to disable manual release checks as well. Redirected output,
JSON, CI, benchmarks, servers and MCP skip background checks.

To use the new Qwen3.5 MoE layout, [pack the original GGUF](agent-quickstart.md#pack-and-inspect-qwen35-models)
to a new file. Version 1 packs still work.

### Windows x64 (PowerShell)

```powershell
$ErrorActionPreference = "Stop"
$base = "https://github.com/codepawl/marrow/releases/download/v0.3.10"
$file = "marrow-0.3.10-windows-x86_64.zip"
if (Test-Path ./marrow-0.3.10) { throw "Choose an empty directory" }
foreach ($suffix in "", ".sha256") {
    curl.exe --max-time 180 -fsSL "$base/$file$suffix" -o "$file$suffix"
    if ($LASTEXITCODE) { throw "Download failed for $file$suffix" }
}
$expected = ((Get-Content -Raw "$file.sha256").Trim() -split '\s+')[0]
if ((Get-FileHash $file -Algorithm SHA256).Hash -ne $expected) {
    throw "Checksum mismatch for $file"
}
Expand-Archive -LiteralPath $file -DestinationPath .
$env:Path = "$PWD\marrow-0.3.10\build;$env:Path"
marrow_run --version
marrow_run doctor --json
```

### macOS arm64 and Linux x64 (Bash)

```bash
(
  set -eu
  case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) target=macos-arm64 ;;
    Linux-x86_64) target=linux-x86_64 ;;
    *) echo "Use the source installer for this platform." >&2; exit 1 ;;
  esac
  test ! -e marrow-0.3.10 || { echo "Choose an empty directory." >&2; exit 1; }
  base=https://github.com/codepawl/marrow/releases/download/v0.3.10
  file=marrow-0.3.10-$target.tar.gz
  curl -fsSLO "$base/$file"
  curl -fsSLO "$base/$file.sha256"
  if command -v sha256sum >/dev/null; then
    sha256sum -c "$file.sha256"
  else
    shasum -a 256 -c "$file.sha256"
  fi
  tar -xzf "$file"
) && export PATH="$PWD/marrow-0.3.10/build:$PATH" && marrow_run --version && marrow_run doctor --json
```

Expect `marrow_run 0.3.10`. Keep the entire folder and add its absolute `build` path to your shell profile for future sessions. The Linux executables target Ubuntu 24.04 x86-64. Use `Get-Command marrow_run` or `command -v marrow_run` to find an older copy on PATH.

The [runner](#marrow_run-cli-reference), [Hub](model-hub.md), HTTP server, [MCP server](agent-quickstart.md#connect-an-mcp-client) and CPU benchmark run without Python. The [project CLI](project-cli.md) and [dashboard](dashboard.md) require Python 3.10+ (or uv on Windows). Run `marrow --version` to check the launcher. Blood and Clang are only needed to compile source or custom Blood projects.

Windows and Linux include multi-architecture CUDA modules beside the executables. Use an NVIDIA driver and cuBLASLt 12 or 13 on the library search path. Leave the `.cubin` files in place. macOS uses Metal on Apple Silicon. Run `marrow_run doctor --json` before selecting a backend. [Backend details](gpu-and-backends.md) cover device-specific limits.

For CPU-only use, you can also download a standalone native tool with its matching checksum from the release page. Rename it to the command name, retain `.exe` on Windows and run `chmod +x` on Unix. The standalone downloads omit project files and CUDA kernels.

### Try a training checkpoint

1. Run `marrow_run train --demo --device cpu --steps 1 --save-ckpt first-run` in a fresh directory.
2. Inspect the saved weights with `marrow_hub inspect first-run/model-1-of-1.safetensors`.
3. Run `marrow_run train --demo --device cpu --steps 1 --resume first-run`. The trainer reaches step 2.

The demo uses synthetic data. For text generation, [train a byte model](project-cli.md#try-a-byte-model) or load a supported model and tokenizer.

## Build from source

1. Clone the current source for the [project command](project-cli.md) and [model API](model-api.md).

```bash
git clone --depth 1 https://github.com/codepawl/marrow.git
cd marrow
```

2. Run the setup script for your platform. It runs `blood check` and `blood test`, builds the CLIs and compiles CUDA kernels on NVIDIA systems.

macOS / Linux:

```bash
./scripts/install.sh
export PATH="$PWD/build:$PATH"
```

Windows (PowerShell 5.1+):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/install.ps1
$env:Path = "$PWD\build;$env:Path"
```

On Windows, each `nvcc` process uses its own working directory for temporary files. Your shell keeps its original `TEMP` and `TMP` values.

The installer builds the five native tools and the [`marrow` project command](project-cli.md) in `build/`. It also builds the Hybrid 25M trainer for CPU on all three platforms and CUDA on Windows and Linux. Keep this checkout in place. The launcher uses Python 3.10+ (via uv on Windows). On Windows, `-Global` copies the tools to `~/.local/bin`. Pass `-InstallDir` with `-Global` to choose another destination.

On a machine with `nvidia-smi`, install the CUDA toolkit, LLVM with `llc` and `opt`, a host C++ compiler and `uv`. The installer builds five CUDA kernel files for the first GPU. Set `MARROW_GPU_ARCH` to override the target (for example `sm_86`). To skip the CUDA build, use `-CpuOnly` on Windows or set `MARROW_CPU_ONLY=1` on Linux. To build just the kernels later, run `uv run --no-project python tools/build_cuda_train.py --all` and keep the five `.cubin` files beside the executables.

3. Run the core workspace test suite anytime from the repository root.

```bash
blood test
```

Blood prints a summary line such as `ok listed=0 picked=N executed=... passed=N failed=0 skipped=0 refused=0 cached=...`, where `picked` and `passed` equal the total test count and `cached` counts unchanged suites reused from cache.

## Create a standalone project

Run the generator from the same checkout you built with Blood `0.0.30`. Use the bundled manifests and lockfile together.

```bash
uv run --no-project python scripts/new_project.py ../my-model
cd ../my-model
blood run --release marrow_transformer_lm.main
```

The script copies the six core packages and their manifests into an empty project, creates `package.lock`, fetches the Blood dependencies and runs `blood check`. Edit `app/main.blood` in that project. Keep the copied packages and lockfile together. The app can build independently of the source checkout.

To train a CNN on handwritten digits, pass `--example digits` with a different destination and follow [the digits guide](../examples/digits/README.md). It includes the data preparation script and a PyTorch check of the reloaded model.

## Minimal Blood program

Core ops that require a compute backend expect `provide { marrow_core.Backend.CpuSimd }` inside `main`. Allocate temporary tensors inside `begin_scope` and `end_scope`:

```blood
namespace my_app

pub fn main() -> u8 needs { std.sys.Stdio } {
    let ctx = marrow_core.Context.default(42u64)
    let mark = ctx.begin_scope()
    provide { marrow_core.Backend.CpuSimd } {
        let a = ctx.from_f32_slice([1.0f32, 2.0f32], [2u64], false) catch { _ => return 1u8 }
        let b = ctx.from_f32_slice([3.0f32, 4.0f32], [2u64], false) catch { _ => return 1u8 }
        let sum = ctx.add(a, b) catch { _ => return 1u8 }
        let vals = ctx.to_f32_vec(sum) catch { _ => return 1u8 }
        std.sys.Stdio.write_out("len=${vals.len()}\n") catch { _ => {} }
    }
    ctx.end_scope(mark)
    0u8
}
```

## Run the five examples

Run the example verification script to compile and execute all five examples under [examples/](../examples/README.md).

```bash
uv run --no-project --with torch --with numpy python tests/phase11_examples_gate.py
```

The script prints `PASS` for `quickstart`, `cnn_resnet`, `rnn_sequence`, `transformer_lm`, and `pt2_inference`.

| Example | Directory | What it demonstrates |
| --- | --- | --- |
| MLP quickstart | `examples/quickstart` | `Linear`, `AdamW`, and in-memory `safetensors` export |
| Residual CNN | `examples/cnn_resnet` | `Conv2d`, `BatchNorm2d`, skip connection, and `fuse_conv_bn_eval` |
| Sequence classifier | `examples/rnn_sequence` | `LSTM`, `clip_grad_norm_`, and `AdamW` |
| Causal Transformer LM | `examples/transformer_lm` | `TransformerBlock` with RoPE/GQA and `KVCache` greedy decoding |
| `.pt2` inference | `examples/pt2_inference` | Zero-CPython `.pt2` execution and Perfetto trace export |

## `marrow_run` CLI reference

Choose a separate JSONL file for `--telemetry`. The CLI checks for conflicts with training data and checkpoint files before writing. New checkpoints compare the training token sequence on resume, so changing JSONL line endings or escaping is safe when the tokens match. To upgrade an older checkpoint, resume once with the original file and save again.

Use `marrow_run <command> --help` to see the options for an individual command. For a complete training and checkpoint example, see [Train from scratch and resume](../skill/recipes/custom-models-and-training.md#5-train-from-scratch-and-resume).

### Find and run a model

```bash
marrow_hub pull hf://HuggingFaceTB/SmolLM2-135M-Instruct:config.json
marrow_hub pull hf://HuggingFaceTB/SmolLM2-135M-Instruct:tokenizer.json
marrow_hub pull hf://HuggingFaceTB/SmolLM2-135M-Instruct:tokenizer_config.json
marrow_hub pull hf://HuggingFaceTB/SmolLM2-135M-Instruct:model.safetensors
marrow_run models --json
marrow_run fit SmolLM2-135M-Instruct --json
marrow_run generate SmolLM2-135M-Instruct --device cpu --prompt "What is the capital of France?"
marrow_run chat SmolLM2-135M-Instruct --device cpu
```

Each pull downloads one file. The hub stores files under `MARROW_CACHE_DIR/hub`, then `HF_HOME/hub` if the first variable is unset. The default is `~/.cache/marrow_hf/hub`. Set `MARROW_MODEL_DIR` to scan a separate collection. The runner and server accept a path, an exact name or a unique partial match.

For GGUF, `fit --vram-mb N` simulates the current CUDA kernels offline. Omit the override to check the installed kernels and free VRAM. With `weight_layout=packed_gguf`, the weights retain their block scales even when the compute mode is FP16. Rebuild the CUDA kernels after upgrading to enable this layout. The weight and KV counts exclude temporary allocations.

`fits` estimates the memory budget. Check `generation` separately for the architecture route. An unknown architecture needs a loader check. A recognized architecture still requires valid compatible weights. For a BERT encoder, export the graph as `.pt2`.

For a Hugging Face directory, add `--gpu-layers 8` to `generate` to put the first eight layers on the GPU. Use `--gpu-layers auto` to estimate a split from available memory. A zero count selects the CPU even if you also pass `--device cuda`. For GGUF or interactive chat, choose a single device with `--device cpu`, `--device cuda` or `--device metal`. The `--speculative ngram` option requires greedy generation on the GPU with no sampling penalties.

Automatic formatting reads common template markers from the tokenizer and preserves already formatted prompts. Use `--chat-format raw` for a plain continuation or a custom template. Qwen3 accepts `--no-think` in chat mode and single-turn generation. Use `generate --prompt TEXT` for a single request. In chat, use `/reset` to clear history and `/quit` to exit. With `chat --json`, each successful turn writes one JSON line. Errors go to stderr. A rejected turn leaves the previous history intact and sets the final exit code to 2.

### Save and reload quantized weights

Create an empty directory called `packed`. Copy `config.json`, `tokenizer.json` and the tokenizer configuration there from your source model. Then run the following commands from its parent directory.

```bash
marrow_run quantize SmolLM2-135M-Instruct --mode i4 --group-size 64 --out packed/model.safetensors
marrow_run generate packed --prompt "What is the capital of France?"
```

Use `--mode i8` for per-channel INT8. A local directory must contain one unsharded `model.safetensors`. A standalone weights file lacks the configuration and tokenizer that generation needs.

### Run an exported graph

The runner accepts `.pt2` models and a subset of ONNX on CPU. Use `--inspect` to check a graph and its input order. The current source build also accepts `--device cuda` or `--device metal` for supported ONNX graphs.

```text
marrow_run <model.pt2|model.onnx> [--in file.npy]... [--out file.npy]... [--trace trace.json] [--warmup N] [--iters M] [--bench] [--version] [--help]
```

| Flag | Purpose |
| --- | --- |
| `--in <file.npy>` | Add an input tensor file (repeat for multi-input models) |
| `--out <file.npy>` | Write an output tensor file (repeat for multi-output models) |
| `--trace <trace.json>` | Export a Perfetto / Chrome Trace JSON file |
| `--warmup <N>` | Run `N` unmeasured warmup passes before timing |
| `--iters <M>` | Run `M` timed inference passes (`M >= 1`) |
| `--bench` | Print JSON latency summary (`load_ms`, `warmup`, `iters`, `median_ms`, `mean_ms`, `min_ms`, `nodes`) |
| `--version`, `-V`, `-v` | Print the `marrow_run` version and exit |
| `--help`, `-h` | Print CLI usage text and exit |

FP16 `.npy` inputs can be passed directly to `.pt2`. ONNX inputs must be float32. For `Bf16` and `F16` `.pt2` models, `marrow_run` accepts `float32` `.npy` inputs because NumPy `.npy` lacks `bfloat16`. It prints a `stderr` warning and upcasts weights to `F32` on CPU. Integer inputs (`I64`) must match the expected input dtype and fail with `DTypeMismatch` if given `float32`.
