# Getting Started

This guide covers installation, minimal Blood setup, running the five examples, and using the `marrow_run` command-line tool.

## Prerequisites

Install these tools before building `marrow`:

- **Blood `v0.0.22+`** compiler on `PATH`.
- **Clang / LLVM** (`BLOOD_CC` on Windows).
- Optional: **CUDA toolkit** for `marrow_cuda` on Windows or Linux.
- Optional: **Xcode Command Line Tools** for `marrow_metal` on Apple Silicon macOS.
- Optional: **uv** and Python with `torch` and `numpy` to export `.pt2` models.

## Build from source

1. Clone the repository.

```bash
git clone https://github.com/codepawl/marrow.git
cd marrow
```

2. Run the setup script for your platform. It runs `blood check` and `blood test`, builds CPU CLIs, and prints GPU check commands.

macOS / Linux:

```bash
./scripts/install.sh
```

Windows (PowerShell 5.1+):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/install.ps1
```

`scripts/install.ps1` checks `$env:BLOOD_CC` before searching `PATH` for `clang.exe`.

3. Run the core workspace test suite anytime from the repository root.

```bash
blood test
```

Blood prints a summary line such as `ok listed=0 picked=N executed=... passed=N failed=0 skipped=0 refused=0 cached=...`, where `picked` and `passed` equal the total test count and `cached` counts unchanged suites reused from cache.

## Add `marrow` to an existing Blood project

Run `blood pkg add` for each package you need, pinned to `v0.2.1`:

```bash
blood pkg add github:codepawl/marrow --name=marrow_core --path=pkg/marrow_core --tag=v0.2.1
blood pkg add github:codepawl/marrow --name=marrow_autograd --path=pkg/marrow_autograd --tag=v0.2.1
blood pkg add github:codepawl/marrow --name=marrow_nn --path=pkg/marrow_nn --tag=v0.2.1
blood pkg add github:codepawl/marrow --name=marrow_optim --path=pkg/marrow_optim --tag=v0.2.1
blood pkg add github:codepawl/marrow --name=marrow_io --path=pkg/marrow_io --tag=v0.2.1
blood pkg add github:codepawl/marrow --name=marrow_tokenizer --path=pkg/marrow_tokenizer --tag=v0.2.1
```

`--tag=v0.2.1` pins the tagged release, while `main` includes subsequent bugfixes, documentation updates, and GPU improvements.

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

`marrow_run` executes `.pt2` graphs on CPU (`Backend.CpuSimd`).

```text
marrow_run <model.pt2> [--in file.npy]... [--out file.npy]... [--trace trace.json] [--warmup N] [--iters M] [--bench] [--version] [--help]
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

For `Bf16` and `F16` `.pt2` models, `marrow_run` accepts `float32` `.npy` inputs because NumPy `.npy` lacks `bfloat16`. It prints a `stderr` warning and upcasts weights to `F32` on CPU. Integer inputs (`I64`) must match the expected input dtype and fail with `DTypeMismatch` if given `float32`.
