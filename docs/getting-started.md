# Getting Started

This guide covers installation, running the five examples, and using the `marrow_run` command-line tool.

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

2. Run the setup script for your platform. It verifies the workspace and builds `build/marrow_run` and `build/marrow_bench`.

macOS / Linux:

```bash
./scripts/install.sh
```

Windows (PowerShell 5.1+):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/install.ps1
```

## Add `marrow` to an existing Blood project

Run `blood pkg add` for each package you need, pinned to `v0.2.0`:

```bash
blood pkg add github:codepawl/marrow --name=marrow_core --path=pkg/marrow_core --tag=v0.2.0
blood pkg add github:codepawl/marrow --name=marrow_autograd --path=pkg/marrow_autograd --tag=v0.2.0
blood pkg add github:codepawl/marrow --name=marrow_nn --path=pkg/marrow_nn --tag=v0.2.0
blood pkg add github:codepawl/marrow --name=marrow_optim --path=pkg/marrow_optim --tag=v0.2.0
blood pkg add github:codepawl/marrow --name=marrow_io --path=pkg/marrow_io --tag=v0.2.0
```

## Run the five examples

Run the example verification script to compile and execute all five examples under `examples/`.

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

```text
marrow_run <model.pt2> [--in file.npy]... [--out file.npy]... [--trace trace.json] [--warmup N] [--iters M] [--bench] [--version] [--help]
```

| Flag | Purpose |
| --- | --- |
| `--in <file.npy>` | Add an input tensor file (repeat for multi-input models) |
| `--out <file.npy>` | Write an output tensor file (repeat for multi-output models) |
| `--trace <trace.json>` | Export a Perfetto / Chrome Trace JSON file |
| `--warmup <N>` | Run `N` unmeasured warmup passes before timing |
| `--iters <M>` | Run `M` timed inference passes |
| `--bench` | Print median and minimum latency in milliseconds |
| `--version`, `-V` | Print the `marrow_run` version and exit |
| `--help`, `-h` | Print CLI usage text and exit |
