# Examples

Five runnable Blood programs live under `examples/` and exercise training, serialization, and `.pt2` inference.

| Example | Directory | What it demonstrates |
| --- | --- | --- |
| MLP quickstart | [quickstart](quickstart/README.md) | `Linear`, `AdamW`, and in-memory `safetensors` export |
| Residual CNN | [cnn_resnet](cnn_resnet/README.md) | `Conv2d`, `BatchNorm2d`, skip connection, and `fuse_conv_bn_eval` |
| Sequence classifier | [rnn_sequence](rnn_sequence/README.md) | `LSTM`, `clip_grad_norm_`, and `AdamW` |
| Causal Transformer LM | [transformer_lm](transformer_lm/README.md) | `TransformerBlock` with RoPE, GQA, and `KVCache` greedy decoding |
| `.pt2` inference | [pt2_inference](pt2_inference/README.md) | Zero-CPython `.pt2` execution and Perfetto trace export |

## Run all five examples

1. Run the verification script from the repository root.

```bash
uv run --no-project --with torch --with numpy python tests/phase11_examples_gate.py
```

The script builds and runs all five examples and prints `PHASE 11 EXAMPLES GATE PASS (5/5)`.

## Run one example manually

1. Copy the example directory, its required `pkg/*` folders, and `package.lock` into one workspace folder.
2. Create a `workspace.blood` file listing each copied package and example path.

```text
Workspace {
    members: [
        "pkg/marrow_core",
        "pkg/marrow_autograd",
        "pkg/marrow_nn",
        "pkg/marrow_optim",
        "examples/quickstart",
    ]
}
```

3. Build the example binary with `blood build` and run it (`.\<name>.exe` on Windows).
