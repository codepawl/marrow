# RNN Sequence Classifier Example

This example trains an `LSTM` sequence classifier with `clip_grad_norm_` and `AdamW` on synthetic batches.

## Run from a local workspace

1. Copy `examples/rnn_sequence`, the four core packages (`marrow_core`, `marrow_autograd`, `marrow_nn`, `marrow_optim`), and `package.lock` into one workspace folder.
2. Save a `workspace.blood` file in that folder.

```text
Workspace {
    members: [
        "pkg/marrow_core",
        "pkg/marrow_autograd",
        "pkg/marrow_nn",
        "pkg/marrow_optim",
        "examples/rnn_sequence",
    ]
}
```

3. Build the binary with `blood build`.

```bash
blood build marrow_rnn_sequence.main --release -o rnn_sequence
```

4. Run `./rnn_sequence` on macOS or Linux, or `.\rnn_sequence.exe` on Windows.

The binary prints decreasing cross-entropy loss across 15 steps.

```text
marrow rnn_sequence ok | loss 1.12410 -> 0.24192
```
