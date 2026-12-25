# RNN Sequence Classifier Example

This example trains an `LSTM` sequence classifier with `clip_grad_norm_` and `AdamW` on synthetic batches.

## Run from a local workspace

1. Copy `examples/rnn_sequence` and the four core packages (`marrow_core`, `marrow_autograd`, `marrow_nn`, `marrow_optim`) into one workspace directory with `package.lock`.
2. Add `"examples/rnn_sequence"` and the package paths to `workspace.blood`.
3. Build and run the binary.

```bash
blood build marrow_rnn_sequence.main --release -o rnn_sequence
./rnn_sequence
```

The command prints decreasing cross-entropy loss across 15 steps.

```text
marrow rnn_sequence ok | loss 1.12410 -> 0.24192
```
