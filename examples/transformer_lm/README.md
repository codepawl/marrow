# Causal Transformer LM Example

This example trains a small causal Transformer with RoPE and GQA attention, then runs greedy decoding with `KVCache`.

## Run from a local workspace

1. Copy `examples/transformer_lm` and the four core packages (`marrow_core`, `marrow_autograd`, `marrow_nn`, `marrow_optim`) into one workspace directory with `package.lock`.
2. Add `"examples/transformer_lm"` and the package paths to `workspace.blood`.
3. Build and run the binary.

```bash
blood build marrow_transformer_lm.main --release -o transformer_lm
./transformer_lm
```

The command prints decreasing cross-entropy loss and the generated token count.

```text
marrow transformer_lm ok | loss 2.84120 -> 0.08914 | generated=6 toks
```
