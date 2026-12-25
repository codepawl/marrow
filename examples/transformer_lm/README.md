# Causal Transformer LM Example

This example trains a small causal Transformer with RoPE and GQA attention, then runs greedy decoding with `KVCache`.

## Run from a local workspace

1. Copy `examples/transformer_lm`, the four core packages (`marrow_core`, `marrow_autograd`, `marrow_nn`, `marrow_optim`), and `package.lock` into one workspace folder.
2. Save a `workspace.blood` file in that folder.

```text
Workspace {
    members: [
        "pkg/marrow_core",
        "pkg/marrow_autograd",
        "pkg/marrow_nn",
        "pkg/marrow_optim",
        "examples/transformer_lm",
    ]
}
```

3. Build the binary with `blood build`.

```bash
blood build marrow_transformer_lm.main --release -o transformer_lm
```

4. Run `./transformer_lm` on macOS or Linux, or `.\transformer_lm.exe` on Windows.

The binary prints decreasing cross-entropy loss and the generated token count.

```text
marrow transformer_lm ok | loss 2.84120 -> 0.08914 | generated=6 toks
```
