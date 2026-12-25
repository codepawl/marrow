# marrow Quickstart Example

A minimal standalone Blood program demonstrating:

- `marrow_core.Context` scoped pool allocation (`begin_scope` / `end_scope`)
- `marrow_nn.ModuleRegistry` and two `Linear` layers
- `marrow_autograd` forward and reverse-mode backward (`ag_relu`, `ag_mse_loss`)
- `marrow_optim.AdamW` optimization over 20 steps
- `marrow_io.write_safetensors` in-memory export (`caps: []`, zero `unsafe`)

## Run from a local clone

Copy `examples/quickstart` and the five core packages (`marrow_core`, `marrow_autograd`, `marrow_nn`, `marrow_optim`, `marrow_io`) plus `package.lock` into a workspace folder with:

```text
Workspace {
    members: [
        "pkg/marrow_core",
        "pkg/marrow_autograd",
        "pkg/marrow_nn",
        "pkg/marrow_optim",
        "pkg/marrow_io",
        "examples/quickstart",
    ]
}
```

Then build and run:

```bash
blood build marrow_quickstart.main --release -o quickstart
./quickstart
```

## Expected output

```text
marrow quickstart ok | loss 0.33192 -> 0.00223 | safetensors=503 bytes
```

## Add packages directly from GitHub

Any external Blood project can pull individual `marrow` packages pinned to tag `v0.1.0`:

```bash
blood pkg add github:codepawl/marrow --name=marrow_core --path=pkg/marrow_core --tag=v0.1.0
blood pkg add github:codepawl/marrow --name=marrow_autograd --path=pkg/marrow_autograd --tag=v0.1.0
blood pkg add github:codepawl/marrow --name=marrow_nn --path=pkg/marrow_nn --tag=v0.1.0
blood pkg add github:codepawl/marrow --name=marrow_optim --path=pkg/marrow_optim --tag=v0.1.0
blood pkg add github:codepawl/marrow --name=marrow_io --path=pkg/marrow_io --tag=v0.1.0
```
