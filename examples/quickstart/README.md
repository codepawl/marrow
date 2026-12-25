# Quickstart Example

This example trains a two-layer MLP with `AdamW` over 20 steps and exports weights to `safetensors` in memory.

## Run from a local workspace

1. Copy `examples/quickstart`, the five core packages (`marrow_core`, `marrow_autograd`, `marrow_nn`, `marrow_optim`, `marrow_io`), and `package.lock` into one workspace folder.
2. Save a `workspace.blood` file in that folder.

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

3. Build the binary with `blood build`.

```bash
blood build marrow_quickstart.main --release -o quickstart
```

4. Run `./quickstart` on macOS or Linux, or `.\quickstart.exe` on Windows.

The binary prints the initial loss, final loss, and exported byte size.

```text
marrow quickstart ok | loss 0.33192 -> 0.00223 | safetensors=503 bytes
```

## Add packages from GitHub

Pin the packages to tag `v0.2.0` inside an existing Blood project.

```bash
blood pkg add github:codepawl/marrow --name=marrow_core --path=pkg/marrow_core --tag=v0.2.0
blood pkg add github:codepawl/marrow --name=marrow_autograd --path=pkg/marrow_autograd --tag=v0.2.0
blood pkg add github:codepawl/marrow --name=marrow_nn --path=pkg/marrow_nn --tag=v0.2.0
blood pkg add github:codepawl/marrow --name=marrow_optim --path=pkg/marrow_optim --tag=v0.2.0
blood pkg add github:codepawl/marrow --name=marrow_io --path=pkg/marrow_io --tag=v0.2.0
```
