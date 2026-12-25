# Residual CNN Example

This example trains a small residual CNN on synthetic images and verifies `Conv2d` plus `BatchNorm2d` folding in eval mode.

## Run from a local workspace

1. Copy `examples/cnn_resnet`, the four core packages (`marrow_core`, `marrow_autograd`, `marrow_nn`, `marrow_optim`), and `package.lock` into one workspace folder.
2. Save a `workspace.blood` file in that folder.

```text
Workspace {
    members: [
        "pkg/marrow_core",
        "pkg/marrow_autograd",
        "pkg/marrow_nn",
        "pkg/marrow_optim",
        "examples/cnn_resnet",
    ]
}
```

3. Build the binary with `blood build`.

```bash
blood build marrow_cnn_resnet.main --release -o cnn_resnet
```

4. Run `./cnn_resnet` on macOS or Linux, or `.\cnn_resnet.exe` on Windows.

The binary prints decreasing cross-entropy loss and a fusion difference near zero.

```text
marrow cnn_resnet ok | loss 1.15832 -> 0.56214 | fused_bn_diff=0.0000004
```
