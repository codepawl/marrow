# Residual CNN Example

This example trains a small residual CNN on synthetic images and verifies `Conv2d` plus `BatchNorm2d` folding in eval mode.

## Run from a local workspace

1. Copy `examples/cnn_resnet` and the four core packages (`marrow_core`, `marrow_autograd`, `marrow_nn`, `marrow_optim`) into one workspace directory with `package.lock`.
2. Add `"examples/cnn_resnet"` and the package paths to `workspace.blood`.
3. Build and run the binary.

```bash
blood build marrow_cnn_resnet.main --release -o cnn_resnet
./cnn_resnet
```

The command prints decreasing cross-entropy loss and a fusion difference near zero.

```text
marrow cnn_resnet ok | loss 1.15832 -> 0.56214 | fused_bn_diff=0.0000004
```
