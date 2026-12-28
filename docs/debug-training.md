# Find a broken gradient

A finite loss can have an infinite derivative. For example, `sum(sqrt([1, 0]))` returns 1. Its second gradient is infinite.

`ModuleRegistry.training_report` inspects the weights and gradients under one module. Each row uses the first registered name for a shared tensor. The report excludes buffers.

## Inspect one training step

1. Run backward before changing the weights or clearing the gradients.
2. Collect a report with the same context and registry.

```blood
tape.backward(mut ctx, loss, .None, false)?
let report = reg.training_report(mut ctx, root)?
std.sys.Stdio.eprintln(report.text(true))
```

The caller needs `marrow_core.Backend` and `std.sys.Stdio` for this example. The registry returns data and leaves printing to the caller.

`report.text(true)` lists only the affected parameters. `report.text(false)` includes healthy parameters. The first line counts unique parameters and rows with issues.

| Output | Meaning |
| --- | --- |
| `missing_gradient` | A trainable parameter has no gradient. A branch may have skipped that parameter. |
| `unexpected_gradient` | A frozen parameter still has a gradient. |
| `mismatched_gradient` | The gradient differs from its weight in shape, dtype or device. |
| `NaN=0 Inf=1 first_bad_index=1` | The first nonfinite value occurs at zero-based logical index 1. |

For the square root example, the gradient contains `Inf=1 first_bad_index=1`. Changing the input to `[1, 4]` gives `issues=0` and a gradient norm of about 0.559.

## Inspect one activation

```blood
let activation = marrow_nn.tensor_stats(mut ctx, y)?
std.sys.Stdio.eprintln(activation.text())
```

`finite_l2` and `finite_max_abs` summarize only finite entries. Both return zero when no finite entries exist. Check `first_nonfinite` before using those values.

Reports keep scalar statistics after the step ends. Inspecting a device tensor copies its values to the CPU. The report handles one tensor at a time. For large models, use these calls on selected steps.
