# `.pt2` Zero-CPython Inference Example

This example loads a PyTorch `.pt2` export and a `.npy` input file without Python, runs inference, and optionally writes a Perfetto trace.

## Run

1. Export a model and its sample input with `tools/marrow_export.py`.

```bash
uv run --no-project --with torch --with numpy python tools/marrow_export.py --builtin convnext --out model.pt2 --save-input input.npy
```

2. Build the example in a workspace containing `marrow_core`, `marrow_io`, `marrow_prof`, and `examples/pt2_inference`.

```bash
blood build marrow_pt2_inference.main --release -o pt2_inference
```

3. Run inference on the exported files.

```bash
./pt2_inference model.pt2 input.npy trace.json
```

The command prints the output element count, the first value, and the elapsed time in milliseconds.
