# `.pt2` Zero-CPython Inference Example

This example loads a PyTorch `.pt2` export and a `.npy` input file without Python, runs inference, and optionally writes a Perfetto trace.

## Run from a local workspace

1. Export a model and its sample input with `tools/marrow_export.py`.

```bash
uv run --no-project --with torch --with numpy python tools/marrow_export.py --builtin convnext --out model.pt2 --save-input input.npy
```

2. Copy `examples/pt2_inference`, `pkg/marrow_core`, `pkg/marrow_io`, `pkg/marrow_prof`, and `package.lock` into one workspace folder.
3. Save a `workspace.blood` file in that folder.

```text
Workspace {
    members: [
        "pkg/marrow_core",
        "pkg/marrow_io",
        "pkg/marrow_prof",
        "examples/pt2_inference",
    ]
}
```

4. Build the binary with `blood build`.

```bash
blood build marrow_pt2_inference.main --release -o pt2_inference
```

5. Run `./pt2_inference model.pt2 input.npy trace.json` on macOS or Linux, or `.\pt2_inference.exe model.pt2 input.npy trace.json` on Windows.

The binary prints the output element count, the first value, and the elapsed time in milliseconds.
