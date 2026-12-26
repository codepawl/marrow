# Migrating from PyTorch

This guide maps common PyTorch modules to their `marrow` equivalents and lists intentional scope boundaries.

## Module mapping

| PyTorch | `marrow` package | Key symbols |
| --- | --- | --- |
| `torch` (tensors, views, math) | `marrow_core` | `Context`, `Tensor`, `DType`, `Device`, `197` Core ATen ops |
| `torch.linalg`, `torch.fft`, `torch.special` | `marrow_core` | `linalg.blood`, `fft.blood`, `special.blood` |
| `torch.distributions` | `marrow_distributions` | Normal, Uniform, Categorical, Bernoulli, Beta, Gamma |
| `torch.autograd` | `marrow_autograd` | `Tape`, `no_grad`, `CustomBackwardFn`, hooks, `version_counter` |
| `torch.nn` | `marrow_nn` | `ModuleRegistry`, `Sequential`, `Linear`, `Conv*`, norms, `RNN`/`LSTM`/`GRU`, `TransformerBlock` |
| `torch.nn.utils` | `marrow_nn` | `clip_grad_norm_`, `clip_grad_value_`, `pad_sequence`, `fuse_conv_bn_eval` |
| `torch.optim` | `marrow_optim` | `SGD`, `AdamW`, `Adafactor`, `Muon`, LR schedulers, `GradScaler` |
| `torch.utils.data` | `marrow_data` | `TensorDataset`, `CsvDataset`, `Philox` samplers, `DataLoader` (`caps: [.Fs, .Scheduler]`, `Tasks.Deterministic`) |
| `transformers` / `tokenizers` | `marrow_tokenizer` | HuggingFace `tokenizer.json` (BPE, Unigram, WordPiece, 4 fixed `ChatFormat` enums without Jinja2) |
| `safetensors`, `GGUF`, checkpoints | `marrow_io` | `write_safetensors`, `read_safetensors`, `GGUF`, `.mckpt`, `.npy` |
| `torch.export` (`.pt2`) | `marrow_io` + `tools/` | `Pt2Program`, `marrow_export.py`, `marrow_run`, `marrow_aot.py` |
| `torch.profiler` | `marrow_prof` | `TraceRecorder`, `to_perfetto_json` |
| `torch.testing`, `gradcheck` | `marrow_test` | `assert_close`, `gradcheck` |

## Export and migration workflow

1. Export a PyTorch model to `.pt2` using `tools/marrow_export.py`. It preserves fused ops with `marrow_decomp_table`.

```bash
uv run --no-project --with torch --with numpy python tools/marrow_export.py --builtin resnet18 --out resnet18.pt2 --save-input input.npy
```

2. Convert legacy `.pt` or `.pth` checkpoints safely using `weights_only=True`.

```bash
uv run --no-project --with torch python tools/marrow_convert.py model.pt model.safetensors
```

3. Compile static `.pt2` graphs ahead of time with Conv+BN folding and arena planning.

```bash
uv run --no-project python tools/marrow_aot.py resnet18.pt2 resnet18_aot.blood --fold-weights resnet18_folded.safetensors --report-json report.json
```

You can also export custom Python models using `--module-file <path.py> --class <ClassName> --shape <dims> --dtype <f32|f16|bf16>`. Use `1,8|1,8` in `--shape` and `--input-dtype i64,f32` for multi-input custom models.

When `--dtype bf16` is used with `--save-input`, `marrow_export.py` writes the input tensor as `float32` `.npy` because standard NumPy `.npy` lacks a native `bfloat16` type. `marrow_run` accepts `float32` `.npy` inputs for `Bf16` and `F16` models with a warning on `stderr` and upcasts CPU weights to `F32`.

## Capability effects and context model

PyTorch stores tensor buffers behind hidden global reference counts. `marrow` requires an explicit `mut ctx: Context`.

Call `let mark = ctx.begin_scope()` at the start of each step. Call `ctx.end_scope(mark)` at the end.

Pin model weights and optimizer state with `ctx.pin(tensor)` so scope cleanup keeps them alive.

When using parallel `DataLoader` helpers in `marrow_data`, declare `caps: [.Fs, .Scheduler]` in `package.blood` and wrap calls in `provide { std.tasks.Tasks.Deterministic }`.

## Intentional non-goals (`v0.2.1`)

These PyTorch features are intentionally excluded to keep the runtime small, safe, and free of dynamic Python dependencies:

- `torch.jit` and TorchScript legacy archives.
- In-Blood `pickle` deserialization (`.pt2` archives with `use_pickle == true` are rejected).
- `torch.onnx` and `torch.package`.
- `torch.distributed` multi-node collectives (deferred until networking and TLS audits are complete).
- Exotic backends (`XLA`, `Vulkan`, `MTIA`, `XPU`).
- Jinja2 chat-template evaluation (only fixed `ChatFormat` presets `Llama3`, `Qwen`, `ChatML`, and `Gemma` are supported).
- Complex autograd and higher-order `create_graph=True`.
- Direct quantized matmul and QLoRA training kernels (planned for `v0.3.0`).
