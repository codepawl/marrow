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

## Train the same decoder on a GPU

Use `.CausalStack { depth: 6u64, hidden: 512u64, heads: 8u64, kv_heads: 2u64 }` inside `Sequential.build` for six independently initialized blocks. This has the same checkpoint keys and initialization order as writing six `.CausalBlock` entries. Use individual blocks for different widths or head counts on the CPU.

A causal `Sequential` stack can use [a device-resident trainer](../examples/decoder_gpu/README.md). The Blood equivalent of one forward pass, cross-entropy, backward pass and AdamW update is `trainer.train_batch(mut ctx, inputs, targets, opt)?`. It returns an optional loss. A skipped update returns `.None`.

For a continuous corpus, `model.fit_tokens(mut ctx, reg, ids, batch, seq_len, epochs, opt)?` handles the loop and returns the first and last loss, update count and number of unused pairs per epoch. It keeps one AdamW state for the whole run. A new call resets that state. For multiple streams or learning rates, use `trainer.fit_tokens(mut ctx, ids, epochs, opt)?` on one [resident trainer](../examples/decoder_gpu/README.md#keep-the-optimizer-across-streams). It retains the AdamW state and leaves weights on the device until `sync_weights`.

For separate sequences, `trainer.train_next(mut ctx, windows, opt)?` accepts a flat array of token IDs. Each of the `batch` rows contains `seq_len + 1` entries. The trainer shifts the labels independently in each row.

Use `trainer.sync_weights(mut ctx)` to refresh the original model before calling `generate` or saving weights. The trainer owns separate optimizer state. Keep the original context and parameter configuration until you close it.

## Export and migration workflow

1. Export a PyTorch model to `.pt2` using `tools/marrow_export.py`. It preserves fused ops with `marrow_decomp_table`.

```bash
uv run --no-project --with torch --with numpy python tools/marrow_export.py --builtin resnet18 --out resnet18.pt2 --save-input input.npy
```

2. Read the exported signature before preparing inputs. This loads the archive without running the graph or writing outputs.

```bash
./build/marrow_run resnet18.pt2 --inspect
```

The JSON lists inputs in `--in` order, output names and counts of weight entries and graph nodes. A dynamic dimension is `null`. A scalar has shape `[]`. An unknown shape is `null`. The weight count includes buffers.

3. Convert legacy `.pt` or `.pth` checkpoints safely using `weights_only=True`.

```bash
uv run --no-project --with torch python tools/marrow_convert.py model.pt model.safetensors
```

4. Compile static `.pt2` graphs ahead of time with Conv+BN folding and arena planning.

```bash
uv run --no-project python tools/marrow_aot.py resnet18.pt2 resnet18_aot.blood --fold-weights resnet18_folded.safetensors --report-json report.json
```

You can also export custom Python models using `--module-file <path.py> --class <ClassName> --shape <dims> --dtype <f32|f16|bf16>`. Use `1,8|1,8` in `--shape` and `--input-dtype i64,f32` for multi-input custom models.

When `--dtype bf16` is used with `--save-input`, `marrow_export.py` writes the input tensor as `float32` `.npy` because standard NumPy `.npy` lacks a native `bfloat16` type. `marrow_run` accepts `float32` `.npy` inputs for `Bf16` and `F16` models with a warning on `stderr` and upcasts CPU weights to `F32`.

## Capability effects and context model

For CPU examples, [`marrow_nn.Model`](model-api.md) owns the context, registry and temporary tensors. The lower-level API takes an explicit `mut ctx: Context`.

Call `let mark = ctx.begin_scope()` at the start of each step. Call `ctx.end_scope(mark)` at the end.

Registering a parameter or buffer pins it. Pin any other tensors that must outlive a scope.

## Build and train a decoder in Blood

The [language model example](../examples/transformer_lm/main.blood) uses the CPU backend.
Use the [export workflow](#export-and-migration-workflow) for inference with an existing PyTorch model.
The dedicated Llama and MiniResNet GPU runners have separate model definitions.

| Task in PyTorch | Marrow equivalent |
| --- | --- |
| Stack layers with `nn.Sequential` | Pass the seed, input width and layer specs to `Model.sequential`. Use `Sequential.build` with your own registry. |
| Use embeddings with grouped query attention | Set `.Embedding` and `.CausalBlock` with `heads` and `kv_heads`. |
| Train on a token stream | `model.fit_tokens(ids, seq_len, opts)?` shifts the labels. For custom loops, `token_cross_entropy` takes `[B,T,V]` logits and `[B,T]` labels. |
| Clear gradients, backpropagate and update once | Call `opt.backward_step(mut ctx, mut tape, loss)?` for a scalar loss. It returns the loss value. |
| Accumulate gradients across microbatches | Keep the individual backward and optimizer calls. |
| Evaluate and extend a prompt | Call `model.generate(prompt, max_new_tokens)?`. The result includes the prompt. |

## Train a subset of a model

Call `reg.freeze(mut ctx, layer.mod_id)?` before constructing the optimizer. Rebuild the parameter list after changing which layers are frozen.

```blood
let params = reg.trainable_parameters(ctx, model.mod_id)?
let opt = marrow_optim.AdamW.with_lr(ctx, params, 0.001f32)?
```

The [quickstart](../examples/quickstart/main.blood) uses `Model.fit` to train all layers. The short constructor uses the [AdamW defaults](https://docs.pytorch.org/docs/2.16/generated/torch.optim.AdamW.html) for betas, epsilon and weight decay. Use `AdamW.new` to customize them.

When layers share one tensor handle, `parameters` and `named_parameters` return it once in registration order. The [PyTorch module API](https://docs.pytorch.org/docs/2.16/generated/torch.nn.Module.html) also removes duplicates by default. `state_dict` keeps each registered path. Strict loading checks all keys and shapes before copying any weights.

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
