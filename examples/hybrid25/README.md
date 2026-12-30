# Train the 25M hybrid from a separate project

With the [release bundle](../../docs/getting-started.md#run-a-prebuilt-executable), use the [project command](../../docs/project-cli.md#train-hybrid-25m) to reuse the compiled trainer and generate from a checkpoint. The steps below build a standalone trainer.

Copy this directory outside a marrow source checkout and pass that checkout with `--marrow`. The launcher stages six packages in a temporary Blood workspace. It fetches the pinned dependencies, compiles the app and builds kernels when CUDA is selected. Training, gradients and checkpoint serialization run in Blood. Python moves the finished checkpoint into place after the executable succeeds.

Use Blood 0.0.28 and Clang. Select `--device cpu` on macOS. For CUDA on Windows or Linux, install nvcc and the NVIDIA driver. Set `MARROW_GPU_ARCH` if the compiler cannot detect your target.

## Run

Prepare a stream of little-endian unsigned 16-bit token IDs with the tokenizer for your dataset. The full configuration expects IDs 0 through 8191. The first token predicts the second, so four steps of 128 tokens at batch size one need at least 513 IDs.

```bash
uv run --no-project python run.py --marrow ../marrow --device cuda --tokens train.bin --steps 4 --seq 128 --batch 1 --output model.safetensors
```

Choose a fresh output path for each run. If another run creates the file first, the launcher preserves it and exits with an error. On Linux, the output filesystem must support hard links.

Use `--device cpu` for the CPU reference. The app checks tensor names and shapes and rejects extra tensors.

## Continue training

Use `--output model.safetensors` for weights alone. Loading those weights with `--weights` starts a fresh AdamW optimizer at the first token.

Choose a `.mckpt` output to keep the training state. The following CPU example needs at least 513 token IDs in `train.bin`.

1. Run two updates and save the training state.

   ```bash
   uv run --no-project python run.py --marrow ../marrow --device cpu --tokens train.bin --steps 2 --output first.mckpt
   ```

2. Continue for two additional updates. The log shows steps 3 and 4.

   ```bash
   uv run --no-project python run.py --marrow ../marrow --device cpu --tokens train.bin --resume first.mckpt --steps 2 --output next.mckpt
   ```

Use the same token file contents, batch size, sequence length and model configuration. The loader checks the token count and CRC32 of the entire stream. A different output path keeps the previous checkpoint intact.

A [training checkpoint](app/resume.blood) stores the weights, AdamW moments, global and per-parameter counters, constant learning rate, schedule position, Philox state and next token offset. The ZIP contains `weights.safetensors`, `optim.safetensors` and `meta.json`. Extract `weights.safetensors` for inference without running another update.

Checkpoints support up to 16,777,216 updates. The CPU test compares both training paths byte for byte. Parallel CUDA reductions can produce small numerical differences.

Run `uv run --no-project python tests/hybrid25_consumer.py` from the checkout to test without a dataset. The test builds an external project and checks resume and corruption handling on a 32-token vocabulary.

## Change the architecture

[model.blood](app/model.blood) defines the model. Eight blocks alternate causal grouped-query attention with a gated recurrence. The recurrent blocks mix each query with its previous value, project a 15-channel state per head and call `ag_affine_scan`. Each step multiplies the previous state by a learned decay and adds a new input. The tape differentiates the recurrence and the surrounding tensor operations.

[main.blood](app/main.blood) owns the training loop. With the full configuration it checks that the 74 gradients cover 25,174,528 parameters and stay on the selected device. CUDA runs also check that the count of live allocations returns to its initial value. [weights.blood](app/weights.blood) maps the tied decoder parameters to safetensors names.

The architecture is a custom attention and state-space hybrid. Loading those names into an ordinary Llama decoder changes what the weights compute. Use the same hybrid layout and tokenizer for evaluation.
