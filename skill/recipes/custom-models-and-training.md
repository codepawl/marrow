# Custom Models, Model Zoo, and GPU Training

Use pure-Blood `ModelCtx` and `GraphBuilder` (`caps: []`, `0 unsafe`) to author architectures that run identically on CPU SIMD, CUDA (Windows/Linux), and Metal (macOS).

## 1. Custom Residual DAG (`ModelCtx` + `GraphBuilder`)

Swap `marrow_core.Backend.CpuSimd` with `marrow_cuda.CudaDevice` or `marrow_metal.MetalDevice` and call `m.to_device(...)` to run the same graph on GPU with zero leaks.

```blood
let m = marrow_nn.ModelCtx.new(7u64, "custom_cnn")
let g = marrow_nn.GraphBuilder.new()
let x = g.input()
let s0 = g.conv2d(mut m, "c1", x, 3u64, 8u64, 3u64, 1i64, 1i64, false)?
let s1 = g.bn2d(mut m, "bn1", s0, 8u64)?
let s = g.relu(s1)
let b0 = g.conv2d(mut m, "c2", s, 8u64, 8u64, 3u64, 1i64, 1i64, false)?
let b = g.bn2d(mut m, "bn2", b0, 8u64)?
let h = g.flatten(g.adaptive_avg_pool2d(g.relu(g.add(b, s)), 1u64, 1u64), 1i64, -1i64)
let out = g.linear(mut m, "head", h, 8u64, 3u64, true)?
m.to_device(marrow_core.Device.Cuda { index: 0u8 })?
let opt = marrow_optim.AdamW.with_lr(m.ctx, m.params().view_of(), 0.02f32)?
for _step in 0u64..10u64 {
    let mark = m.begin_step()
    defer m.end_step(mark)
    let logits = g.forward_node(mut m, images, out)?
    let loss = marrow_nn.cross_entropy_loss(mut m.ctx, mut m.tape, logits, targets, -100i64, 0.0f32)?
    let _lv = opt.backward_step(mut m.ctx, mut m.tape, loss)?
}
opt.release_device_state(mut m.ctx)?
```

Remember to call `opt.release_device_state(mut m.ctx)?` and `ema.release(mut ctx)` before exiting GPU contexts to keep live allocations at `0`.

## 2. Model Zoo (`pkg/marrow_nn/`)

- **Vision** (`models_vision.blood`): `ResNet`, `ConvNeXt`, `ViT`, `UNet`.
- **Language** (`models_lm.blood`): `CausalLM` (`.llama`, `.qwen3`, `.gemma`, optional `tied_lm_head`) and `MoELM` (returns `(logits, aux_loss)`).
- **Multimodal** (`models_vlm.blood`): `VisionEncoderConfig`, `VlmConfig`, `MultimodalProjector`, `VisionLanguageModel`.
- **Tensor/Model Parallel & DDP** (`parallel.blood`): `ColumnParallelLinear`, `RowParallelLinear`, `ddp_sync_grads`, and `plan_layer_offload`.

## 3. Training Primitives (All GPU-Safe)

- **RAII no-grad guard**: `let guard = m.tape.no_grad()` followed by `defer m.tape.restore_grad(move guard)` (enforced linear struct).
- **Gradient checkpointing**: implement `layer MyCkpt: marrow_autograd.CheckpointRunner needs { marrow_core.Backend }`, call `ag_checkpoint_service`, and run `tape.backward_with_runners`.
- **Optimizers**: `SGD`, `AdamW`, `Adam`, `AdamW8bit`, `Muon`, `RMSprop`, `Adagrad`, `Adafactor`. All support `.from_param_groups`, `.set_lr`, `.set_group_lrs`, `.backward_step`, `.release_device_state`, `.export_state_dict_backend`, and `.load_state_dict_backend`. Direct `opt.lr = ...` edits auto-sync on the next `.step()` across all optimizers while preserving group ratios (`AdamW8bit` scales per-group LRs proportionally).
- **GPU pool flush**: Call `ctx.empty_device_cache(dev)` between stages or eval passes to release idle slab memory on CUDA and Metal without tearing down active weights.
- **Initializers & helpers**: 15 `init` functions, `clip_grad_norm_`, `clip_grad_norm_p_`, `clip_grad_value_`, device-native `EMA`, `fuse_conv_bn_eval`, and global `ctx.argmax`/`ctx.argmin` with `keepdim=true` on CPU and GPU.
- **Losses**: `cross_entropy_loss`, `token_cross_entropy`, `mse_loss`, `l1_loss`, `bce_with_logits_loss` (uses `log1p(exp(-|x|))` and tail-last subtraction on CPU to preserve small losses and gradients for confident predictions), `nll_loss`, `smooth_l1_loss`, `huber_loss`, `bce_loss`, `kl_div_loss`, `cosine_embedding_loss`.
- **Differentiable distributions** (`marrow_distributions`): `Normal`, `Uniform`, `Bernoulli`, `Categorical`, `Gumbel` with `.log_prob_ag` and `.entropy_ag`.

### Fused GPU Ops First

Avoid writing host-side `for t in 0..seq` or `for c in 0..n_chunks` autograd loops on GPU tensors. Every step inside a host loop records separate tape nodes, pins CPU at 100%, and multiplies activation VRAM. Route sequence and memory-heavy blocks to the native fused ops instead (supported on both CUDA and Metal for opcodes 65 through 73):

| Pattern | Use This Native Op |
| --- | --- |
| Sliding-window causal attention (0-byte mask) | `ag_sdpa_window(..., window_size, scale)` |
| Short depthwise causal conv1d (optional bias + SiLU) | `ag_causal_conv1d(mut ctx, mut tape, x, weight, bias, silu)` |
| Gated DeltaNet / Falcon-1 recurrence (`shift_key`, bounded decay) | `ag_gated_delta_rule_ext(...)` |
| 2-state momentum delta-rule recurrence (`S`, `M`, optional `r_norm`) | `ag_momentum_delta_rule_ext(...)` |
| Zero-expansion sparse-bank Gated DeltaNet recurrence | `ag_sparse_bank_gdn(...)` |
| Linear affine recurrence with optional initial state | `ag_affine_scan_with_state(...)` |
| Large-vocab LM head + cross-entropy | `ag_linear_cross_entropy_fwd_bwd(...)` |
| Low-VRAM SwiGLU FFN over long sequences | `ag_tiled_mlp(...)` |
| Static CUDA training step replay | `CudaTrainGraph.{new, begin_capture, end_capture, replay, destroy}` |

## 4. QLoRA Fine-Tuning and Merge CLI

```sh
marrow_run finetune <hf_dir> --data sft.jsonl --out adapter_dir \
  --qlora --grad-checkpoint --bf16 --pack --rank 8 --lr 5e-4 --steps 12 --seq-len 64 --trace ft_trace.json --format json

marrow_run eval <hf_dir> --data val.jsonl --adapter adapter_dir --format json
marrow_run merge-lora <base_hf_dir> --adapter adapter_dir --out merged_dir --dtype bf16 --format json
```

Both `train` and `finetune` accept `--trace FILE` for Perfetto JSON spans and `gpu_mem_info` VRAM counter samples (`--view` HTML reports apply to `.pt2`, `.onnx`, `generate`, `hybrid`, `fit`, and `--inspect --view`).

The adapter stores LoRA weights and config. Use `eval` to compare its loss against the same base model and validation file.

`trainable_params` counts trainable elements. `trainable_tensors` counts the tensors that contain them. Read `peak_vram_scope` alongside `peak_vram_bytes`. CUDA tracks live allocations in the training pool. Metal samples allocations in the process. `device_used_sample_max_bytes` includes other processes.

## 5. Train from scratch and resume

Run `marrow_run train --demo --device cpu` to try the synthetic batch. Omitting `--data` also selects this demo. Use `--data` for real text.

1. Save these two lines in `train.jsonl` as UTF-8.

```jsonl
{"text":"At dawn the cats chase red leaves."}
{"text":"At dusk the birds catch black flies."}
```

2. Train for four optimizer updates. Each update averages two microbatches.

```sh
marrow_run train --arch tiny --data train.jsonl --device cpu --grad-accum 2 --steps 4 --save-ckpt first --format json
```

The command reports `"data_mode":"utf8-jsonl"`, `"step":4` and `"microbatches":8`. The model learns next-byte predictions from a repeating stream of records. It also accepts `prompt` and `completion` pairs or chat `messages`. It trains on every role. The vocabulary contains 256 bytes, one record separator and four role markers.

3. Resume for eight more updates. Keep the data file, architecture, precision, sequence length and accumulation settings unchanged.

```sh
marrow_run train --arch tiny --data train.jsonl --device cpu --grad-accum 2 --steps 8 --resume first --save-ckpt resumed --format json
```

The result reports `"step":12`. The v2 directory holds model and AdamW shards, their indexes and `meta.json`. Resume restores the original learning rate, update counter, scaler and RNG state. The first update uses half the base rate. Later updates use the full rate, independent of invocation length. Earlier directories missing AdamW tensors cannot resume exactly. Keep the original checkpoint until you verify the new one.

4. Compare the result with one uninterrupted CPU run.

```sh
marrow_run train --arch tiny --data train.jsonl --device cpu --grad-accum 2 --steps 12 --save-ckpt full --format json
uv run --no-project python -c "from pathlib import Path as P; files = lambda p: {f.name: f.read_bytes() for f in P(p).iterdir()}; assert files('resumed') == files('full') and len(files('full')) == 5"
```

The comparison exits successfully when the files match. For a separate regression check, run `uv run --no-project python tests/train_cli_regression.py build/marrow_run`. Append `.exe` on Windows.
