# Spec 03: Autograd, Neural Networks, Optimizers, Data, and Tokenizer

This specification locks the contracts for `marrow_autograd`, `marrow_nn`, `marrow_optim`, `marrow_data`, and `marrow_tokenizer` using verified Blood `v0.0.22` patterns.

## 1. `marrow_autograd` (`caps: []`, `0 unsafe`)

### 1.1 Tape Nodes and Extensible `CustomBackwardFn`

Because capturing closures cannot live inside heap structs in Blood `v0.0.22`, and bare `type` aliases require `where` clauses, the autograd tape stores a tagged `GradNode` enum plus a struct-wrapped function-pointer registry (verified in Spike B).

```blood
// Verified on Blood v0.0.22: fn(...) pointer types in structs return Result instead of fails { ... }.
pub struct CustomBackwardFn {
    pub func: fn(mut marrow_core.Context, u64, marrow_core.Tensor) -> Result<Vec<marrow_core.Tensor>, marrow_core.MarrowError>
}

pub enum GradNode {
    AccumulateGrad { leaf: Tensor }
    Unary { op: UnaryKind, input: Tensor, saved_out: Tensor }
    Binary { op: BinaryKind, lhs: Tensor, rhs: Tensor }
    MatMul { lhs: Tensor, rhs: Tensor, trans_a: bool, trans_b: bool }
    Addmm { bias: Tensor, lhs: Tensor, rhs: Tensor, beta: f32, alpha: f32 }
    Linear { input: Tensor, weight: Tensor, has_bias: bool }
    RmsNorm { input: Tensor, weight: Tensor, rstd: Tensor, eps: f32 }
    LayerNorm { input: Tensor, weight: Tensor, mean: Tensor, rstd: Tensor, norm_dims: u8 }
    Softmax { saved_out: Tensor, dim: i64, is_log: bool }
    Sdpa { q: Tensor, k: Tensor, v: Tensor, lse: Tensor, is_causal: bool, scale: f32 }
    Conv2d { input: Tensor, weight: Tensor, has_bias: bool, cfg_id: u32 }
    Dropout { mask: Tensor, scale: f32 }
    View { base: Tensor, orig_rank: u8, orig_shape: [u64; 8] }
    Custom { op_id: u32, payload_id: u64 }
}
```

### 1.2 Reverse-Mode Topological Execution

Follows PyTorch `engine.cpp` (`compute_dependencies` and `evaluate_function`):

1. **Dependency count pass**: Walk reachable `GradNode` entries backwards from `loss` (respecting `inputs` filter if provided). Count incoming edges per `grad_node_idx` into `deps: Vec<u32>`.
2. **Ready queue**: Seed `ready: Vec<u64>` with `loss.grad_node_idx` and set its incoming gradient tensor to `grad_output` (default scalar `1.0`).
3. **Dispatch loop**: Pop node index, wait on cross-stream GPU event when `Device` is `Cuda` or `Metal`, verify `version_snapshot == storage.version` for every saved tensor (failing `MarrowError.InplaceVersionConflict` on stale saves), invoke tensor `register_hook` callback if `hook_id != 0`, compute input gradients, accumulate into each parent's pending gradient buffer, and decrement `deps[parent]`. Push `parent` to `ready` when `deps[parent] == 0`.
4. **Eager activation release**: When `retain_graph == false`, clear saved intermediate `Tensor` handles on each node immediately after its backward finishes so peak memory drops during backprop.
5. **Leaf accumulation**: `AccumulateGrad` adds the final gradient into `leaf.grad_key_raw` (creating the grad tensor on first touch).

### 1.3 Guard Modes, Checkpointing, Hooks, and `gradcheck`

- **`no_grad` / `set_grad_enabled(bool)`**: Flips `ctx.grad_enabled`. When `false`, forward ops skip pushing to `ctx.tape`.
- **Activation checkpointing (`checkpoint`)**: Records `PhiloxState` before forward, executes forward with `grad_enabled = false`, pushes one `GradNode.Custom` storing the saved inputs and `PhiloxState`. During backward, restores `PhiloxState`, replays forward with `grad_enabled = true` inside a nested `ScopeMark`, runs local backward, and calls `end_scope`.
- **Hooks**: Integer IDs (`u32`) index `ctx.tensor_hooks` (`fn(Tensor) -> Tensor`) and module `forward_hooks` / `full_backward_hooks`.
- **`marrow_test.gradcheck` defaults** (verified verbatim from `torch 2.16.0+cpu`, Spike A):
  - `eps = 1e-6`, `atol = 1e-5`, `rtol = 1e-3`, `nondet_tol = 0.0`.
  - Uses central finite difference `(f(x + eps) - f(x - eps)) / (2 * eps)` in `F64` compared against analytical backward output.

## 2. `marrow_nn` (`caps: []`, `0 unsafe`)

### 2.1 Explicit LibTorch-Style `Module` Registry

Blood has no dynamic Python `__setattr__` reflection. Every layer registers children explicitly into a `ModuleRegistry`:

```blood
pub struct ModuleMeta {
    pub name: str
    pub training: bool
    pub params: Vec<(str, Tensor)>
    pub buffers: Vec<(str, Tensor)>
    pub children: Vec<(str, u32)>
    pub fwd_hook_id: u32
    pub bwd_hook_id: u32
}
```

Required helpers on `ModuleRegistry`: `register_param`, `register_buffer`, `register_module`, `named_parameters` (dotted keys matching PyTorch, such as `layers.0.self_attn.q_proj.weight`), `state_dict`, `load_state_dict(strict: bool)`, `train()`, `eval()`, `to_device(dev)`, `to_dtype(dt)`.

### 2.2 Core Modules, Losses, Init, and `nn.utils`

- **Layers**: `Linear`, `Bilinear`, `Identity`, `Embedding`, `EmbeddingBag`, `Conv1d`, `Conv2d`, `Conv3d`, `ConvTranspose2d`, `RMSNorm`, `LayerNorm`, `GroupNorm`, `BatchNorm1d`, `BatchNorm2d`, `InstanceNorm2d`, `MultiheadAttention` (plus GQA/SDPA helper), `Dropout`, `Dropout2d`, `Flatten`, `Unflatten`, `Sequential`, `ModuleList`, `ModuleDict`, `TransformerEncoderLayer`, `TransformerDecoderLayer`, `LSTMCell`, `GRUCell`.
- **Fine-tuning wrapper**: `LoRALinear` (frozen base weight + trainable `lora_a [r, in]`, `lora_b [out, r]`, scaling `alpha / r`).
- **Activations**: `ReLU`, `ReLU6`, `GELU` (`none` and `tanh` approximations), `SiLU`, `Sigmoid`, `Tanh`, `ELU`, `LeakyReLU`, `Hardtanh`, `Hardswish`, `Hardsigmoid`, `Mish`, `Softplus`, `Softmax`, `LogSoftmax`.
- **Losses**: `CrossEntropyLoss` (with `ignore_index` and `label_smoothing`), `NLLLoss`, `MSELoss`, `L1Loss`, `SmoothL1Loss`, `HuberLoss`, `BCELoss`, `BCEWithLogitsLoss`, `KLDivLoss`, `CosineEmbeddingLoss`.
- **Init (`15` primary PyTorch functions)**: `calculate_gain`, `uniform_`, `normal_`, `trunc_normal_`, `constant_`, `ones_`, `zeros_`, `eye_`, `dirac_`, `xavier_uniform_`, `xavier_normal_`, `kaiming_uniform_`, `kaiming_normal_`, `orthogonal_`, `sparse_`.
- **`nn.utils` helpers**: `clip_grad_norm_` (global L2/Lp norm), `clip_grad_value_`, `parameters_to_vector`, `vector_to_parameters`, `pad_sequence`, `fuse_conv_bn_eval`, `einops`-style named-axis `rearrange` and `reduce`.

## 3. `marrow_optim` (`caps: []`, `0 unsafe`)

### 3.1 Exact Optimizer Update Rules

| Optimizer | State Buffers | Update Equation |
| --- | --- | --- |
| `SGD` | Optional `v` | `v = mu * v + g` (with dampening/Nesterov), `p = p - lr * (v + wd * p)` |
| `Adam` | `m`, `v`, `step` | `m = b1*m + (1-b1)*g`, `v = b2*v + (1-b2)*g^2`, bias-corrected `m_hat / (sqrt(v_hat) + eps)` |
| `AdamW` | `m`, `v`, `step` | Decoupled weight decay `p *= (1 - lr * wd)`, then `Adam` step |
| `Adafactor` | Row/col factors `r`, `c` | Factored second-moment estimator for large 2D matrices |
| `Muon` | Momentum `m` | `m = beta*m + g`, Nesterov `u = g + beta*m`, `5`-step Newton-Schulz `polar(u)` with `(a, b, c) = (3.4445, -4.7750, 2.0315)`: `X = a*X + (b*A + c*A@A)@X` where `A = X @ X^T` (normalized by Frobenius norm), then `p -= lr * sqrt(max(1, rows/cols)) * X` |

### 3.2 LR Schedulers and AMP

- **Schedulers**: `ConstantLR`, `LinearLR`, `StepLR`, `MultiStepLR`, `ExponentialLR`, `CosineAnnealingLR`, `CosineAnnealingWarmRestarts`, `OneCycleLR`, `SequentialLR`, `ReduceLROnPlateau`.
- **AMP policy**: When enabled with `F16` or `Bf16`, cast `mm`/`bmm`/`addmm`/`linear`/`conv` inputs to low precision while keeping `RMSNorm`, `LayerNorm`, `softmax`, `log_softmax`, losses, and optimizer master weights in `F32`.
- **`GradScaler`**: Dynamic `scale` (default `65536.0`), `growth_factor = 2.0`, `backoff_factor = 0.5`, `growth_interval = 2000`. Skip `opt.step()` and halve scale on any `inf`/`nan` grad.

## 4. `marrow_data` (`caps: [.Fs, .Scheduler]`)

Blood has no GIL. `marrow_data` spawns `std.tasks` worker threads feeding a bounded prefetch ring buffer instead of Python `multiprocessing` forks.

- **Traits/interfaces**: `Dataset` (`len() -> u64`, `get(idx: u64) -> Sample`), `IterableDataset`, `Sampler` (`Sequential`, `Random` seeded by `Philox`, `Distributed` shard split), `BatchCollate`, `DataLoader` (`batch_size`, `shuffle`, `drop_last`, `num_workers`, `prefetch_factor`).
- **Format adapters (reusing official Blood packages)**: `pkg/parquet`, `pkg/arrow`, `pkg/csv`, `pkg/image`, `pkg/audio`, `pkg/flac`, `pkg/tar`, `pkg/zip`, plus `npy`/`npz` helper inside `marrow_io`.
- **Hub download boundary**: `marrow_data` never imports Blood's unaudited `pkg/tls` or `pkg/http.tls`. Model weights and datasets are fetched locally before runtime via CLI or OS TLS (`curl`).

## 5. `marrow_tokenizer` (`caps: []` over `[u8]`)

Community `superintelligenceco/bpe` handles OpenAI tiktoken tables only. `marrow_tokenizer` parses HuggingFace `tokenizer.json` directly using `std.json.Doc`:

- **`normalizer`**: `Sequence`, `NFC`/`NFD` (reusing community `nfd`), `Lowercase`, `Replace`, `Strip`, `Prepend`.
- **`pre_tokenizer`**: `Sequence`, `ByteLevel` (`add_prefix_space`, `use_regex`), `Metaspace`, `Whitespace`, `Split` (via `pkg/regex`), `Digits`.
- **`model`**: `BPE` (`vocab` map + ordered `merges` list, `unk_token`, `byte_fallback`), `Unigram` (Viterbi DP over log-prob pieces), `WordPiece` (`continuing_subword_prefix = "##"`).
- **`added_tokens`**: Longest-match scan before pre-tokenization respecting `special`, `lstrip`, `rstrip`, `normalized`, `single_word`.
- **`post_processor` and `decoder`**: `TemplateProcessing`, `ByteLevel`, `Metaspace`, `Fuse`, `ByteFallback`, `Strip`, `CTC`.
- **Chat template helper**: Supports common Llama 3, Qwen, ChatML, and Gemma role framing without embedding Jinja2.
