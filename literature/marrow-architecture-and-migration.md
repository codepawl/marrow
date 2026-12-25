# marrow Technical Architecture and CPython-to-Blood Migration Plan

This spec translates the verified Blood `v0.0.22` and PyTorch `2.17.0a0` audits into a concrete workspace layout, core API pattern, and three complete migration paths from CPython/PyTorch to Blood.

## 1. Multi-Package Workspace Architecture

Blood enforces compile-time capability manifests (`caps`) and FFI authority (`ffi`). Putting a Windows native link in a cross-platform root `package.blood` grants broader root FFI authority (`std.os.Libc` and related APIs) across every target. `marrow` therefore splits pure-Blood libraries from host and accelerator FFI packages.

### Pure-Blood Core (`caps: []`, `0 unsafe`, `0 FFI`)

| Package | Responsibility | Reuses From Blood |
| --- | --- | --- |
| `marrow_core` | `DType` (`f32`, `f64`, `f16`, `Bf16`, `i64`, `i32`, `u8`, `bool`), `Shape`/`Strides`/broadcasting, `Context`, `Tensor`, `CpuSimd` kernels | `std.SlotMap`, `std.simd`, `std.math`, `std.arena`, `std.soa` |
| `marrow_autograd` | Arena `Tape`, enum `GradNode`, topological reverse engine, eager variable release, `version_counter`, `no_grad`, grad clip, checkpoint | `std.SlotMap`, `std.Vec` |
| `marrow_nn` | LibTorch-style explicit registration, `Param`/`Buffer`, dotted `StateDict`, layers, activations, losses, `nn.init` | `marrow_core`, `marrow_autograd` |
| `marrow_optim` | `SGD`, `Adam`, `AdamW`, `Adafactor`, `Muon`, LR schedulers, AMP policy, `GradScaler` | `marrow_core`, `marrow_nn` |
| `marrow_io` | `safetensors` reader/writer, `GGUF` adapter, `.pt2` archive reader, optional `marrow-aot` codegen | `pkg/zip`, `pkg/gguf`, `std.json.Doc` |

### Opt-In Host and Accelerator Packages (Isolated Capabilities and FFI)

| Package | Authority | Responsibility |
| --- | --- | --- |
| `marrow_data` | `caps: [Fs, Scheduler]` | `Dataset`, `IterableDataset`, `Sampler`, `DataLoader` over `pkg/parquet`, `pkg/arrow`, `pkg/csv`, `pkg/image`, `pkg/audio`, and community `bpe` |
| `marrow_cblas` | `allow_ffi: true` | Wraps `pkg/blas/cblas` (Accelerate on macOS, OpenBLAS on Linux). Windows OpenBLAS linking stays in a Windows-only runner manifest |
| `marrow_metal` | `allow_ffi: true` (macOS) | Adopts `pkg/gpu/metal` and `pkg/gpu/mps` once PR `#274` merges, or mirrors its thin Objective-C `c_sources` shim (`F32`/`F16`/`BF16` MPS GEMM) |
| `marrow_cuda` | `allow_ffi: true` (Win/Linux) | `nvcuda` plus `cublasLt` FFI for training GEMM throughput, plus Blood-to-NVPTX (`blood --emit ir -> opt + llc -march=nvptx64`) fused elementwise/norm/RoPE kernels until `#267` ships |
| `marrow_py` | `--emit cdylib --emit-header` | C ABI plus DLPack zero-copy exchange for continuous differential oracle testing against `torch 2.16.0+cpu` |

## 2. Core Blood Design Patterns

### 2.1 Explicit `mut ctx: Context` + Stateless `service Backend`

Blood `layer` definitions cannot capture `mut` borrows (`layer_captures_borrow`). Every stateful layer in upstream Blood (such as `pkg/gpu/sim/sim.blood`) wraps mutable state in `std.sync.Shared<std.sync.Mutex<State>>` and locks on every call. Wrapping a tensor context in a `service` would acquire a mutex per op and deadlock whenever a composite op like `layernorm` calls sub-ops.

`marrow` separates mutable memory/graph state from stateless compute dispatch:

```text
// Conceptual Blood signature sketch (exact syntax finalized in Phase 1)
struct Context {
    storages: std.SlotMap<Storage>,
    metas: std.SlotMap<TensorMeta>,
    tape: Vec<GradNode>,
    grad_enabled: bool,
    rng: RngState,
}

// Copy handle, 64-bit generation-checked raw key from std.SlotMap.Key.raw(k)
// (std.SlotMap.Key<T> itself is not @derive(Copy) in Blood v0.0.22)
@derive(Copy, Eq)
struct Tensor {
    pub key_raw: u64
}

// Stateless, thread-safe compute backend wired via provide { ... }
service Backend {
    fn gemm_f32(...)
    fn conv2d_f32(...)
    fn sdpa_f32(...)
}
```

Benefits of this split:
- Zero mutex overhead on tensor metadata lookup and op recording.
- Zero re-entrancy deadlock risk in composite ops.
- Generation-checked dangling-handle safety via `std.SlotMap`.
- Direct compatibility with `@budget(max_heap_allocs: 0)` verification tests on hot inner loops.

### 2.2 Fluent Method API (No Arithmetic Operator Overloading)

Blood only supports `std.Eq` and `std.Ord` operator traits. Arithmetic expressions use explicit fluent calls such as `ctx.add(a, b)` or `a.add(mut ctx, b)` and `ctx.matmul(a, b)`. This matches Blood idioms and keeps `mut ctx` borrow sites visible for autograd recording.

### 2.3 Enum-Based Zero-Closure Autograd Tape

Blood capturing closures (`fn(T) -> R`) are second-class and cannot be stored inside heap collections. `marrow_autograd` stores a flat `Vec<GradNode>` enum tagged by op kind (`Add`, `Mul`, `MatMul`, `RmsNorm`, `Softmax`, `Conv2d`, `Slice`, `View`, and others) holding only `Copy` `Tensor` keys, saved scalar hyperparameters, and parent node indices.

Execution semantics follow PyTorch `engine.cpp` and `variable.cpp` selectively:
- **Phase 2 core**: Reverse topological pass with incoming edge dependency counts, eager release of saved intermediate buffers when `!retain_graph`, leaf `AccumulateGrad`, and `version_counter` panic/error traps when in-place ops mutate a saved tensor.
- **Deferred until needed**: `CopySlices` view-inplace rebasing, reentrant nested backwards, and `create_graph=True` second-order differentiation.

### 2.4 `Bf16`, SIMD Kernels, and Non-`shareable` BLAS

- Blood has native `f16`, `f32`, and `f64`, with no native `bf16`. `marrow_core` defines `@repr(transparent) struct Bf16 { bits: u16 }` with fast bit-shift widening to and from `f32`.
- Pure-Blood elementwise, norm, and softmax kernels use `std.simd.f32x4`/`f32x8` (including built-in `sqrt` and `fma`) plus the persistent spin-barrier pool proven in `blood-llm`. Transcendentals (`exp`, `log`, `tanh`, `sin`, `cos`) use SIMD polynomial approximations or scalar `std.math` fallbacks.
- `pkg/blas.Blas` is **not** `shareable`, so `std.tasks.par_for` and `par_map` worker closures cannot capture it. Batched GEMM (`bmm`) loops must either run serially relying on OpenBLAS/Accelerate internal threading, use structured `fork`/`all`/`race`, or capture `blas.cblas.Sys` directly (which is `shareable`).
- Because `blood-llm` showed `2.18x` to `5.3x` compute-bound GEMM/prefill gaps without vendor libraries, `marrow_cuda` (`cublasLt`) and `marrow_metal` (`MPS`) are mandatory for competitive training throughput.

### 2.5 `.pt2` Parsing with `std.json.Doc`

`.pt2` serializes `ScalarType` and layout enums as integers (`"dtype": 7`), encodes unions like the `31`-variant `Argument` as externally-tagged single-key JSON objects (`{"as_int": 8}`), and emits nullable fields (`"index": null`). Rather than brittle `@derive(std.Json)` structs (which also tested `0.72x` vs `yyjson` in `blood-benchmarks`), `marrow_io` parses `.pt2` metadata directly with `std.json.Doc`, Blood's zero-copy flat-arena tape DOM.

### 2.6 Scoped Tensor Reclamation and Storage Buffer Pool

Because `Tensor` wraps a `Copy` `std.SlotMap.Key<TensorMeta>`, Blood does not run automatic destructors when intermediate activations leave scope. Without explicit reclamation, a multi-step training loop leaks every intermediate tensor and hits OOM.

`Context` therefore provides two complementary reclamation primitives:
- **Scoped arenas (`ctx.with_scope(...)` and `ctx.end_step(keep)`)**: Reclaim every non-pinned intermediate `TensorMeta` and non-retained `Storage` allocated after the scope watermark while keeping model parameters, optimizer states, and explicitly promoted outputs alive.
- **Size-bucketed `Storage` free-list**: Recycled buffers return to power-of-two size buckets inside `Context` (and `CachingAllocator` on CUDA), eliminating repeated OS malloc/free overhead and enabling `@budget(max_heap_allocs: 0)` steady-state steps.

### 2.7 Extensible `GradNode.Custom`, Hooks, and Deterministic `Philox4x32-10`

- **`GradNode.Custom(CustomOpId)`**: Extends the closed enum autograd tape with a user-registered backward function-pointer table so custom ops (FlashAttention, STE quantization, fused losses) plug in without modifying `marrow_autograd`.
- **Hooks**: Supports tensor `register_hook` plus module `register_forward_hook` and `register_full_backward_hook` via integer hook IDs stored on `TensorMeta` and `Module` metadata.
- **`Philox4x32-10` PRNG**: Provides counter-based deterministic randomness with `get_rng_state`, `set_rng_state`, and `fork_rng` so activation checkpointing replays exact dropout masks during backward recomputation.

## 3. Three Complete CPython/PyTorch-to-Blood Migration Paths

### Path 1: `.pt2` Graph Export + Optional `marrow-aot` (Zero-CPython Execution)

Use this path to migrate existing PyTorch inference models or static forward+backward training graphs out of CPython entirely.

1. Export in Python with explicit selective decompositions (mandatory because bare `torch.export.export()` emits pre-decomposition Training IR such as `aten.linear.default`):

```python
ep = torch.export.export(model, example_inputs)
ep = ep.run_decompositions(decomp_table=marrow_decomp_table)
torch.export.save(ep, "model.pt2")
```

2. Keep high-value fused ops (`aten.linear`, `aten.scaled_dot_product_attention`, `aten.rms_norm`, `aten.silu`) in `marrow_decomp_table` while decomposing every other op to the `193` Core ATen IR ops.
3. Open `model.pt2` in Blood using `pkg/zip`, discovering the dynamic `<archive_stem>/` prefix (`<stem>/models/<name>.json`, `<stem>/data/weights/<name>_weights_config.json`, raw binary `<stem>/data/weights/weight_*` when `use_pickle == false`).
4. Run either through the `marrow_io` graph interpreter or through `marrow-aot`, which emits static `.blood` source compiled with LLVM `-O3 --lto full`.

**Explicit CPython-migration boundary**: Models with Python data-dependent control flow (autoregressive KV-cache decode loops, beam search, dynamic MoE token routing, arbitrary Python custom ops) cannot export as one static graph. Export per-step graphs (`prefill.pt2` and `decode_step.pt2`) driven by a native Blood loop, or rewrite dynamic branches with `torch.cond` and `torch.while_loop` HOPs.

### Path 2: Weights-Only Import (`safetensors` / `GGUF`) + Native `marrow_nn` (Pure-Blood Training)

Use this path for full pure-Blood authoring, fine-tuning, and inference with zero CPython dependency at runtime or training time.

1. Define the architecture in `marrow_nn` with PyTorch-matching dotted `StateDict` keys.
2. Load HuggingFace `safetensors` (via `marrow_io` + `std.json.Doc`) or quantized/float `GGUF` metadata (via `pkg/gguf`).
3. Feed data through `marrow_data` reusing `pkg/parquet`, `pkg/arrow`, `pkg/csv`, `pkg/image`, `pkg/audio`, and community `superintelligenceco/bpe` (replacing Python's `datasets`, `torchvision`, `torchaudio`, and `tiktoken`).
4. Train with `marrow_autograd` plus `marrow_optim` on `marrow_cblas`, `marrow_metal`, or `marrow_cuda`.

### Path 3: Incremental Bridge and Continuous Differential Oracle (`marrow_py` + DLPack)

Use this path during Phases 0 to 4 to verify every op against real PyTorch without copying tensors unnecessarily.

1. Compile `marrow_py` with `blood build --emit cdylib --emit-header marrow.h`.
2. Pass tensors across the C boundary using DLPack structs (`DLManagedTensor`) with zero copy.
3. Run automated forward and backward parity suites comparing `marrow` outputs and gradients against `torch 2.16.0+cpu` (already cached via `uv` on `an-2`) across shapes, non-contiguous strides, broadcasts, and NaN/Inf edges.

## 4. PyTorch-to-Blood Gap and Blocker Matrix

| PyTorch Component | Blood Status Today | Strategy in `marrow` |
| --- | --- | --- |
| `c10::Storage` / `TensorImpl` | `std.SlotMap`, `std.arena.Arena`, `std.soa` available | Build `marrow_core` (`caps: []`, `0 unsafe`) |
| `49` `ScalarType`s | Native `f16`, `f32`, `f64`, ints, `bool` | Add `Bf16` wrapper now. Defer FP8/FP6/FP4/complex/bits |
| `20` ATen backend dirs | CPU + `wasm32` only (`#267` open) | `std.simd` + `marrow_cblas` + `marrow_cuda` + `marrow_metal` |
| `193` Core ATen IR ops | `pkg/blas` covers `12` `f32`/`f64` routines | Tier-0 (~45 ops) in Phase 1, full `193` in Phase 3 |
| `695` `derivatives.yaml` rules | None (`std/tape.blood` is unrelated) | Hand-author enum `GradNode` rules for Core ATen + fused ops |
| `163` `nn.modules` / `144` `F` | None (`pkg/math` is 2D/3D graphics) | Ship high-demand Transformer/CNN/MLP subset first |
| `15` `optim` / `15` schedulers | None | Ship `SGD`, `Adam`, `AdamW`, `Adafactor`, `Muon` + `3` schedulers |
| `DataLoader` / tokenizers | `pkg/arrow`, `parquet`, `csv`, `image`, `audio`, `bpe` | Thin `marrow_data` wrapper (`caps: [Fs, Scheduler]`) |
| `.pt2` / `NativeRT` | `pkg/zip`, `std.json.Doc`, `pkg/gguf` | Build `marrow_io` `.pt2` loader + `marrow-aot` codegen |
| `PyTree` `in_spec`/`out_spec` | Not implemented | Inspect `torch/utils/_pytree.py` (`treespec_loads`) in Phase 3 |
| `torch.distributed` / DDP / FSDP2 | Blood crypto/TLS unaudited | Out of scope for `v0.1.0`. Revisit post-Phase 5 |
| `Copy` `SlotMap` activation lifetime | No automatic Drop on `Copy` keys | Add `ctx.with_scope`/`end_step(keep)` + size-bucketed `Storage` pool |
| Extensible autograd / hooks | Closures non-heap-storable | Add `GradNode.Custom(CustomOpId)` registry + hook IDs |
| HF `tokenizer.json` | Community `bpe` is tiktoken-only | Build pure-Blood `marrow_tokenizer` (BPE, Unigram, WordPiece) |
| `.pt`/`.pth` + resume checkpoints | No pickle in Blood | `.mckpt` bundle + offline Python `marrow-convert` (`weights_only=True`) |
| `torch.linalg` / `polar` (`Muon`) | `pkg/blas` has 12 basic ops only | Add `marrow_linalg` (`norm`, `polar`/Newton-Schulz, LAPACK subset) |
| `torch.fft` / `special` / `distributions` | Scalar `std.math` only | Phase 2 to 3 subset (`rfft`/`irfft`, `erf`/`gammaln`/`logsumexp`, core dists) |
| `torch.nn.utils` / `random` | No `clip_grad_norm_` or Philox | Add `nn.utils` helpers + `Philox4x32-10` replayable RNG |
| CUDA `CachingAllocator` / Graphs / FlexAttn | No native GPU runtime (`#267`) | Build in Phase 4 inside `marrow_cuda` |
| Toolchain on Windows (`an-2`) | Verified working (`D:\tools\blood-0.0.22` + `D:\tools\llvm-21.1.8\bin`) | Complete. Add Mac `v0.0.22` install when running Tier-1 macOS parity |
| Windows LP64 OpenBLAS | Not installed in standard Windows paths on `an-2` | Decide prebuilt OpenBLAS vs pure-Blood AVX2 + CUDA `cublasLt` |
