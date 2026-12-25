# Competitor Benchmark Results and Bottleneck Backlog (Phase 12)

Fair cross-framework baseline measured on **Windows 11 RTX 3060 12 GB** (`results/competitor-benchmarks-pc.json`) and **macOS 27.3.1 Apple M5** (`results/competitor-benchmarks-macos.json`) following `docs/benchmark-methodology.md` (`warmup=10`, `iters=30`, `cold-runs=5`, dual timers).

## Methodology notes and caveats

- **Weights parity**: `bge_small_en_v1_5` uses identical real Hugging Face weights (`BAAI/bge-small-en-v1.5`) across every framework including `.pt2` (`cos=1.0000000`). For `llama_85m_prefill` and `resnet18_224`, `seed=2026` regenerated different weights from the saved `.pt2` files. All competitor frameworks share one frozen export. `marrow` runs the same architecture and shapes against `.pt2`.
- **Accuracy gate**: Every Track 1 warm inference row passed its accuracy gate (`cosine_sim >= 0.9999` for `F32`, `>= 0.999` for `TF32`/`FP16`).
- **Windows `torch.compile`**: Skipped on RTX 3060 because Triton is unavailable on this Windows environment (`torch 2.11.0+cu128`).
- **ONNX Runtime `CoreMLExecutionProvider` partitioning**: Reported from ORT profiling so CPU fallback is never hidden. `bge_small_en_v1_5` and `resnet18_224` ran `40/40` partitions on CoreML. `llama_85m_prefill` ran `520` CoreML / `960` CPU partitions due to explicit opset-17 `RMSNorm` decomposition.
- **P0 correctness flag**: `marrow_cuda_train_f32` on `llama_4l` failed determinism across runs (`loss0`: `7.308320`, `7.306745`, `7.306042` vs ground truth `7.307084`). All other frameworks including `marrow_metal` matched `7.307084` to 7 digits.

## Track 1: Warm Inference (`warmup=10`, `iters=30`)

Values are `host_med_ms` / `dev_med_ms` (where hardware GPU event timers exist). Lower is better.

### Windows RTX 3060 12 GB

| Contestant | Tier | Precision | `bge_small_en_v1_5` (ms) | `llama_85m_prefill` (ms) | `resnet18_224` (ms) |
| --- | --- | --- | ---: | ---: | ---: |
| `pytorch_cuda_graph` | Static graph | FP16 | **0.79 / 0.77** | **2.57 / 2.35** | 0.98 / 0.93 |
| `ort_cuda_graph` | Static graph | FP16 | 1.18 | 3.31 | **0.94** |
| `pytorch_cuda_graph` | Static graph | TF32 | 1.75 / 1.51 | 4.58 / 4.44 | 1.16 / 1.14 |
| `ort_cuda_graph` | Static graph | F32 | 2.08 | 4.66 | 1.49 |
| `pytorch_cuda_graph` | Static graph | F32 | 2.21 / 1.98 | 6.62 / 6.25 | 1.70 / 1.48 |
| `marrow_cuda_graph` | Static graph | FP16 | 2.73 / 2.49 | 5.06 / 5.03 | 1.42 / 1.29 |
| `marrow_cuda_graph` | Static graph | TF32 | 3.09 / 2.85 | 6.73 / 6.50 | 1.32 / 1.21 |
| `marrow_cuda_graph` | Static graph | F32 | 3.84 / 3.54 | 8.53 / 8.28 | 1.64 / 1.63 |
| `pytorch_cuda_eager` | Eager | FP16 | 3.41 / 3.38 | 5.77 / 5.74 | 2.13 / 2.10 |
| `pytorch_cuda_eager` | Eager | TF32 | 4.74 / 4.71 | 6.08 / 6.05 | 2.96 / 2.76 |
| `pytorch_cuda_eager` | Eager | F32 | 2.83 / 2.74 | 7.78 / 7.75 | 2.25 / 2.01 |
| `ort_cpu` | Compiled CPU | F32 | 9.72 | 27.44 | 4.50 |
| `pytorch_cpu` | Eager CPU | F32 | 12.27 | 46.70 | 10.45 |

### macOS Apple M5

| Contestant | Tier | Precision | `bge_small_en_v1_5` (ms) | `llama_85m_prefill` (ms) | `resnet18_224` (ms) |
| --- | --- | --- | ---: | ---: | ---: |
| `ort_coreml` | Compiled | FP16 | **1.68** (40/40 CoreML) | 11.05 (520/1480 CoreML) | **0.62** (40/40 CoreML) |
| `pytorch_mps_eager` | Eager | FP16 | 2.04 | **4.75** | 2.27 |
| `mlx_eager` | Eager | FP16 | 2.91 | 5.09 | 5.34 |
| `pytorch_mps_eager` | Eager | F32 | 2.95 | 10.66 | 3.55 |
| `mlx_compile` | Compiled | F32 | 3.10 | 6.57 | 3.52 |
| `mlx_compile` | Compiled | FP16 | 3.51 | 9.75 | 3.25 |
| `ort_coreml` | Compiled | F32 | 3.38 (40/40 CoreML) | 15.65 (520/1480 CoreML) | 2.18 (40/40 CoreML) |
| `mlx_eager` | Eager | F32 | 5.62 | 6.24 | 5.71 |
| `marrow_metal_graph` | Static graph | FP16 | 8.34 / 3.74 | 13.04 / 7.87 | 6.55 / 5.78 |
| `marrow_metal_graph` | Static graph | F32 | 9.00 / 4.37 | 17.61 / 12.52 | 6.57 / 5.71 |
| `candle_metal` | Native binary | FP16 | 8.48 | 22.31 | 12.29 |
| `candle_metal` | Native binary | F32 | 8.41 | 22.77 | 12.53 |
| `ort_cpu` | Compiled CPU | F32 | 7.48 | 22.76 | 4.23 |
| `pytorch_cpu` | Eager CPU | F32 | 9.00 | 28.61 | 6.40 |
| `candle_cpu` | Native binary | F32 | 57.88 | 111.28 | 38.57 |

Key observation: `marrow_metal_graph` beat `candle_metal` on all three warm models (both host wall clock and GPU timer). However, dual timers exposed a hidden `+4.60 ms` (`bge`) to `+5.17 ms` (`llama`) CPU encoding tax inside `mmg_encode_all`.

## Track 2: Native GPU Training (`warmup=10`, `iters=30`)

Values are `host_med_ms` / `dev_med_ms`. Exact saved `.bin` weights from `build/phase10_gate/`.

| Platform | Contestant | Precision | `llama_4l` (ms) | `llama_4l` `loss0` | `resnet_mini` (ms) | `resnet_mini` `loss0` |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| RTX 3060 | `marrow_cuda_train` | TF32 | 5.98 / 5.89* | 7.308076* | 4.55 / 4.54 | 2.650770 |
| RTX 3060 | `marrow_cuda_train` | FP16 | 6.09 / 6.07* | 7.309202* | 5.26 / 5.24 | 2.650710 |
| RTX 3060 | `marrow_cuda_train` | F32 | 6.37 / 6.34* | 7.308320* | 4.98 / 4.96 | 2.650772 |
| RTX 3060 | `pytorch_cuda_train` | F32 | 10.81 / 10.68 | 7.307084 | **1.93 / 1.87** | 2.650772 |
| RTX 3060 | `pytorch_cuda_train` | TF32 | 11.02 / 10.98 | 7.307072 | 2.01 / 1.94 | 2.650770 |
| RTX 3060 | `pytorch_cuda_train` | AMP FP16 | 12.72 / 12.65 | 7.307022 | 2.47 / 2.44 | 2.650635 |
| Apple M5 | `mlx_metal_train` | FP16 | **2.40** | 7.307286 | n/a | n/a |
| Apple M5 | `mlx_metal_train` | F32 | 3.16 | 7.306738 | n/a | n/a |
| Apple M5 | `pytorch_mps_train` | AMP FP16 | 5.12 | 7.307068 | 2.38 | 2.650635 |
| Apple M5 | `pytorch_mps_train` | F32 | 5.30 | 7.307084 | **2.36** | 2.650772 |
| Apple M5 | `marrow_metal_train` | FP16 | 10.54 / 7.78 | 7.307070 | 8.01 / 7.34 | 2.650708 |
| Apple M5 | `marrow_metal_train` | F32 | 10.78 / 7.95 | 7.307084 | 6.72 / 6.07 | 2.650772 |

`*` Flagged by P0 non-deterministic CUDA shared-memory race below. `marrow_cuda_train` is `1.70x` to `2.09x` faster than eager PyTorch CUDA on small 4-layer Llama steps, but `2.58x` slower on `resnet_mini`. On Apple M5, `marrow_metal_train` trails PyTorch MPS by `2.1x` and compiled MLX by `4.4x` on `llama_4l`. On `resnet_mini`, it trails PyTorch MPS by `2.85x`.

## Track 3: Fair Cold-Start, Peak RSS, and Disk Footprint (`runs=5`)

Every process loads real weights from disk, runs eval/`inference_mode`, computes final outputs (including BGE CLS + L2 norm), and writes `output.npy`.

### Runtime disk footprint

- **Windows RTX 3060**: `marrow_run` **`0.98 MB`** vs `onnxruntime` `226.49 MB` (`231x`) vs `torch` `4,197.90 MB` (`4,284x`).
- **macOS Apple M5**: `marrow_run` **`0.90 MB`** vs `candle_bench` `3.73 MB` (`4.1x`) vs `onnxruntime` `79.42 MB` (`88x`) vs `torch` `523.20 MB` (`581x`).

### Cold-start latency and Peak RSS

| Platform | Model | Contestant | Cold median (ms) | Cold min (ms) | Peak RSS median (MB) |
| --- | --- | --- | ---: | ---: | ---: |
| PC | `resnet18_224` | `ort_cpu` | **243.00** | 236.12 | 173.24 |
| PC | `resnet18_224` | `marrow_run_cpu` | 343.09 | 341.88 | **148.70** |
| PC | `resnet18_224` | `pytorch_cpu` | 1,390.17 | 1,337.40 | 584.52 |
| PC | `bge_small_en_v1_5` | `ort_cpu` | **338.97** | 333.22 | **230.40** |
| PC | `bge_small_en_v1_5` | `marrow_run_cpu` | 503.11 | 499.52 | 392.38 |
| PC | `bge_small_en_v1_5` | `pytorch_cpu` | 1,515.53 | 1,470.19 | 748.83 |
| Mac | `resnet18_224` | `candle_metal` | **54.41** | 54.14 | 123.75 |
| Mac | `resnet18_224` | `candle_cpu` | 59.18 | 57.93 | 143.83 |
| Mac | `resnet18_224` | `mlx_metal` | 108.09 | 105.55 | **111.91** |
| Mac | `resnet18_224` | `ort_cpu` | 122.43 | 121.43 | 193.61 |
| Mac | `resnet18_224` | `marrow_run_cpu` | 249.05 | 248.43 | 184.34 |
| Mac | `resnet18_224` | `pytorch_cpu` | 504.69 | 496.35 | 301.91 |
| Mac | `bge_small_en_v1_5` | `candle_metal` | **68.16** | 63.29 | 286.42 |
| Mac | `bge_small_en_v1_5` | `candle_cpu` | 88.64 | 85.81 | 272.59 |
| Mac | `bge_small_en_v1_5` | `mlx_metal` | 108.74 | 107.90 | **195.30** |
| Mac | `bge_small_en_v1_5` | `ort_cpu` | 118.76 | 117.34 | 236.39 |
| Mac | `bge_small_en_v1_5` | `marrow_run_cpu` | 432.60 | 430.90 | 468.28 |
| Mac | `bge_small_en_v1_5` | `pytorch_cpu` | 586.82 | 585.90 | 461.89 |

## Ranked Bottleneck Backlog (for Phase 13)

### P0: Non-deterministic shared-memory race in CUDA training kernels

- **Symptom**: `marrow_cuda_train_f32` `llama_4l` varied across 3 runs (`7.308320`, `7.306745`, `7.306042`). Ground truth is `7.307084` across PyTorch and `marrow_metal`.
- **Root cause**: `pkg/marrow_cuda/kernels/train_ops.cu:476-489` (`t_sdpa_fwd`) misses `__syncthreads()` after reading `smem[0]`. Warp 0 overwrites `smem[0]` before warp 1 reads it. Audit `t_sdpa_bwd_dq` (`573-582`), `t_sdpa_bwd_dkv` (`656-665`), `t_layernorm_fwd` (`209-215`), `t_batchnorm_fwd` (`306-314`), and `t_ce_fwd_bwd` (`869-874`).
- **Fix**: Insert `__syncthreads()` before every `smem` reuse. Rebuild `marrow_cuda_train_ops.cubin`. Add a multi-run `HD=64` determinism test.

### P1: Apple M5 inference `+4.6 ms` to `+5.2 ms` CPU ObjC encode tax

- **Gap**: `marrow_metal_graph_fp16` spends `4.60 ms` encoding `bge` (`8.34` vs `3.74 ms`) and `5.17 ms` on `llama`. It trails PyTorch MPS by `4.1x` and ORT CoreML by `5.0x`.
- **Root cause**: `pkg/marrow_metal/metal_shim.m:2346-2395` (`mmg_encode_all` SDPA path) allocates 4 fresh ObjC `MPSMatrix` objects per head per layer (`576` allocs, `288` matmuls, `144` switches).
- **Fix**: Fuse attention into one Metal FlashAttention dispatch per layer. Pre-allocate and cache remaining `MPSMatrix` descriptors at compile time.

### P1: Apple M5 training `2.1x` to `4.4x` behind PyTorch MPS and MLX

- **Gap**: `marrow_metal_train_fp16` `llama_4l` is `10.54 ms` host / `7.78 ms` dev vs MLX `2.40 ms` and PyTorch MPS `5.12 ms`. Host overhead alone adds `+2.76 ms`.
- **Root cause**: `pkg/marrow_metal/metal_shim.m:3668-3688` allocates `MPSMatrixDescriptor`, `MPSMatrix`, and `MPSMatrixMultiplication` on every GEMM. Pseudo-FP16 casts and unfused backward kernels add extra cost.
- **Fix**: Cache `MPSMatrixMultiplication` and descriptors by shape, transpose, and dtype. Batch compatible Metal training ops into fewer encoders.

### P1: Pseudo-FP16 cast tax and missing native FP16 / FlashAttention in CUDA and Metal graphs

- **Gap**: On RTX 3060, `marrow_cuda_graph_fp16` trails `pytorch_cuda_graph_fp16` by `3.45x` on `bge` (`2.73` vs `0.79 ms`) and `1.97x` on `llama` (`5.06` vs `2.57 ms`).
- **Root cause**: `pkg/marrow_cuda/cuda_shim.c:1197-1202` and `2227-2258` keep activations in `F32` and cast around GEMMs. Conv2D (`d_b16 == 0`) and `beta != 0` fall back to `TF32`/`F32`. SDPA loops per head in `F32`.
- **Fix**: Add a native `FP16` activation arena with `FP16` elementwise, norm, bias, and FlashAttention kernels. Add an `FP16` Conv2D path.

### P1: Naive `im2col`/`col2im` and unfused Conv/BN/ReLU on CUDA and Metal

- **Gap**: `resnet_mini` training trails PyTorch CUDA (`4.98` vs `1.93 ms`) and PyTorch MPS (`6.72` vs `2.36 ms`). `resnet18_224` on Mac trails CoreML (`0.62 ms`) and PyTorch MPS (`2.27 ms`).
- **Root cause**: Explicit `im2col`/`col2im` plus separate BN and ReLU kernels run on every block. No Conv+BN folding or cuDNN/MPSGraph Conv2D dispatch exists.
- **Fix**: Fold Conv+BN weights during graph lowering. Fuse bias and ReLU into epilogues. Benchmark `FP16` Conv2D and optional `MPSGraph`/cuDNN Conv.

### P2: Cold-start latency and `3.1x` to `3.7x` Peak RSS amplification in `marrow_run`

- **Gap**: `marrow_run` is `0.90` to `0.98 MB`. Yet on `bge`, it takes `503 ms` / `392 MB` RSS (PC) and `433 ms` / `468 MB` RSS (Mac). By contrast, `candle_metal` takes `68 ms` / `286 MB` and `ort_cpu` takes `119 ms` / `236 MB`.
- **Root cause**: `tools/marrow_run/main.blood:72-79` and `pkg/marrow_io/pt2.blood:340` keep `archive_bytes` live while copying tensor payloads (`~3x` RAM). Execution stays on single-threaded `CpuSimd` without Windows BLAS or GPU flags.
- **Fix**: Free `archive_bytes` right after extraction (or mmap `.pt2` weights directly). Add `--device auto|cpu|cuda|metal` on `marrow_run` plus multi-threaded CPU execution.

### P2: Missing capabilities vs competitors (post-Phase 13 / `v0.3.0`)

- **Quantized inference** (`INT8`/`INT4` weight-only GEMM) for LLM memory bandwidth.
- **GPU-resident KV-cache decode loop** for autoregressive token generation.
- **Operator fusion pass** (RMSNorm/LayerNorm + Linear, bias + GELU/SiLU/ReLU, QKV projection fusion).
- **Windows multi-threaded BLAS** backend (or parallel tiled SIMD GEMM inside `marrow_core`).

## Phase 13 Before/After Verification

Phase 13 fixed the P0 CUDA shared-memory race and added GQA-folded batched SDPA on CUDA and Metal. It also added mixed-precision GEMM and descriptor caches, safe-alias Conv2D plus BatchNorm folding, and a roofline `min(m, n, k) >= 64` FP16 gate.

All accuracy checks passed (`67/67` tests, `15/15` Phase 9 checks, Phase 10 `LEAK_OK`, and `parity_pass=True` across every Track 1 row). On CUDA `llama_4l`, `loss0` became deterministic (`7.307083`, `HD=64` spread `4.80e-07` in Phase 10).

### RTX 3060 (Windows) Phase 12 (`c4614b4`) to Phase 13

Values are `host_med_ms` (`dev_med_ms` in parentheses). Lower is better.

| Track | Workload | Precision | Phase 12 (ms) | Phase 13 (ms) | Delta |
| --- | --- | --- | ---: | ---: | ---: |
| Track 1 | `bge_small_en_v1_5` | F32 | `3.84` (`3.54`) | `2.50` (`2.49`) | `-34.8%` |
| Track 1 | `bge_small_en_v1_5` | TF32 | `3.09` (`2.85`) | `1.97` (`1.76`) | `-36.4%` |
| Track 1 | `bge_small_en_v1_5` | FP16 | `2.73` (`2.49`) | `1.29` (`1.27`) | `-52.8%` |
| Track 1 | `llama_85m_prefill` | F32 | `8.53` (`8.28`) | `6.74` (`6.71`) | `-21.0%` |
| Track 1 | `llama_85m_prefill` | TF32 | `6.73` (`6.50`) | `5.41` (`5.38`) | `-19.7%` |
| Track 1 | `llama_85m_prefill` | FP16 | `5.06` (`5.03`) | `3.57` (`3.54`) | `-29.5%` |
| Track 1 | `resnet18_224` | F32 | `1.64` (`1.63`) | `1.64` (`1.62`) | `0.0%` |
| Track 1 | `resnet18_224` | TF32 | `1.32` (`1.21`) | `1.23` (`1.22`) | `-7.2%` |
| Track 1 | `resnet18_224` | FP16 | `1.42` (`1.29`) | `1.39` (`1.36`) | `-1.9%` |
| Track 2 | `llama_4l` | F32 | `6.37` (`6.34`)* | `5.95` (`5.91`) | `-6.6%` |
| Track 2 | `llama_4l` | TF32 | `5.98` (`5.89`)* | `5.77` (`5.74`) | `-3.5%` |
| Track 2 | `llama_4l` | FP16 | `6.09` (`6.07`)* | `6.09` (`6.07`) | `0.0%` |
| Track 2 | `resnet_mini` | F32 | `4.98` (`4.96`) | `4.29` (`4.27`) | `-13.8%` |
| Track 2 | `resnet_mini` | TF32 | `4.55` (`4.54`) | `4.52` (`4.47`) | `-0.7%` |
| Track 2 | `resnet_mini` | FP16 | `5.26` (`5.24`) | `4.16` (`4.15`) | `-20.9%` |

### Apple M5 (macOS) Phase 12 (`c4614b4`) to Phase 13

| Track | Workload | Precision | Phase 12 (ms) | Phase 13 (ms) | Delta |
| --- | --- | --- | ---: | ---: | ---: |
| Track 1 | `bge_small_en_v1_5` | F32 | `9.00` (`4.37`) | `7.66` (`5.57`) | `-14.9%` |
| Track 1 | `bge_small_en_v1_5` | FP16 | `8.34` (`3.74`) | `6.17` (`4.16`) | `-26.0%` |
| Track 1 | `llama_85m_prefill` | F32 | `17.61` (`12.52`) | `14.07` (`12.18`) | `-20.1%` |
| Track 1 | `llama_85m_prefill` | FP16 | `13.04` (`7.87`) | `9.33` (`7.29`) | `-28.4%` |
| Track 1 | `resnet18_224` | F32 | `6.57` (`5.71`) | `6.78` (`5.95`) | `+3.3%` |
| Track 1 | `resnet18_224` | FP16 | `6.55` (`5.78`) | `6.49` (`5.73`) | `-0.9%` |
| Track 2 | `llama_4l` | F32 | `10.78` (`7.95`) | `9.73` (`7.74`) | `-9.7%` |
| Track 2 | `llama_4l` | FP16 | `10.54` (`7.78`) | `8.55` (`6.99`) | `-18.8%` |
| Track 2 | `resnet_mini` | F32 | `6.72` (`6.07`) | `6.54` (`6.05`) | `-2.6%` |
| Track 2 | `resnet_mini` | FP16 | `8.01` (`7.34`) | `6.50` (`6.01`) | `-18.8%` |

### Remaining gaps against competitors

- On RTX 3060 FP16 inference, `pytorch_cuda_graph` (`0.77 ms` on `bge`, `2.43 ms` on `llama`, `1.03 ms` on `resnet18`) and `ort_cuda_graph` (`1.11 ms`, `2.93 ms`, `0.97 ms`) remain faster than `marrow_cuda_graph` (`1.29 ms`, `3.57 ms`, `1.39 ms`).
- On Apple M5 inference, `ort_coreml` FP16 (`1.60 ms` on `bge`, `0.62 ms` on `resnet18`), `pytorch_mps_eager` FP16 (`3.58 ms`, `4.76 ms`, `2.31 ms`), and `mlx_compile` remain ahead. `marrow_metal_graph` beats `candle_metal` across all three models (`6.17` vs `8.53 ms`, `9.33` vs `23.18 ms`, `6.49` vs `12.32 ms`).
- On `resnet_mini` training, `marrow` trails eager PyTorch F32 (`4.29` vs `1.94 ms` CUDA, `6.54` vs `2.35 ms` Metal).
- On `marrow_run` Track 3 cold start, binary size is `1.34 MB` (PC) and `1.20 MB` (Mac). Peak RSS on `bge` stays `392 MB` (PC) and `469 MB` (Mac) because `Pt2Program.load` holds the archive and extracted tensors simultaneously. Streaming `.pt2` loading is deferred to `v0.3.0`.
### Post-`v0.2.0` Fairness + Metal/CUDA Pass Update

Resolved since Phase 13:

- **Shared frozen weights export**: `tools/export_competitor_models.py` now exports `.pt2`, `.onnx`, `.safetensors`, `_input.npy`, and `_ref_out.npy` from one frozen model instance (`ref_cos = 1.0000000`).
- **Benchmark fairness & honesty**: renamed `used_cuda_graph` to `used_static_graph`, added `run_with_cv_guard()`, added `bench_mlx_train_resnet()`, added `check_inf_nan` symmetry (`AMP FP16` vs `F32`/`TF32`/`FP16`), and added `effective_precision` (`f16_hits` / `f32_hits`).
- **Metal M1/M2/M3**: added single-CB training, GPU-side AdamW, native `FP16` arenas, fused `bias+act`, and `SiLU*Mul`. Added cached `MPSGraphExecutable` Conv2D, roofline gating, and `commitAndContinue` wall-clock fallback (`resnet18_224` FP16 dropped `6.49 -> 3.63 ms`).
- **CUDA NHWC training and graph fusions**: `llama_4l` TF32 dropped `5.77 -> 4.84 ms` and FP16 dropped `6.09 -> 5.09 ms`. `MiniResNet` dropped `4.29 -> 3.02 ms` F32 and `4.52 -> 2.81 ms` TF32 via Welford BN and gather `col2im`. `CUDAGraph` added fused `bias+act` and `SiLU*Mul` (`phase9` `17/17 PASS`, `graph=1`).
- **Remaining gaps**: streaming `.pt2` loader for `marrow_run` RSS, multi-threaded Windows BLAS, and quantized `INT8`/`INT4` inference. Small convs still use `F32` training tensors.

- Mac note: `~/.local/bin/python3.12` is a broken recursive stub on the Mac host. Benchmarks ran cleanly via `build/bench_venv_mac/bin/python`.
