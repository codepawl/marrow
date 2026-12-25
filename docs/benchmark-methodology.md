# Fair Cross-Framework Benchmark Methodology

This document defines the rules used to compare `marrow` against PyTorch, ONNX Runtime, Apple MLX, and Candle (Rust). Every rule fixes a specific measurement asymmetry found during the internal audit.

## 1. Frozen models, weights, and inputs

Every framework loads `.pt2`, `.onnx`, `.safetensors`, `_input.npy`, and `_ref_out.npy` exported from one frozen PyTorch model instance by `tools/export_competitor_models.py` (`ref_cos = 1.0000000`).

### Inference (`build/competitor_models/`)

| Model | Params | Input | Output | Weights source |
| --- | ---: | --- | --- | --- |
| `bge_small_en_v1_5` | `33,212,160` | `int64` `[1, 128]` | `float32` `[1, 384]` (L2-norm CLS) | Real HF `BAAI/bge-small-en-v1.5` |
| `llama_85m_prefill` | `124,668,672` | `int64` `[1, 128]` | `float32` `[1, 128, 32000]` | Seeded synthetic (`seed=2026`, untied head) |
| `resnet18_224` | `11,689,512` | `float32` `[1, 3, 224, 224]` | `float32` `[1, 1000]` | Seeded synthetic (`seed=2026`) |

### Training (`build/phase10_gate/`)

| Model | Shape | Weights source |
| --- | --- | --- |
| `llama_4l` | `4` layers, `B=4`, `S=64`, `D=256`, `H=4`, `KV=2`, `HD=64`, `FFN=688`, `vocab=1024` | Seeded `.bin` tensors (`seed=7`) |
| `MiniResNet` | `B=16`, `C_in=3`, `C_hid=32`, `32x32`, `10` classes | Seeded `.bin` tensors (`seed=9`) |

## 2. Accuracy gate

A framework timing counts only when its output passes the numerical accuracy gate against the PyTorch `F32` reference (`TF32=OFF`).

- Inference `F32`: `cosine_sim >= 0.9999`.
- Inference `TF32` and `FP16`: `cosine_sim >= 0.999`.
- Training `F32`: initial `loss_diff <= 1e-4` against PyTorch `F32`.

## 3. Dual-timer symmetry

Do not compare a hardware GPU event from one framework against a host wall clock from another framework. Every warm benchmark reports both timers:

- **`host_e2e_ms`**: host wall clock (`perf_counter`, `QueryPerformanceCounter`, or `clock_gettime`) bracketing dispatch, encoding, execution, and device sync.
- **`device_kernel_ms`**: GPU hardware timeline (`cuEventElapsedTime`, `torch.cuda.Event`, or Metal `GPUEndTime - GPUStartTime`) when available. If `MPSGraphExecutable` triggers `commitAndContinue`, `marrow_metal` falls back to step wall clock (`t1 - g_mt_cb_t0`). This avoids trailing sub-CB timings.

## 4. Execution tiers

Label every row with its exact execution tier:

- **Eager**: normal op-by-op dispatch (`pytorch_cuda_eager`, `pytorch_mps`, `mlx_eager`).
- **Compiled or Static Graph**: captured or compiled execution (`marrow_cuda CUDAGraph`, `marrow_metal 1-CB`, `torch.cuda.CUDAGraph`, `ORT CUDA Graph + IOBinding`, `mlx mx.compile`). JSON receipts record this flag as `used_static_graph` (never `used_cuda_graph` on macOS).
- **Native Binary**: standalone binary without Python (`marrow_run`, `candle_rust`).

## 5. Precision parity

Separate `F32 (TF32=OFF)`, `TF32`, and `FP16` into distinct columns. Disable PyTorch TF32 explicitly for `F32` baselines (`allow_tf32 = False`). On inference, `marrow_metal` uses a native `FP16` activation arena (with `F32` internal accumulation). On training, the roofline gate (`min_dim >= 64` and `m*n*k >= 4M` for GEMMs, `ci >= 64 && co >= 64` for Metal Conv2D) routes small shapes to `F32`. Track 2 JSON receipts record `f16_hits`, `f32_hits`, and `effective_precision` (`f32`, `tf32`, `fp16`, or `f32_routed`) so routed `F32` runs are never labeled as `FP16`.

## 6. Fair training step work

In PyTorch `RefLlama`, pre-allocate causal masks and RoPE `cos`/`sin` tables outside the timed loop. Use native `F.scaled_dot_product_attention` so PyTorch is not artificially slowed down. Measure PyTorch in `F32 (TF32=OFF)`, `TF32`, and `AMP FP16` with `GradScaler`. Run `marrow` with `check_inf_nan = false` for `F32`/`TF32`/`FP16` (no mid-step host stall) and `check_inf_nan = true` with `loss_scale = 128.0` for `AMP FP16` using GPU-side conditional AdamW updates. On macOS, `bench_competitors.py` also benchmarks `MLX` NHWC `MiniResNet` training via `bench_mlx_train_resnet()`.

## 7. Fair cold start, Peak RSS, and disk footprint

Every cold-start contestant must perform the same work inside a fresh process:

1. Load real weights from disk (`.pt2`, `.onnx`, or `.safetensors`).
2. Run inference in evaluation mode with autograd disabled.
3. Compute the exact final output (including CLS pooling and L2 normalization for `bge_small_en_v1_5`).
4. Write `output.npy` to disk.

Report cold wall `ms` (median and min across `5` runs), `Peak RSS (MB)`, and runtime disk footprint (`MB`).

## 8. Statistical discipline and provider verification

- Warm benchmarks use `warmup=10` and `iters=30`. Report `median`, `min`, `p95`, and `CV%` using `np.median`.
- If a contestant reports `host_cv_pct > 10.0`, `run_with_cv_guard()` cools down for `3 s` and retries once, recording `retried: true` and `first_cv_pct`.
- Log `session.get_providers()` for ONNX Runtime to prevent silent CPU fallbacks.
- On Apple Silicon, run benchmarks over `ssh` with `caffeinate -dimsu` and insert a brief cooldown between contestants.
