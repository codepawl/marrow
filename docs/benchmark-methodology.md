# Fair Cross-Framework Benchmark Methodology

This document defines the rules used to compare `marrow` against PyTorch, ONNX Runtime, Apple MLX, and Candle (Rust). Every rule fixes a specific measurement asymmetry found during the internal audit.

## 1. Frozen models, weights, and inputs

Every framework loads the exact same weights and inputs for each workload.

### Inference (`build/real_models/` and `build/competitor_models/`)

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
- **`device_kernel_ms`**: GPU hardware timeline (`cuEventElapsedTime`, `torch.cuda.Event`, or Metal `GPUEndTime - GPUStartTime`) when available.

## 4. Execution tiers

Label every row with its exact execution tier:

- **Eager**: normal op-by-op dispatch (`pytorch_cuda_eager`, `pytorch_mps`, `mlx_eager`).
- **Compiled or Static Graph**: captured or compiled execution (`marrow_cuda CUDAGraph`, `marrow_metal 1-CB`, `torch.cuda.CUDAGraph`, `ORT CUDA Graph + IOBinding`, `mlx mx.compile`).
- **Native Binary**: standalone binary without Python (`marrow_run`, `candle_rust`).

## 5. Precision parity

Separate `F32 (TF32=OFF)`, `TF32`, and `FP16` into distinct columns. Disable PyTorch TF32 explicitly for `F32` baselines (`allow_tf32 = False`). Note that `marrow` currently uses pseudo-FP16 (casting `F32` activations to `F16` around each GEMM and back to `F32`).

## 6. Fair training step work

In PyTorch `RefLlama`, pre-allocate causal masks and RoPE `cos`/`sin` tables outside the timed loop. Use native `F.scaled_dot_product_attention` so PyTorch is not artificially slowed down. Measure PyTorch in `F32 (TF32=OFF)`, `TF32`, and `AMP FP16` with `GradScaler`.

## 7. Fair cold start, Peak RSS, and disk footprint

Every cold-start contestant must perform the same work inside a fresh process:

1. Load real weights from disk (`.pt2`, `.onnx`, or `.safetensors`).
2. Run inference in evaluation mode with autograd disabled.
3. Compute the exact final output (including CLS pooling and L2 normalization for `bge_small_en_v1_5`).
4. Write `output.npy` to disk.

Report cold wall `ms` (median and min across `5` runs), `Peak RSS (MB)`, and runtime disk footprint (`MB`).

## 8. Statistical discipline and provider verification

- Warm benchmarks use `warmup=10` and `iters=30`. Report `median`, `min`, `p95`, and `CV%` using `np.median`.
- Log `session.get_providers()` for ONNX Runtime to prevent silent CPU fallbacks.
- On Apple Silicon, run benchmarks over `ssh` with `caffeinate` when possible and insert a brief cooldown between contestants.
