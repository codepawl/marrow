# Benchmarks and Verification Receipts

Every number on this page comes directly from committed JSON receipts in [results/](../results/). Cross-framework runs follow [benchmark-methodology.md](benchmark-methodology.md) (`warmup=10`, `iters=30`, `cold-runs=5`, dual host and device timers).

## Cross-framework inference (Track 1)

Sources: [competitor-benchmarks-pc.json](../results/competitor-benchmarks-pc.json) and [competitor-benchmarks-macos.json](../results/competitor-benchmarks-macos.json). Every row passed its cosine parity gate (`>= 0.9999` F32, `>= 0.999` TF32/FP16). Values show `host_med_ms` (`dev_med_ms` in parentheses where available).

### RTX 3060 12 GB (Windows 11)

| Contestant | Tier | Precision | `bge_small_en_v1_5` (ms) | `llama_85m_prefill` (ms) | `resnet18_224` (ms) |
| --- | --- | --- | ---: | ---: | ---: |
| `pytorch_cuda_graph` | Static graph | FP16 | `0.77` (`0.73`) | `2.43` (`2.36`) | `1.03` (`1.00`) |
| `ort_cuda_graph` | Static graph | FP16 | `1.11` | `2.93` | `0.97` |
| `marrow_cuda_graph` | Static graph | FP16 | `1.29` (`1.27`) | `3.57` (`3.54`) | `1.39` (`1.36`) |
| `pytorch_cuda_graph` | Static graph | TF32 | `1.44` (`1.41`) | `4.23` (`4.16`) | `1.25` (`1.22`) |
| `marrow_cuda_graph` | Static graph | TF32 | `1.97` (`1.76`) | `5.41` (`5.38`) | `1.23` (`1.22`) |
| `ort_cuda_graph` | Static graph | F32 | `1.93` | `4.44` | `1.26` |
| `pytorch_cuda_graph` | Static graph | F32 | `2.20` (`2.15`) | `6.00` (`5.93`) | `1.66` (`1.57`) |
| `marrow_cuda_graph` | Static graph | F32 | `2.50` (`2.49`) | `6.74` (`6.71`) | `1.64` (`1.62`) |
| `pytorch_cuda_eager` | Eager | FP16 | `3.74` (`3.72`) | `7.49` (`7.46`) | `2.57` (`2.53`) |
| `ort_cpu` | Compiled CPU | F32 | `10.44` | `35.11` | `4.19` |
| `pytorch_cpu` | Eager CPU | F32 | `17.45` | `49.08` | `12.02` |

### Apple M5 (macOS 27.3.1, ARM64)

| Contestant | Tier | Precision | `bge_small_en_v1_5` (ms) | `llama_85m_prefill` (ms) | `resnet18_224` (ms) |
| --- | --- | --- | ---: | ---: | ---: |
| `ort_coreml` | Compiled | FP16 | `1.60` | `11.01` | `0.62` |
| `pytorch_mps_eager` | Eager | FP16 | `3.58` | `4.76` | `2.31` |
| `pytorch_mps_eager` | Eager | F32 | `4.76` | `10.80` | `2.24` |
| `mlx_compile` | Compiled | FP16 | `7.00` | `10.39` | `8.13` |
| `mlx_compile` | Compiled | F32 | `8.17` | `8.15` | `5.04` |
| `marrow_metal_graph` | Static graph | FP16 | `6.17` (`4.16`) | `9.33` (`7.29`) | `6.49` (`5.73`) |
| `marrow_metal_graph` | Static graph | F32 | `7.66` (`5.57`) | `14.07` (`12.18`) | `6.78` (`5.95`) |
| `candle_metal` | Native binary | FP16 | `8.53` | `23.18` | `12.32` |
| `candle_metal` | Native binary | F32 | `8.54` | `22.68` | `12.50` |
| `ort_cpu` | Compiled CPU | F32 | `7.44` | `22.59` | `4.17` |
| `pytorch_cpu` | Eager CPU | F32 | `8.56` | `28.05` | `6.30` |
| `candle_cpu` | Native binary | F32 | `58.16` | `112.79` | `38.40` |

## Cross-framework GPU training (Track 2)

Models: `llama_4l` (`4` layers, `B=4`, `S=64`, `D=256`, `H=4`, `KV=2`, `FFN=688`, `vocab=1024`) and `MiniResNet` (`N=16`, `C=32`, `32x32`, `10` classes). Each step runs forward, cross-entropy, backward, and `AdamW` on device.

| Platform | Contestant | Precision | `llama_4l` (ms) | `llama_4l` `loss0` | `MiniResNet` (ms) | `MiniResNet` `loss0` |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| RTX 3060 | `marrow_cuda_train` | F32 | `5.95` (`5.91`) | `7.307083` | `4.29` (`4.27`) | `2.650773` |
| RTX 3060 | `marrow_cuda_train` | TF32 | `5.77` (`5.74`) | `7.307086` | `4.52` (`4.47`) | `2.650771` |
| RTX 3060 | `marrow_cuda_train` | FP16 | `6.09` (`6.07`) | `7.307043` | `4.16` (`4.15`) | `2.650770` |
| RTX 3060 | `pytorch_cuda_train` | F32 | `11.32` | `7.307084` | `1.94` | `2.650772` |
| RTX 3060 | `pytorch_cuda_train` | TF32 | `11.06` | `7.307072` | `2.09` | `2.650770` |
| RTX 3060 | `pytorch_cuda_train` | AMP FP16 | `13.91` | `7.307022` | `3.30` | `2.650635` |
| Apple M5 | `mlx_metal_train` | FP16 | `2.33` | `7.307286` | n/a | n/a |
| Apple M5 | `mlx_metal_train` | F32 | `3.15` | `7.306738` | n/a | n/a |
| Apple M5 | `pytorch_mps_train` | AMP FP16 | `5.16` | `7.307068` | `2.37` | `2.650635` |
| Apple M5 | `pytorch_mps_train` | F32 | `5.27` | `7.307084` | `2.35` | `2.650772` |
| Apple M5 | `marrow_metal_train` | FP16 | `8.55` (`6.99`) | `7.307068` | `6.50` (`6.01`) | `2.650772` |
| Apple M5 | `marrow_metal_train` | F32 | `9.73` (`7.74`) | `7.307084` | `6.54` (`6.05`) | `2.650772` |

Both platforms report `LEAK_OK base=0 after=1`, deterministic `HD=64` attention (`spread=4.8e-07` CUDA, `1.43e-06` Metal), and `AMP` FP16 infinity-skip verification (`scale: 128 -> 64`).

## Cold start, peak RSS, and binary size (Track 3)

Every process loads weights from disk, runs evaluation, and writes `output.npy`.

| Platform | Binary Footprint | Model | `marrow_run` ms (RSS MB) | `ort_cpu` ms (RSS MB) | `pytorch_cpu` ms (RSS MB) | `candle_metal` ms (RSS MB) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Windows x64 | `marrow_run` `1.34 MB` | `resnet18_224` | `357.51` (`148.67`) | `258.78` (`173.56`) | `1,432.78` (`584.52`) | n/a |
| Windows x64 | `torch` `4,197.92 MB` | `bge_small_en_v1_5` | `520.79` (`391.91`) | `368.63` (`230.42`) | `1,681.75` (`749.25`) | n/a |
| macOS ARM64 | `marrow_run` `1.20 MB` | `resnet18_224` | `253.25` (`184.58`) | `128.33` (`193.52`) | `501.68` (`301.97`) | `56.85` (`123.80`) |
| macOS ARM64 | `candle_bench` `3.73 MB` | `bge_small_en_v1_5` | `439.02` (`468.55`) | `121.60` (`236.39`) | `590.30` (`461.83`) | `81.20` (`286.47`) |

Runtime disk footprints on macOS are `1.20 MB` (`marrow_run`), `3.73 MB` (`candle_bench`), `79.42 MB` (`onnxruntime`), and `526.50 MB` (`torch`). On Windows, footprints are `1.34 MB` (`marrow_run`), `226.49 MB` (`onnxruntime`), and `4,197.92 MB` (`torch`).

## Recent speedup delta (Phase 12 to Phase 13)

Key `host_med_ms` improvements come from CUDA barrier fixes, batched GQA SDPA, descriptor caching, Conv2D-BN folding, and roofline GEMM gating. Full tables live in [competitor-bottleneck-backlog.md](../results/competitor-bottleneck-backlog.md).

| Platform | Workload | Precision | Before (ms) | After (ms) | Change |
| --- | --- | --- | ---: | ---: | ---: |
| RTX 3060 | `bge_small_en_v1_5` | FP16 | `2.73` | `1.29` | `-52.8%` |
| RTX 3060 | `llama_85m_prefill` | FP16 | `5.06` | `3.57` | `-29.5%` |
| RTX 3060 | `resnet18_224` | TF32 | `1.32` | `1.23` | `-7.2%` |
| RTX 3060 | `llama_4l` train | F32 | `6.37` | `5.95` | `-6.6%` |
| RTX 3060 | `MiniResNet` train | FP16 | `5.26` | `4.16` | `-20.9%` |
| Apple M5 | `bge_small_en_v1_5` | FP16 | `8.34` | `6.17` | `-26.0%` |
| Apple M5 | `llama_85m_prefill` | FP16 | `13.04` | `9.33` | `-28.4%` |
| Apple M5 | `llama_4l` train | FP16 | `10.54` | `8.55` | `-18.8%` |
| Apple M5 | `MiniResNet` train | FP16 | `8.01` | `6.50` | `-18.8%` |

## Persistent graph sessions (`.pt2` compile-once, run-twice)

Sources: [phase9-pt2-aot-gpu-pc.json](../results/phase9-pt2-aot-gpu-pc.json) and [phase9-pt2-aot-gpu-macos.json](../results/phase9-pt2-aot-gpu-macos.json).

| Model | RTX 3060 Run A / B (ms) | RTX 3060 Max Diff | Apple M5 Run A / B (ms) | Apple M5 Max Diff |
| --- | ---: | ---: | ---: | ---: |
| `convnext` | `0.251 / 0.155` | `4.84e-08` | `0.600 / 0.601` | `2.98e-08` |
| `unet` | `0.149 / 0.067` | `1.07e-06` | `0.381 / 0.376` | `1.06e-06` |
| `padded_bert` | `0.105 / 0.075` | `2.38e-07` | `0.206 / 0.305` | `2.38e-07` |

## CPU A/A microbenchmarks (Apple M5)

Gate: `25` samples, raw `CV < 5.0%`, `heap_allocs_delta == 0`. Source: [phase1-bench-aa-macos.json](../results/phase1-bench-aa-macos.json).

| Kernel | Median A (ns) | Raw CV (%) | A/A Ratio | Heap Allocs |
| --- | ---: | ---: | ---: | ---: |
| `add_f32_64k_cpusimd` | `5,955.2` | `0.79` | `1.002` | `0` |
| `rmsnorm_f32_128x768_cpusimd` | `15,391.1` | `0.71` | `0.961` | `0` |
| `softmax_f32_128x512_cpusimd` | `101,927.1` | `1.19` | `0.998` | `0` |
| `gemm_f32_128x128x128_cpusimd` | `217,833.4` | `0.73` | `0.997` | `0` |
| `gemm_f32_128x128x128_blasref` | `935,203.1` | `1.14` | `0.993` | `0` |
| `gemm_f32_256x256x256_cpusimd` | `1,876,166.8` | `0.38` | `0.998` | `0` |
| `steady_scope_100_steps` | `366.8` | `1.27` | `0.998` | `0` |

## GPU GEMM throughput

Sources: [phase4-cuda-bench.json](../results/phase4-cuda-bench.json) and [phase4-metal-bench.json](../results/phase4-metal-bench.json).

| Hardware | Shape | F32 ms (TFLOP/s) | F16 ms (TFLOP/s) | BF16 ms (TFLOP/s) |
| --- | --- | ---: | ---: | ---: |
| RTX 3060 12 GB (`cublasLt`) | `1024^3` | `0.3275` (`6.56`) | `0.1342` (`16.01`) | `0.1260` (`17.05`) |
| RTX 3060 12 GB (`cublasLt`) | `2048^3` | `2.4150` (`7.11`) | `0.8273` (`20.77`) | `0.8236` (`20.86`) |
| Apple M5 (`MPS` / `MPSGraph`) | `1024^3` | `0.8219` (`2.61`) | `0.1693` (`12.68`) | `0.2290` (`9.38`) |
| Apple M5 (`MPS` / `MPSGraph`) | `2048^3` | `5.1349` (`3.35`) | `1.2088` (`14.21`) | `1.2462` (`13.79`) |

## Apple M5 Metal 4 NAX probe

Source: [phase6-metal4-nax-bench.json](../results/phase6-metal4-nax-bench.json).

| Shape | `MPSMatrixMultiplication` F16 (TFLOP/s) | NAX `matmul2d` `64x32` (TFLOP/s) | Ratio vs MPS | Max Diff vs CPU |
| --- | ---: | ---: | ---: | ---: |
| `1024^3` | `4.04` | `8.12` | `2.01x` faster | `0.00002` |
| `2048^3` | `9.56` | `8.42` | `0.88x` | `0.00002` |
| `4096^3` | `14.14` | `5.84` | `0.41x` | `0.00001` |

## Negative results and known caveats

- **Windows CPU A/A noise**: [phase1-bench-aa.json](../results/phase1-bench-aa.json) ran under ~49% desktop load (`9.6%` to `30.5%` CV). Qualified CPU A/A numbers use idle Apple Silicon.
- **Windows LP64 OpenBLAS missing**: `pkg/blas/cblas` fails linking on Windows. The default workspace uses pure-Blood `marrow_cblas`, while `marrow_cblas_sys` stays opt-in.
- **`MPSMatrixMultiplication` BF16 assertion**: macOS `27.3.1` rejects `MPSDataTypeBFloat16` in `MPSMatrixMultiplication`. `marrow_metal` routes BF16 GEMM through `MPSGraph`.
- **`bf16` NaN bit pattern**: `marrow_core.Bf16` canonicalizes quiet NaN to `0x7FC0`. PyTorch `2.16.0+cpu` on x86 emits `0xFFFF`.
- **Metal 4 NAX tiling**: the un-tiled `64x32` kernel beats `MPS` at `1024^3` but trails at `2048^3` and `4096^3`.
- **Windows `uv` launcher RSS**: `tools/bench_cold_start.py` reads `K32GetProcessMemoryInfo(GetCurrentProcess())` inside the child process on Windows and `/usr/bin/time -l` on macOS.
- **Local Python PyTorch on Windows**: `uv --with torch` installed CPU PyTorch, so the Windows training receipt compares RTX 3060 against CPU.

## Reproduce

```bash
python tools/bench_competitors.py --track all --warmup 10 --iters 30 --cold-runs 5
uv run --no-project --with torch --with numpy python tests/phase9_pt2_aot_gpu_gate.py
uv run --no-project --with torch --with numpy python tests/phase10_gpu_train_gate.py
```
