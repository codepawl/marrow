# Benchmarks and Verification Receipts

Every number on this page comes directly from committed JSON receipts in [results/](../results/). Cross-framework runs follow [benchmark-methodology.md](benchmark-methodology.md) (`warmup=10`, `iters=30`, `cold-runs=5`, dual host and device timers).

## Cross-framework inference (Track 1)

Sources: [competitor-benchmarks-pc.json](../results/competitor-benchmarks-pc.json) and [competitor-benchmarks-macos.json](../results/competitor-benchmarks-macos.json). Every row passed its cosine parity gate (`>= 0.9999` F32, `>= 0.999` TF32/FP16). Values show `host_med_ms` (`dev_med_ms` in parentheses where available).

### RTX 3060 12 GB (Windows 11)

| Contestant | Tier | Precision | `bge_small_en_v1_5` (ms) | `llama_85m_prefill` (ms) | `resnet18_224` (ms) |
| --- | --- | --- | ---: | ---: | ---: |
| `pytorch_cuda_graph` | Static graph | FP16 | `0.75` (`0.73`) | `2.41` (`2.37`) | `1.03` (`1.01`) |
| `ort_cuda_graph` | Static graph | FP16 | `1.17` | `2.90` | `0.94` |
| `marrow_cuda_graph` | Static graph | FP16 | `1.26` (`1.26`) | `3.53` (`3.52`) | `1.34` (`1.34`) |
| `pytorch_cuda_graph` | Static graph | TF32 | `1.52` (`1.48`) | `4.45` (`4.43`) | `1.24` (`1.21`) |
| `marrow_cuda_graph` | Static graph | TF32 | `1.76` (`1.75`) | `5.12` (`4.85`) | `1.22` (`1.21`) |
| `ort_cuda_graph` | Static graph | F32 | `1.91` | `4.71` | `7.50` (`1.20` min) |
| `pytorch_cuda_graph` | Static graph | F32 | `2.16` (`2.13`) | `5.92` (`5.88`) | `1.59` (`1.56`) |
| `marrow_cuda_graph` | Static graph | F32 | `2.48` (`2.47`) | `7.00` (`6.98`) | `1.62` (`1.61`) |
| `pytorch_cuda_eager` | Eager | FP16 | `3.38` (`3.36`) | `5.80` (`5.61`) | `2.09` (`2.06`) |
| `ort_cpu` | Compiled CPU | F32 | `10.77` | `27.25` | `3.81` |
| `pytorch_cpu` | Eager CPU | F32 | `11.80` | `45.75` | `9.80` |

### Apple M5 (macOS 27.3.1, ARM64)

| Contestant | Tier | Precision | `bge_small_en_v1_5` (ms) | `llama_85m_prefill` (ms) | `resnet18_224` (ms) |
| --- | --- | --- | ---: | ---: | ---: |
| `ort_coreml` | Compiled | FP16 | `1.26` | `12.99` | `0.59` |
| `pytorch_mps_eager` | Eager | FP16 | `2.31` | `5.06` | `2.75` |
| `pytorch_mps_eager` | Eager | F32 | `3.06` | `14.58` | `2.39` |
| `mlx_compile` | Compiled | FP16 | `7.95` | `11.07` | `6.70` |
| `mlx_compile` | Compiled | F32 | `6.45` | `8.57` | `6.93` |
| `marrow_metal_graph` | Static graph | FP16 | `5.99` (`3.99`, `2.66` min) | `9.88` (`6.84`, `6.31` min) | `3.63` (`2.65` min) |
| `marrow_metal_graph` | Static graph | F32 | `7.30` (`5.41`, `3.92` min) | `20.65` (`17.59`, `14.43` min) | `4.75` (`3.27` min) |
| `candle_metal` | Native binary | FP16 | `11.04` | `39.52` | `25.21` |
| `candle_metal` | Native binary | F32 | `10.54` | `51.64` | `18.58` |
| `ort_cpu` | Compiled CPU | F32 | `10.95` | `33.88` | `5.48` |
| `pytorch_cpu` | Eager CPU | F32 | `13.24` | `45.69` | `8.71` |
| `candle_cpu` | Native binary | F32 | `110.29` | `221.77` | `72.00` |

`marrow_metal_graph` uses a native `FP16` activation arena on Apple M5 (`0.84 MB` on `bge_small_en_v1_5`, `8.00 MB` on `llama_85m_prefill`, `3.45 MB` on `resnet18_224`).

## Cross-framework GPU training (Track 2)

Models: `llama_4l` (`4` layers, `B=4`, `S=64`, `D=256`, `H=4`, `KV=2`, `FFN=688`, `vocab=1024`) and `MiniResNet` (`N=16`, `C=32`, `32x32`, `10` classes). Each step runs forward, cross-entropy, backward, and `AdamW` on device. `effective_precision` reports `f32_routed` when the roofline gate routes small shapes to `F32`.

| Platform | Contestant | Precision | `llama_4l` (ms) | `llama_4l` `eff` | `MiniResNet` (ms) | `MiniResNet` `eff` |
| --- | --- | --- | ---: | --- | ---: | --- |
| RTX 3060 | `marrow_cuda_train` | F32 | `5.97` (`5.93`) | `f32` | `3.02` (`2.92`) | `f32` |
| RTX 3060 | `marrow_cuda_train` | TF32 | `4.84` (`4.80`) | `tf32` | `2.81` (`2.77`) | `tf32` |
| RTX 3060 | `marrow_cuda_train` | FP16 | `5.09` (`5.05`) | `fp16` | `2.79` (`2.76`) | `f32_routed` |
| RTX 3060 | `marrow_cuda_train` | AMP FP16 | `6.05` (`6.00`) | `fp16` | n/a | n/a |
| RTX 3060 | `pytorch_cuda_train` | F32 | `10.18` (`10.09`) | `f32` | `1.94` (`1.89`) | `f32` |
| RTX 3060 | `pytorch_cuda_train` | TF32 | `9.34` (`9.32`) | `tf32` | `1.84` (`1.82`) | `tf32` |
| RTX 3060 | `pytorch_cuda_train` | AMP FP16 | `11.47` (`11.45`) | `amp_fp16` | `2.39` (`2.36`) | `amp_fp16` |
| Apple M5 | `mlx_metal_train` | FP16 | `2.74` | `fp16` | `5.16` | `fp16` |
| Apple M5 | `mlx_metal_train` | F32 | `4.40` | `f32` | `5.91` | `f32` |
| Apple M5 | `pytorch_mps_train` | AMP FP16 | `9.29` | `amp_fp16` | `2.96` | `amp_fp16` |
| Apple M5 | `pytorch_mps_train` | F32 | `6.75` | `f32` | `2.83` | `f32` |
| Apple M5 | `marrow_metal_train` | FP16 | `11.20` (`9.07`) | `fp16` | `9.16` (`9.16`) | `f32_routed` |
| Apple M5 | `marrow_metal_train` | AMP FP16 | `13.07` (`10.43`) | `fp16` | n/a | n/a |
| Apple M5 | `marrow_metal_train` | F32 | `9.34` (`7.37`) | `f32` | `8.13` (`8.13`) | `f32` |

Both platforms report `LEAK_OK base=0 after=1`, deterministic `HD=64` attention (`spread=0.00e+00` CUDA, `1.43e-06` Metal), and `AMP` FP16 infinity-skip verification (`scale: 128 -> 64`).

## Cold start, peak RSS, and binary size (Track 3)

Every process loads weights from disk, runs evaluation, and writes `output.npy`.

| Platform | Binary Footprint | Model | `marrow_run` ms (RSS MB) | `ort_cpu` ms (RSS MB) | `pytorch_cpu` ms (RSS MB) | `candle_metal` ms (RSS MB) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Windows x64 | `marrow_run` `1.34 MB` | `resnet18_224` | `348.49` (`148.19`) | `240.75` (`173.35`) | `1,353.91` (`584.40`) | n/a |
| Windows x64 | `torch` `4,198.11 MB` | `bge_small_en_v1_5` | `497.45` (`392.11`) | `322.23` (`230.33`) | `1,450.31` (`749.13`) | n/a |
| macOS ARM64 | `marrow_run` `1.20 MB` | `resnet18_224` | `382.68` (`184.55`) | `186.03` (`192.72`) | `696.08` (`301.05`) | `69.04` (`123.94`) |
| macOS ARM64 | `candle_bench` `3.73 MB` | `bge_small_en_v1_5` | `614.96` (`468.48`) | `164.36` (`236.38`) | `827.91` (`461.95`) | `84.54` (`286.58`) |

Runtime disk footprints on macOS are `1.20 MB` (`marrow_run`), `3.73 MB` (`candle_bench`), `79.42 MB` (`onnxruntime`), and `526.61 MB` (`torch`). On Windows, footprints are `1.34 MB` (`marrow_run`), `226.49 MB` (`onnxruntime`), and `4,198.11 MB` (`torch`).

## Recent speedup delta (Phase 13 to Fairness + Metal/CUDA Pass)

Key `host_med_ms` gains come from native FP16 Metal arenas and fused `bias+act` and `SiLU*Mul` kernels. NHWC CUDA training adds multi-block Welford BatchNorm, gather `col2im`, and zero mid-step `d2h` stalls. Full history lives in [competitor-bottleneck-backlog.md](../results/competitor-bottleneck-backlog.md).

| Platform | Workload | Precision | Phase 13 (ms) | Current (ms) | Change |
| --- | --- | --- | ---: | ---: | ---: |
| RTX 3060 | `bge_small_en_v1_5` | FP16 | `1.29` | `1.26` | `-2.3%` |
| RTX 3060 | `llama_85m_prefill` | TF32 | `5.41` | `5.12` | `-5.4%` |
| RTX 3060 | `llama_4l` train | TF32 | `5.77` | `4.84` | `-16.1%` |
| RTX 3060 | `llama_4l` train | FP16 | `6.09` | `5.09` | `-16.4%` |
| RTX 3060 | `MiniResNet` train | F32 | `4.29` | `3.02` | `-29.6%` |
| RTX 3060 | `MiniResNet` train | TF32 | `4.52` | `2.81` | `-37.8%` |
| Apple M5 | `resnet18_224` | FP16 | `6.49` | `3.63` (`2.65` min) | `-44.1%` |
| Apple M5 | `resnet18_224` | F32 | `6.78` | `4.75` (`3.27` min) | `-29.9%` |

## Persistent graph sessions (`.pt2` compile-once, run-twice)

Sources: [phase9-pt2-aot-gpu-pc.json](../results/phase9-pt2-aot-gpu-pc.json) and [phase9-pt2-aot-gpu-macos.json](../results/phase9-pt2-aot-gpu-macos.json).

| Model | RTX 3060 Run A / B (ms) | RTX 3060 Max Diff | Apple M5 Run A / B (ms) | Apple M5 Max Diff |
| --- | ---: | ---: | ---: | ---: |
| `convnext` | `0.211 / 0.155` | `5.22e-08` | `0.622 / 0.509` | `4.47e-08` |
| `unet` | `0.095 / 0.062` | `1.07e-06` | `0.637 / 0.597` | `1.30e-06` |
| `padded_bert` | `0.099 / 0.071` | `2.38e-07` | `0.203 / 0.204` | `2.38e-07` |
| `gqa_sdpa` | `0.069 / 0.048` | `6.56e-07` | `0.170 / 0.170` | `8.34e-07` |
| `resnet_s1_fold` | `0.054 / 0.037` | `4.77e-07` | `0.528 / 0.539` | `4.77e-07` |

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

Source: [phase6-metal4-nax-bench.json](../results/phase6-metal4-nax-bench.json) (re-run under `caffeinate -dimsu`). At `1024^3`, `MPSMatrixMultiplication` F16 reads `4.26 TFLOP/s` here versus `12.68 TFLOP/s` in `phase4-metal-bench.json`. `phase4-metal-bench.json` runs `100` back-to-back single-CB dispatches inside `marrow_metal.MetalSys.bench_gemm`. `nax_bench.m` allocates fresh buffers per shape and batches `iters` inside one CB after compiling `metallib`.

| Shape | `MPSMatrixMultiplication` F16 (TFLOP/s) | NAX `matmul2d` `64x32` (TFLOP/s) | Ratio vs MPS | Max Diff vs CPU |
| --- | ---: | ---: | ---: | ---: |
| `1024^3` | `4.26` | `8.09` | `1.90x` faster | `0.00002` |
| `2048^3` | `8.34` | `8.52` | `1.02x` | `0.00002` |
| `4096^3` | `9.86` | `1.50` | `0.15x` | `0.00001` |

## Negative results and known caveats

- **Windows CPU A/A noise**: [phase1-bench-aa.json](../results/phase1-bench-aa.json) ran under ~49% desktop load (`9.6%` to `30.5%` CV). Qualified CPU A/A numbers use idle Apple Silicon.
- **Windows LP64 OpenBLAS missing**: `pkg/blas/cblas` fails linking on Windows. The default workspace uses pure-Blood `marrow_cblas`, while `marrow_cblas_sys` stays opt-in.
- **`MPSMatrixMultiplication` BF16 assertion**: macOS `27.3.1` rejects `MPSDataTypeBFloat16` in `MPSMatrixMultiplication`. `marrow_metal` routes BF16 GEMM through `MPSGraph`.
- **`bf16` NaN bit pattern**: `marrow_core.Bf16` canonicalizes quiet NaN to `0x7FC0`. PyTorch `2.16.0+cpu` on x86 emits `0xFFFF`.
- **Metal 4 NAX tiling**: the `64x32` kernel beats `MPS` at `1024^3` (`1.90x`). It matches `MPS` at `2048^3` (`1.02x`) and thrashes at `4096^3` (`0.15x`).
- **Windows `uv` launcher RSS**: `tools/bench_cold_start.py` reads `K32GetProcessMemoryInfo(GetCurrentProcess())` inside the child process on Windows and `/usr/bin/time -l` on macOS.
- **Windows `ort_cuda_graph_f32` jitter**: the latest `resnet18_224` run hit `7.50 ms` median (`1.20 ms` min, `28.9%` CV) from brief desktop GPU scheduling jitter.
- **macOS `marrow_metal` `commitAndContinue`**: when `MPSGraphExecutable` splits a command buffer, `marrow_metal` reports full-step wall clock instead of the trailing sub-CB timestamp.
- **Blood `0.0.22` AOT resolve depth**: `tools/marrow_aot.py` splits graphs over `40` emitted nodes into `<= 32`-node helpers. This keeps `llama_85m_prefill.pt2` (`591` nodes) within compiler nesting limits.
- **GPU shim pool and descriptor caches**: `cuda_shim.c` and `metal_shim.m` dynamically grow pools past `4096` allocations. Both shims evict cached `cublasLt` and `MPSMatrixMultiplication` descriptors at capacity (`256` and `128` entries).

## Reproduce

CPU model exports and example checks run cleanly with `uv run --no-project --with torch --with numpy`. Full Windows CUDA competitor benchmarks require CUDA-enabled PyTorch in `build\bench_venv_cuda\Scripts\python.exe`:

```powershell
build\bench_venv_cuda\Scripts\python.exe tools\export_competitor_models.py
build\bench_venv_cuda\Scripts\python.exe tools\bench_competitors.py --track all --warmup 10 --iters 30 --cold-runs 5
build\bench_venv_cuda\Scripts\python.exe tests\phase9_pt2_aot_gpu_gate.py
build\bench_venv_cuda\Scripts\python.exe tests\phase10_gpu_train_gate.py
```

macOS Apple Silicon (`build/bench_venv_mac` with `caffeinate -dimsu`):

```bash
caffeinate -dimsu build/bench_venv_mac/bin/python tools/export_competitor_models.py
caffeinate -dimsu build/bench_venv_mac/bin/python tools/bench_competitors.py --track all --warmup 10 --iters 30 --cold-runs 5
caffeinate -dimsu build/bench_venv_mac/bin/python tests/phase9_pt2_aot_gpu_gate.py
caffeinate -dimsu build/bench_venv_mac/bin/python tests/phase10_gpu_train_gate.py
```
