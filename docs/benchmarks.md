# Benchmarks and Verification Receipts

Every number on this page comes directly from committed JSON receipts in [results/](../results/).

## Native device-resident GPU training

Models: `llama_4l` (`4` layers, `B=4`, `S=64`, `D=256`, `H=4`, `KV=2`, `FFN=688`, `vocab=1024`) and `MiniResNet` (`N=16`, `C=32`, `32x32`, `10` classes). Each step runs forward, cross-entropy, backward, and `AdamW` entirely on device.

Sources: [phase10-gpu-train-pc.json](../results/phase10-gpu-train-pc.json) and [phase10-gpu-train-macos.json](../results/phase10-gpu-train-macos.json).

| Hardware | Model | F32 (ms) | TF32 (ms) | FP16 (ms) | PyTorch CPU (ms) | PyTorch GPU (ms) | Max Grad Diff |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 3060 12 GB | `llama_4l` | `6.20` | `6.15` | `7.50` | `70.15` | n/a | `1.04e-07` |
| RTX 3060 12 GB | `MiniResNet` | `5.02` | `4.27` | `5.32` | `23.50` | n/a | `8.20e-08` |
| Apple M5 Metal | `llama_4l` | `7.62` | n/a | `7.49` | `13.35` | `6.34` | `1.19e-07` |
| Apple M5 Metal | `MiniResNet` | `5.94` | n/a | `7.11` | `11.09` | `2.56` | `7.45e-08` |

Both platforms report `LEAK_OK base=0 after=1` across 50 scope cycles and pass `AMP` FP16 infinity-skip verification (`scale: 128 -> 64`).

## Real-world `.pt2` inference

Sources: [real-model-benchmarks-macos.json](../results/real-model-benchmarks-macos.json) and [real-model-benchmarks-pc.json](../results/real-model-benchmarks-pc.json).

### Apple M5 (macOS 27.3.1, ARM64, idle host)

| Model | PyTorch 1T (ms) | PyTorch MPS F32 (ms) | `marrow CpuSimd` (ms) | `marrow_cblas_sys` (ms) | Metal 1-CB F32 (ms) | Metal 1-CB FP16 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bge_small_en_v1_5` (`33.2M`) | `10.19` | `6.73` | `366.67` | `43.05` | `6.41` | `3.66` |
| `llama_85m_prefill` (`124.7M`) | `28.99` | `10.65` | `1,566.43` | `67.05` | `12.07` | `7.28` |
| `resnet18_224` (`11.7M`) | `9.59` | `2.36` | `218.60` | `24.33` | `5.38` | `5.38` |

### Windows x64 + RTX 3060 12 GB (`CUDAGraph`, `graph=1`)

| Model (Arena) | `marrow CpuSimd` (ms) | `marrow_cuda` eager (ms) | `CUDAGraph` F32 (ms) | `CUDAGraph` TF32 (ms) | `CUDAGraph` FP16 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bge_small_en_v1_5` (`1.69 MB`) | `354.10` | `98.67` | `7.03` | `5.70` | `4.98` |
| `llama_85m_prefill` (`16.00 MB`) | `1,651.19` | `174.24` | `17.74` | `12.66` | `10.15` |
| `resnet18_224` (`6.13 MB`) | `288.39` | `50.49` | `2.78` | `2.49` | `2.62` |

## Persistent graph sessions (`.pt2` compile-once, run-twice)

Sources: [phase9-pt2-aot-gpu-pc.json](../results/phase9-pt2-aot-gpu-pc.json) and [phase9-pt2-aot-gpu-macos.json](../results/phase9-pt2-aot-gpu-macos.json).

| Model | RTX 3060 Run A / B (ms) | RTX 3060 Max Diff | Apple M5 Run A / B (ms) | Apple M5 Max Diff |
| --- | ---: | ---: | ---: | ---: |
| `convnext` | `0.251 / 0.155` | `4.84e-08` | `0.600 / 0.601` | `2.98e-08` |
| `unet` | `0.149 / 0.067` | `1.07e-06` | `0.381 / 0.376` | `1.06e-06` |
| `padded_bert` | `0.105 / 0.075` | `2.38e-07` | `0.206 / 0.305` | `2.38e-07` |

## Cold start and peak RSS vs PyTorch `2.16.0`

Sources: [phase6-cold-start-pc.json](../results/phase6-cold-start-pc.json) and [phase6-cold-start-macos.json](../results/phase6-cold-start-macos.json).

| Platform (`marrow_run` size) | Model | `marrow` Cold ms (RSS MB) | PyTorch Cold ms (RSS MB) | Speedup | RAM Ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| Windows x64 (`0.98 MB`) | `resnet18_224` | `371.86` (`148.68`) | `2,733.35` (`370.51`) | `7.35x` | `2.49x` |
| Windows x64 (`0.98 MB`) | `bge_small_en_v1_5` | `542.81` (`392.27`) | `4,061.31` (`502.07`) | `7.48x` | `1.28x` |
| macOS ARM64 (`0.90 MB`) | `resnet18_224` | `242.41` (`184.36`) | `944.48` (`382.88`) | `3.90x` | `2.08x` |
| macOS ARM64 (`0.90 MB`) | `bge_small_en_v1_5` | `431.35` (`468.28`) | `1,917.68` (`476.89`) | `4.45x` | `1.02x` |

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
uv run --no-project --with numpy python tools/run_cuda_graph_bench.py
uv run --no-project --with numpy python tools/run_metal_graph_bench.py
uv run --no-project --with numpy --with torch --with torchvision --with transformers python tools/bench_cold_start.py
uv run --no-project --with torch --with numpy python tests/phase9_pt2_aot_gpu_gate.py
uv run --no-project --with torch --with numpy python tests/phase10_gpu_train_gate.py
```
