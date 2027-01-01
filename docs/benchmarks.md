# Benchmarks and verification

The [protocol](benchmark-methodology.md) defines timing boundaries, model checks and comparison rules. Each section links to its own results. Separate runs can differ in launch order, devices and software versions.

## Qwen3-0.6B on Tesla T4

The [development run](../results/t4-prefill-900mhz.json) used one resident FP16 model and one request at a time. The file records the model revision and binary hashes. The [v0.3.5 measurements](../results/t4-035.json) cover a different build.

Each pass rotated through four prompt lengths. After three warmup passes the benchmark recorded eight passes per engine. Each cell shows median total time in milliseconds through token 16, including prefill and 15 decode steps. Model loading and tokenization are outside the timing window. vLLM includes scheduling and llama.cpp uses server timings without HTTP. This test measures single-stream latency. It does not measure throughput under concurrent load.

### Default clocks

| Input tokens | Precision | marrow | torch.compile GQA | torch.compile SDPA | llama.cpp | vLLM |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 512 | FP16 | 111.818 | 154.162 | 166.935 | 209.228 | 214.896 |
| 1024 | FP16 | 141.877 | 209.558 | 226.325 | 269.983 | 399.376 |
| 2048 | FP16 | 224.052 | 333.883 | 358.725 | 416.454 | 1017.946 |
| 4096 | FP16 | 427.771 | 630.212 | 682.442 | 795.206 | 3278.326 |

At 512 tokens, prefill took 22.715 ms in marrow, 22.385 ms with compiled GQA and 22.486 ms with expanded SDPA. Faster decode gave marrow the lowest total median at all four lengths. At 4,096 tokens, marrow decoded 130.31 tokens/s after the first token.

![With a 4,096-token prompt, marrow took 312.2 ms for prefill and decoded 130.31 tokens per second. Lower prefill time and higher decode rate are better.](../assets/t4-decode.svg)

### Fixed clock at 900 MHz

| Input tokens | Precision | marrow | torch.compile GQA | torch.compile SDPA | llama.cpp |
| ---: | --- | ---: | ---: | ---: | ---: |
| 512 | FP16 | 121.770 | 163.347 | 171.690 | 220.255 |
| 1024 | FP16 | 157.227 | 223.328 | 236.064 | 281.022 |
| 2048 | FP16 | 255.469 | 365.080 | 384.509 | 431.467 |
| 4096 | FP16 | 494.304 | 695.754 | 739.819 | 808.438 |

The fixed-clock run did not include vLLM. At 512 tokens, prefill was effectively tied with GQA (28.265 vs 28.266 ms). In a separate uninterrupted test at default clocks, marrow lost all 24 prefill pairs against each PyTorch variant immediately after a 4,096-token prompt. marrow started the short prompt at lower GPU clocks. See [timing boundaries and reproduction steps](benchmark-methodology.md#comparing-resident-cuda-engines).

![Compared with torch.compile GQA, marrow took less total time at all four prompt lengths at both clock settings. With default clocks it took 1.5% longer to return the first token at 512 input tokens.](../assets/t4-compiled.svg)

## Apple M5 operation timings

The [Metal results](../results/frontier-ops-macos.json) cover eight operations at two precisions. Each warm median uses seven trials with multiple operations per synchronization. Through `marrow_metal_dev_exec`, marrow recorded lower medians than PyTorch 2.16.0 MPS in **16/16** cases and MLX 0.33.0 in **13/16**. The count describes this run. The file contains no trial distribution or exact build revision.

MLX led three of the four attention forward cases. These times are milliseconds per operation. The last column excludes marrow dispatch and serves only as a kernel diagnostic.

| Head width | Precision | marrow operation | MLX operation | PyTorch MPS operation | marrow kernel only |
| ---: | --- | ---: | ---: | ---: | ---: |
| 64 | F32 | 0.0946 | 0.0869 | 0.3204 | 0.0904 |
| 128 | F32 | 0.2563 | 0.2921 | 0.7019 | 0.2559 |
| 64 | FP16 | 0.0630 | 0.0593 | 0.1182 | 0.0583 |
| 128 | FP16 | 0.1355 | 0.1252 | 0.2541 | 0.1220 |

Only **3/4** isolated kernels fell below the MLX operation time. The F32 kernel at width 64 took 0.0904 ms versus 0.0869 ms. In the separate FP16 forward and backward test at width 64, MLX rose from 2.1503 to 6.1694 ms. Treat that ratio as unstable. For full steps, see [training and inference](#apple-m5-training-and-inference).

## GPU-resident KV-cache and quantized decode

The resident decoder preallocates static `[kv_heads, max_seq, head_dim]` buffers on device and writes rotated keys and values in place. On CUDA, single-token decoding captures one `CUgraphExec` per session and advances a device position counter without per-layer host launches. Attention uses 4-warp (128-thread) FlashDecoding with zero barriers inside the key loop and fuses QKV and Gate+Up+SwiGLU projections. On Metal, decode uses 4-row register-blocked SIMD-group GEMV and prefill uses `simdgroup_float8x8` 32x32x32 shared-memory tiling.

### F32 and FP16 decode versus PyTorch

Each run prefills 64 tokens and generates 128 greedy tokens (127 decode steps) after warmup ([RTX 3060](../results/gpu-kv-decode-pc.json), [Apple M5](../results/gpu-kv-decode-macos.json)). The 32-token reference checks matched PyTorch F32 token IDs exactly on both hosts. Maximum logit differences stayed below `0.0000003` and both reported `live_allocs=0`.

| Host | Model | Precision | marrow (tok/s) | PyTorch eager (tok/s) | marrow decode (ms) | Weight memory (MB) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| RTX 3060 | Llama 4L d512 | F32 | 2691.05 | 411.47 | 47.19 | 61.10 |
| RTX 3060 | Llama 4L d512 | FP16 | 3595.72 | 340.05 | 35.32 | 34.75 |
| RTX 3060 | Llama 8L d768 | F32 | 957.42 | 196.80 | 132.65 | 251.71 |
| RTX 3060 | Llama 8L d768 | FP16 | 1435.57 | 214.21 | 88.47 | 138.46 |
| Apple M5 | Llama 4L d512 | F32 | 1247.53 | 1246.16 | 101.80 | 61.10 |
| Apple M5 | Llama 4L d512 | FP16 | 1727.69 | 1427.18 | 73.51 | 34.75 |
| Apple M5 | Llama 8L d768 | F32 | 434.48 | 423.02 | 292.30 | 251.71 |
| Apple M5 | Llama 8L d768 | FP16 | 688.64 | 648.85 | 184.42 | 138.46 |

### Weight-only INT8 and INT4 decode versus FP16

Standalone quantized GEMM matched pure-Blood CPU SIMD within `0.0000019` on CUDA and `0.0000014` on Metal ([RTX 3060](../results/quant-decode-pc.json), [Apple M5](../results/quant-decode-macos.json)). The recorded INT4 relative L2 errors against F32 were 0.063196 on CUDA and 0.063222 on Metal. Quantized models can produce different token sequences.

| Host | Model | Mode | Decode (tok/s) | Speed vs FP16 | Weight memory (MB) | Memory vs FP16 | Prefill (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| RTX 3060 | Llama 8L d768 | F32 | 966.27 | 0.66x | 251.71 | 1.82x | 2.22 |
| RTX 3060 | Llama 8L d768 | FP16 | 1473.12 | 1.00x | 138.46 | 1.00x | 1.21 |
| RTX 3060 | Llama 8L d768 | INT8 | 1796.33 | 1.22x | 82.10 | 0.59x | 1.97 |
| RTX 3060 | Llama 8L d768 | INT4 g64 | 2030.49 | 1.38x | 60.61 | 0.44x | 1.89 |
| RTX 3060 | Llama 12L d1024 | F32 | 416.51 | 0.57x | 608.28 | 1.90x | 4.90 |
| RTX 3060 | Llama 12L d1024 | FP16 | 727.61 | 1.00x | 320.97 | 1.00x | 2.54 |
| RTX 3060 | Llama 12L d1024 | INT8 | 972.46 | 1.34x | 177.79 | 0.55x | 4.36 |
| RTX 3060 | Llama 12L d1024 | INT4 g64 | 1066.10 | 1.47x | 123.44 | 0.39x | 4.39 |
| Apple M5 | Llama 8L d768 | F32 | 425.92 | 0.60x | 251.71 | 1.82x | 5.67 |
| Apple M5 | Llama 8L d768 | FP16 | 709.41 | 1.00x | 138.46 | 1.00x | 2.51 |
| Apple M5 | Llama 8L d768 | INT8 | 1030.09 | 1.45x | 82.10 | 0.59x | 2.53 |
| Apple M5 | Llama 8L d768 | INT4 g64 | 1237.94 | 1.75x | 57.07 | 0.41x | 2.98 |
| Apple M5 | Llama 12L d1024 | F32 | 178.30 | 0.53x | 608.28 | 1.90x | 13.59 |
| Apple M5 | Llama 12L d1024 | FP16 | 337.03 | 1.00x | 320.97 | 1.00x | 5.18 |
| Apple M5 | Llama 12L d1024 | INT8 | 520.79 | 1.55x | 177.79 | 0.55x | 4.90 |
| Apple M5 | Llama 12L d1024 | INT4 g64 | 706.32 | 2.10x | 114.46 | 0.36x | 5.88 |

### Rival decode comparison (PyTorch CUDAGraph and MLX)

`tools/bench_decode_rivals.py` recorded PyTorch CUDA Graph on the [RTX 3060](../results/decode-rivals-pc.json) and MPS plus MLX on the [M5](../results/decode-rivals-macos.json). The marrow column uses the four-layer KV run and the larger quantization runs above. These are separate sessions. MLX uses group size 64 for INT8 while marrow uses per-channel scales.

| Host | Model | Mode | marrow (tok/s) | PyTorch Graph/MPS (tok/s) | MLX (tok/s) |
| --- | --- | --- | ---: | ---: | ---: |
| RTX 3060 | Llama 4L d512 | FP16 | 3595.72 | 1753.73 | n/a |
| RTX 3060 | Llama 8L d768 | FP16 | 1473.12 | 760.25 | n/a |
| RTX 3060 | Llama 12L d1024 | FP16 | 727.61 | 439.86 | n/a |
| Apple M5 | Llama 4L d512 | FP16 | 1727.69 | 1437.14 | 1936.85 |
| Apple M5 | Llama 8L d768 | FP16 | 709.41 | 646.32 | 763.66 |
| Apple M5 | Llama 8L d768 | INT8 | 1030.09 | n/a | 1103.47 |
| Apple M5 | Llama 8L d768 | INT4 g64 | 1237.94 | n/a | 1433.93 |
| Apple M5 | Llama 12L d1024 | FP16 | 337.03 | 327.47 | 360.66 |
| Apple M5 | Llama 12L d1024 | INT8 | 520.79 | n/a | 575.74 |
| Apple M5 | Llama 12L d1024 | INT4 g64 | 706.32 | n/a | 833.89 |

### Native `.pt2` cold-start latency and Peak RSS

The pure-Blood zero-copy ZIP central-directory reader in `marrow_io` eliminates the duplicate archive buffer during `.pt2` weight loading ([RTX 3060 host](../results/phase6-cold-start-pc.json), [Apple M5 host](../results/phase6-cold-start-macos.json)).

| Host | Model | marrow cold (ms) | PyTorch cold (ms) | Speedup | marrow RSS (MiB) | PyTorch RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Windows PC | ResNet-18 | 236.69 | 2904.01 | 12.27x | 96.15 | 646.03 |
| Windows PC | BGE-small-en-v1.5 | 283.36 | 4854.63 | 17.13x | 263.13 | 780.80 |
| Apple M5 | ResNet-18 | 106.59 | 951.31 | 8.92x | 147.28 | 383.09 |
| Apple M5 | BGE-small-en-v1.5 | 155.66 | 1883.06 | 12.10x | 314.94 | 476.80 |

Reproduce the decode, quant, rival, and cold-start suites on Windows (`build/bench_venv_cuda`) or macOS (`build/bench_venv_mac`):

```sh
python tools/bench_gpu_kv_decode.py --out build/gpu-kv-decode.json
uv run --no-project python tools/bench_quant.py --out build/quant-decode.json
python tools/bench_decode_rivals.py --out build/decode-rivals.json
python tools/bench_cold_start.py --runs 3
```

## Apple M5 training and inference

[Transformer inference](../results/metal4-transformer-macos.json) used four fresh processes per implementation. [Training](../results/metal4-final-training-macos.json) used six. Each process ran ten warmups and thirty timed iterations. Each cell is the median of those process medians in milliseconds. MLX exceeded 10% CV in at least one Llama FP16 training process. The spread between runs matters for small gaps.

| Workload | Precision | marrow | PyTorch MPS eager | MLX eager | MLX compiled |
| --- | --- | ---: | ---: | ---: | ---: |
| BGE inference | F32 | 2.805 | 2.98905 | 3.5166 | 3.31935 |
| BGE inference | FP16 | 1.42475 | 2.09215 | 2.5825 | 3.64715 |
| Llama prefill | F32 | 9.27625 | 10.7457 | 10.0813 | 9.86135 |
| Llama prefill | FP16 | 3.63475 | 4.7774 | 4.6523 | 10.04375 |
| Llama 4L training | F32 | 3.58885 | 5.5129 | n/a | 3.9577 |
| Llama 4L training | FP16 | 2.4104 | 5.37535 | n/a | 2.85415 |
| MiniResNet training | F32 | 2.26665 | 2.5855 | n/a | 5.8214 |
| MiniResNet training | FP16 | 1.9193 | 2.5982 | n/a | 5.1437 |

The Metal 4 encoder and decoder led all four inference orders. The FP16 BGE run for marrow and the FP16 Llama run for PyTorch each had at least one process above 10% CV. Each marrow run recorded which kernel path it used. The [alternate input checks](../results/metal4-transformer-parity-macos.json) compare reversed and constant token streams against PyTorch.

The [paired memory test](../results/metal4-transformer-memory-macos.json) alternated Metal 4 with the previous compiler on the same inputs. Median peak process RSS was lower on all four workloads in this run. BGE FP16 used `614227968` bytes with Metal 4 and `641867776` before. Llama FP16 used `1980735488` and `2003361792` bytes respectively. RSS includes loading and compilation. Llama F32 timings in this separate test were noisy.

The [earlier FP16 decoder](../results/metal-packed-order-macos.json) packs three projection matrices sharing an input. In the [paired comparison](../results/metal-pack-memory-macos.json), prefill went from `4.832 ms` to `4.38625 ms`. Median peak process memory went from `1964883968` to `2002984960` bytes. The memory reading includes loading and compilation. [Alternate inputs](../results/metal-packed-parity-macos.json) also passed the numerical checks. This benchmark measures prefill across all positions, including the full vocabulary projection.

On MiniResNet, the [previous compiler](../results/metal4-training-macos.json) trailed PyTorch MPS in F32. The new code centers the inputs before calculating variance and reuses the normalized activations during backpropagation. It adds a zero channel to the RGB filter gradient computation and discards that channel before the optimizer step. Both precisions led the measured peers in all six orders.

The [paired run with the previous binary](../results/metal4-final-paired-macos.json) reproduced the four training leads. All four implementations ran in every position and stayed below 10% CV. The [separate AMP test](../results/metal4-amp-macos.json) used a loss scale of 128 and checked every update. It took `2.9126 ms` for marrow and `11.32035 ms` for PyTorch MPS. There is no matched MLX AMP measurement.

The [full MiniResNet batch](../results/phase10-gpu-train-macos.json) had a maximum initial gradient difference of `0.00005302438512444496` against PyTorch F32. After three AdamW updates the relative L2 difference in the weights was `0.0011828298447653651`. The largest individual difference was `0.0023418422788381577`. The full batch check gates the initial gradients, running statistics and three losses. The separate small fixture also gates each updated weight.

On Llama 4L, the Metal 4 path had the lowest median in every order at both precisions. Every marrow process ran it once for the initial loss and 40 times for updates. The [previous six orders](../results/metal-training-three-macos.json) used MPSGraph and favored MLX. An [earlier Metal 4 repeat](../results/metal-mpp-training-macos.json) also favored marrow, with some noisy processes. The [four-runner check](../results/metal-mpp-paired-macos.json) includes the earlier binary. Several of its process timings were noisy, so use the six-order table for framework comparisons.

The [decoder parity test](../results/metal-decoder-parity-macos.json) compares all gradient tensors, three losses and all weights after three AdamW updates with PyTorch F32. It covers grouped, multi-head and multi-query attention, an odd sequence length and an unsupported head width. The FP16 test also checks that an overflow skips the optimizer update.

### Six runtimes on the M5

The [six-way run](../results/metal4-extended-macos.json) added Candle and ONNX Runtime. Every implementation ran once in each position and followed each other implementation once. These medians come from this run alone. Each number is in milliseconds.

| Model | Precision | marrow | PyTorch MPS | MLX eager | MLX compiled | Candle Metal | ORT CoreML |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BGE | F32 | 2.85075 | 3.08965 | 4.25055 | 3.5703 | 10.00885 | 3.40265 |
| BGE | FP16 | 1.49045 | 2.55425 | 2.9738 | 3.86255 | 10.71625 | 1.2108 |
| Llama prefill | F32 | 19.3255 | 15.70145 | 22.2479 | 19.45765 | 48.68155 | 20.99875 |
| Llama prefill | FP16 | 4.51625 | 6.14575 | 6.36365 | 11.26865 | 51.51975 | 11.74895 |

CoreML led FP16 BGE in every order. Its session accepts host arrays and permits all compute units. A separate profile recorded one CoreML node on BGE. On Llama it recorded 13 CoreML nodes and 24 CPU nodes. Provider counts do not identify the hardware inside a CoreML partition.

PyTorch led F32 prefill in this run. Every implementation had at least one process above 10% CV for this case. Candle also exceeded that threshold on F32 BGE and FP16 prefill. In a [separate six-pair repeat](../results/metal4-prefill-pair-macos.json), F32 prefill took `12.18775 ms` in marrow and `13.45645 ms` in PyTorch MPS. Two marrow processes exceeded 10% CV. The ordering changes between sessions, so the evidence for an F32 prefill lead is inconclusive.

### Tiled encoder on the M5

The [FP16 BGE repeat](../results/metal-encoder-six-macos.json) measures the new attention tiles and fused projections across six launch orders. The inputs and exported model match the [four-way comparison](../results/metal-encoder-macos.json) by SHA-256. The earlier comparison measured attention tiles before the projection changes. It recorded 1.20725 ms against 1.4325 ms for the previous marrow binary.

| Model | Precision | marrow | PyTorch MPS | MLX eager | MLX compiled | Candle Metal | ORT CoreML |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BGE | FP16 | 1.16675 | 2.11135 | 2.5977 | 3.64645 | 8.497 | 1.17905 |

marrow had a lower median than CoreML in five orders. The first order favored CoreML at 1.1804 ms against 1.5525 ms. Three marrow processes exceeded 10% CV. Treat those two implementations as close. CoreML could use any compute unit. PyTorch ran in eager mode.

[Alternate token tests](../results/metal-encoder-tiled-parity-macos.json) check BGE and Llama against the CPU reference. [Additional encoder tests](../tests/encoder_variants.py) cover different batch sizes, partial tiles and the fallback attention path.

### Causal prefill on the M5

The [prefill repeat](../results/metal-fused-prefill-macos.json) tests a 12-layer decoder with grouped-query attention. All six runners use the same sequence and frozen weights. The previous marrow build used separate score, softmax, value and head-merge operations. The new Metal kernel keeps the scores in threadgroup memory and applies the causal mask there.

| Precision | marrow | PyTorch MPS | MLX eager | MLX compiled | Candle Metal | Previous marrow |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F32 | 10.4635 | 11.3612 | 12.88885 | 12.99185 | 28.07345 | 11.4198 |
| FP16 | 3.701 | 5.02885 | 5.86045 | 10.63145 | 35.14145 | 3.7885 |

marrow had a lower median than PyTorch MPS in all six orders at both precisions. It beat the previous binary in four orders at each precision. Both marrow builds exceeded 10% CV in at least one F32 process. Candle exceeded that threshold in FP16.

The [alternate inputs](../results/metal-fused-prefill-parity-macos.json) also passed. [Prefix checks](../tests/prefill_variants.py) replace later tokens and require every earlier logit to remain identical. ONNX Runtime appears in the earlier comparison above.

### Long Metal runs

Each [BGE FP16](../results/metal-long-encoder-macos.json) and [Llama F32](../results/metal-long-prefill-macos.json) process used 40 warmups and 180 timed iterations. Tables show the median of six host medians in milliseconds. Both marrow runs included processes with over 10% timing variation.

| BGE FP16 | marrow | PyTorch MPS | MLX eager | MLX compiled | Candle Metal | ORT CoreML |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| encoder | 1.1573 | 2.0837 | 2.55495 | 3.5886 | 8.48755 | 1.17645 |

CoreML chooses its own device placement. Its median was close to marrow's and it finished first in one order.

| Llama F32 | marrow | PyTorch MPS |
| --- | ---: | ---: |
| prefill | 9.54505 | 10.781 |

marrow finished ahead of MPS in all six orders on both tasks. To reproduce, add `--long` to the `--encoder-six` and `--prefill-pair` commands.

### Sustained Metal repeats

The [longer M5 prefill repeat](../results/metal-steady-prefill-macos.json) measured 9.56 ms for marrow and 10.87145 ms for PyTorch MPS. All six marrow processes stayed below 10% request CV. Use `--steady --prefill-pair` to reproduce.

BGE FP16 changed rank under the longer workload. In the [first six-way run](../results/metal-steady-encoder-macos.json), CoreML measured 1.1469 ms against 1.4545 ms for marrow. An animated wallpaper was active when the machine was checked after that run. A partial run during a display change was stopped before scoring.

The [unlocked repeat](../results/metal-steady-open-encoder-macos.json) still showed drift across Metal runtimes. CoreML measured 1.1616 ms and marrow measured 1.6317 ms. Device placement differs across providers.

In the [isolated pair](../results/metal-steady-paired-encoder-macos.json), marrow measured 1.3851 ms against 2.3538 ms for PyTorch MPS. Variation between marrow launch medians fell from above 20% to below 7%. One marrow process still exceeded 10% request CV.

The comparison does not isolate a thermal or display cause. Run `--steady --encoder-six` for cross-runtime coverage and `--steady --encoder-pair` for the shorter comparison.

### Reproduce on Apple Silicon

Prepare the [frozen inputs](benchmark-methodology.md#1-frozen-models-weights-and-inputs) first. Use the benchmark environment with MLX and PyTorch installed.

```sh
uv run --no-project python tools/bench_metal_order.py --output build/metal-inference.json
uv run --no-project python tools/bench_metal_order.py --extended --output build/metal-extended.json
uv run --no-project python tools/bench_metal_order.py --encoder-six --output build/metal-encoder-six.json
uv run --no-project python tools/bench_metal_order.py --encoder-baseline ./previous --output build/metal-encoder.json
uv run --no-project python tools/bench_metal_order.py --prefill-pair --output build/metal-prefill.json
uv run --no-project python tools/bench_metal_order.py --prefill-baseline ./previous --output build/metal-prefill-repeat.json
uv run --no-project python tests/prefill_variants.py
uv run --no-project python tests/encoder_variants.py
uv run --no-project python tools/bench_metal_pack.py --compare-mpp --output build/metal-memory.json
uv run --no-project python tests/metal_transformer_parity.py --out build/metal-parity.json
uv run --no-project python tests/metal_decoder_parity.py
uv run --no-project python tools/bench_metal_training.py --output build/metal-training.json
uv run --no-project python tools/bench_metal_training.py --amp-only --output build/metal-amp.json
```

The optional `--baseline` argument to `bench_metal_training.py` takes a previous `p12_train` executable. This adds a fourth runner and switches to four balanced orders.

## RTX 3060 Transformer inference

The [four-way run](../results/cuda-transformers-fused-pc.json) measures FP16 graph replay with resident inputs and synchronized host timing. Each column uses the same four launch orders. The previous binary already included projection and softmax optimizations. Its executable and kernel hashes are in the JSON.

| Model | marrow (ms) | PyTorch CUDA Graph (ms) | ONNX Runtime CUDA Graph (ms) | Previous marrow (ms) |
| --- | ---: | ---: | ---: | ---: |
| BGE | 1.0169 | 0.80025 | 1.1887 | 1.1819 |
| Llama prefill | 2.5553 | 2.57835 | 3.28845 | 3.20145 |

PyTorch had the lowest BGE median in every order. On Llama, marrow recorded a lower median than PyTorch in all four orders. The gap was smaller than the variation within a process. All four BGE implementations exceeded 10% CV in at least one process. So did the current marrow and PyTorch runners on Llama. Treat the Llama ranking as inconclusive.

Both new marrow medians were lower than the previous binary in every order. The [intermediate run](../results/cuda-transformers-pc.json) used the same baseline and inputs before combining normalization and activation with FP16 conversion. It has its own [input checks](../results/cuda-transformer-parity-pc.json). [Final reversed and constant token inputs](../results/cuda-transformer-fused-parity-pc.json) also passed in F32, TF32 and FP16.

### CUDA library isolation

The [repeat](../results/cuda-transformers-repeat-pc.json) loads ONNX Runtime's CUDA dependencies only inside its own worker. The two runs used identical executable, cubin and input hashes. Each runner again used a separate process. PyTorch led BGE in every order. The difference between marrow and PyTorch on Llama stayed within timing variation. Both had a process above 10% CV on each workload.

| Model | marrow (ms) | PyTorch CUDA Graph (ms) | ONNX Runtime CUDA Graph (ms) | Previous marrow (ms) |
| --- | ---: | ---: | ---: | ---: |
| BGE | 1.021 | 0.7995 | 1.19445 | 1.18215 |
| Llama prefill | 2.55315 | 2.5835 | 3.2767 | 3.1431 |

### Packed encoder projections on CUDA

The [device conversion run](../results/cuda-encoder-lazy-pc.json) uses the isolated CUDA libraries and the previous binary from the [isolation run](../results/cuda-transformers-repeat-pc.json). Four process orders cover every position once. The table reports median warm latency in milliseconds.

| Model | marrow | PyTorch CUDA Graph | ONNX Runtime CUDA Graph | Previous marrow |
| --- | ---: | ---: | ---: | ---: |
| BGE | 0.78475 | 0.80065 | 1.19415 | 1.02965 |
| Llama prefill | 2.4765 | 2.58255 | 3.29205 | 2.38685 |

marrow recorded a lower BGE median than its previous binary in all four orders. Its narrow lead over PyTorch also held across all four orders, but each marrow BGE process exceeded 10% CV. PyTorch and marrow also had noisy Llama processes. Compared with the previous binary, the new Llama median was higher. The [first packing experiment](../results/cuda-encoder-pc.json) shows a similar tradeoff.

The separate startup test includes process launch, model loading, compilation, graph capture, one replay, writing the output and exit. The test keeps driver and file caches intact. On BGE the median rose from about 572 to 615 ms. On Llama it fell from about 1505 to 1414 ms. The test covers marrow only. Warm medians exclude this cost.

The [alternate input checks](../results/cuda-encoder-parity-pc.json) compare reversed and constant token IDs with PyTorch in F32, TF32 and FP16. [Shape checks](../tests/encoder_variants.py) also exercise multi-batch inputs, partial tiles and the generic path.

### Same binaries in a second CUDA session

The [repeat](../results/cuda-encoder-repeat-pc.json) used the same inputs, binaries, cubins, library versions and launch orders. The table reports warm medians in milliseconds.

| Model | marrow | PyTorch CUDA Graph | ONNX Runtime CUDA Graph | Previous marrow |
| --- | ---: | ---: | ---: | ---: |
| BGE | 0.78895 | 0.80075 | 1.20635 | 1.02525 |
| Llama prefill | 2.37885 | 2.5867 | 3.30875 | 2.38505 |

PyTorch led one BGE order by 0.0003 ms. All four BGE runners had noisy processes. Both Llama medians for marrow were close and changed order from the first session. Across both sessions the strongest improvement over previous marrow was on BGE. The process startup penalty for BGE also repeated.

### CUDA convolution and compiler comparison

The [six-way ResNet18 run](../results/cuda-conv-pc.json) uses fresh processes in six balanced orders. All timing cells show median FP16 milliseconds across processes. The previous executable already included the Transformer optimizations.

| Model | marrow | PyTorch graph | ORT graph | Previous marrow | PyTorch compiled | PyTorch eager |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet18 | 0.6573 | 1.02325 | 1.0236 | 1.35415 | 0.6909 | 1.8419 |

marrow ran faster than the previous binary in every order with the same relative L2 error. The error was higher than PyTorch's. All implementations passed the output checks. Every runner exceeded 10% CV in at least one process, so the small gap to compiled PyTorch is inconclusive.

ONNX Runtime reported that some cuDNN frontend plans were unavailable. The CUDA provider completed all six graph runs and passed validation. These timings describe the installed configuration.

Before decoder packing, the [three-precision sweep](../results/cuda-compile-optimized-pc.json) includes PyTorch compilation for the two Transformer models as well. This sweep used a fixed order and kept the first timing when a noisy measurement triggered a retry. It complements the balanced runs above.

| Model | Precision | marrow graph | PyTorch CUDA Graph | PyTorch compiled |
| --- | --- | ---: | ---: | ---: |
| BGE | F32 | 2.3188 | 2.0976 | 2.4253 |
| BGE | TF32 | 1.7619 | 1.4552 | 1.7766 |
| BGE | FP16 | 0.8103 | 0.8232 | 0.8502 |
| Llama prefill | F32 | 6.5152 | 5.9402 | 6.1462 |
| Llama prefill | TF32 | 4.1773 | 4.1825 | 4.4443 |
| Llama prefill | FP16 | 2.5471 | 2.4153 | 2.0865 |
| ResNet18 | F32 | 1.2193 | 1.6412 | 2.1859 |
| ResNet18 | TF32 | 0.9164 | 1.2213 | 1.6839 |
| ResNet18 | FP16 | 0.6581 | 1.0282 | 0.6801 |

PyTorch CUDA Graph led F32 on both Transformers and TF32 on BGE. Compiled PyTorch led FP16 prefill. The narrow TF32 prefill and FP16 BGE gaps fell within timing variation.

### Packed decoder projections on CUDA

The [six-way prefill comparison](../results/cuda-prefill-pc.json) repeats Llama FP16 after packing both rotary attention and the gated feed-forward projections. The previous executable is the one used in the ResNet18 comparison above. The table reports milliseconds for a complete forward pass including all output logits.

| Model | marrow | PyTorch graph | ORT graph | Previous marrow | PyTorch compiled | PyTorch eager |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama prefill | 1.9791 | 2.59545 | 3.30545 | 2.49275 | 2.2963 | 5.5394 |

marrow recorded a lower median than each alternative in all six orders. Every runner had at least one noisy process. All six marrow processes exceeded 10% CV. These results describe warm replay on this RTX 3060.

The current binary took longer to start in the separate one-replay test. Both builds used 200146944 bytes for FP16 weights. The new layout accounts for 99090432 of those bytes.

Relative L2 error rose from 0.0003899704211163836 to 0.00040708259022460255. The [alternate inputs](../results/cuda-gates-parity-pc.json) passed the same output checks in all three precisions. The additional graph tests cover shared intermediates, independent rotary tables, multiple batches, a single KV head and the switches that disable packing. ONNX Runtime warned that it could not fold some constants on the CPU and completed all six CUDA Graph runs.

### Strided projections on CUDA

The [F32 comparison](../results/cuda-strided-f32-pc.json) and [TF32 comparison](../results/cuda-strided-tf32-pc.json) used the same binaries, inputs, state dictionaries, exported models and reference outputs. The previous executable is the FP16 prefill build above. These four-way runs compare explicit graph replay in milliseconds. They exclude eager and compiled PyTorch.

| Model | Precision | marrow | PyTorch graph | ORT graph | Previous marrow |
| --- | --- | ---: | ---: | ---: | ---: |
| BGE | F32 | 2.0468 | 2.05465 | 2.97925 | 2.2819 |
| BGE | TF32 | 1.3317 | 1.6032 | 1.8542 | 1.7789 |
| Llama prefill | F32 | 6.22035 | 6.76015 | 6.24845 | 6.60045 |
| Llama prefill | TF32 | 4.6391 | 5.1181 | 5.1961 | 5.0169 |

On BGE, TF32 led both runtimes and the previous binary in every order. Every TF32 runner had noisy processes. In F32, marrow and PyTorch led two orders each. Packing the F32 matrices cost an extra 21288960 bytes and increased the median process time through first output in both precisions.

Llama F32 used other cuBLASLt algorithms for two projection shapes and led PyTorch in three of four orders. ONNX Runtime and marrow split the four orders. In TF32 the tuner retained the original algorithms in all four processes. The difference between the two marrow builds in that row is consistent with run variation.

All [twelve changed inputs](../results/cuda-strided-parity-pc.json) passed validation. The [encoder tests](../tests/encoder_variants.py) cover F32, TF32 and FP16, including fallback layouts and runs with packing and tuning disabled. Neither F32 nor TF32 used FP16 weights.

### Compiler repeat after projection packing

This [fixed-order repeat](../results/cuda-compile-strided-pc.json) compares the same three precision modes with explicit CUDA Graph replay and PyTorch compilation in `reduce-overhead` mode. The executable and cubin hashes matched the four-way F32 and TF32 runs. Times are in milliseconds. Each cell is the primary process median.

| Model | Precision | marrow graph | PyTorch CUDA Graph | PyTorch compiled |
| --- | --- | ---: | ---: | ---: |
| BGE | F32 | 2.0693 | 2.0974 | 2.325 |
| BGE | TF32 | 1.3273 | 1.6847 | 1.6739 |
| BGE | FP16 | 0.8018 | 0.8178 | 0.8583 |
| Llama prefill | F32 | 6.0891 | 6.4849 | 6.3227 |
| Llama prefill | TF32 | 4.3908 | 4.1763 | 4.3783 |
| Llama prefill | FP16 | 1.9707 | 2.5244 | 2.1985 |
| ResNet18 | F32 | 1.2197 | 1.7349 | 2.2939 |
| ResNet18 | TF32 | 0.9109 | 1.2343 | 1.7988 |
| ResNet18 | FP16 | 0.6709 | 1.0377 | 0.7292 |

The TF32 prefill order reversed in this sweep. PyTorch CUDA Graph led, followed by compiled PyTorch. BGE TF32 retained its lead. The small gaps in BGE F32, BGE FP16 and Llama F32 need more measurements. The six-way FP16 prefill test above includes independent processes for all six implementations.

### Rotary head layout on CUDA

The [F32 run](../results/cuda-rotary-f32-pc.json) and [TF32 run](../results/cuda-rotary-tf32-pc.json) compare Llama prefill across six process orders. The previous binary already used cuBLASLt algorithm selection. The new decoder projects Q, K and V together and rotates each pair while writing the head layout. The table reports host milliseconds for warm inference.

| Precision | marrow | PyTorch graph | ORT graph | Previous marrow | PyTorch compiled | PyTorch eager |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F32 | 5.9578 | 6.5195 | 6.29505 | 6.1435 | 6.48135 | 15.8917 |
| TF32 | 3.7082 | 4.52875 | 4.46625 | 4.1011 | 4.54605 | 14.72325 |

In TF32 the new path led every alternative in all six orders. One marrow process exceeded 10% CV. The median startup time through one replay was slightly higher than before. Relative L2 error changed from 0.00039021211091012524 to 0.0003895490903533901.

In F32 the new build led the previous one, PyTorch CUDA Graph and ONNX Runtime in five of six orders. It led compiled and eager PyTorch in all six. Three marrow processes exceeded 10% CV. Startup was slower, and relative L2 error went from 6.473822603020855e-7 to 6.479955535876138e-7.

Both modes allocated 47185920 extra bytes for packed weights. No half weights were used. The [alternate-input checks](../results/cuda-rotary-parity-pc.json) passed. The [graph tests](../tests/cuda_graph_fusion.py) include one KV head, a group of three query heads, shared intermediates, larger batches and packing disabled.

### Long CUDA runs

The [F32](../results/cuda-repeat-long-f32-pc.json), [TF32](../results/cuda-repeat-long-tf32-pc.json) and [FP16](../results/cuda-repeat-long-fp16-pc.json) runs used the same two builds. The [F32 confirmation](../results/cuda-repeat-confirm-f32-pc.json) repeats the comparison after allowing 128-byte alignment for smaller encoder biases. BGE and Llama qualified before and after that change. Each cell shows the median of four synchronized host medians in milliseconds. Each process ran 40 warmups and 180 timed iterations. Add `--long` to the commands below.

| Model | Precision | Run | marrow | PyTorch CUDA Graph | ORT CUDA Graph | Previous marrow |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| BGE | F32 | long | 1.8874 | 2.0454 | 2.74235 | 1.94725 |
| Llama | F32 | long | 5.816 | 6.59595 | 6.53375 | 5.9031 |
| BGE | TF32 | long | 1.24055 | 1.45995 | 1.7985 | 1.23765 |
| Llama | TF32 | long | 3.57525 | 4.65255 | 4.39865 | 3.46965 |
| BGE | FP16 | long | 0.7909 | 0.8584 | 1.1406 | 0.771 |
| Llama | FP16 | long | 1.8586 | 2.42625 | 3.40695 | 2.00085 |
| BGE | F32 | confirm | 1.90165 | 2.16725 | 2.77065 | 1.9627 |
| Llama | F32 | confirm | 5.3499 | 6.2279 | 6.15335 | 5.8682 |

BGE F32 finished ahead of both graph runtimes and the prior build in all eight orders. The new kernel uses one warp for two query rows. The graph also combines residual addition and layer normalization. These measurements cover warm inference on a single RTX 3060.

Individual BGE timings varied by over 10% in some processes. For FP16, PyTorch led one BGE order. Llama TF32 had a higher median than the previous build, including a slower process launch through first replay. See the JSON for all startup samples.

The [Llama F32 allocation trace](../results/cuda-weight-memory-pc.json) shows peak live device allocations falling from 568963072 to 521777152 bytes. The 47185920 bytes saved match the former QKV copy. Both traces ended with all dynamic allocations released. This measure excludes static storage and driver overhead.

To reproduce the memory comparison, profile each executable with its own cubin using `nsys profile --trace=cuda --cuda-memory-usage=true --cuda-graph-trace=node --export=sqlite`. Pass the same Llama archive, input, output path, cubin and `0 1 2` to the runner. In `CUDA_GPU_MEMORY_USAGE_EVENTS`, select `memKind=2` and sort by `start, rowid`. Add bytes on allocation and subtract on release. Take the highest running sum.

### Steady replay and timing variation

The [TF32 comparison](../results/cuda-steady-tf32-pc.json) keeps the same RTX 3060, inputs and earlier executable as the long runs. Add `--steady` for 240 warmups and 360 individual timings. The [F32](../results/cuda-steady-f32-pc.json) and [FP16](../results/cuda-steady-fp16-pc.json) repeats use the same preset. Times are medians of four process medians in milliseconds.

| Model | Precision | marrow | PyTorch CUDA Graph | ORT CUDA Graph | Previous marrow |
| --- | --- | ---: | ---: | ---: | ---: |
| BGE | F32 | 1.9026 | 2.04105 | 2.7414 | 1.95505 |
| BGE | TF32 | 1.23775 | 1.4586 | 1.7953 | 1.2468 |
| BGE | FP16 | 0.73945 | 0.7644 | 1.1128 | 0.74575 |
| Llama | F32 | 5.5845 | 6.36195 | 6.2869 | 5.86565 |
| Llama | TF32 | 3.3804 | 4.29695 | 4.2083 | 3.4812 |
| Llama | FP16 | 1.86 | 2.41035 | 3.35595 | 1.85925 |

The new TF32 build led the prior build in three of four Llama orders. In a [separate paired run](../results/cuda-pair-tf32-pc.json), it led in all six orders, at 3.3675 ms versus 3.4764 ms. Use `--steady --precision tf32 --prefill-pair` with the same baseline arguments to repeat it. The wider algorithm search increases setup cost. The median process time through first output was higher in the four-way run.

The [TF32 memory trace](../results/cuda-tf32-memory-pc.json) shows 521777152 live device bytes at peak versus 568963072 before. The saving remains 47185920 bytes.

The [timing diagnostics](../results/inference-jitter.json) show a 120 Hz peak in all six new TF32 prefill traces in the paired run. The display operated at 120 Hz. BGE F32 also peaked at 120 Hz in all four processes for both marrow and PyTorch. This is consistent with periodic GPU contention on a shared desktop. No specific application has been isolated as the cause.

In the paired TF32 run, the median varied by less than 1% across launches of the new binary. The mean latency of consecutive 30-request windows varied by less than 3% in each process. Individual request CV still exceeded 10% in two processes. All requests remain in the [analysis](benchmark-methodology.md#timing-variation). The [alternate inputs](../results/cuda-tf32-parity-pc.json) exercise the fused normalization and the regular paths.

### Reproduce on Windows

Keep a copy of the previous executable and cubin outside the generated workspace before rebuilding. From the CUDA benchmark environment, run these checks after compiling the [graph kernels](gpu-and-backends.md). The six-way runs require the Windows Triton package shown in the PowerShell commands below.

```sh
uv run --no-project python tests/cuda_attention.py
uv run --no-project python tests/cuda_graph_fusion.py
uv run --no-project python tests/cuda_conv_graph.py
uv run --no-project python tests/encoder_variants.py
uv run --no-project python tests/metal_transformer_parity.py --out build/transformer-parity.json
uv run --no-project python tools/bench_cuda_transformers.py --baseline build/previous.exe --baseline-cubin build/previous.cubin --startup --output build/cuda-transformers.json
uv run --no-project python tools/bench_cuda_transformers.py --precision f32 --baseline build/previous.exe --baseline-cubin build/previous.cubin --startup --output build/transformers-f32.json
uv run --no-project python tools/bench_cuda_transformers.py --precision tf32 --baseline build/previous.exe --baseline-cubin build/previous.cubin --startup --output build/transformers-tf32.json
```

## Initial full runs

```sh
uv run --no-project python tools/compare_benchmarks.py results/audit-pc.json results/audit-macos.json
```

The report selects the lowest eligible peer median at the same precision on the same accelerator. It compares eager and compiled programs, checks outputs and loss trajectories, and reports missing or invalid measurements. `close` marks differences within the larger coefficient of variation. `noisy` marks a CV above 10% on either side. CoreML can mix compute units and appears separately.

- **M5 inference**. Llama F32 prefill took `10.4695 ms` in marrow and `10.8457 ms` in PyTorch MPS. FP16 took `4.8525 ms` in marrow and `4.8497 ms` in eager MLX. The FP16 gap falls within variation. BGE F32 took `5.715 ms` in the full run against `2.9843 ms` in PyTorch MPS. The faster isolated BGE run below did not repeat here.
- **M5 training**. Llama FP16 took `4.579 ms` per step in marrow, `3.1322 ms` in MLX and `5.2826 ms` in PyTorch. MiniResNet F32 took `5.2284 ms` in marrow and `2.6677 ms` in PyTorch. These timings predate the Metal 4 decoder and the BatchNorm changes.
- **Windows**. Llama F32 training took `5.9812 ms` in marrow and `23.0784 ms` in eager PyTorch. PyTorch CUDA Graph led F32 Llama inference. Most CUDA inference pairs were noisy. The initial run lacked Triton. The [CUDA repeat](../results/cuda-compile-pc.json) includes all nine PyTorch compilation cases. The [optional cuDNN path](gpu-and-backends.md) was enabled for TF32 and FP16 MiniResNet. The FP16 row recorded 10 reduced precision calls. All CUDA training comparisons exceeded the variation threshold.

The [Metal training checks](../results/phase10-gpu-train-macos.json) compare gradients, BatchNorm state and weights after three updates. On the small MiniResNet input, the FP16 gradient differed from the F32 gradient by about 9.18% in both implementations. The relative L2 error between marrow and a PyTorch reference with matching FP16 convolution and classifier operands was `0.0011233572771751658`. Keep the two comparisons separate. F32 runs retain their strict absolute error checks.

The [CUDA training checks](../results/phase10-gpu-train-pc.json) compare both cuDNN modes to PyTorch. FP16 runs use F32 accumulators, gradient storage and classifier weights. The FP16 gradient relative L2 error was `0.0008871149672103754` against a reference with matching casts.

### CUDA graph and compiler repeat

The [Windows repeat](../results/cuda-compile-pc.json) ran marrow and both PyTorch paths in the same session with Triton available. All 27 rows passed the inference quality checks. The FP16 medians below include noisy runs. PyTorch CUDA Graph led the two Transformer cases. PyTorch compilation led ResNet18.

| Model | Precision | marrow graph (ms) | PyTorch CUDA Graph (ms) | PyTorch compile (ms) |
| --- | --- | ---: | ---: | ---: |
| BGE | FP16 | 1.1903 | 0.8411 | 1.0586 |
| Llama prefill | FP16 | 3.3425 | 2.4637 | 2.7352 |
| ResNet18 | FP16 | 1.3645 | 1.0459 | 0.7723 |

### Apple M5 launch order before projection packing

The [repeat](../results/metal-order-macos.json) balanced the position of each runner and the previous runner. Each process used a fresh runtime, ten warmups and thirty measured passes. The table shows the median across four process medians in milliseconds. No process exceeded 10% CV.

| Model | Precision | marrow | PyTorch MPS | MLX eager | MLX compiled |
| --- | --- | ---: | ---: | ---: | ---: |
| BGE | F32 | 3.22255 | 2.9769 | 3.51275 | 3.3076 |
| BGE | FP16 | 2.05325 | 2.088 | 2.5883 | 3.6557 |
| Llama prefill | F32 | 10.45075 | 10.81065 | 10.06515 | 9.852 |
| Llama prefill | FP16 | 4.77375 | 4.7546 | 4.62065 | 9.9413 |

MLX led Llama at both precisions in this repeat. The F32 ordering changed from the first session. The small BGE FP16 gap needs more independent sessions to establish a lead. CoreML uses a different execution scope and appears in the full run.

[Additional input checks](../results/metal-input-parity-macos.json) compare BGE and Llama to PyTorch with reversed token order and a repeated token. Both F32 and FP16 passed the same quality limits as the main run.

### Paired changes within marrow

[Metal graph measurements](../results/metal-graphs-macos.json) alternate individual operators and compiled graphs in the order ABBA BAAB. Both paths use the same binary, inputs, weights and optimizer. Each entry is the median of four process medians. These comparisons isolate the effect of compilation on a warm session.

| M5 workload | Individual operators (ms) | Compiled (ms) | Variation |
| --- | ---: | ---: | --- |
| BGE FP16 | 4.0475 | 2.05675 | Within 10% |
| Llama prefill F32 | 13.95325 | 10.4435 | Within 10% |
| Llama prefill FP16 | 8.1713 | 4.7845 | Within 10% |
| Llama train F32 | 7.58495 | 5.82395 | Within 10% |
| Llama train FP16 | 7.20085 | 6.36925 | Noisy |
| MiniResNet train F32 | 6.5912 | 5.0224 | Within 10% |

[CUDA projection traces](../results/cuda-projections-pc.json) show that BGE used 48 activation conversions and 12 copies, down from 72 and 48 respectively. Both BGE and Llama had identical outputs across the two FP16 builds. Timing variation exceeded 10% in some processes.

The [CPU decoder comparison](../results/decode-kv-pc.json) uses a 64-token prompt and 128 greedy tokens on Windows. Reusing KV storage and reading grouped heads directly reduced the median from `9.738 ms` to `5.8778 ms` with identical tokens. The [same-binary control](../results/decode-control-pc.json) checks the timing method. The [example](../examples/transformer_lm/README.md) describes the workload.

### Process start through first output

Five fresh processes per case load the model, run inference and save the first output. The Accelerate runner links system BLAS. [Build instructions](gpu-and-backends.md#optional-apple-cpu-runner) describe its GELU approximation. The M5 rows include CPU and Metal measurements.

| Host and model | marrow CPU (ms) | Accelerate CPU (ms) | ONNX Runtime CPU (ms) | Candle CPU (ms) | Candle Metal (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Windows ResNet18 | 337.7161 | n/a | 523.1152 | n/a | n/a |
| Windows BGE | 495.7715 | n/a | 891.3422 | n/a | n/a |
| M5 ResNet18 | 110.7209 | 50.4085 | 116.9719 | 54.0328 | 63.256 |
| M5 BGE | 164.0348 | 68.61 | 113.9786 | 84.3753 | 72.2322 |

The Windows BGE run used `389.66 MiB` median peak RSS in marrow and `228.69 MiB` in ONNX Runtime. Executable size alone cannot predict working memory.

## Historical cross-framework inference (Track 1)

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

## Historical cross-framework GPU training (Track 2)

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

The current [CUDA](../results/phase10-gpu-train-pc.json) and [Metal](../results/phase10-gpu-train-macos.json) checks close the outer scope as well as the 50 inner scopes. Both report `LEAK_OK base=0 after=0`. Both also pass the AMP overflow check.

## Cold start, peak RSS, and binary size (Track 3)

This section records the first SIMD pass. The [full runs](#initial-full-runs) include the subsequent loader changes.

Each fresh process loads weights, runs F32 inference and writes `output.npy`. After the timer stops, the harness checks each file against the PyTorch F32 reference. The table shows median milliseconds and median peak RSS in MiB across five processes. Python runtimes include interpreter and import time. The Windows desktop was busy during this run, so treat its latencies as exploratory.

[Windows results](../results/cold-start-pc.json) and [macOS results](../results/cold-start-macos.json) include the minimum cosine similarity per runner. The original Track 3 measurements remain in the Track 1 and 2 receipts.

| Platform | Model | marrow CPU | ORT CPU | PyTorch CPU | Candle CPU | Candle Metal | MLX Metal |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Windows x64 | `resnet18_224` | `342.48` (`148.68`) | `600.67` (`173.55`) | `2582.62` (`584.75`) | n/a | n/a | n/a |
| Windows x64 | `bge_small_en_v1_5` | `558.9` (`392.36`) | `995.91` (`230.3`) | `2758.83` (`749.05`) | n/a | n/a | n/a |
| Apple M5 | `resnet18_224` | `113.76` (`184.64`) | `120.37` (`193.58`) | `499.22` (`299.73`) | `56.68` (`143.88`) | `57.58` (`124.56`) | `90.05` (`95.95`) |
| Apple M5 | `bge_small_en_v1_5` | `178.98` (`468.59`) | `116.49` (`236.41`) | `586.33` (`461.92`) | `87.74` (`272.83`) | `62.74` (`287.27`) | `92.25` (`179.2`) |

On the M5, Candle CPU leads both CPU workloads. The median for `marrow_run` is lower than ONNX Runtime on ResNet18 and higher on BGE. The ResNet18 p95 for marrow reaches `329.34` ms, compared with `135.18` ms for ONNX Runtime.

On disk, `marrow_run` occupies `1.39 MiB` on Windows and `1.25 MiB` on macOS. The Windows packages occupy `226.49 MiB` for ONNX Runtime and `4198.11 MiB` for CUDA PyTorch. The figures exclude weights and compare standalone executables with installed packages.

### First SIMD pass since `c2a2aa5`

The SIMD backend now reuses inputs and weights across output rows and columns. The F32 loader fills pooled storage directly. The [Windows](../results/cpu-pair-pc.json) and [macOS](../results/cpu-pair-macos.json) comparisons alternate the two release binaries on identical inputs. Each pair produced byte-identical files. These are separate sessions from the cross-framework table above.

| CPU cold median in ms | Windows before | Windows after | M5 before | M5 after |
| --- | ---: | ---: | ---: | ---: |
| BGE-small | 1017.8864 | 553.3978 | 474.1977 | 219.2426 |
| Llama prefill | 4766.8762 | 2132.5992 | 1879.231 | 702.4127 |
| ResNet18 | 718.8202 | 343.3627 | 289.7991 | 158.2123 |

Both BGE pairs exceeded the variability threshold on the first attempt. The files retain that attempt and the retry. The table reports the retry. Run `tools/bench_cpu_pair.py` with two release builds of `marrow_run.main` and the frozen model exports.

```sh
uv run --no-project --with numpy python tools/bench_cpu_pair.py build/before/marrow_run build/marrow_run --baseline-ref c2a2aa5 --output build/cpu-pair.json
```

### MiniResNet CUDA profiling

[Nsight Systems measurements](../results/cuda-gap-profile-pc.json) cover 41 forward pooling calls on an RTX 3060. Unrolling the spatial loop reduced their total from `3370760` to `1164886` ns. Full-step variation exceeded 10%, so the measurements do not establish a training speedup. The two convolution layout kernels still account for more GPU time than pooling.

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

## RTX 3060 ONNX CUDA Graph, paged `q4_0` KV, and hybrid serving

Measured on RTX 3060 (`sm_86`) across `v0.3.8` (`820df4a`, `f4488ce`, `5ed62ab`) and development builds for `v0.3.9` (`d4267d8`, `2f966c4`, Blood `0.0.30`).

![marrow serving on RTX 3060 with Qwen3-4B Q4_K_M, paged q4_0 and INT8 KV cache.](../assets/rtx3060-serve-4k.svg)

![marrow CUDA Graph and ONNX on RTX 3060.](../assets/rtx3060-graph-speedups.svg)

### ONNX persistent GPU session and CUDA Graph replay

| Model | Precision | Eager (ms) | CUDA Graph (ms) | Min (ms) | Speedup | Max abs vs CPU | Cosine |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `resnet18_224_f32.onnx` | F32 | `182.859` | `1.876` | `1.744` | `97.5x` | `3.725e-09` | `1.00000000` |
| `bge_small_en_v1_5_f32.onnx` | F32 | `221.429` | `4.338` | `3.909` | `51.0x` | `2.086e-07` | `1.00000000` |

### `marrow_serve` paged `q4_0` KV, `M=2..32` `dp4a`, and VRAM auto-budget

| Model | Config | KV dtype | VRAM (MiB) | 4K / 3.6K prefill (tok/s) | Decode throughput |
| --- | --- | --- | ---: | ---: | --- |
| `Qwen3-4B-Instruct-2507-Q4_K_M` | `4608x16` | `int8` | `8,998` | `1,540.1` | `118.9 tok/s` (`C=16`) |
| `Qwen3-4B-Instruct-2507-Q4_K_M` | `4608x16` | `q4_0` | `6,887` (`-2,111`) | `1,663.2` (`+8.0%`) | `113.1 tok/s` (`C=16`, `cos=1.000000`) |
| `Qwen3-4B-Instruct-2507-Q4_K_M` | `512x32` | `q4_0` | fits 12 GB | n/a | `221.0 tok/s` (`C=32`) |
| `Qwen3-4B-Instruct-2507-Q4_K_M` | `4608x32` auto-budget | `int8` | `11,689 / 12,288` | `1,749.6` (3,641 tok) | `9,216 -> 6,002` pages, zero WDDM paging |

### Native `Qwen3.5-9B` hybrid serving (`marrow_serve`, `--max-seq 2048`)

| Endpoint | Mode | Status | Wall (s) | Output |
| --- | --- | ---: | ---: | --- |
| `POST /v1/chat/completions` | Sync (`temperature=0`) | `200` | `0.431` | `'Paris'` (TTFT `409.53 ms`) |
| `POST /v1/chat/completions` | SSE (`stream: true`) | `200` | `0.383` | `14` events + `[DONE]`, primary colors |
| `POST /v1/messages` | Anthropic sync | `200` | `0.142` | `'4'` |
| `POST /v1/completions` | OpenAI sync | `200` | `0.188` | `' Tokyo.\nA. True\nB'` |

## Negative results and known caveats

- **Windows CPU A/A noise**: [phase1-bench-aa.json](../results/phase1-bench-aa.json) ran under ~49% desktop load (`9.6%` to `30.5%` CV). Qualified CPU A/A numbers use idle Apple Silicon.
- **Windows LP64 OpenBLAS missing**: `pkg/blas/cblas` fails linking on Windows. The default workspace uses pure-Blood `marrow_cblas`, while `marrow_cblas_sys` stays opt-in.
- **`MPSMatrixMultiplication` BF16 assertion**: macOS `27.3.1` rejects `MPSDataTypeBFloat16` in `MPSMatrixMultiplication`. `marrow_metal` routes BF16 GEMM through `MPSGraph`.
- **`bf16` NaN bit pattern**: `marrow_core.Bf16` canonicalizes quiet NaN to `0x7FC0`. PyTorch `2.16.0+cpu` on x86 emits `0xFFFF`.
- **Metal 4 NAX tiling**: the `64x32` kernel beats `MPS` at `1024^3` (`1.90x`). It matches `MPS` at `2048^3` (`1.02x`) and thrashes at `4096^3` (`0.15x`).
- **Windows `uv` launcher RSS**: `tools/bench_cold_start.py` reads `K32GetProcessMemoryInfo(GetCurrentProcess())` inside the child process on Windows and `/usr/bin/time -l` on macOS.
- **Windows `ort_cuda_graph_f32` jitter**: the earlier `resnet18_224` run hit `7.50 ms` median (`1.20 ms` min, `28.9%` CV) from brief desktop GPU scheduling jitter.
- **macOS `marrow_metal` `commitAndContinue`**: when `MPSGraphExecutable` splits a command buffer, `marrow_metal` reports full-step wall clock instead of the trailing sub-CB timestamp.
- **Blood `0.0.22` AOT resolve depth**: `tools/marrow_aot.py` splits graphs over `40` emitted nodes into `<= 32`-node helpers. This keeps `llama_85m_prefill.pt2` (`591` nodes) within compiler nesting limits.
- **GPU shim pool and descriptor caches**: `cuda_shim.c` and `metal_shim.m` dynamically grow pools past `4096` allocations. Both shims evict cached `cublasLt` and `MPSMatrixMultiplication` descriptors at capacity (`256` and `128` entries).

## Reproduce

Build `marrow_run.main` in release mode and place the executable under `build/`. Install the benchmark dependencies described in [the methodology](benchmark-methodology.md). Run the training gate first to prepare the shared binary fixtures. Use a fresh result filename to preserve earlier sessions.

On Windows with CUDA and the optional cuDNN path available, run the following commands from PowerShell.

```powershell
$env:MARROW_CUDNN="1"
$py = "build/bench_venv_cuda/Scripts/python.exe"
uv run --no-project --python $py python tools/export_competitor_models.py
uv run --no-project --python $py python tests/phase9_pt2_aot_gpu_gate.py
uv run --no-project --python $py python tests/phase10_gpu_train_gate.py
uv run --no-project --python $py python tools/bench_competitors.py --track all --out build/measurement-pc.json
```

To repeat CUDA graph inference alongside `torch.compile`, run this separate track with [PyTorch 2.11's Triton version](https://raw.githubusercontent.com/pytorch/pytorch/v2.11.0/.ci/docker/triton_version.txt). The [Windows wheel](https://pypi.org/project/triton-windows/3.6.0.post26/) loads through a temporary uv environment. Keep the CUDA toolkit on the library path. A single compiler thread avoids the Windows subprocess restriction.

```powershell
$env:TORCHINDUCTOR_COMPILE_THREADS="1"
uv run --no-project --with triton-windows==3.6.0.post26 --python $py python tools/bench_competitors.py --track cuda-compile --out build/compile-pc.json
uv run --no-project --with triton-windows==3.6.0.post26 --python $py python tools/bench_cuda_transformers.py --resnet --baseline build/previous.exe --baseline-cubin build/previous.cubin --startup --output build/cuda-conv.json
foreach ($precision in "f32", "tf32", "fp16") {
    uv run --no-project --with triton-windows==3.6.0.post26 --python $py python tools/bench_cuda_transformers.py --prefill --precision $precision --baseline build/previous.exe --baseline-cubin build/previous.cubin --startup --output "build/cuda-prefill-$precision.json"
}
```

On Apple Silicon use the local benchmark environment and build the optional Accelerate executable.

```bash
run_mac() { caffeinate -dimsu uv run --no-project --python build/bench_venv_mac/bin/python python "$@"; }
run_mac tools/export_competitor_models.py
run_mac tools/build_accelerate.py
run_mac tests/phase9_pt2_aot_gpu_gate.py
run_mac tests/phase10_gpu_train_gate.py
run_mac tests/metal_transformer_parity.py --out build/metal-inputs.json
run_mac tools/bench_competitors.py --track all --include-accelerate --out build/measurement-macos.json
run_mac tools/bench_metal_pair.py --output build/metal-pair.json
run_mac tools/bench_metal_order.py --output build/metal-order.json
```
