# GPU and Backends

`marrow` isolates hardware GPU and LP64 BLAS drivers inside opt-in packages outside root `workspace.blood`. Pure core packages always keep `caps: []` and `0 unsafe`. Only the `marrow_py` Python oracle bridge lives inside default `workspace.blood` to support cross-framework parity tests.

## Available backends

| Package | Hardware | Compute API | Scope |
| --- | --- | --- | --- |
| `marrow_core` (`Backend.CpuSimd`) | x64 / ARM64 CPU | SIMD `f32x8` | Default portable backend |
| `marrow_cblas` | Any CPU | Pure-Blood `blas.Ref` | Reference fallback |
| `marrow_cblas_sys` | macOS / Linux | Accelerate / OpenBLAS | Opt-in LP64 CPU BLAS |
| `marrow_cuda` | NVIDIA GPUs | `cublasLt`, `CUDAGraph`, NVPTX | Opt-in CUDA inference and training |
| `marrow_metal` | Apple Silicon | `MPS`, `MPSGraph`, MSL | Opt-in Metal inference and training |
| `marrow_run` | AMD GPUs | HIP, rocBLAS | [Experimental FP32 matrix offload](agent-quickstart.md#experimental-rocm-offload) for ONNX, `.pt2` and dense Hugging Face generation |

Both `marrow_cuda` and `marrow_metal` declare `caps: []` in `package.blood`. Blood gates their native linking through `ffi:` declarations and `allow_ffi: true` in caller dependencies.

## Optional Apple CPU runner

From the repository root on macOS, build the native runner in an isolated workspace.

```sh
uv run --no-project python tools/build_accelerate.py
./build/marrow_run_accelerate model.pt2 --inspect
./build/marrow_run_accelerate model.pt2 --in input.npy --out output.npy
```

This variant links Accelerate at the application boundary and enables a vector approximation of erf for contiguous F32 GELU. The default CPU runner still uses scalar erf. The two can differ in the last digits. Both take the same arguments. See the [cold-start measurements](benchmarks.md#initial-full-runs).

## Device-resident storage and transfer

`StorageBuf.External` stores opaque GPU buffer handles (`u64` device pointers on CUDA, shared `MTLBuffer` slot IDs on Metal).

`marrow_core` exposes the stateless `DeviceTransfer` service for allocating, freeing, copying, and moving tensors:

- `ctx.to_device(tensor, target)` moves a tensor to `Device.Cuda` or `Device.Metal`. It preserves `F32`, `I64`, `F16`, `Bf16`, `Bool`, and `C64` bytes.
- `ctx.to_cpu(tensor)` copies an external tensor back to CPU memory with its exact original `dtype`.
- `reg.to_device(mut ctx, root_id, target)` updates `TensorMeta` in place across a `ModuleRegistry` tree. Layer struct handles stay valid on the target device.
- `ctx.end_scope_device(mark)` releases unpinned external tensors and drains `pending_external_frees` back to the pool.

## Persistent inference graph sessions

Both GPU backends provide compile-once, run-many sessions for `.pt2` models:

- `marrow_cuda.CudaGraphSession` compiles a static-arena `CUDAGraph` once (`F32`, `TF32`, or `FP16`) with fused `bias+act` and `SiLU*Mul` kernels, and replays it with new inputs. If `cuStreamEndCapture` or replay fails, `marrow_cg_compile*` logs `cuGetErrorString` to `stderr`. It returns a non-zero error code instead of claiming success.
- `marrow_metal.MetalGraphSession` encodes each graph into one `MPSCommandBuffer` using native `F32` or `FP16` arenas. It fuses `bias+act` and `SiLU*Mul` kernels and caches `MPSGraphExecutable` Conv2D ops. `marrow_mg_compile` runs one warmup command buffer to prime `MPSGraphExecutable` and pipeline objects. Metal has no direct `CUDAGraph` capture equivalent.

All silent wrong-output fallbacks were removed in both runners. General `permute`, `conv2d` (with batch, groups, and channel bias), `select`, `slice`, `cat`, `mean`, `sum`, `bmm`, and `softmax` execute directly on device.

Both C and Objective-C GPU shims (`cuda_shim.c` and `metal_shim.m`) hold single-thread, single-GPU global pools and descriptor caches without cross-thread locks. Invoke GPU session and training APIs from one dedicated host thread per process.

For `.pt2` models with embedding layers (`bge_small`, `llama_85m`, `resnet18`), `skip_checked_classes` (in `pkg/marrow_core/context.blood`, `device_backend.blood`, and `tools/marrow_run/main.blood`) and `graph_capturing` guards in `cuda_shim.c` enable full `CUDAGraph` capture (`4.402 ms`, `7.428 ms`, and `1.691 ms` median on idle RTX 3060, `cos=1.0000000`). GPU ONNX execution (`run_onnx_device`) runs `bge_small` in `198.034 ms` idle (`100.38 ms` boosted, `37.2x` to `73.4x` faster than Wave 1). `mg_build_lt_gemm` in `cuda_shim.c` also fuses `cuBLASLt` `GELU_BIAS` (`36`) and `RELU_BIAS` (`6`) epilogues with automatic bias-only fallback.

Metal can combine a convolution stack or an attention stack into one [MPSGraph executable](https://developer.apple.com/documentation/metalperformanceshadersgraph/mpsgraphexecutable). Embedding lookup still reads the current token IDs. The decoder binds most uploaded weights directly. Compatible FP16 projections share a packed copy. Updating a compiled weight disables the combined path. A request for an intermediate value uses the individual kernels.

On Apple GPU family 10 and newer, a Metal 4 decoder uses [Metal Performance Primitives](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf) for F32 and mixed FP16 training. It keeps attention scores, reductions, residuals, parameter gradients and AdamW state in F32. It requires a macOS 26 or newer SDK and runtime. Eligible decoders have at most 256 positions, a head width divisible by 16 and feed-forward and vocabulary widths divisible by 16.

The scratch budget is the smaller of 1 GiB and a quarter of the recommended working set. Unsupported shapes and allocation failures use the previous path. Set `MARROW_METAL_MPP=0` to compare with MPSGraph.

Set `MARROW_METAL_COMPILE=0` before launching the process to compare individual Transformer inference kernels and training kernels with their compiled versions. The convolution inference cache is independent. Run `uv run --no-project python tools/bench_metal_pair.py --output results/metal-graphs-macos.json` in the benchmark environment after preparing the shared fixtures. This test alternates both paths and checks output or loss agreement. The first compilation adds startup cost. Warm timings exclude it.

Run the input, output and weight update test on macOS with the following commands.

```sh
clang -O2 -fobjc-arc tests/metal_stack.m -o build/metal_stack -framework Foundation -framework Metal -framework MetalPerformanceShaders -framework MetalPerformanceShadersGraph
./build/metal_stack
```

### Convolution inference on CUDA

For FP16 convolution, the graph compiler can write image patches directly to the half input buffer of the next matrix multiply. F32 and TF32 keep the column data in F32. A 3 by 3 kernel writes a whole patch per thread.

The compiler can combine bias, an optional residual addition and ReLU for a full convolution output. An extra consumer of the raw projection or residual sum keeps the separate operations. Older kernel modules use the original path. Run `tests/cuda_conv_graph.py` to check groups, dilation, stride and extra consumers.

### Transformer inference on CUDA

The CUDA graph compiler recognizes split-half rotary embeddings from the model’s slices, products and concatenation. It checks the table shapes and uses the exported sine and cosine values. It can also pass grouped K and V heads directly to attention when only attention consumes the expanded tensors. Model outputs and concatenation inputs count as consumers.

On Ampere and newer GPUs, the FP16 path uses one warp per 16 query rows. It keeps the attention scores and reductions in F32. The matrix operands use FP16, including the normalized probabilities for the final product. This path supports head widths of 32 or 64, query lengths divisible by 16 and key lengths divisible by 32, up to 128 positions. Causal attention is supported. An explicit mask, unsupported layout or older cubin uses the existing path.

For eligible FP16 projections, GELU and gated SiLU can prepare the next matrix input while keeping the F32 result. A residual addition followed by LayerNorm or RMSNorm can do the same for widths divisible by 128 up to 1024. The residual remains available to later branches. `tests/cuda_graph_fusion.py` exports graphs with and without these extra consumers.

For self-attention with three frozen biased projections, the compiler can pack the weights into one FP16 matrix. The input and output stay in token order. The intermediate projections must be private. The unmasked or causal sequence length must be divisible by 32 and at most 128. Head width must be 32 or 64.

For grouped attention with three frozen, bias-free projections and shared rotary tables, the compiler packs only the original K and V heads. It rotates Q and K inside the packed buffer. The FP16 projection rounds before rotation. Rotation uses F32 arithmetic and rounds again for attention. Unrelated consumers, different tables and unsupported shapes keep the separate operations.

A bias-free SiLU gate and its parallel projection can also share one matrix product. Both outputs round to FP16 before the elementwise operations in F32. The compiler keeps the separate projections when another operation reads either intermediate.

The packed buffers have a 64 MiB limit per projection group and a shared 128 MiB limit per graph. Set `MARROW_CUDA_PACK_QKV=0` to disable attention packing or `MARROW_CUDA_PACK_GATE=0` to disable gate packing.

For batch-one encoders with compatible frozen biases, F32 and TF32 use a separate layout. A single projection writes adjacent Q, K and V channels for each token. Batched cuBLASLt operations read the original rows with a stride between heads. The output uses token order.

For F32 heads of width 32, a warp computes two output rows together and reuses each value load. The F32 graph can also combine residual addition with layer normalization. The graph keeps its original ungrouped path when the layout is unsupported.

Batch-one grouped decoders in F32 and TF32 can use a packed projection. A single kernel then rotates Q and K and rearranges all three sets of heads. The kernel preserves the original KV head count. It reuses the projection buffer for the attention result. Both this path and the encoder layout respect `MARROW_CUDA_PACK_QKV=0`.

For F32 and TF32, the loader uploads compatible Q, K and V tensors into adjoining slices of one allocation. Each projection retains its own address for independent reads. The graph checks adjacency and allocation ownership before using the combined projection. In the benchmark output, `shared_weight_bytes` counts the portion of `packed_weight_bytes` already stored in the original weights.

Before capture, cuBLASLt can time up to eight algorithms for repeated F32 or TF32 projections and three for repeated biased FP16 projections. Candidates must share the compute type and operand layouts. TF32 also tests algorithms that need no workspace and can tune a single wide output projection. For large TF32 outputs, trials can use the destination if it is separate from both inputs, unredirected and bias free. The real operation overwrites the entire trial result. The TF32 decoder can fuse a residual addition with RMS normalization.

Set `MARROW_CUDA_TUNE=0` to skip this setup cost. The JSON reports the algorithm choices, packed weight bytes and total FP16 weight bytes. Packed FP16 weights count toward both totals.

Build `pkg/marrow_cuda/kernels/graph_ops.cu` as `build/marrow_cuda_graph_ops.cubin` with NVCC for the target GPU. Set `MARROW_CUDA_REPORT_PATH=1` to inspect kernel selection during capture.

### Transformer inference on Metal 4

The Metal 4 compiler recognizes compatible post-LayerNorm encoders and single-batch causal decoders. It checks data dependencies, attention layout, rotary tables and residual connections. The decoder reads the model’s saved sine and cosine values. It shares K and V across query heads and runs the full vocabulary projection.

A threadgroup can compute 16 rows of attention at a time for a sequence of 128 positions. The encoder path supports a head width of 32. Causal decoder prefill supports 64 and shares keys and values across groups of query heads.

Scores stay in F32 in threadgroup memory. The kernel stores the result in token order, so the graph skips two full attention buffers and the head merge. Other shapes use separate operations. [The prefix test](../tests/prefill_variants.py) changes the second half of the input and checks every earlier logit for exact equality.

Each graph has a 128 MiB limit for extra buffers. Other graphs keep the previous execution path. Use `MARROW_METAL_MPP=0` to compare both paths.

### Packed decoder projections

On Metal, the FP16 inference compiler can combine three bias-free projections of one activation into a single matrix multiplication. It keeps the original weights for intermediate reads and invalidates the stack on a weight update. Packed weights have a 64 MiB budget per graph. Set `MARROW_METAL_PACK_QKV=0` to disable packing. The [paired memory run](../results/metal-pack-memory-macos.json) includes the cost of retaining both copies.

## Native GPU training engines

Use [the decoder example](../examples/decoder_gpu/README.md) to train a supported `Sequential` model on either device. The runner wires `marrow_metal.MetalTrainSys` and `marrow_metal_nn.Decoder` on Apple Silicon, or `marrow_cuda.CudaTrainSys` and `marrow_cuda_nn.Decoder` on CUDA. The two adapters declare no native symbols. Enable `allow_ffi: true` on the application dependencies for both the chosen runtime and its adapter. User training functions can request `marrow_nn.DecoderBackend` alone.

The trainer checks for gradient overflow on every update. The plain FP16 performance tests use the lower-level unscaled path with overflow checks disabled. Use the AMP rows when comparing scaled training.

Both `marrow_cuda/cuda_train.blood` and `marrow_metal/metal_train.blood` keep activations, gradients, and AdamW moments resident on device during each step.

- **CUDA (`RTX 3060`)**: uses `cublasLt` caching with FIFO descriptor eviction, block-parallel SDPA, dynamically growing pooled VRAM with `dev_scratch_reserve` OOM recovery, `empty_device_cache` (`DEV_OP_EMPTY_CACHE = 65`) anti-slab-pinning pool guards, portable multi-arch fatbins (`compute_75` PTX + `sm_75..90`), `CudaTrainGraph`, and `O(D^2)` linear-attention backward kernels (`ag_sdpa_window`, `ag_causal_conv1d`, `ag_gated_delta_rule_ext`, `ag_momentum_delta_rule_ext`, `ag_sparse_bank_gdn`). ResNet training stays NHWC with multi-block Welford BatchNorm, gather `col2im`, and conditional AdamW updates. Shared-memory slot-0 WAR barriers (`device_ops.inc.cu`, `e4_ops.cu`) and divergent `__syncthreads()` checks are enforced across all `pkg/marrow_cuda/kernels/*.cu` files by `check_cuda_smem_barriers()` in `tests/regression_guard.py`.
- **Metal on Apple Silicon** compiles Llama and MiniResNet forward and backward passes and matches CUDA opcodes `65` through `73` (`empty_device_cache`, `ag_sdpa_window`, `ag_causal_conv1d`, `ag_gated_delta_rule_ext`, `ag_momentum_delta_rule_ext`, and `ag_sparse_bank_gdn`). Each step binds the current parameters and gradient buffers. AdamW and overflow checks stay outside the graph. The graph uses F32 master weights, normalization and residuals. Mixed precision casts projection and convolution operands to FP16. Streaming attention handles sequences above 1,024 tokens or more than 16,777,216 score elements.
- **Mixed precision**: `AMP` FP16 pairs with `GpuGradScaler` to skip updates on `Inf`/`NaN` and halve the loss scale.

### Optional cuDNN 9 training

For TF32 or FP16 MiniResNet, set `MARROW_CUDNN=1` before starting the process. Put the cuDNN 9 runtime and its libraries on the loader path. On Windows the runtime DLL is `cudnn64_9.dll`.

The opt-in path uses [cuDNN 9 convolution routines](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-cnn-library.html) for 3x3, stride-one layers. It saves the input for backward and packs filters in the existing workspace. The serialized model still uses OIHW.

```powershell
$env:MARROW_CUDNN = "1"
uv run --no-project --with torch --with numpy python tests/phase10_gpu_train_gate.py
```

The setting is cached on the first TF32 or FP16 convolution. Unset it or set it to `0` for the default im2col implementation. F32 uses the default path. FP16 casts the activations, filters and output gradients while keeping F32 master weights. The classifier uses F32 for small shapes. A requested but unavailable cuDNN 9 library returns an error.

This adapter uses the legacy v9 CNN API. Revisit the graph API before supporting another major version. Tested on Windows with an RTX 3060.

## GPU-resident KV-cache decode and quantized GEMM

Eval-mode `Sequential` causal decoders run autoregressive decoding directly on CUDA or Metal through `marrow_nn.DecoderInferBackend`, implemented by `marrow_cuda_nn.DecoderInfer` and `marrow_metal_nn.DecoderInfer`.

- **Static KV cache and single-launch replay**: each session preallocates `[kv_heads, max_seq, head_dim]` buffers per layer. On CUDA, `seq_q == 1` captures one `CUgraphExec` and advances a device counter (`d_pos`) via `t_kv_inc_pos`. When `marrow_serve` enables `paged_only` (`marrow_cuda_kv_set_default_paged_only`), non-paged scratch caps at `act_seq = min(max_seq, 512)`, saving `903 MiB` VRAM on Qwen3-4B at `max-seq 4608`. Metal encodes each decode token in one `commandBufferWithUnretainedReferences` and one compute encoder.
- **Paged Tensor Core prefill, 8-warp split-KV decode, and dynamic NVTX**: on CUDA, `e4_kv_paged_flash_tc_f16` and `e4_kv_paged_flash_tc_i8` run `m16n8k16` Tensor Core paged prefill (`head_dim` 64 or 128), and `e4_kv_paged_gqa_sdpa_f32`/`f16`/`i8` split keys across 8 warps with zero per-token `__syncthreads()` and 1 final merge barrier (raising Qwen3-4B 4K paged prefill to `2.657 s` / `1,531.4 tok/s` and `C=16` uncached decode to `150.30` to `153.14 tok/s` on idle RTX 3060). Unpaged decode (`t_kv_gqa_sdpa_devpos_f32` and `mt_kv_gqa_sdpa_f32`) splits keys across 4 warps (128 threads), both backends fuse QKV and Gate+Up+SwiGLU launches, and Metal prefill (`seq_q >= 8`) runs `simdgroup_float8x8` 32x32x32 tiled GEMM for F32, FP16, INT8, and INT4. `cuda_shim.c` and `marrow_hybrid_shim.c` also dynamically load `nvToolsExt64_1.dll` or `libnvToolsExt.so` with no-op fallback around `prefill`, `decode_step`, `paged_prefill`, `paged_decode`, `hybrid_step`, and `qlora_dequant`.
- **Weight-only quantization, `IQ4_XS` GPU GEMV, and symmetric `q4_0` KV**: `marrow_core` provides pure-Blood `f32x8` SIMD kernels for INT8 (`quant_gemm_i8_simd_f32`) and INT4 (`quant_gemm_i4_simd_f32`). CUDA adds W8A16 small-batch Tensor Core GEMM (`t_gemm_q8_w8a16_f32` for `seq_q = 2..32`), native `IQ4_XS` GPU GEMV (`t_gemv_iq4_xs_f32` and `t_deq_iq4_xs_to_f16`), and symmetric `--kv-dtype q4_0` kernels (`t_kv_*_q4_sym`). `marrow_io` packs INT8/INT4 in `safetensors` (`I8`/`U8` plus `F32` scales and zeros) and converts GGUF `Q4_0` and `Q4_K` losslessly. Use `model.pack_quantized_state` and `DecoderGenerator.from_quantized_state` to load quantized decoders straight into GPU VRAM without materializing F32 weights.

## Running GPU verification scripts

Use `uv run --no-project --with torch --with numpy` for CPU exports, `phase11_examples_gate.py`, and `phase9_pt2_aot_gpu_gate.py`. On Windows, PyTorch CUDA competitor benchmarks and GPU training checks with CUDA-enabled PyTorch use `build\bench_venv_cuda\Scripts\python.exe`.

Windows RTX 3060:

```powershell
uv run --no-project --with torch --with numpy python tests/phase9_pt2_aot_gpu_gate.py
uv run --no-project --with torch --with numpy python tests/phase10_gpu_train_gate.py
```

macOS Apple M5:

```bash
uv run --no-project --with torch --with numpy python tests/phase9_pt2_aot_gpu_gate.py
uv run --no-project --with torch --with numpy python tests/phase10_gpu_train_gate.py
```
