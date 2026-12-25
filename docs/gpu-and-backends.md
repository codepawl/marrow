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

## Device-resident storage and transfer

`StorageBuf.External` stores opaque GPU buffer handles (`u64` device pointers on CUDA, shared `MTLBuffer` slot IDs on Metal).

`marrow_core` exposes the stateless `DeviceTransfer` service for allocating, freeing, copying, and moving tensors:

- `ctx.to_device(tensor, target)` moves a tensor to `Device.Cuda` or `Device.Metal`.
- `ctx.to_cpu(tensor)` copies an external tensor back to CPU memory.
- `reg.to_device(mut ctx, root_id, target)` moves every parameter and buffer in a `ModuleRegistry` tree.
- `ctx.end_scope_device(mark)` releases unpinned external tensors and drains `pending_external_frees` back to the pool.

## Persistent inference graph sessions

Both GPU backends provide compile-once, run-many sessions for `.pt2` models:

- `marrow_cuda.CudaGraphSession` compiles a static-arena `CUDAGraph` once (`F32`, `TF32`, or `FP16`) with fused `bias+act` and `SiLU*Mul` kernels, and replays it with new inputs.
- `marrow_metal.MetalGraphSession` encodes each graph into one `MPSCommandBuffer` using native `F32` or `FP16` arenas. It fuses `bias+act` and `SiLU*Mul` kernels and caches `MPSGraphExecutable` Conv2D ops.

All silent wrong-output fallbacks were removed in both runners. General `permute`, `conv2d` (with batch, groups, and channel bias), `select`, `slice`, `cat`, `mean`, `sum`, `bmm`, and `softmax` execute directly on device.

## Native GPU training engines

Both `marrow_cuda/cuda_train.blood` and `marrow_metal/metal_train.blood` keep activations, gradients, and AdamW moments resident on device during each step.

- **CUDA (`RTX 3060`)**: uses `cublasLt` caching, block-parallel SDPA, and pooled VRAM. ResNet training stays NHWC with multi-block Welford BatchNorm, gather `col2im`, and conditional AdamW updates.
- **Metal (`Apple M5`)**: encodes each step in one `MPSCommandBuffer` with `MPSMatrixMultiplication` and cached `MPSGraphExecutable` Conv2D. It gates Conv2D `FP16` on `C_in >= 64` and `C_out >= 64`, and uses wall-clock fallback on `commitAndContinue`.
- **Mixed precision**: `AMP` FP16 pairs with `GpuGradScaler` to skip updates on `Inf`/`NaN` and halve the loss scale.

## Running GPU verification scripts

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
