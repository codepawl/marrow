# Spec 04: Serialization, `.pt2`, C/PyTorch Interop, CUDA, and Metal

This specification locks all wire formats, FFI boundaries, and GPU runtime contracts, aligned with verified Spikes A, B, C, and D (`2026-12-25`).

## 1. `.pt2` Archive Reader and `marrow-aot`

### 1.1 Verified ZIP Layout (Spike A & Spike B)

The root folder inside a `.pt2` ZIP archive is **dynamic** and equals the saved archive filename stem (`<stem>/`, verified live as `tiny_mlp/` inside `tiny_mlp.pt2`):

1. Open raw bytes with `zip.Archive.from_bytes_with(bytes, zip.Options.default())`.
2. Scan `archive.entries()` for the entry matching `*/models/*.json` and extract `<stem>` as the first `/` path segment.
3. Read `<stem>/archive_format` (must trim to `"pt2"`), `<stem>/archive_version` (`"0"`), and `<stem>/byteorder` (`"little"`).
4. Parse `<stem>/models/<name>.json` with `std.json.Doc.parse_bytes(...)`. Remember Blood `v0.0.22` iterators borrow explicitly: `elems_it.next(nodes)` and `fields_it.next(obj)`.
5. Locate `<stem>/data/weights/*_weights_config.json`, parse `config`, and read each `path_name` blob from `<stem>/data/weights/<path_name>` when `use_pickle == false`. Reject `use_pickle == true` with `MarrowError.InvalidArchive`.
6. Map integer `ScalarType` enums per PyTorch `schema.py` (`BYTE=1`, `CHAR=2`, `SHORT=3`, `INT=4`, `LONG=5`, `HALF=6`, `FLOAT=7`, `DOUBLE=8`, `COMPLEXFLOAT=10`, `BOOL=12`, `BFLOAT16=13`, `UINT16=28`, `UINT32=34`, `UINT64=35`).
7. Decode externally-tagged `Argument` objects across all `31` variants (`as_none`, `as_tensor`, `as_tensors`, `as_int`, `as_ints`, `as_float`, `as_floats`, `as_string`, `as_strings`, `as_sym_int`, `as_sym_ints`, `as_scalar_type`, `as_memory_format`, `as_layout`, `as_device`, `as_bool`, `as_bools`, `as_sym_bool`, `as_sym_bools`, `as_graph`, `as_optional_tensors`, `as_custom_obj`, `as_operator`, `as_sym_float`, `as_sym_floats`, `as_optional_tensor`, `as_complex`, `as_nested_tensors`, `as_int_lists`, `as_string_to_argument`, `as_float_lists`).

### 1.2 Selective Decomposition Exporter (`marrow-export`)

```python
table = dict(torch.export.default_decompositions())
for target in [
    torch.ops.aten.linear.default,
    torch.ops.aten.scaled_dot_product_attention.default,
    torch.ops.aten.rms_norm.default,
    torch.ops.aten.silu.default,
]:
    table.pop(target, None)
ep = torch.export.export(model, example_inputs).run_decompositions(decomp_table=table)
torch.export.save(ep, f"{stem}.pt2")
```

Spike A verified `all_outside_197_ops = []` across `TinyMLP`, `MiniTransformer`, `MiniResNet`, `NestedPyTree`, and a `CrossEntropyLoss` training step graph.

### 1.3 Verified `PyTree` Protocol `1` Format (Spike A)

`module_call_graph[0].signature.in_spec` and `out_spec` serialize as a JSON two-element array `[1, node]`:

- `node` keys: `"type"` (string or `null` for leaf tensor), `"context"` (**JSON-encoded string**, such as `"null"`, `"[]"`, or `"[\"x\", \"mask\"]"`), and **`"children_spec"`** (singular, array of child nodes).
- Supported `type` values for `marrow_io`: `null` (leaf), `"builtins.tuple"`, `"builtins.list"`, `"builtins.dict"`.

### 1.4 `marrow-aot` Static Codegen

Emits a standalone `.blood` file with one `pub fn forward(mut ctx: Context, weights: &Weights, inputs: ...) -> ... needs { Backend }` function in topological node order, eliminating JSON graph dispatch overhead. Compiles with `blood build --release --opt 3 --lto full`.

## 2. `safetensors`, `GGUF`, `.mckpt`, and `marrow-convert`

- **`safetensors` format** (`caps: []` over `[u8]`):
  - Bytes `0..8`: little-endian `u64` `header_len`.
  - Bytes `8..8+header_len`: UTF-8 JSON object mapping tensor name -> `{"dtype": "F32"|"F16"|"BF16"|"I64"|"I32"|"U8"|"BOOL", "shape": [...], "data_offsets": [begin, end]}` plus optional `"__metadata__"`.
  - Bytes `8+header_len..`: contiguous little-endian tensor payloads addressed by `data_offsets`.
  - Safety checks: reject `header_len > 100 MiB`, overlapping `data_offsets`, or out-of-bounds slices.
- **`GGUF` adapter**: Reuses official Blood `pkg/gguf` (`caps: []`) for v2/v3 metadata and tensor layouts, plus dequantization hooks for `Q8_0` (`block = 32` int8 + `f16` scale).
- **`.mckpt` native training checkpoint bundle** (directory or `.zip`):
  - `weights.safetensors`: model parameters and buffers.
  - `optim.safetensors`: optimizer moment states keyed `<param_fqn>.m`, `<param_fqn>.v`.
  - `meta.json`: `{"format": "mckpt", "version": 1, "step": u64, "epoch": u64, "lr": f64, "grad_scaler": f64, "philox_seed": u64, "philox_offset": u64, "scheduler_state": {...}}`.
- **`marrow-convert` offline Python CLI**: Converts legacy `.pt`/`.pth` checkpoints using `torch.load(path, map_location="cpu", weights_only=True)` into `safetensors` or `.mckpt`. Blood never parses Python pickle.

## 3. `marrow_py` Zero-`unsafe` C ABI and `DLPack`

Empirical Spike C verified `blood build cdylib_probe --emit cdylib --emit-header marrow_probe.h -o marrow_probe.dll` (`0` `unsafe`, `max_abs_diff = 0.0` calling directly on `torch.randn(1024)`).

- **Manifest rule**: Declare `ffi: Ffi { symbols: ["marrow_*"] }` in `marrow_py/package.blood`. Never put `allow_ffi` on `Package`.
- **Slice ABI**: Blood automatically maps `[T]` to `(const T*, size_t)` and `mut [T]` to `(T*, size_t)`.
- **Zero-copy `DLPack` struct (`@repr(C)`)**:
  - `DLDevice { device_type: i32, device_id: i32 }` (`kDLCPU = 1`, `kDLCUDA = 2`, `kDLMetal = 8`).
  - `DLDataType { code: u8, bits: u8, lanes: u16 }` (`kDLInt = 0`, `kDLUInt = 1`, `kDLFloat = 2`, `kDLBfloat = 4`, `kDLComplex = 5`, `kDLBool = 6`).
  - `DLTensor { data, device, ndim, dtype, shape, strides, byte_offset }`.
  - `DLManagedTensor { dl_tensor, manager_ctx, deleter }`.
- **Thread safety**: External caller threads invoke `blood_thread_enter()` once before entering Blood and `blood_thread_leave()` on exit (declared automatically in `--emit-header`). Check `blood_last_trap_code()` (`0` = ok) after every call.

## 4. `marrow_cuda` (`Windows`/`Linux`, Opt-In FFI Package)

Spike D verified both halves on Windows 11 with an RTX 3060, CUDA `13.5` and LLVM `21.1.8`.
1. `cublasLt64_13.dll` (version `131000`) loads and creates a `cublasLtHandle_t` (`status == 0`).
2. `blood build --emit ir` (31 shards) -> `opt.exe` -> `llc.exe -march=nvptx64 -mcpu=sm_86` -> `ptxas.exe V13.5.37 --gpu-name=sm_86` emits valid `cubin` with zero errors.

### Architecture

- **GEMM / Attention**: Route `mm`, `bmm`, `addmm`, `linear`, and `conv2d` (im2col/implicit GEMM) through `cublasLt` (`F32`, `F16`, `Bf16` Tensor Core layouts with cached algorithm heuristics).
- **Fused elementwise/norm/RoPE/softmax kernels**: Write in pure Blood using `extern service Gpu` (wired bare via `provide { pkg.Gpu }` in kernel entry shards, never a mock layer) and lower via `blood --emit ir -> opt -> llc -march=nvptx64`. Switch to native `--target nvptx64` when `anomalyco/blood#267` lands.
- **`CachingAllocator`**: Maintain per-stream small (`<= 1 MiB`) and large (`> 1 MiB`) free lists, split oversized blocks, track `record_stream(event)` cross-stream lifetimes, and on `CUDA_ERROR_OUT_OF_MEMORY` flush unused blocks before retrying allocation once.
- **Transfers and graphs**: Support pinned host buffers (`cuMemHostAlloc`), async H2D/D2H (`cuMemcpyHtoDAsync`), `Stream`/`Event` barriers, and `CUDAGraph` capture/replay for static decode or training loops.
- **FlashAttention / FlexAttention**: Fused online-softmax tiled SDPA kernel supporting causal masks, GQA (`kv_heads <= heads`), and block-sparse mask callbacks.

## 5. `marrow_metal` (`macOS`, Opt-In FFI Package)

- **Near-term**: Follow `anomalyco/blood#274`'s verified thin Objective-C `c_sources` shim pattern (`metal_gpu.m` + `mps_gemm.m`) exposing `MPSMatrixMultiplication` batched 3D GEMM (`F32`, `F16`, `Bf16`) plus MSL compute pipelines for elementwise/norm/RoPE/SDPA.
- **Long-term seam**: Depend directly on upstream `pkg/gpu/metal` and `pkg/gpu/mps` once PR `#274` merges into `anomalyco/blood`.
- Unified memory on Apple Silicon shares CPU/GPU pages (`MTLStorageModeShared`), allowing zero-copy host reads without explicit H2D/D2H staging.
