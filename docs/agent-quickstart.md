# Agent and Developer Quickstart

Use the [skill](../skill/SKILL.md) as the task index. Paths here start at the extracted bundle or repository root. On Windows, append `.exe` to native executable paths.

## Check the native tools

1. Run `marrow_run --info` to discover the available commands, graph formats and flags.
2. Run `marrow_run doctor --json` to read `recommended_backend`, `free_vram_bytes` and `cached_models`.
3. Use `marrow_run models --json` and `marrow_run fit MODEL --json` before loading local weights. A memory estimate does not guarantee model support.

The [full bundle](getting-started.md#run-a-prebuilt-executable) includes `marrow_run`, `marrow_hub`, `marrow_serve`, `marrow_mcp`, `marrow_bench`, the project CLI and Hybrid trainer. Keep the adjacent CUDA modules on Windows and Linux. Use `marrow_run --version` and `marrow --version` to confirm the same runner version. Use the [CPU smoke test](../skill/SKILL.md#verify-the-setup-without-weights) before touching real checkpoints.

Agents working in a different directory can start with the absolute path to `skill/SKILL.md` from the installation. Keep its sibling docs and recipes in place so links resolve. Add the bundle's `build` directory to the agent process PATH, or call tools by absolute path.

## Connect an MCP client

1. Configure a stdio server with the absolute path to `build/marrow_mcp` as its command and no arguments.
2. Send `initialize` and `notifications/initialized`, then call `tools/list` for the running server's input schemas.
3. Call `marrow_info` with `{}`, omitted `arguments`, or `arguments: null` to verify the connection before loading weights.

| Tool | Input |
| --- | --- |
| `marrow_info` | No arguments (`{}`, omitted, or `null`) (returns version, `recommended_backend`, `cuda_sm`, VRAM, sandbox caps) |
| `marrow_doctor` | No arguments (`{}`, omitted, or `null`) (full runtime health report matching `marrow_run doctor --json`) |
| `marrow_models` | No arguments (`{}`, omitted, or `null`) (lists locally cached GGUF and safetensors models) |
| `marrow_inspect` | `model_path` (supports GGUF, ONNX, `.mckpt` v2 checkpoint directory with `meta.json`, or raw file) |
| `marrow_fit` | `model_path`, optional `max_seq` (estimates `fp16`, `int8`, and `q4_0` KV cache budgets) |
| `marrow_generate` | `model_path`, `tokenizer_path`, `prompt`. Pass `json_schema` as a JSON string. |
| `marrow_quantize` | `model_path`, `out_path`, optional `mode` (`i4`, `q8_0`, `q4_0`, `q4_k`, `iq4_xs`) and `group_size` |

Check JSON-RPC `error` first and then `result.isError`. Parse JSON from `result.content[0].text`. The server works with local files. Use [Hub](model-hub.md) separately to download weights. Training, evaluation and serving use the [CLI recipes](../skill/SKILL.md#native-command-reference).

From the bundle or checkout, run `uv run --no-project python tests/mcp_client_regression.py build/marrow_mcp` to exercise error recovery and a Unicode path in one session.

## Inspect the source toolchain

Run the Python diagnostic from the checkout to check the compiler, GPU backend and local builds.

```sh
uv run --no-project python tools/marrow_cli.py doctor --json
```

The command prints one JSON object with `blood_bin`, `cuda_gpu`, `metal_gpu`, `marrow_run_ready`, `recommended_backend`, `core_caps`, and `core_unsafe`.

## Inspect and run `.pt2` models without Python

`marrow_run` executes exported `.pt2` models on CPU with zero Python runtime. It supports fast metadata-only inspection, runtime discovery, and structured JSON output.

1. Query supported formats and flags.

```sh
./build/marrow_run --info
```

The result includes `version`, `backend`, `core_caps`, `core_unsafe`, `formats`, and `flags`.

2. Inspect a `.pt2` or `.onnx` model without loading weight tensors, optionally exporting a 3-level semantic HTML report (`pkg/marrow_prof/visualizer.blood`, `caps: []`, `0 unsafe`).

```sh
./build/marrow_run model.pt2 --inspect --view report.html
./build/marrow_run model.onnx --inspect --view onnx_report.html
```

It prints JSON with `inputs` (`name`, `dtype`, `shape`), `outputs`, `weights`, and `nodes`.

3. Run inference with JSON status, Perfetto `--trace` (including `gpu_mem_info` VRAM counters), and `--view` semantic HTML reports.

```sh
./build/marrow_run model.pt2 --in input.npy --out output.npy --trace trace.json --view report.html --format json
./build/marrow_run generate MODEL --prompt "Hello" --trace trace.json --view report.html --json
./build/marrow_run hybrid MODEL --prompt "Hello" --trace trace.json --view report.html --json
./build/marrow_run fit MODEL --view fit.html --json
```

`--trace <FILE>` is supported across `.pt2`, `.onnx`, `generate`, `hybrid`, `train`, and `finetune`. `--view <FILE>` is supported across `.pt2`, `.onnx`, `generate`, `hybrid`, `fit`, and `--inspect --view` (not `train` or `finetune`).

On success, stdout receives one JSON object with `status`, `load_ms`, `warmup`, `iters`, `median_ms`, `mean_ms`, `min_ms`, `nodes`, and `outputs`. On failure, stderr receives `{"status":"error","code":...,"message":...}` with a non-zero exit code.

You can also invoke these flows through `tools/marrow_cli.py`:

```sh
uv run --no-project python tools/marrow_cli.py inspect model.pt2 --json
uv run --no-project python tools/marrow_cli.py run model.pt2 --in input.npy --out output.npy --bench --json
```

## Run GPU KV-cache and quantized decode

`tools/marrow_cli.py` detects CUDA on Windows/Linux and Metal on macOS automatically.

1. Verify GPU KV-cache decode parity and zero VRAM leaks.

```sh
uv run --no-project python tools/marrow_cli.py decode --verify --json
```

2. Verify weight-only INT8 and INT4 GEMM, decode parity, and direct quantized `safetensors` GPU loading.

```sh
uv run --no-project python tools/marrow_cli.py quant --verify --json
```

3. Measure resident decode and quantization. Run the rival script with a GPU-enabled PyTorch environment. On Apple Silicon, include MLX in that environment.

```sh
uv run --no-project python tools/marrow_cli.py decode --out build/gpu-kv-decode.json
uv run --no-project python tools/marrow_cli.py quant --out build/quant-decode.json
python tools/bench_decode_rivals.py --out build/decode-rivals.json
```

## Save and load quantized decoders directly on GPU

Pure-Blood `marrow_nn` packs a `Sequential` causal decoder into compact `I8` or `U8` tensors without materializing F32 projections on reload.

```blood
let q_ctx = marrow_core.Context.default(0u64)
let state = model.pack_quantized_state(mut q_ctx, ctx, reg, marrow_nn.DecodeMode.Int4, 64u64)?
let bytes = marrow_io.write_safetensors(q_ctx, state)?

let load_ctx = marrow_core.Context.default(0u64)
let loaded = marrow_io.read_safetensors(mut load_ctx, bytes.view_of(), true)?
let gen = marrow_nn.DecoderGenerator.from_quantized_state(
    load_ctx, loaded, plan.shape, max_seq, marrow_nn.DecodeMode.Int4, 64u64,
)?
let tokens = gen.generate(prompt, marrow_nn.GenerateConfig.greedy(64u64))?
gen.close()?
```

## Zero-copy Python DLPack v1 bridge

`python/marrow/__init__.py` wraps `pkg/marrow_py/dlpack_bridge.c` (`build/marrow_dlpack.dll` on Windows, `libmarrow_dlpack.so` on Linux, `libmarrow_dlpack.dylib` on macOS) for zero-copy tensor exchange with PyTorch and NumPy:

- **CUDA zero-copy (`K_DL_CUDA`, `device_type = 2`)**: imports and exports GPU tensors without copying via `marrow_py_from_dlpack` and `marrow_py_to_dlpack`, with `cuMemcpyDtoH_v2` host readback (`to_list()`).
- **DLPack v1 and lifetime safety**: `Tensor` exposes `_require_open()`, `__dlpack_device__()`, and DLPack v1 `__dlpack__(stream, max_version, dl_device, copy)`. Capsules use the pure-C destructor `marrow_py_dlpack_capsule_destructor` with registered `PyCapsule_IsValid` and `PyCapsule_GetPointer` API pointers, backed by a lock-protected dynamic slot table (`MPY_INIT_HANDLES = 1024`) with 32-bit generation tags (`mpy_encode_handle`).
- **Cache-blocked CPU matmul**: `marrow_py_tensor_matmul` uses `64x64` `ikj` tiling (`MPY_MM_TILE = 64`) for CPU tensors.

## Verify repository invariants

Run one command to execute `blood check`, `blood test`, and `tests/regression_guard.py`.

```sh
uv run --no-project python tools/marrow_cli.py check --json
```

## Rules for agents editing `marrow`

- Keep the 8 highlighted pure core packages (`marrow_core`, `marrow_autograd`, `marrow_nn`, `marrow_optim`, `marrow_io`, `marrow_tokenizer`, `marrow_grammar`, `marrow_prof`) along with `marrow_distributions`, `marrow_test`, and `marrow_cblas` in `workspace.blood` at `caps: []` with `0 unsafe`.
- Keep platform FFI packages (`marrow_cblas_sys`, `marrow_cuda`, `marrow_metal`, `marrow_cuda_nn`, `marrow_metal_nn`) outside root `workspace.blood`.
- Pass read-only Blood parameters by default view instead of `mut`, and wrap intentional integer hashes with modulo or `@overflow(wrap)`.
- Call `gen.close()?` or `ctx.end_scope_device(mark)` before exiting so GPU `live_allocs()` returns to zero.
- Run `tests/regression_guard.py` and `uv run --no-project --with numpy python tests/test_benchmark_fairness.py` after any kernel, CLI, or benchmark doc edit.
