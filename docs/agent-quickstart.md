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
| `marrow_doctor` | No arguments (`{}`, omitted, or `null`) (runtime health, memory and local model count). Use `marrow_run doctor --json` to check ROCm. |
| `marrow_models` | No arguments (`{}`, omitted, or `null`) (lists locally cached GGUF and safetensors models) |
| `marrow_inspect` | `model_path` (supports GGUF, ONNX, `.mckpt` v2 checkpoint directory with `meta.json`, or raw file) |
| `marrow_fit` | `model_path`, optional `max_seq` (estimates `fp16`, `int8`, and `q4_0` KV cache budgets) |
| `marrow_generate` | `model_path`, `tokenizer_path`, `prompt`. Pass `json_schema` as a JSON string. |
| `marrow_quantize` | `model_path`, `out_path`, optional `mode` (`i4`, `int4`, `i8`, `int8`) and `group_size` |

MCP reads GGUF or safetensors up to 4 GiB and writes safetensors. Use a new output path. The default mode is `i8`. For `i4`, use a positive even group size (default 64). Matrices whose width is not divisible by the group size fall back to INT8. Check the resulting tensor shapes and types. For GGUF output, use `marrow_run quantize MODEL --mode q4_0 --out weights.gguf --json`. See `marrow_run quantize --help` for the other GGUF modes.

After a bundle update, restart the MCP server. Verify that `result.serverInfo.version` from `initialize`, the `version` fields of `marrow_info` and `marrow_doctor`, and the installed runner all agree. If they differ, check the absolute command path in the client.

Check JSON-RPC `error` first and then `result.isError`. Parse JSON from `result.content[0].text`. The server works with local files. Use [Hub](model-hub.md) separately to download weights. Training, evaluation and serving use the [CLI recipes](../skill/SKILL.md#native-command-reference).

From the bundle or checkout, run `uv run --no-project python tests/mcp_client_regression.py build/marrow_mcp` to exercise error recovery and a Unicode path in one session.

## Inspect the source toolchain

Run the Python diagnostic from the checkout to check the compiler, GPU backend and local builds.

```sh
uv run --no-project python tools/marrow_cli.py doctor --json
```

The command prints one JSON object with `blood_bin`, `cuda_gpu`, `metal_gpu`, `marrow_run_ready`, `recommended_backend`, `core_caps`, and `core_unsafe`.

## Pack and inspect Qwen3.5 models

Use a Qwen3.5 or Qwen3.5-MoE GGUF file. Packing and inspection run on CPU.
Hybrid inference needs CUDA. A complete pack can replace a previous MRW1
file at the same path. The writer uses an exclusive sibling `.tmp` file and
renames it after the index and payloads are complete. If a process is killed,
check for an active pack job before removing a leftover temporary file.
Keep the GGUF until you have compared outputs.

```sh
marrow_run pack model.gguf -o model.marrow --json
marrow_run inspect model.marrow --json
marrow_run fit model.marrow --max-seq 768 --vram-mb 8192 --json
marrow_run hybrid model.marrow --prompt "The capital of France is" --max-tokens 12 --json
```

Check the version in the JSON output. Dense packs use MRW1 version 1.
New Qwen3.5-MoE packs use version 2. The runner reads both versions.
To use an older runner, pass `--planar` to `pack` for a version 1 MoE file.
Repack from GGUF to benefit from the new disk layout.

In version 2, each layer stores one record per expert. Each record contains
the gate, up and down projections in that order with their original quantization.
The layer starts on a 4096-byte boundary. Each projection's index offset points
to its first slice. Its length counts all experts. Divide the sum of the three
lengths by the expert count to get the stride between consecutive records.
For untied input embeddings the runner reserves the full GPU table and uploads
rows when their token IDs first appear. A tied output head needs the whole table.

Inspection reads the header, metadata and tensor index. It reports the embedded
tokenizer flag, GPU weight bytes and mapped host weight bytes. It does not read
every tensor payload. The fit estimate includes session buffers and the Q8_0
cache for full attention layers. Actual usage also depends on temporary buffers,
the CUDA context and other processes.

For noninteractive hybrid runs, `load_ms` measures session creation and weight
loading. `first_token_ms` starts at hybrid command entry and ends at selection
of the first token, or is null for zero requested tokens. `generation_ms` runs
from the same start through the last generated token. It excludes benchmark
loops, teardown and JSON serialization. These intervals overlap. Use
`tests/benchmark_marrow_startup.py` for process wall time including teardown.

Both formats map Qwen3.5 MoE expert weights from the model file. Keep that
file unchanged while the process is using it. MRW1 also groups GPU weights
into a contiguous range. Rebuild the hybrid CUDA module and the runner
together when upgrading from a checkout with the previous kernel signature.

On Windows, the default asks the OS to read the selected experts in batches.
A fast GPU weight prefetch above 16 GiB/s is treated as a cache hit and skips
the extra requests. This is a heuristic. Set `MARROW_MMAP_PREFETCH` to
`routed` to force selected reads, `gpu` for only the contiguous GPU range,
`off` to disable hints, or `all` to request a bulk read when RAM permits.
On Linux the default hints the contiguous GPU range and faults in experts
as needed.

Run the offline pack tests anywhere. Add `--gpu` to check CUDA output under
each prefetch setting. The paired benchmark below needs Windows and enough
space for one additional model copy in `--fresh-dir`. Both formats run
from that directory, even if the source files live on another drive.
Each trial writes a fresh file with unbuffered I/O, starts a new process,
then opens that file again in a second process. File preparation runs
outside the timer. This leaves system and device caches intact.

On Windows, add `--volume-io` to record the drive's read and write counters
around each process. Compare first reads with immediate reruns and check for
background disk activity. These counters cover the whole volume.
Use `phase_sum_ms` for load plus prefill plus decode, `generation_ms` for
command entry through the final token and `wall_ms` for launch through exit.
The median of a sum can differ from the sum of individual medians.

```sh
uv run --no-project python tests/marrow_pack_regression.py build/marrow_run.exe
uv run --no-project python tests/benchmark_marrow_startup.py build/marrow_run.exe model.marrow --baseline model.gguf --fresh-dir . --volume-io --repeats 3 --output startup.json
```

### Compare visible CLI output with llama.cpp

The Windows [stream capture](../tests/benchmark_marrow_stream.py) compares
the Qwen3.5 35B A3B Q4_K_M source with its version 2 pack. Use
`llama-completion` from the CUDA b13665 build. The script checks the prompt
IDs in its verbose log, the CUDA buffer, mmap and all twelve output pieces.
It fails if the terminals produce different text after newline normalization.
This fixed prompt is for a latency comparison and does not measure quality.

```sh
uv run --no-project python tests/benchmark_marrow_stream.py --marrow build/marrow_run.exe --llama llama-completion.exe --gguf model.gguf --pack model.marrow --fresh-dir . --output stream.json
```

Pass an explicit executable path for each runner. To sample physical disk
read bytes, add `--with psutil` before `python` and `--disk PhysicalDriveN`
after the other options. Replace N with the disk number for the target
volume. The script captures one new file per engine, then three repeat
processes on that file. It records when each stdout chunk arrives and
counts a token when its last byte arrives. Pipe buffering can group tokens.
Both processes run separately. Model preparation is outside the clock.

The llama.cpp command uses `--load-mode mmap --lazy-mode on` and
`--cpu-moe -ngl all --no-repack --no-warmup` with eight CPU threads. The runtime warns
that CPU tensor overrides with mmap may benefit from a different load mode.
This comparison specifically exercises mmap. Marrow keeps expert weights
on the CPU as well. Differences between these two programs include startup
and execution costs as well as their file layouts.

Use `--count 128 --pairs 3 --repeats 1` for the extended comparison. Each
launch yields times at tokens 1, 12, 32, 64 and 128. The five-token prompt
repeats the same sentence. To check a different continuation, pass
`--reference FILE.json` with `prompt`, `prompt_ids` and an array of output
`pieces` in token order. The script rejects output that differs from this
reference. Reopening a file can still involve physical disk reads.

## Generate text and serve chat requests

For CPU generation, `--quant auto` and `--quant f16` retain BF16 matrices from
safetensors and widen values on demand. `--quant f32` expands them at load
time. Check `weight_bytes` and `kv_bytes` separately in `--bench` output.

Keep `marrow_cuda_e4_ops.cubin` beside the main CUDA module. A custom
installation can set `MARROW_CUDA_E4_CUBIN` to its absolute path. When
the paged kernels are missing, CUDA prefill can fall back to processing
one token at a time. Run `uv run --no-project python tools/build_cuda_train.py --all`
to build the full set from source.

After HTTP 200, handle a streaming `error` object before treating
`[DONE]` as success. A disconnected stream may end without either event.
During paged generation, Metal distinguishes context overflow (`-5`),
unavailable KV pages (`-6`), command failure (`-51`), GPU memory exhaustion
(`-52`) and buffer allocation failure (`-53`). For memory pressure,
reduce `--max-batch` or `--max-seq` and check other GPU workloads.

Paged serving accepts up to 32 slots and 32,768 tokens per slot. A failed
pool setup stops startup before the server listens. Metal starts its automatic
pool with at most 8,192 tokens shared across slots and grows it as requests
arrive. A healthy server can still run out of memory on longer requests.
For a cold prefix test, start a new server for each sample. The following
command checks text, token counts and cache usage across both binaries.

```sh
uv run --no-project python tests/metal_serve_prefill.py build/marrow_serve Qwen3-4B-Instruct-2507-Q4_K_M.gguf --baseline PREVIOUS_SERVER
```

For chat completions, supply a `tools` array and check for
`finish_reason: "tool_calls"`. The server recognizes a single named JSON
call or a Qwen `<tool_call>` envelope. It can also map a fenced `tool_code`
call with one positional JSON string to a single required string property.
Other code remains text. Validate arguments against the tool schema
before invoking a function in the client.

## ONNX and optional matrix backends

The importer resolves node dependencies, including a Cast serialized after
its consumers. It accepts BOOL and byte initializers. Byte tensors are
decoded into the existing numeric representation. The host handles scalar
and per-axis 8-bit `QuantizeLinear` and `DequantizeLinear`, dynamic UINT8
quantization, `MatMulInteger` and `QLinearMatMul` with a rank-two weight,
and 2D `ConvInteger` and `QLinearConv`. Selecting a GPU for the graph
does not move the integer loops to the GPU. Spatial Resize supports nearest and linear sampling
of NCHW images. On macOS, `--device accelerate` selects Accelerate for
matrix operations. Compare the small graphs against ONNX Runtime with

```sh
uv run --no-project --with numpy --with onnx --with onnxruntime python tests/onnx_vision_gate.py build/marrow_run cpu metal accelerate
uv run --no-project --with numpy --with onnx --with onnxruntime python tests/onnx_issue17.py build/marrow_run cpu metal accelerate
```

## Experimental ROCm offload

On Linux or Windows, `--device rocm` requires a visible
HIP device and loadable HIP and rocBLAS libraries. The ONNX and `.pt2`
runners keep tensors on the host and copy operands for FP32 matrix
multiplication. Other operations run on the CPU. The runner rejects a
graph with no successful offload. Check `rocm_gemm_calls` in the JSON
output. Automatic device selection and the CUDA hybrid model path are
unchanged. Verification on AMD hardware is pending.

For `generate` and `chat`, use a dense Hugging Face model directory with
floating-point safetensors. The decoder expands weights to FP32 on the host.
On first use it copies the seven projections per layer and the output head
to the GPU. These copies persist across tokens and chat resets. Activations
cross the bus for each matrix product. Embedding lookup, normalization,
attention, KV storage and sampling stay on the CPU. Both RAM and VRAM must
fit the respective copies and temporary buffers.

```sh
marrow_run doctor --json
marrow_run generate MODEL --device rocm --prompt "Hello" --deterministic --max-seq 128 --max-tokens 6 --json
```

Check `rocm_gemm_calls` per response. The cumulative `rocm_weight_uploads`
and `rocm_weight_bytes` count cached projections. The separate `weight_bytes`
and `kv_bytes` count host tensors. This path accepts default options or
`--quant f32 --kv-dtype f32`. It rejects packed weights, GGUF, `.marrow`,
layer splitting and speculative decoding. Training and HTTP serving have
no ROCm backend.

Run the following checks on AMD hardware. Add `--model MODEL` to the
generation test to compare an additional local dense model with the CPU.

```sh
uv run --no-project --with numpy --with onnx python tests/rocm_gemm.py build/marrow_run --require-gpu
uv run --no-project python tests/rocm_generate.py build/marrow_run --require-gpu
```

For an exported linear layer, add `--with torch` before `python` and
`--pt2` after the runner path. The ONNX cases cover all four transpose
combinations and two consecutive products with different shapes. Test
padded matrix rows and nonzero beta directly on Linux with

```sh
cc -O2 -std=c11 tests/rocm_gemm_native.c -ldl -o build/rocm_gemm_native
build/rocm_gemm_native
```

Exit 77 means the native backend was unavailable. Exit zero confirms
24 general products and eight repeated projections with two uploads.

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
