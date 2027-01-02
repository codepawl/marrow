# Troubleshooting and Blood v0.0.30 Idioms

## 1. Blood v0.0.30 Language Rules

- Pass `mut ctx` explicitly. `let mut` is not Blood syntax.
- Do not escape quotes inside `${...}` interpolation. Write inner string literals unescaped: `"${helper("arg")}"`.
- Do not nest two calls borrowing `mut ctx, mut tape` in the same expression. Bind intermediate tensors with `let`.
- `needs { ... }` precedes `fails { ... }`. Stored `fn(...)` pointers cannot carry `needs` or `fails`. Use a `service` + `layer` instead.
- Return owned values from `view` parameters with `.clone()`, or mark the parameter `move`.
- When a callee takes `mut flag: bool`, write `mut flag` at the call site too.
- `linear struct` guards (like `NoGradGuard`) must be consumed exactly once via `restore_grad(move guard)`.
- `std.os.args()` omits `argv[0]`. `std.Vec.pop()` fails with `std.NotFound`.
- Float parsing lives at `std.num.parse_f64` (not `std.text.parse_f64`).
- `std.sys.Stdio` has `write_err_bytes` and `eprintln` (no `eprint`). `str` uses `.push(...)` (not `.push_str(...)`, which belongs to `std.bytes.Bytes`).
- `Context.from_f32_slice(values, shape, pinned)` takes `pinned`, not `requires_grad`. Call `ctx.set_requires_grad(t, true)?` explicitly on every trainable leaf tensor.
- `Context.to_f32_vec(t)` requires `Device.Cpu`. Move GPU tensors with `let cpu_t = ctx.to_device_backend(t, Device.Cpu)?` before reading values back on the host.
- Leading-dot `.Some(...)` or `.None` in a `let x = match ...` expression needs an explicit `Option<T>` annotation in Blood `0.0.30`.

## 2. Windows Setup and Global Install

Install Blood 0.0.30, LLVM and uv as described in [Getting Started](../../docs/getting-started.md#build-from-source). In PowerShell, resolve Clang from PATH before running the installer.

```powershell
$env:BLOOD_CC = (Get-Command clang.exe -ErrorAction Stop).Source
powershell -ExecutionPolicy Bypass -File scripts/install.ps1
$env:Path = "$PWD\build;$env:Path"
marrow_run doctor --json
```

Use `-CpuOnly` to skip CUDA compilation or `-Global` to copy the build to the install directory. Keep the checkout for the project launcher.

Keep `marrow_cuda_*.cubin` beside `marrow_run.exe` (or set `MARROW_CUDA_CUBIN` / `MARROW_CUDA_HYBRID_CUBIN`).

## 3. Rebuilding CUDA Cubins (Portable `--arch fatbin` or Native `sm_86`)

```sh
# Portable multi-arch SASS+PTX fatbin (sm_75/80/86/89/90, avoids CUresult=209 on remote GPUs like L4)
uv run --no-project python tools/build_cuda_train.py --all --arch fatbin

# Single local GPU build
uv run --no-project python tools/build_cuda_train.py --all --arch sm_86
```

Verify the detected GPU compute capability with `marrow_run doctor --json` (field `cuda_sm`).

Do not include `<windows.h>` inside headers included by `tools/marrow_run/stream_shim.c` because `pkg/marrow_cuda/cuda_shim.c` uses lightweight manual Win32 externs. Use `SRWLOCK` / `CONDITION_VARIABLE` or `FindFirstFileA` externs wrapped in `extern "C"` for C++ compatibility.

When compiling standalone C++ unit tests with Clang 21 against VS 2026 STL headers, pass `-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH`.

With a complete release, keep `marrow_cuda_e4_ops.cubin` beside the other modules. If CUDA prefill suddenly processes one token at a time, check the module location before timing it. The GGUF session workspace now allows up to 32 MiB for cuBLASLt.

## 4. Verification Gates and Guards

```sh
blood check --frozen --all-errors
blood test --frozen
uv run --no-project python tests/regression_guard.py
uv run --no-project python tests/agent_quickstart.py build
uv run --no-project python tests/test_cuda_prefill_protocol.py
uv run --no-project --with numpy python tests/test_benchmark_fairness.py
```

Common `regression_guard.py` failures (`blood test --frozen` runs 475/475 passing tests):
- `core_sandbox`: one of the pure core packages (`marrow_core`, `marrow_autograd`, `marrow_distributions`, `marrow_nn`, `marrow_optim`, `marrow_io`, `marrow_tokenizer`, `marrow_grammar`, `marrow_prof`, `marrow_test`, `marrow_cblas` in `workspace.blood`) gained a capability or `unsafe`. Move FFI into an opt-in package.
- `paths_and_dashes`: remove personal home paths, em dashes, or en dashes from tracked `.md` and code files.
- `cuda_smem_barriers`: missing `__syncthreads()` between shared-memory slot-0 reads (`sm[0]`/`smem[0]`/`shared[0]`) and writes, or divergent `__syncthreads()` inside thread-dependent branches across `pkg/marrow_cuda/kernels/*.cu`.

For GPU profiling, `marrow_cuda` loads NVTX dynamically (`nvToolsExt64_1.dll` on Windows or `libnvToolsExt.so` / `libnvToolsExt.so.1` on Linux, falling back to no-op when absent) for Nsight Systems ranges around `prefill`, `decode_step`, `paged_prefill`, `paged_decode`, `hybrid_step`, and `qlora_dequant`. Pair `--trace FILE` with `--view FILE` (on `.pt2`, `.onnx`, `generate`, `hybrid`, `fit`, or `--inspect --view`) for offline Chrome Trace and semantic HTML analysis.

## 5. macOS on Apple Silicon

Use Blood 0.0.30, Xcode Command Line Tools and Python 3.10 or later. Check `python3 --version` first. In the checkout, run the installer and verify the Metal backend.

```bash
./scripts/install.sh
export PATH="$PWD/build:$PATH"
marrow_run doctor --json
```
