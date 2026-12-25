# marrow Preliminary Empirical Verification

**Date**: `2026-12-25`
**Host**: `an-2` (Windows 11 `x86_64`, RTX 3060 12 GB)
**Machine-Readable Receipt**: [results/preliminary-verification.json](results/preliminary-verification.json)

All four empirical spikes passed on real toolchains before finalizing `specs/01..04`. This eliminates guesswork across Blood `v0.0.22`, LLVM `21.1.8`, CUDA `13.5`, and PyTorch `2.16.0+cpu`.

## Verified Toolchain

| Tool | Version / Proof | Path |
| --- | --- | --- |
| Blood compiler | `0.0.22 (#bf91a928, store vintage #97d9c993)` | `D:\tools\blood-0.0.22\bin\blood.exe` |
| Blood ZIP SHA-256 | `52292dd17861f8f33edab7b8f395e52487d184c5da01c6e2392d2cb2132cfbff` | Matched `SHA256SUMS.txt` |
| LLVM / Clang | `21.1.8` (`clang`, `llc`, `lld-link`, `opt`, `llvm-ar`) | `D:\tools\llvm-21.1.8\bin` |
| CUDA Toolkit | `13.5` (`ptxas V13.5.37`, `cublasLt 131000`, `create status 0`) | `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5` |
| PyTorch oracle | `2.16.0+cpu` via `uv run --no-project --with torch` | Local `uv` cache |

Mac (`ans-macbook-air`) is reachable via `ssh mac` with Apple Clang `21.0.0`. Blood is not currently installed on Mac.

## Spike Summary

| Spike | What It Proved | Result |
| --- | --- | --- |
| [Spike A](spikes/pytorch_export_probe.py) | Exported `4` models plus training loss graph with selective decompositions | `PASS`. `all_outside_197_ops = []`, `train_loss_outside_197 = []` |
| [Spike B](spikes/blood_core_probe/core/main.blood) | Core Blood `v0.0.22` patterns plus `.pt2` parsing and forward pass | `PASS`. `5/5` tests, `0` steady heap allocs (`1,000` steps), `max_abs_diff = 8.33e-8` |
| [Spike C](spikes/cdylib_probe/main.blood) | Zero-`unsafe` `cdylib` plus `--emit-header` called zero-copy from `torch` | `PASS`. `rc = 0`, `max_abs_diff = 0.0` on `1024`-element `RMSNorm` |
| [Spike D](spikes/gpu_probe/lower_to_ptx.py) | `blood --emit ir` lowered to `sm_86` PTX and validated by `ptxas V13.5.37` | `PASS`. `31` IR shards, `2,374 B` PTX, `3,880 B` cubin, `cublasLt` handle `0` |

## Critical Corrections Discovered Live

1. **`.pt2` ZIP root prefix is dynamic `<archive_stem>/`.** `tiny_mlp.pt2` stores `tiny_mlp/models/model.json`, not `archive/models/model.json`. `marrow_io` discovers the prefix dynamically by locating `<prefix>/models/*.json`.
2. **`PyTree` protocol `1` uses singular `"children_spec"`.** The `context` field stores a JSON-encoded string (such as `"[\"x\", \"mask\"]"` or `"null"`).
3. **`std.SlotMap.Key<T>` is not `@derive(Copy)`.** `Tensor` stores `pub key_raw: u64` via `std.SlotMap.Key.raw(key)` to remain a 64-bit `Copy` handle.
4. **No inherent `impl` blocks in Blood `v0.0.22`.** Write standalone methods as `fn Type.method(...)` and reserve `impl` for traits.
5. **No bare `type` aliases without `where`.** Wrap non-capturing function pointers in structs (`struct CustomBackwardFn { pub func: fn(f32) -> f32 }`).
6. **Structured `fails` types only.** Declare `pub enum Error { ... }` instead of `fails { str }`.
7. **`std.json.Doc` iterators borrow explicitly.** Call `elems_it.next(nodes)` and `fields_it.next(node)` per step.
8. **Zero-alloc steady state requires pre-reserved pools.** Pre-reserve `std.SlotMap.with_capacity`, `tape`, and scope key `Vec`s before `@budget(max_heap_allocs: 0)` steps.
9. **FFI and `extern service` manifest rules.** Use `ffi: Ffi { symbols: [...] }` (not `allow_ffi` on `Package`), and wire `extern service` bare via `provide { pkg.Service }`.
10. **Float literals and UTF-8 borrows.** Suffix the first float array literal element (`[1.0f32, ...]`), and pass `view` (not `move`) to `std.text.from_utf8`.

## Reproduction Commands

1. Run Spike A PyTorch probe:

```powershell
uv run --no-project --with torch python spikes/pytorch_export_probe.py
```

It prints `all_outside_197=[]` and writes `spikes/artifacts/tiny_mlp.pt2`.

2. Run Spike B Blood tests and `.pt2` runner (with `D:\tools\blood-0.0.22\bin` and `D:\tools\llvm-21.1.8\bin` on `PATH`):

```powershell
blood.exe test core
```

It prints `ok listed=0 picked=5 executed=2 passed=5 failed=0`.

3. Run Spike C `cdylib` build:

```powershell
blood.exe build cdylib_probe --emit cdylib --emit-header marrow_probe.h -o marrow_probe.dll
```

It prints `ok: built cdylib_probe -> marrow_probe.dll`.

4. Run Spike D NVPTX lowering:

```powershell
uv run --no-project python spikes/gpu_probe/lower_to_ptx.py
```

It prints `SPIKE D NVPTX PASS`.
