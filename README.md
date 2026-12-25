# marrow: PyTorch Rewrite and CPython-to-Blood Migration Study

**Status**: Phase 0 Complete (Audits, `4/4` Empirical Spikes, and `4` Zero-TBD Specs Green)
**Date**: `2026-12-25`
**Primary Sources Audited**: `anomalyco/blood` (`v0.0.22`, `dev`, `2026-12-24`), `https://blood.supply/api/registry` (`128` packages), `pytorch/pytorch` (`main`, `2.17.0a0`), local `torch 2.16.0+cpu`, and `research/blood-llm`.

## Executive Verdict

Rewriting PyTorch in Blood (`marrow`) is viable for a focused tensor and training stack. The design must follow three verified facts from Blood and PyTorch source code.

1. **Zero ML foundation exists on `blood.supply` today.** The registry lists `128` packages (`112` official and `16` community). None provide tensors, autograd, layers, `safetensors`, ONNX, or PyTorch import. Only `bpe` and `hnsw` target ML directly. Official building blocks include `pkg/blas`, `pkg/blas/cblas`, `pkg/gguf`, `pkg/zip`, `pkg/arrow`, and `pkg/parquet`.
2. **Training requires vendor GEMM libraries.** Pure-Blood SIMD (`std.simd`) and NVPTX fit memory-bound decode and fused elementwise kernels. Local `blood-llm` benchmarks show pure-Blood CPU trails `llama.cpp` by `5.3x` on Windows `pp512`. Custom CUDA INT8 kernels also trail `llama-bench -fa1` by `2.18x` to `2.83x`. `marrow` links `cuBLAS`/`cublasLt`, `MPS`/Accelerate, or OpenBLAS/BLIS inside opt-in FFI packages. The core keeps `caps: []` and `0 unsafe`.
3. **Migration uses `.pt2` Core ATen plus selective decompositions.** PyTorch `native_functions.yaml` defines `2,605` schemas (`1,566` unique base ops). The Core ATen IR tag covers exactly `193` ops. Bare `torch.export.export()` emits Training IR (like `aten.linear.default`). Exporters must call `ep.run_decompositions(decomp_table=...)` before `torch.export.save()`.

## Headline Verified Inventory

| Area | Blood (`v0.0.22`) | PyTorch (`2.17.0a0` / `2.16.0+cpu`) | Implication for `marrow` |
| --- | --- | --- | --- |
| Registry packages | `128` (`112` official, `16` community) | PyPI + C++ LibTorch ecosystem | Git-native `blood pkg add` and `blood.supply/registry` |
| SIMD float and int | `28` `std.simd` namespaces (`sqrt` on all floats) | ATen AVX2/AVX-512/NEON/SVE + CUDA | Missing `f32x16`/`f64x8`, SIMD transcendentals, `bf16` |
| Native floats | `f16`, `f32`, `f64` (no `bf16`) | `49` `ScalarType`s (`4` float, `8` FP8/6/4) | Use `@repr(transparent) struct Bf16 { bits: u16 }` |
| Devices and GPU | CPU + `wasm32` (no native GPU target, `#267`) | `21` `DeviceType`s, `20` native backend dirs | Opt-in FFI for `cublasLt` and `MPS` (`#274` open) |
| Operators | `pkg/blas` has `12` `f32`/`f64` ops | `2,605` schemas, `193` Core ATen IR ops | Target `193` Core ATen ops plus fused fast paths |
| Autograd | None (`std/tape.blood` is prop-testing) | `695` `derivatives.yaml` rules, `engine.cpp` | Enum `GradNode` tape (no capturing closures) |
| NN and Optim | None (`pkg/math` is 2D/3D graphics) | `163` `nn.modules` (`23` files), `142`/`144` `F`, `15` optim, `15` sched | Explicit LibTorch-style registration API |
| Serialization | `pkg/gguf`, `pkg/zip`, `std.json.Doc` | `.pt2` ZIP (`archive/`), `schema.py`, `NativeRT` | Parse `.pt2` with `pkg/zip` and `std.json.Doc` |
| Benchmarks | `6/42` suites measured, `1` qualified, `0` ML | Mature MLPerf and Inductor suites | Build A/A-gated `marrow-bench` in Phase 0 |

## Folder Map

```text
marrow/
  README.md                                    Study status, headline verdict, folder map, setup commands
  VERIFICATION.md                              Empirical Spike A to D receipts on Blood v0.0.22 and torch 2.16.0+cpu
  ROADMAP.md                                   Final Phases 1 to 5 implementing locked specs/01..04
  decisions.tsv                                Append-only audit, verification, and architecture log
  results/preliminary-verification.json        Machine-readable versions, SHA-256, parity diffs, quirks
  literature/
    README.md                                  Index of primary-source audit and architecture docs
    blood-ecosystem-audit.md                   Blood v0.0.22, all 28 std.simd, all 128 registry packages, benchmarks
    pytorch-architecture-audit.md              PyTorch 2.17.0a0, 51 submodules, 49 dtypes, 193 Core ATen ops, .pt2
    marrow-architecture-and-migration.md       Workspace design, Context/SlotMap, scoped pools, 3 migration paths
    port-and-build-checklist.md                51-submodule port ledger, CPython ML deps, 10 new Blood systems
  specs/
    README.md                                  Spec index and locked Blood v0.0.22 conventions
    01-core-memory-and-tensor.md               DType, StoragePool, Context, key_raw, Bf16, Philox, Backend
    02-core-aten-197-op-matrix.md              All 193 Core ATen IR ops plus 4 preserved fused ops
    03-autograd-nn-optim-data.md               Autograd, CustomBackwardFn, nn, optim, data, tokenizer
    04-serialization-pt2-interop-and-gpu.md    .pt2, PyTree, safetensors, .mckpt, cdylib, CUDA, Metal
  spikes/                                      Runnable Spike A to D probes (build outputs gitignored)
```

## Key Architectural Decisions

- **Explicit `mut ctx: Context` over `service MarrowCtx`.** Blood `layer` blocks cannot capture `mut` borrows (`layer_captures_borrow`) and force `Shared<Mutex<T>>` locks on every call. `marrow` passes `mut ctx: Context` (backed by `std.SlotMap`) explicitly and keeps `service Backend` stateless.
- **Multi-package workspace isolation.** `marrow_core`, `marrow_autograd`, `marrow_nn`, `marrow_optim`, and `marrow_io` stay `caps: []` with `0 unsafe`. FFI packages (`marrow_cblas`, `marrow_cuda`, `marrow_metal`, `marrow_py`) sit in separate manifests to prevent Windows root FFI authority leaks.
- **Selective `.pt2` decomposition plus `std.json.Doc`.** Export keeps fused `aten.linear`, `aten.scaled_dot_product_attention`, `aten.rms_norm`, and `aten.silu`. Other ops lower to Core ATen `193`. Blood parses `.pt2` JSON via `std.json.Doc`.
- **Three parallel migration paths.** `.pt2` runs exported PyTorch graphs without CPython. `safetensors`/`GGUF` plus native `marrow_nn` supports pure-Blood training. `marrow_py` (`cdylib` plus DLPack) runs continuous parity tests against `torch`.

## Phase 0 Status and Reproduction Commands

Windows PC (`an-2`) now runs verified Blood `v0.0.22` (`D:\tools\blood-0.0.22\bin\blood.exe`), LLVM `21.1.8`, CUDA `13.5`, and `torch 2.16.0+cpu`. Mac (`ans-macbook-air`) is reachable via `ssh mac` with Apple Clang `21.0.0` (Blood not yet installed). See [VERIFICATION.md](VERIFICATION.md) for all four spike results.

1. Refresh the live `blood.supply` package snapshot:

```powershell
curl.exe -sS --max-time 15 "https://blood.supply/api/registry" -o registry.json
```

It writes the `128`-entry JSON registry catalog.

2. Verify local PyTorch `nn.modules` and `nn.functional` counts:

```powershell
uv run --no-project --with torch python -c "import torch, torch.nn.modules as nm; print(torch.__version__, len(nm.__all__))"
```

It prints `2.16.0+cpu 163`.

3. Check code and tests from the repository root:

```powershell
blood check
blood lint
```

It exits `0` with zero lint findings.
