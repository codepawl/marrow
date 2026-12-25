# marrow Literature and Audit Index

This directory stores the primary-source audits and technical architecture blueprint for rewriting PyTorch in Blood (`marrow`). All facts come directly from upstream source trees, live API snapshots, and local runtime execution on `2026-12-25`.

## Reading Order

1. [blood-ecosystem-audit.md](blood-ecosystem-audit.md): Blood `v0.0.22` language rules, all `28` `std.simd` namespaces, all `128` registry packages, publishing rules, and benchmarks.
2. [pytorch-architecture-audit.md](pytorch-architecture-audit.md): PyTorch `2.17.0a0` (`2.16.0+cpu` checked), `51` submodules, `49` dtypes, `193` Core ATen ops, `163` `nn.modules`, and `.pt2`.
3. [marrow-architecture-and-migration.md](marrow-architecture-and-migration.md): `marrow` workspace design, `Context`/`SlotMap` scopes, `GradNode.Custom`, `3` migration paths, and gap matrix.
4. [port-and-build-checklist.md](port-and-build-checklist.md): Master ledger mapping all `51` `torch` submodules, CPython ML deps, `10` new Blood systems, and non-goals.

Implementation specs live in [../specs/README.md](../specs/README.md). Empirical spike results live in [../VERIFICATION.md](../VERIFICATION.md).

## Primary Sources Audited

| Source | Ref / Version | Date Audited | What Was Verified |
| --- | --- | --- | --- |
| `anomalyco/blood` | `dev` / `v0.0.22` | `2026-12-24` to `2026-12-25` | Releases, `docs/targets.md`, `docs/guide/effects.md`, `std/simd.blood`, `std/slot_map.blood`, `std/json.blood`, `pkg/blas/cblas`, `pkg/gpu/sim`, PR `#274`, `#267`, `#2509` |
| `https://blood.supply/api/registry` | Live JSON snapshot | `2026-12-25` | All `128` indexed packages (`112` official, `16` community) with `caps`, `ffi`, `version`, `license`, and descriptions |
| `anomalyco/blood-benchmarks` | `.blood-version = 0.0.19` (`v0.0.17` receipts) | `2026-12-25` | `42` suites, `6` measured, `1` qualified (`json`), `564/887` noisy rows, `0` ML suites |
| `research/blood-llm` | Local repo + `results/bench-rtx3060.json` + `decisions.tsv` | `2026-12-25` | M5 CPU wins, RTX 3060 contention caveat, `2.18x` to `5.3x` compute-bound GEMM gaps |
| `pytorch/pytorch` | `main` (`version.txt = 2.17.0a0`) | `2026-12-25` | `ScalarType.h`, `DeviceType.h`, `native_functions.yaml`, `derivatives.yaml`, `engine.cpp`, `variable.cpp`, `schema.py`, `torch/nativert/` |
| Local `torch` via `uv` | `2.16.0+cpu` | `2026-12-25` | Live `torch.export.export()` vs `ep.run_decompositions()`, `.pt2` `archive/` ZIP layout, `163` `nn.modules.__all__`, `142` `F` callables, `15` `optim`, `15` schedulers |
