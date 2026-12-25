# marrow Technical Specifications

These four specifications lock every contract required to implement `marrow` in Blood `v0.0.22`. All syntax, wire formats, tolerances, and runtime traps match the empirical spikes recorded in [../VERIFICATION.md](../VERIFICATION.md).

## Spec Index

1. [01-core-memory-and-tensor.md](01-core-memory-and-tensor.md): `DType`, `Device`, `StoragePool`, `Context` scopes, `key_raw`, `Bf16`, `Philox4x32-10`, and `service Backend`.
2. [02-core-aten-197-op-matrix.md](02-core-aten-197-op-matrix.md): All `193` Core ATen ops plus `4` fused ops, with shapes, backward rules, and tiers.
3. [03-autograd-nn-optim-data.md](03-autograd-nn-optim-data.md): `marrow_autograd`, `marrow_nn`, `marrow_optim`, `marrow_data`, and HuggingFace `marrow_tokenizer`.
4. [04-serialization-pt2-interop-and-gpu.md](04-serialization-pt2-interop-and-gpu.md): `.pt2`, `PyTree`, `safetensors`, `.mckpt`, `marrow_py` `cdylib`, `marrow_cuda`, and `marrow_metal`.

## Locked Blood `v0.0.22` Conventions

- Write standalone methods as `fn Type.method(...)` because Blood `v0.0.22` has no inherent `impl` blocks.
- Wrap non-capturing function pointers in structs (`struct CustomBackwardFn { pub func: fn(f32) -> f32 }`) because `type` aliases require `where`.
- Define structured `pub enum MarrowError` types for `fails { MarrowError }` instead of bare `str`.
- Store `std.SlotMap.Key.raw(key)` as `u64` inside `@derive(Copy, Eq) struct Tensor`.
- Pre-reserve `std.SlotMap.with_capacity`, `tape`, and scope `Vec`s so steady-state steps pass `@budget(max_heap_allocs: 0)`.
- Keep `marrow_core`, `marrow_autograd`, `marrow_nn`, `marrow_optim`, and `marrow_io` at `caps: []` with `0 unsafe`.
