# Spec 01: Core Memory, Tensor Layout, Numerics, and Backend Service

This specification defines `marrow_core` (`caps: []`, `0 unsafe`, `0 FFI`) using verified Blood `v0.0.22 (#bf91a928)` syntax.

## 1. Scalar Types, Devices, and Errors

```blood
@derive(Copy, Eq, Hash, Show)
pub enum DType {
    F32     // .pt2 ScalarType = 7,  4 bytes
    F64     // .pt2 ScalarType = 8,  8 bytes
    F16     // .pt2 ScalarType = 6,  2 bytes
    Bf16    // .pt2 ScalarType = 13, 2 bytes
    I64     // .pt2 ScalarType = 5,  8 bytes
    I32     // .pt2 ScalarType = 4,  4 bytes
    I16     // .pt2 ScalarType = 3,  2 bytes
    I8      // .pt2 ScalarType = 2,  1 byte
    U8      // .pt2 ScalarType = 1,  1 byte
    U16     // .pt2 ScalarType = 28, 2 bytes
    U32     // .pt2 ScalarType = 34, 4 bytes
    U64     // .pt2 ScalarType = 35, 8 bytes
    Bool    // .pt2 ScalarType = 12, 1 byte
    C64     // .pt2 ScalarType = 10, 8 bytes (Complex64: re f32, im f32)
}

@derive(Copy, Eq, Hash, Show)
pub enum Device {
    Cpu
    Cuda { index: u8 }
    Metal { index: u8 }
    Meta
}

@derive(Show)
pub enum MarrowError {
    ShapeMismatch { detail: str }
    DTypeMismatch { expected: DType, got: DType }
    DeviceMismatch { expected: Device, got: Device }
    OutOfBounds { index: i64, size: u64 }
    InvalidStride { detail: str }
    StaleHandle { key_raw: u64 }
    InplaceVersionConflict { expected: u32, got: u32 }
    UnsupportedOp { name: str }
    InvalidArchive { detail: str }
    Io { detail: str }
}
```

*Note*: `DType.byte_size(dt: DType) -> u64` returns `1`, `2`, `4`, or `8`. `DType.is_float(dt)` returns `true` for `F32`, `F64`, `F16`, `Bf16`.

## 2. `Bf16` and `Complex64` Representations

```blood
@derive(Copy, Eq)
@repr(transparent)
pub struct Bf16 {
    pub bits: u16
}

// Verified in Spike B: round-to-nearest-even (RNE) f32 -> Bf16
@overflow(wrap)
pub fn Bf16.from_f32_rne(value: f32) -> Bf16 {
    let bits = std.f32.to_bits(value)
    let rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    Bf16 { bits: ((bits + rounding_bias) >> 16).to_u16() }
}

pub fn Bf16.to_f32(b: Bf16) -> f32 {
    std.f32.from_bits(b.bits.to_u32() << 16)
}

@derive(Copy, Eq)
@repr(C)
pub struct Complex64 {
    pub re: f32
    pub im: f32
}
```

Conversion invariants:
- `Bf16.from_f32_rne` preserves sign bit, handles normal rounding ties-to-even, and callers flush NaN payloads to quiet NaN `0x7FC0` when exact IEEE propagation is required.
- `Bf16` arithmetic promotes to `f32`, computes in `f32`, and rounds back to `Bf16` unless executing inside native `MPS`/`cublasLt` BF16 Tensor Core kernels.

## 3. Shape, Strides, Views, and Indexing Invariants

- Maximum rank is `8` (`MAX_RANK = 8`) stored inline in fixed `[u64; 8]` / `[i64; 8]` arrays to eliminate heap allocations for tensor metadata (`TensorMeta` is fixed-size and `Copy`-friendly inside `SlotMap`).
- `numel = prod(shape[0..rank])`, with `rank == 0` representing a scalar (`numel == 1`).
- **Contiguous row-major strides**: `stride[rank - 1] = 1`, `stride[i] = stride[i + 1] * shape[i + 1].to_i64()`.
- **Zero-stride broadcasting (`expand`)**: broadcasted dimensions have `stride[d] == 0`. Mutating or running in-place ops on a tensor with overlapping zero strides fails `MarrowError.InvalidStride`.
- **Negative strides (`flip`)**: `offset` points to the logical index `0` element. For element index `(i_0, ..., i_{r-1})`, flat storage element offset is `storage_offset + sum(i_d * stride[d])`. Bounds checks verify both minimum and maximum reachable offsets fall within `[0, storage.byte_len / elem_bytes)`.
- **`as_strided` invariant**: reject negative reachable offsets or offsets beyond `storage.byte_len`.
- **`Slice` builder** (replaces Python `x[:, 1:-1:2, None, ...]`):

```blood
@derive(Copy, Eq)
pub enum SliceArg {
    All
    Index { at: i64 }
    Range { start: i64, stop: i64, step: i64 }
    NewAxis
    Ellipsis
}
```

Negative `at`, `start`, and `stop` normalize by adding `dim_size` and clamping to `[0, dim_size]`. `step == 0` fails `MarrowError.InvalidStride`.

## 4. `Storage`, `StoragePool`, `Tensor`, and `Context`

Empirical Spike B verified that `std.SlotMap.Key<T>` is **not** `@derive(Copy)` in Blood `v0.0.22`, and that `@budget(max_heap_allocs: 0)` passes over `1,000` steady-state steps when `SlotMap`, `tape`, and scope key `Vec`s are pre-reserved.

```blood
pub enum StorageBuf {
    CpuBytes { data: Vec<u8> }
    External { ptr_raw: u64, byte_len: u64, device: Device, deleter_id: u32 }
}

pub struct Storage {
    pub buf: StorageBuf
    pub byte_len: u64
    pub bucket: u64          // 0..24 covering power-of-two sizes from 64 B to 512 MiB
    pub device: Device
    pub pinned: bool
    pub version: u32         // shared version counter checked by autograd SavedVariable
    pub ref_count: u32       // count of live TensorMeta records referencing this storage
}

@derive(Copy, Eq, Hash)
pub struct Tensor {
    pub key_raw: u64         // produced by std.SlotMap.Key.raw(m_key)
}

pub struct TensorMeta {
    pub storage_key_raw: u64 // std.SlotMap.Key.raw(s_key)
    pub storage_offset: i64  // element offset from start of Storage
    pub rank: u8
    pub shape: [u64; 8]
    pub strides: [i64; 8]
    pub dtype: DType
    pub device: Device
    pub requires_grad: bool
    pub grad_key_raw: u64    // 0 if no accumulated grad
    pub grad_node_idx: u64   // u64.MAX if leaf / detached
    pub hook_id: u32         // 0 if no backward tensor hook attached
    pub pinned: bool
    pub version_snapshot: u32
}

@derive(Copy, Eq)
pub struct ScopeMark {
    pub storage_pos: u64
    pub meta_pos: u64
    pub tape_pos: u64
}
```

### Bucket Sizing and Reclamation Rules

- Bucket `b` covers `64 << b` bytes for `b in 0..24` (`64 B` up to `512 MiB`). Buffers larger than `512 MiB` bypass the pool and free directly on scope exit.
- `Context.new(seed: u64, meta_cap: u64, storage_cap: u64, tape_cap: u64) -> Context` pre-reserves `std.SlotMap.with_capacity`, `scope_storage_keys`, `scope_meta_keys`, `tape`, and `25` free-bucket `Vec`s.
- `Context.begin_scope(ctx: Context) -> ScopeMark` captures current `scope_storage_keys.len()`, `scope_meta_keys.len()`, and `tape.len()`.
- `Context.end_scope(mut ctx: Context, mark: ScopeMark)` pops every non-pinned `TensorMeta`, decrements parent `Storage.ref_count`, returns zero-ref non-pinned `Storage` objects to `free_buckets[bucket]`, and truncates `tape` to `mark.tape_pos`.
- `Context.end_step_keep(mut ctx: Context, mark: ScopeMark, keep: [Tensor])` clones or promotes storage for every `Tensor` in `keep` above `mark` (setting `pinned` or re-registering into the parent scope) before running `end_scope`.
- `Context.pin(mut ctx: Context, t: Tensor)` marks `TensorMeta.pinned = true` and `Storage.pinned = true` for model weights and optimizer states.
- `Context.resolve_meta(ctx: Context, t: Tensor) -> TensorMeta fails { MarrowError }` converts `t.key_raw` via `std.SlotMap.Key.from_raw` and fails `MarrowError.StaleHandle` if the generation expired.

## 5. Deterministic `Philox4x32-10` PRNG

Verified bit-exact state replay in Spike B:

- **Multipliers**: `M0 = 0xD251_1F53`, `M1 = 0xCD9E_8D57`.
- **Weyl bump constants**: `W0 = 0x9E37_79B9`, `W1 = 0xBB67_AE85`.
- **Rounds**: `10` full multiply-hi-lo + XOR rounds.
- **State**: `PhiloxState { pub seed: u64, pub offset: u64 }`.
- **API**: `Context.get_rng_state(ctx) -> PhiloxState`, `Context.set_rng_state(mut ctx, state: PhiloxState)`, `Context.fork_rng(ctx, seed_override: u64) -> PhiloxState`.
- **Float conversion**: uniform `[0, 1)` maps `u32` via `(val >> 8).to_f32() * (1.0 / 16777216.0)`. Normal `randn` applies Box-Muller over `(u1, u2)` clamping `u1 >= 1e-7`.

## 6. Stateless `service Backend` Contract

Empirical Spike B verified zero-mutex static dispatch via `provide { Backend.CpuSimd }`. Mutable tensor/tape state stays outside `Backend` inside explicit `mut ctx: Context`.

```blood
pub service Backend {
    fn add_f32(lhs: [f32], rhs: [f32], mut out: [f32]);
    fn rmsnorm_f32(input: [f32], weight: [f32], eps: f32, mut out: [f32]);
    fn layernorm_f32(input: [f32], weight: [f32], bias: [f32], eps: f32, mut out: [f32], mut mean_out: [f32], mut rstd_out: [f32]);
    fn softmax_f32(input: [f32], rows: u64, cols: u64, mut out: [f32]);
    fn gemm_f32(trans_a: bool, trans_b: bool, m: u64, n: u64, k: u64, alpha: f32, a: [f32], lda: u64, b: [f32], ldb: u64, beta: f32, mut c: [f32], ldc: u64);
    fn sdpa_f32(q: [f32], k: [f32], v: [f32], heads: u64, kv_heads: u64, seq_q: u64, seq_k: u64, head_dim: u64, is_causal: bool, scale: f32, mut out: [f32]);
    fn conv2d_f32(input: [f32], weight: [f32], bias: [f32], cfg_ints: [i64], mut out: [f32]);
}
```

Implementations: `Backend.CpuSimd` (`caps: []`, `std.simd.f32x4`/`f32x8` with native `sqrt`/`fma`), `Backend.Cblas` (`marrow_cblas`, LP64 Accelerate/OpenBLAS, note `blas.Blas` is not `shareable`), `Backend.Cuda` (`marrow_cuda`, `cublasLt64_13.dll` + NVPTX), and `Backend.Metal` (`marrow_metal`, MPS Obj-C shim).

## 7. `marrow_test.assert_close` Default Tolerances

Copied verbatim from live `torch 2.16.0+cpu` (`torch.testing._comparison._DTYPE_PRECISIONS`, Spike A):

| DType | Default `rtol` | Default `atol` |
| --- | ---: | ---: |
| `F16` | `0.001` | `1e-05` |
| `Bf16` | `0.016` | `1e-05` |
| `F32` | `1.3e-06` | `1e-05` |
| `F64` | `1e-07` | `1e-07` |
| `C64` | `1.3e-06` | `1e-05` |
| Integer / `Bool` | `0.0` | `0.0` |

Comparison rule: `|actual - expected| <= atol + rtol * |expected|`. NaN matches NaN only when `equal_nan == true`.
