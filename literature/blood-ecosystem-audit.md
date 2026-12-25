# Blood Ecosystem Audit (`anomalyco/blood` `v0.0.22`)

**Audit Date**: `2026-12-25`
**Sources**: `anomalyco/blood` (`dev` / `v0.0.22`, released `2026-12-24`, MIT), `https://blood.supply/api/registry` (`128` packages), `anomalyco/blood-benchmarks` (`.blood-version = 0.0.19`, `v0.0.17` receipts), and local `research/blood-llm`.

## 1. Releases, Targets, and Local Host State

### Release Artifacts (`v0.0.22`)

| Platform | Artifact / Tier | Status and Notes |
| --- | --- | --- |
| `macos-arm64` | Tier 1 | Prebuilt tarball, primary development and Apple Silicon target |
| `linux-x86_64` | Tier 1 | Prebuilt tarball, glibc/musl CI-verified |
| `linux-arm64` | Release CI + QEMU | Prebuilt tarball |
| `windows-x86_64` | `blood-0.0.22-windows-x86_64.zip` | **Experimental**, cold-bootstrapped, native `x86_64-pc-windows-msvc` via `clang.exe` + `lld-link.exe` + MSVC/UCRT |

On Windows, `blood toolchain install` and `blood toolchain default` do not work yet. Installation runs through `tools/install/install.ps1` into `%LOCALAPPDATA%\Programs\Blood`.

### Build Targets and Emit Modes (`docs/targets.md`)

- **Native CPU targets**: `macos-arm64`, `macos-x64`, `linux-x64` (glibc/musl), `linux-arm64` (glibc/musl), `windows-x64`, `windows-arm64`, `android-arm64`, Apple mobile `staticlib`.
- **WebAssembly targets**: `wasm32-unknown`, `wasm32-wasi` (with SIMD128).
- **Emit modes**: `exe`, `cdylib` (supports `--emit-header out.h`), `staticlib`, `dylib`, `ir` (LLVM IR).
- **GPU targets**: No native GPU target exists yet. NVPTX and AMDGCN support is tracked in `anomalyco/blood#267`.

### Local Machine State (`an-2` and `ans-macbook-air`)

- **Windows PC (`an-2`)**: CUDA `13.5` and `uv`-cached `torch 2.16.0+cpu` are installed. `blood.exe`, `clang.exe`, `lld-link.exe`, and `llc.exe` are currently **not** on `PATH`. No standard LP64 OpenBLAS install exists under `C:\vcpkg`, `C:\tools`, `C:\msys64`, or `C:\ProgramData\chocolatey`.
- **Mac (`ans-macbook-air`)**: Previously ran Blood `0.0.19` for `blood-llm`. Upgrade to `0.0.22` in Phase 0.

## 2. Language Semantics Shaping `marrow`

| Language Feature | Verified Behavior in `v0.0.22` | Impact on `marrow` |
| --- | --- | --- |
| Operator overloading | `std.Eq` and `std.Ord` only. No arithmetic operator overloading | Use fluent method API (`ctx.add(a, b)`, `ctx.matmul(a, b)`) |
| Closures | Capturing closures (`fn(T) -> R`) are second-class and cannot live in heap structs | Autograd uses enum-based `GradNode` tape, zero closures |
| Ownership and lifetimes | Zero-RC affine ownership without lifetime syntax. `view T` cannot outlive its lender. `Shared<T>` is `linear` | Store tensors in `std.SlotMap<T>` with 64-bit `Copy` keys |
| `service` / `layer` | `layer` cannot capture `mut` borrows (`layer_captures_borrow`). Stateful layers (verified in `pkg/gpu/sim/sim.blood`) wrap state in `std.sync.Shared<std.sync.Mutex<State>>` | Pass `mut ctx: Context` explicitly to avoid per-op mutex locks and re-entrancy deadlocks. Keep `service Backend` stateless |
| Floating-point types | Native `f16`, `f32`, `f64`. No native `bf16` | Define `@repr(transparent) struct Bf16 { bits: u16 }` |
| Compile-time checks | `@budget(max_heap_allocs: 0)` (test-time verified), `@overflow(wrap)`, `requires`/`ensures` refinements | Enforce zero heap allocations inside inner tensor kernels |
| Root FFI authority | Adding `ffi: Ffi { windows: Link { libs: [...] } }` to a cross-platform root `package.blood` grants broader root FFI authority (`std.os.Libc` etc.) on all targets | Keep FFI wrappers in separate opt-in subpackages and isolate Windows OpenBLAS linking |

## 3. Standard Library Inventory (`std/`)

### `std/simd.blood` (`1,483` lines, `28` Verified Namespaces)

| Group | Namespaces (Total `28`) | Verified Operations |
| --- | --- | --- |
| Boolean masks (`6`) | `boolx2`, `boolx4`, `boolx8`, `boolx16`, `boolx32`, `boolx64` | Mask reductions, selection, lane logic |
| Float SIMD (`8`) | `f16x2`, `f16x4`, `f16x8`, `f32x2`, `f32x4`, `f32x8`, `f64x2`, `f64x4` | **`sqrt` on every float namespace**, `fma`, `abs`, `neg`, `min`, `max`, `reduce_add`, `reduce_min`, `reduce_max`, `clamp`, `to_f16`, `to_f32`, `to_i32`, `to_u32` |
| Signed 8-bit (`3`) | `i8x16`, `i8x32`, `i8x64` | `sdot` on `i8x16` and `i8x32` |
| Unsigned 8-bit (`3`) | `u8x16`, `u8x32`, `u8x64` | `udot` and `usdot` on `u8x16`, `usdot` on `u8x32` and `u8x64` |
| 16-bit ints (`3`) | `i16x8`, `i16x16`, `u16x16` | `madd` on `i16x8`/`i16x16`, `widen_u8`/`widen_i8` on `i16x16` |
| 32-bit ints (`5`) | `i32x4`, `i32x8`, `i32x16`, `u32x4`, `u32x8` | `widen_i16` on `i32x8`, `to_f32` casts |

**Verified `std.simd` gaps**:
- No 512-bit float vectors `f32x16` or `f64x8` (tracked in `anomalyco/blood#2509`).
- No SIMD transcendentals (`exp`, `log`, `tanh`, `sin`, `cos`).
- No `bf16` SIMD vectors.

### `std/math/` (Scalar `f32` and `f64` Only)

Files: `atan.blood`, `exp.blood`, `round.blood`, `special.blood`, `trig.blood`. Covers `sin`, `cos`, `tan`, `atan`, `exp`, `exp2`, `expm1`, `ln`, `log1p`, `log2`, `log10`, `pow`, `cbrt`, `sinh`, `cosh`, `tanh`, `erf`, `erfc`, `fma`, and rounding. Missing: complex arithmetic, FFT, LAPACK, and special functions beyond `erf`/`erfc`.

### Key Containers, Runtime, and False Friends

- **Containers and parsing**: `std.SlotMap<T>` (`std/slot_map.blood`, generation-checked 64-bit `Copy` `SlotMap.Key<T>`, compatible with `?Discard` linear values), `std.arena.Arena` (`std/arena.blood`), `std.soa` (`std/soa.blood`), `std.json.Doc`/`Value`/`Cursor`/`Pull` (zero-copy flat-arena tape DOM).
- **Concurrency and randomness**: `std.rand`, `std.tasks`, `std.sync.{Atomic, Barrier, CachePadded, Latch, Mutex, Semaphore, Shared, Channel}`.
- **False friends (do not confuse with ML tooling)**:
  - `std/tape.blood`: Property-test random input tape and shrinker (not autodiff).
  - `apps/bpm`: Process monitor TUI (not a package manager).
  - `pkg/shader`: WGSL fragment-shader CPU path only (no compute shaders).
  - `pkg/math`: 2D and 3D graphics vectors, matrices, and quaternions only.

## 4. Deep Dive on ML-Relevant Official Packages

- **`pkg/blas` (`caps: []`, pure Blood)**: `12` row-major `f32`/`f64` routines (`sdot`, `ddot`, `saxpy`, `daxpy`, `sscal`, `dscal`, `snrm2`, `dnrm2`, `sgemv`, `dgemv`, `sgemm`, `dgemm`) exposed through `service blas.Blas` and `blas.Ref`. Missing batched GEMM, `f16`/`bf16`, and LAPACK.
- **`pkg/blas/cblas` (`ffi: yes`, LP64)**: Connects `blas.Blas` to native Apple Accelerate or OpenBLAS. **Critical constraint**: `blas.Blas` is not `shareable`, so `std.tasks.par_for` and `par_map` callbacks cannot capture it. Parallel `bmm` loops must rely on BLAS internal threading, `fork`/`all`/`race`, or `blas.cblas.Sys` (which is `shareable`). Windows requires manual OpenBLAS linking inside an isolated wrapper.
- **`pkg/gpu` (`caps: []`, simulator only in `dev`)**: Defines host primitives plus `Gpu.Sim` (`pkg/gpu/sim/sim.blood`). No hardware drivers exist in `dev`. Open PR `anomalyco/blood#274` (`19` changed files, open as of `2026-12-25`) adds `pkg/gpu/metal/mac/metal_gpu.m` (`1,755` lines of Objective-C) and `pkg/gpu/mps/mac/mps_gemm.m` (`368` lines of Objective-C) via `c_sources` FFI (`2,123` LOC Objective-C total) for batched 3D GEMM (`F32`, `F16`, `BF16`).
- **`pkg/gguf` (`caps: []`, pure Blood)**: Zero-alloc GGUF v2/v3 header and tensor-layout parser without loading weights into RAM.
- **`pkg/zip`, `pkg/tar`, `pkg/lz4`, `pkg/snappy`, `pkg/brotli`, `pkg/xz`**: Archive and compression codecs needed for `.pt2` ZIP reading and dataset pipelines.
- **`pkg/arrow`, `pkg/parquet`, `pkg/csv`, `pkg/image`, `pkg/audio`**: Pure-Blood data ingestion stack that replaces significant parts of Python's `datasets`, `torchvision`, and `torchaudio`.
- **`pkg/proto`, `pkg/msgpack`, `pkg/cbor`, `pkg/abi`, `pkg/verify`**: Wire serialization, C header generation, and property/state-model verification.

## 5. Complete `blood.supply/api/registry` Catalog (`128` Packages)

Snapshot taken `2026-12-25` from `https://blood.supply/api/registry`. Registry total is `128` (`112` official + `16` community). Zero packages provide tensors, autograd, neural networks, `safetensors`, ONNX, or PyTorch import.

### Official Packages (`112`, Grouped by Category)

#### Algorithms (16)

| Package | Path | Version | Caps | FFI | Description |
| --- | --- | --- | --- | --- | --- |
| `bitmap` | `pkg/bitmap` | `0.0.19` | `none` | no | Represent sets of integers using dense bitmaps or Roaring compression. |
| `blas` | `pkg/blas` | `0.0.19` | `none` | no | Perform linear algebra on vectors and matrices using Blood routines. |
| `blas.cblas` | `pkg/blas/cblas` | `0.0.19` | `none` | yes | Connect BLAS operations to native Accelerate or OpenBLAS libraries. |
| `cache` | `pkg/cache` | `0.0.19` | `none` | no | Bound cache size with expiration, LRU or TinyLFU policies. |
| `decimal` | `pkg/decimal` | `0.0.19` | `none` | no | Represent exact base-ten amounts for currency calculations. |
| `graph` | `pkg/graph` | `0.0.19` | `none` | no | Traverse graphs and find shortest paths between nodes. |
| `kmeans` | `pkg/kmeans` | `0.0.19` | `Scheduler` | no | Group data points around centroids using k-means clustering. |
| `math` | `pkg/math` | `0.0.19` | `none` | no | Transform 2D and 3D geometry with vectors, matrices and quaternions. |
| `math.tex` | `pkg/math/tex` | `0.0.19` | `none` | no | Turn LaTeX equations into positioned mathematical notation. |
| `pool` | `pkg/pool` | `0.0.19` | `none` | no | Limit and reuse resources such as database connections. |
| `ratelimit` | `pkg/ratelimit` | `0.0.19` | `none` | no | Meter incoming work with a token bucket. |
| `rational` | `pkg/rational` | `0.0.19` | `none` | no | Calculate with exact ratios of integers. |
| `schedule` | `pkg/schedule` | `0.0.19` | `Clock` | no | Control the timing of retries and recurring work with optional jitter. |
| `sketch` | `pkg/sketch` | `0.0.19` | `none` | no | Estimate cardinality, frequency and quantiles with compact data structures. |
| `trie` | `pkg/trie` | `0.0.19` | `none` | no | Look up prefixes in a radix tree or match addresses to IP routes. |
| `uint` | `pkg/uint` | `0.0.19` | `none` | no | Work with unsigned numbers wider than 64 bits, up to 512 bits. |

#### Archives (6)

| Package | Path | Version | Caps | FFI | Description |
| --- | --- | --- | --- | --- | --- |
| `brotli` | `pkg/brotli` | `0.0.19` | `none` | no | Decompress Brotli data, including compressed web content. |
| `lz4` | `pkg/lz4` | `0.0.19` | `none` | no | Process LZ4 compressed blocks and framed streams. |
| `snappy` | `pkg/snappy` | `0.0.19` | `none` | no | Handle raw Snappy blocks and the framed stream format. |
| `tar` | `pkg/tar` | `0.0.19` | `none` | no | Work with tar archives in GNU, PAX and USTAR formats. |
| `xz` | `pkg/xz` | `0.0.19` | `none` | no | Process XZ streams and LZMA2 compressed data. |
| `zip` | `pkg/zip` | `0.0.19` | `none` | no | Handle ZIP containers and the files stored inside them. |

#### Cryptography (4)

| Package | Path | Version | Caps | FFI | Description |
| --- | --- | --- | --- | --- | --- |
| `bls` | `pkg/bls` | `0.0.19` | `none` | yes | Experiment with BLS signatures using native blst bindings. Avoid production use. |
| `kzg` | `pkg/kzg` | `0.0.19` | `none` | yes | Use native blst bindings for experimental KZG commitments. Avoid production use. |
| `merkle` | `pkg/merkle` | `0.0.19` | `none` | no | Build Merkle trees and check inclusion proofs. Unaudited and unsuitable for production. |
| `secp256k1` | `pkg/secp256k1` | `0.0.19` | `none` | yes | Use experimental libsecp256k1 bindings for ECDSA. Avoid production use. |

#### Data formats (16)

| Package | Path | Version | Caps | FFI | Description |
| --- | --- | --- | --- | --- | --- |
| `arrow` | `pkg/arrow` | `0.0.19` | `none` | no | Work with Apache Arrow columns, compute on batches and exchange IPC data. |
| `cbor` | `pkg/cbor` | `0.0.19` | `none` | no | Convert values to and from the compact CBOR binary format. |
| `config` | `pkg/config` | `0.0.19` | `Env, Fs` | no | Layer environment settings over TOML files and redact secrets from diagnostics. |
| `csv` | `pkg/csv` | `0.0.19` | `none` | no | Read and write tabular data with commas or tabs as separators. |
| `gguf` | `pkg/gguf` | `0.0.19` | `none` | no | Inspect GGUF model metadata and tensor layouts without loading model weights. |
| `md` | `pkg/md` | `0.0.19` | `none` | no | Render Markdown and GitHub extensions for a browser or terminal. |
| `mermaid` | `pkg/mermaid` | `0.0.19` | `none` | no | Lay out Mermaid diagrams and turn them into SVG illustrations. |
| `msgpack` | `pkg/msgpack` | `0.0.19` | `none` | no | Serialize application data as MessagePack and read it back. |
| `parquet` | `pkg/parquet` | `0.0.19` | `none` | no | Read columnar datasets stored in Apache Parquet files. |
| `pdf` | `pkg/pdf` | `0.0.19` | `none` | no | Extract text and reorganize PDF pages across documents. |
| `proto` | `pkg/proto` | `0.0.19` | `none` | no | Read and write the Protocol Buffers wire format. |
| `proto.gen` | `pkg/proto/gen` | `0.0.19` | `none` | no | Generate Blood code from Protocol Buffers definitions. |
| `semver` | `pkg/semver` | `0.0.19` | `none` | no | Compare semantic versions and match them against version requirements. |
| `toml` | `pkg/toml` | `0.0.19` | `none` | no | Read and edit TOML configuration while preserving comments. |
| `xml` | `pkg/xml` | `0.0.19` | `none` | no | Scan XML 1.0 incrementally from a stream of bytes. |
| `yaml` | `pkg/yaml` | `0.0.19` | `none` | no | Load and emit documents using the YAML 1.2.2 core schema. |

#### Databases (8)

| Package | Path | Version | Caps | FFI | Description |
| --- | --- | --- | --- | --- | --- |
| `bsqlite` | `pkg/bsqlite` | `0.0.19` | `Clock, Fs, Stdio` | no | Open and modify SQLite 3 databases directly from Blood. |
| `bsqlite.cabi` | `pkg/bsqlite/cabi` | `0.0.19` | `Clock, Fs, Stdio` | yes | Expose Blood’s SQLite implementation to C and WebAssembly callers. |
| `kv` | `pkg/kv` | `0.0.19` | `Fs` | no | Store and retrieve values by key within your application. |
| `pg` | `pkg/pg` | `0.0.19` | `Clock, Fs, Net, Random` | no | Connect a Blood program to a PostgreSQL server. |
| `redis` | `pkg/redis` | `0.0.19` | `Clock, Fs, Net, Random` | no | Communicate with Redis from a Blood application. |
| `sql` | `pkg/sql` | `0.0.19` | `Clock` | no | Use a common query interface across PostgreSQL and SQLite. |
| `sql.pg` | `pkg/sql/pg` | `0.0.19` | `Clock, Fs, Net, Random` | no | Use PostgreSQL as the backend for Blood’s SQL interface. |
| `sql.sqlite` | `pkg/sql/sqlite` | `0.0.19` | `Clock, Fs, Stdio` | no | Run the shared SQL API against a local bsqlite database. |

#### Interfaces (17)

| Package | Path | Version | Caps | FFI | Description |
| --- | --- | --- | --- | --- | --- |
| `pty` | `pkg/pty` | `0.0.19` | `none` | yes | Launch a subprocess inside a pseudo-terminal. |
| `terminal` | `pkg/terminal` | `0.0.19` | `Env` | yes | Interpret terminal input, maintain a screen and draw text cells. |
| `tui` | `pkg/tui` | `0.0.19` | `Env` | yes | Create interactive terminal interfaces, inline or full screen. |
| `ui` | `pkg/ui` | `0.0.19` | `none` | yes | Build graphical interfaces for desktop, mobile and browser hosts. |
| `ui.android` | `pkg/ui/android` | `0.0.19` | `none` | no | Host Blood UI scenes in Android applications. |
| `ui.app` | `pkg/ui/app` | `0.0.19` | `none` | no | Launch a desktop application built with Blood’s UI library. |
| `ui.authority` | `pkg/ui/authority` | `0.0.19` | `none` | no | Manage UI route lifetimes and decide which requests to accept. |
| `ui.desktop` | `pkg/ui/desktop` | `0.0.19` | `none` | yes | Use platform file pickers and open links from macOS or Windows apps. |
| `ui.doc` | `pkg/ui/doc` | `0.0.19` | `none` | no | Share UTF-8 document state across independent editor sessions. |
| `ui.handoff` | `pkg/ui/handoff` | `0.0.19` | `none` | no | Record versioned state and motion samples between UI updates. |
| `ui.inbox` | `pkg/ui/inbox` | `0.0.19` | `none` | no | Track asynchronous work until its result reaches the UI or gets cancelled. |
| `ui.inbox.darwin` | `pkg/ui/inbox/darwin` | `0.0.19` | `none` | yes | Deliver completed work to the main dispatch queue on Apple platforms. |
| `ui.render_plan` | `pkg/ui/render_plan` | `0.0.19` | `none` | no | Order rendering dependencies and manage access to external textures. |
| `ui.terminal` | `pkg/ui/terminal` | `0.0.19` | `Clock, Env, Fs, Net, Process, Random, Scheduler` | yes | Embed an interactive terminal pane in a graphical application. |
| `ui.tokens` | `pkg/ui/tokens` | `0.0.19` | `none` | no | Share UI conventions for key events, text wrapping and cell layout. |
| `ui.web` | `pkg/ui/web` | `0.0.19` | `none` | no | Display a Blood UI application in a web browser. |
| `vt` | `pkg/vt` | `0.0.19` | `Env` | no | Emulate a terminal in memory without opening a window. |

#### Media (15)

| Package | Path | Version | Caps | FFI | Description |
| --- | --- | --- | --- | --- | --- |
| `audio` | `pkg/audio` | `0.0.19` | `Fs` | no | Synthesize sounds and arrange them into musical scores. |
| `audio.sfx` | `pkg/audio/sfx` | `0.0.19` | `Fs` | no | Generate sound effects and procedural cues with the audio library. |
| `color` | `pkg/color` | `0.0.19` | `none` | no | Convert color spaces, correct colors and apply .cube lookup tables. |
| `ffv1` | `pkg/ffv1` | `0.0.19` | `none` | no | Encode and decode lossless FFV1 video independently of the media container. |
| `flac` | `pkg/flac` | `0.0.19` | `none` | no | Convert between FLAC streams and integer PCM samples. |
| `gpu` | `pkg/gpu` | `0.0.19` | `none` | no | Build GPU host code and exercise it with a simulator. |
| `image` | `pkg/image` | `0.0.19` | `none` | no | Load images, change their dimensions and encode the result. |
| `image.cabi` | `pkg/image/cabi` | `0.0.19` | `none` | yes | Call the image library through a C or WebAssembly interface. |
| `materials` | `pkg/materials` | `0.0.19` | `none` | no | Choose from twenty OpenPBR materials and generate procedural surfaces. |
| `motion` | `pkg/motion` | `0.0.19` | `none` | no | Animate changes with easing, springs and timed sequences. |
| `noise` | `pkg/noise` | `0.0.19` | `none` | no | Create repeatable procedural noise from a seed. |
| `shader` | `pkg/shader` | `0.0.19` | `none` | no | Run WGSL fragment shaders with a CPU execution path. |
| `svg` | `pkg/svg` | `0.0.19` | `none` | no | Read SVG vector graphics and rasterize them on the CPU. |
| `time` | `pkg/time` | `0.0.19` | `Fs` | no | Work with local time across named time zones. |
| `timeline` | `pkg/timeline` | `0.0.19` | `none` | no | Calculate video frame boundaries and shutter intervals. |

#### Networking (9)

| Package | Path | Version | Caps | FFI | Description |
| --- | --- | --- | --- | --- | --- |
| `grpc` | `pkg/grpc` | `0.0.19` | `Clock, Fs, Net, Process, Random, Scheduler` | no | Call remote gRPC services and implement gRPC endpoints. |
| `http` | `pkg/http` | `0.0.19` | `Clock, Fs, Net, Process, Random, Scheduler` | no | Build HTTP clients and servers with routing, WebSockets and SSE. TLS is experimental. |
| `http.h3` | `pkg/http/h3` | `0.0.19` | `Clock, Net` | no | Send requests and datagrams over HTTP/3 using the QUIC package. |
| `http.tls` | `pkg/http/tls` | `0.0.19` | `Clock, Fs, Net, Process, Random, Scheduler` | no | Connect the HTTP client to Blood’s experimental TLS stack. Avoid production use. |
| `jsonrpc` | `pkg/jsonrpc` | `0.0.19` | `none` | no | Exchange JSON-RPC 2.0 requests and responses on either side of a service. |
| `jwt` | `pkg/jwt` | `0.0.19` | `none` | no | Create and check JSON Web Tokens. The underlying cryptography is unaudited. Avoid production use. |
| `quic` | `pkg/quic` | `0.0.19` | `Clock, Net` | yes | Use native ngtcp2 and OpenSSL to communicate over QUIC. |
| `tls` | `pkg/tls` | `0.0.19` | `Fs` | no | Experiment with TLS 1.3 protocol handling and certificate validation. Avoid production use. |
| `tls.io` | `pkg/tls/io` | `0.0.19` | `Fs, Net` | no | Connect Blood’s experimental TLS implementation to network sockets. Avoid production use. |

#### Systems (14)

| Package | Path | Version | Caps | FFI | Description |
| --- | --- | --- | --- | --- | --- |
| `abi` | `pkg/abi` | `0.0.19` | `none` | no | Generate C and shader headers from Blood structure definitions. |
| `binfmt` | `pkg/binfmt` | `0.0.19` | `none` | no | Inspect executable formats, libraries and DWARF source line information. |
| `blood_core` | `pkg/core` | `0.0.19` | `none` | no | Share basic asset, snapshot and cache types between packages. |
| `git` | `pkg/git` | `0.0.19` | `Env, Fs` | no | Inspect local Git objects, references and working tree changes. |
| `jni` | `pkg/jni` | `0.0.19` | `none` | yes | Call across the Java Native Interface from Blood. |
| `log` | `pkg/log` | `0.0.19` | `Clock, Env, Fs, Stdio` | no | Route std.Log messages to a file, memory or standard error. |
| `log.otlp` | `pkg/log/otlp` | `0.0.19` | `Clock, Env, Fs, Net, Process, Random, Scheduler, Stdio` | no | Forward application logs to an OpenTelemetry collector using OTLP. |
| `metrics` | `pkg/metrics` | `0.0.19` | `none` | no | Expose counters, gauges and histograms in Prometheus format. |
| `objc` | `pkg/objc` | `0.0.19` | `none` | yes | Call Objective-C APIs from Blood programs. |
| `otel` | `pkg/otel` | `0.0.19` | `Clock, Env, Fs, Net, Process, Random, Scheduler` | no | Instrument applications with OpenTelemetry traces. |
| `verify` | `pkg/verify` | `0.0.19` | `none` | no | Check properties, explore state models and simulate program behavior. |
| `walk` | `pkg/walk` | `0.0.19` | `Env, Fs` | yes | Enumerate files in a directory tree while respecting Git ignore rules. |
| `watch` | `pkg/watch` | `0.0.19` | `Clock, Env, Fs` | yes | Receive file change events across a directory tree. |
| `watch.cabi` | `pkg/watch/cabi` | `0.0.19` | `Clock, Env, Fs` | yes | Monitor filesystem changes through a C interface to watch. |

#### Text (7)

| Package | Path | Version | Caps | FFI | Description |
| --- | --- | --- | --- | --- | --- |
| `ansi` | `pkg/ansi` | `0.0.19` | `none` | no | Identify ANSI control codes embedded in terminal output. |
| `diff` | `pkg/diff` | `0.0.19` | `none` | yes | Compare revisions, apply patches and reconcile changes with a common base. |
| `fuzzy` | `pkg/fuzzy` | `0.0.19` | `none` | no | Rank partial text matches for search boxes and command palettes. |
| `grammar` | `pkg/grammar` | `0.0.19` | `none` | yes | Constrain generated text with JSON Schema, regular expressions or EBNF. |
| `regex` | `pkg/regex` | `0.0.19` | `none` | no | Find text that matches regular expression patterns. |
| `syntax` | `pkg/syntax` | `0.0.19` | `none` | no | Tokenize source code in ten languages for syntax highlighting. |
| `tree_sitter` | `pkg/tree_sitter` | `0.0.19` | `Random` | no | Parse code with Tree-sitter and update the syntax tree as edits arrive. |

### Community Packages (`16`, Only `bpe` and `hnsw` Are ML-Adjacent)

| Package | Repo | Version | License | Caps | FFI | Description |
| --- | --- | --- | --- | --- | --- | --- |
| `artery` | `matthewp/artery` | `unversioned` | `unspecified` | `none` | no | Typed routes, HTML templates and binding services for Cloudflare Workers. This installs the core library. The Artery CLI and Worker shim are separate. |
| `bpe` | `superintelligenceco/bpe` | `0.1.0` | `MIT` | `none` | no | High-performance tiktoken-compatible pure-Blood BPE tokenizer (cl100k_base, o200k_base, r50k_base), 6.5x to 14.4x faster than OpenAI Rust tiktoken 0.14.0 with 0 mismatches. |
| `bson` | `infinitytmbots/bson.blood` | `0.1.0` | `MIT` | `none` | no | BSON, MongoDB's document format, with Extended JSON and struct mapping. |
| `discord` | `infinitytmbots/discord.blood` | `0.1.0` | `MIT` | `Clock, Fs, Net, Process, Random, Scheduler` | no | A Discord bot library. Not for production yet: Blood's cryptography and TLS are unaudited. |
| `discord.gateway` | `infinitytmbots/discord.blood` | `0.1.0` | `MIT` | `Clock, Fs, Net, Process, Random, Scheduler` | no | Discord's gateway: events over a WebSocket, with heartbeats, resuming and shards. |
| `discord.model` | `infinitytmbots/discord.blood` | `0.1.0` | `MIT` | `none` | no | Discord's data: ids, messages, users, embeds, components, interactions, events and permissions. |
| `discord.redis` | `infinitytmbots/discord.blood` | `0.1.0` | `MIT` | `Clock, Fs, Net, Random` | no | Lets several processes run one bot: they share its state, and hand each other events, through Redis. |
| `discord.rest` | `infinitytmbots/discord.blood` | `0.1.0` | `MIT` | `Clock, Fs, Net, Process, Random, Scheduler` | no | Discord's REST API: typed calls, rate limits, retries and file uploads. |
| `discord.store` | `infinitytmbots/discord.blood` | `0.1.0` | `MIT` | `Clock` | no | The place where a bot keeps what it must remember. In memory, unless you plug in another one. |
| `hnsw` | `superintelligenceco/hnsw` | `0.1.0` | `MIT` | `none` | no | High-performance SIMD-accelerated HNSW approximate nearest neighbor vector index for Blood (116ns 768D f32 dot, 17.3ns SQ8 sdot, 51.8us search, 0 heap allocs). |
| `humanize` | `infinitytmbots/humanize.blood` | `0.1.0` | `MIT` | `none` | no | Numbers, byte sizes, durations and times as text people can read, and back again. |
| `mongo` | `infinitytmbots/mongo.blood` | `0.1.0` | `MIT` | `Clock, Fs, Net, Random` | no | A MongoDB client. Not for production yet: Blood's cryptography and TLS are unaudited. |
| `nfd` | `tedin7/blood-nfd` | `0.1.0` | `MIT` | `none` | no | Normalize Unicode text to NFD so that equivalent letter and accent sequences compare consistently. |
| `uuid` | `superintelligenceco/uuid` | `0.1.0` | `MIT` | `none` | no | Parse and generate UUIDs, ULIDs and NanoIDs. Some constructors need clock or random access. |
| `wikilink` | `raythurman2386/blood-wikilink` | `0.1.0` | `MIT` | `none` | no | Find Obsidian links in Markdown with their original byte offsets, skipping examples inside code. |
| `xxh3` | `vercel-labs/blood-xxh3` | `0.1.0` | `unspecified` | `none` | no | xxh3: pure-Blood implementation of the XXH3 non-cryptographic hash algorithm (64-bit XXH3_64bits and 128-bit XXH3_128bits / XXH128 variants). Pure computation: no capabilities, no… |

## 6. Publishing and Discovery (`docs/guide/packages.md` and `blood.supply/docs/#registry`)

Blood has no centralized PyPI or crates.io upload server. Distribution is Git-native:

1. Create library packages with `blood new <name> --lib` and keep examples or CLIs in separate workspace members.
2. Put a literal `Package { ... }` block, a `license` field, and a leading `///` description comment in `package.blood`.
3. Push a public GitHub repository with topic `blood-lang` and a stable tag (such as `v0.1.0`) matching the manifest `version`.
4. Consumers install with `blood pkg add github:<owner>/marrow@v0.1.0 [--path <subpkg>]`, pinned in `package.lock`.
5. Sign in to `blood.supply` and submit the repo, tag, and optional subdirectory. The registry indexes the commit, shows `caps`, `ffi`, and `deps` badges, and prints `blood pkg add` and `npx -y https://blood.supply/cli.tgz pkg add` commands.
6. Open a PR to `neiii/awesome-blood` (`projects.json`) for broader discovery.

## 7. Honest Benchmark Reality Check

| Source | Coverage | Key Verified Numbers and Caveats |
| --- | --- | --- |
| `anomalyco/blood/bench/manifest.json` | `28` suites (`13` active, `15` planned) | **`0` ML, BLAS, or GPU suites** |
| `anomalyco/blood-benchmarks` | `42` suites (`6` measured, `10` awaiting ingest, `26` pending) | Only `1/6` (`json`) is A/A-qualified. `564/887` rows are `NOISY` on the shared VM. `@derive(std.Json)` on `twitter.json` is `0.72x` vs `yyjson` (slower, inconclusive). **`0` ML suites** |
| Local `research/blood-llm` (Apple M5 CPU) | Pure-Blood `caps: []` `0 unsafe` inference | `716.12` vs `484.79 tok/s` (`llama.cpp 1.2.0` 6T decode), `2148.9 tok/s` `pp512`, `116.83 ms` cold wall, `172.5 MiB` footprint |
| Local `research/blood-llm` (Windows CPU) | Compute-bound prefill vs decode | `pp512`: `423.68` vs `2260.99 tok/s` (**`5.3x` slower** than `llama.cpp`). `tg128`: `205.45` vs `252.43 tok/s` |
| Local `research/blood-llm` (RTX 3060 CUDA) | `results/bench-rtx3060.json` and `decisions.tsv` | `pure_blood_nvptx` (`280.02` vs `290.10`/`283.90 tok/s`) was **only measured under 92 to 100% SM contention** from `swage.exe` (idle `llama-bench` is `783.20 tok/s`). Experimental CUDA/NVPTX packages were later moved to `D:\cold\XOA-DI-2026-12-24\blood-llm-cleanup`. Custom SM 8.6 INT8 TC `pp512` trailed `llama-bench -fa1` by **`2.18x` on 135M** (`15,401` vs `33,499 tok/s`) and **`2.83x` on 1.7B** (`2,801` vs `7,918 tok/s`) |

**Takeaway**: Zero training, autograd, or tensor benchmarks exist in Blood today. Pure-Blood code excels at memory-bound decode and fused elementwise kernels, while training requires vendor GEMM and attention libraries (`cuBLAS`/`cublasLt`, `MPS`/Accelerate, OpenBLAS/BLIS).
