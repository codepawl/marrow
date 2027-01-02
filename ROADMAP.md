# marrow Roadmap

All planned milestones from Phase 0 through Phase 15 are implemented and verified across Windows RTX 3060 and macOS Apple M5.

The [v0.3.11 verification checklist](docs/verification.md) tracks training continuity, distributed execution and release checks by device.

## Phase Overview

| Phase | Scope | Status | Primary Receipt |
| --- | --- | --- | --- |
| Phase 0 | Audits, empirical spikes, zero-TBD specs (`01..04`) | COMPLETE | [preliminary-verification.json](results/preliminary-verification.json) |
| Phase 1 | Core tensor pool, Tier-0 ops, `safetensors`/`GGUF`, `marrow_py` oracle | COMPLETE | [phase1-oracle-parity.json](results/phase1-oracle-parity.json), [phase1-bench-aa-macos.json](results/phase1-bench-aa-macos.json) |
| Phase 2 | Autograd, `nn`, optimizers, `data`, HuggingFace `tokenizer.json`, `.mckpt` | COMPLETE | [phase2-training-parity.json](results/phase2-training-parity.json), [phase2-tokenizer-parity.json](results/phase2-tokenizer-parity.json) |
| Phase 3 | Full `197`-op matrix, `.pt2` runtime, `marrow-aot`, `marrow_prof`, `marrow_run` | COMPLETE | [phase3-pt2-parity.json](results/phase3-pt2-parity.json) |
| Phase 4 | `marrow_cuda`, `marrow_metal`, NVPTX kernels, `AmpPolicy`, FlashAttention | COMPLETE | [phase4-cuda-bench.json](results/phase4-cuda-bench.json), [phase4-metal-bench.json](results/phase4-metal-bench.json) |
| Phase 5 | Install scripts, `examples/quickstart`, `v0.1.0` public release | COMPLETE | Tag `v0.1.0` |
| Phase 6 | Quick wins, `CUDAGraph`, Metal 1-CB, NAX probe, `marrow-aot` v2, cold start | COMPLETE | [real-model-benchmarks-pc.json](results/real-model-benchmarks-pc.json), [real-model-benchmarks-macos.json](results/real-model-benchmarks-macos.json) |
| Phase 7 | Autograd hardening, `linalg`, `fft`, `special`, `marrow_distributions` | COMPLETE | [phase7-scientific-parity.json](results/phase7-scientific-parity.json) |
| Phase 8 | Classical-to-modern `nn`, `optim`, `data`, `tokenizer`, `io` expansion | COMPLETE | [phase8-arch-parity.json](results/phase8-arch-parity.json) |
| Phase 9 | `197/197` `.pt2` ops, `marrow-aot` v2 fixes, `marrow_export.py`, persistent GPU sessions | COMPLETE | [phase9-pt2-aot-gpu-pc.json](results/phase9-pt2-aot-gpu-pc.json), [phase9-pt2-aot-gpu-macos.json](results/phase9-pt2-aot-gpu-macos.json) |
| Phase 10 | Device-resident `Storage`, `DeviceTransfer`, native CUDA and Metal training | COMPLETE | [phase10-gpu-train-pc.json](results/phase10-gpu-train-pc.json), [phase10-gpu-train-macos.json](results/phase10-gpu-train-macos.json) |
| Phase 11 | Human-first docs, `5` runnable examples, CI/release workflows, `v0.2.0` prep | COMPLETE | [phase11-examples-pc.json](results/phase11-examples-pc.json) |
| Phase 12 | Fair 3-track benchmark suite vs PyTorch, ORT, MLX, Candle (`c4614b4`) | COMPLETE | [competitor-bottleneck-backlog.md](results/competitor-bottleneck-backlog.md) |
| Phase 13 | CUDA barrier fix, batched GQA SDPA, descriptor caches, Conv+BN fold, roofline gate (`453fcfe`) | COMPLETE | [competitor-benchmarks-pc.json](results/competitor-benchmarks-pc.json), [competitor-benchmarks-macos.json](results/competitor-benchmarks-macos.json) |
| Phase 14 | Human-first docs refresh across `README.md`, `docs/benchmarks.md`, `CHANGELOG.md` (`8e65234`) | COMPLETE | [benchmarks.md](docs/benchmarks.md) |
| Phase 15 | Permanent regression suite, CI/release workflow fix, `marrow_run` CLI flags, `v0.2.0` release | COMPLETE | Tag `v0.2.0` |
| Wave A (A0..A3) | Blood `v0.0.24`, P0/P1 fixes, unified GPU `Backend` dispatch, `marrow_swage`, `marrow_cpu_mt`, `marrow_run --device` | COMPLETE | [a3_gate_pc.json](results/a3_gate_pc.json), [a3_gate_macos.json](results/a3_gate_macos.json) |
| Wave B1 | Real HF `Qwen3-0.6B` and `GGUF Q4_K_XL` across CUDA, Metal, and `marrow_swage` | COMPLETE | [b1_gate_pc.json](results/b1_gate_pc.json), [b1_gate_macos.json](results/b1_gate_macos.json) |
| Wave B2 | Native BF16 `CUDAGraph`, tiled FA2 TC (`hd=32..256`), `1.0x` FP16 VRAM, lifted shape cliffs | COMPLETE | [b2_gate_pc.json](results/b2_gate_pc.json) |
| Wave B3 | Metal 4 NAX `64x64` GEMM, fused RMSNorm+GEMV, FP16 `fast::exp`, single-CB greedy decode | MEASURED ON M5 (42% util: NAX `13.10 TFLOPS`, `bge` `1.149 ms`, `int4` `1473 tok/s`, `fp16` `823.5 tok/s` vs `850` idle target) | [b3_gate_macos.json](results/b3_gate_macos.json) |
| Wave B4 | CUDA tied FP16 embeddings, direct GPU BF16 upload, generalized fused QKV, zero-sync `CUDAGraph` greedy decode | COMPLETE (RTX 3060) | [b4_cuda_decode_pc.json](results/b4_cuda_decode_pc.json), [b1_gate_pc.json](results/b1_gate_pc.json) |
| Wave B5 | CUDA quantized tied embeddings, `uint4` INT8 GEMV, 2D dequant prefill (`seq_q >= 4`), mixed-quant GGUF (`Q4_0`/`Q8_0`/`Q5_K`/`Q6_K`) | COMPLETE (RTX 3060) | [b1_gate_pc.json](results/b1_gate_pc.json), [quant-decode-pc.json](results/quant-decode-pc.json) |
| Wave C1 | Unified `marrow_run generate`/`chat` CLI over GGUF and HF safetensors, streaming sampling (`min_p`, penalties, stop IDs), `marrow_cpu_mt` `--threads` | COMPLETE (RTX 3060) | [b1_gate_pc.json](results/b1_gate_pc.json) |
| Wave C2 | `FP16`/`INT8` GPU KV-cache (50.0% / 25.8% KV VRAM), on-disk `cublasLt` heuristic cache, `marrow_run fit`, Metal 3 guard | COMPLETE (RTX 3060) | [c2_kv_cache_pc.json](results/c2_kv_cache_pc.json) |
| Wave C3 | `marrow_grammar` (`caps: []`), automatic KV prefix caching, paged KV batch pool (`PAGE_TOKENS=16`), `marrow_serve` HTTP/SSE (`std.sys.Net`) | COMPLETE (RTX 3060) | [c3_serve_pc.json](results/c3_serve_pc.json) |
| Wave C4 | `DecoderShape`/`HfConfig` extensions (GeGLU, unit-offset RMSNorm, softcap, SWA, MoE), chunked CE, `DType.F8E4M3`, `Q5_0`/`Q2_K`/`Q3_K`/`IQ4_NL`/`MXFP4`, `marrow_run quantize`/`perplexity` | COMPLETE (RTX 3060) | [c4_arch_train_quant_pc.json](results/c4_arch_train_quant_pc.json) |
| Wave C5 | Pure-Blood ONNX importer (`onnx.blood`), N-gram speculative decode with KV rollback, opt-in `marrow_hub` (`hf://`), `marrow_py` + `python/marrow` | COMPLETE (RTX 3060) | [c5_onnx_spec_hub_pc.json](results/c5_onnx_spec_hub_pc.json) |
| Wave M5 | Metal `FP16`/`INT8` KV-cache MSL shaders + live Apple M5 build & `164/164` test verification | COMPLETE (Apple M5) | [m5_metal_kv_macos.json](results/m5_metal_kv_macos.json), [b3_gate_macos.json](results/b3_gate_macos.json) |
| Wave D (D1..D5) | Agent-native upgrade: `skill/SKILL.md` + `marrow.sig`, JSON `suggested_fix`, CoW paged KV fork, OpenAI `tools` grammar, zero-Python `marrow_mcp`, `--deterministic` + `SimDecoderBackend` | COMPLETE (RTX 3060 & M5 tests) | [d_agent_pc.json](results/d_agent_pc.json) |
| Wave E (E0..E5) | 15 P0 fixes, `GraphBuilder` DSL + Model Zoo, GPU QLoRA/grad-checkpoint/mckpt v2, CUDA/Metal perf push, trie grammar + continuous-batching `marrow_serve`, CPU-GPU offload, DDP/TP/VLM, ONNX/DLPack/AOT v3, standalone native training demo and QLoRA serving benchmark | COMPLETE (RTX 3060 & M5) | [e0_p0_sweep_pc.json](results/e0_p0_sweep_pc.json), [e5_scaling_ecosystem_pc.json](results/e5_scaling_ecosystem_pc.json) |
| Native Hybrid DeltaNet / MoE / MTP | `marrow_run hybrid` Qwen3.5 (`16/16` parity, `prefill_ms=91.989`, `pp512_ms=424.041`), batched `m=2..8` `dp4a`, real `Qwen3.5-35B-A3B` CPU+GPU MoE (`20.38 tok/s` AVX2 MT, `0` expert VRAM), MTP draft + DeltaNet rollback | COMPLETE (RTX 3060 & M5 build/tests) | [hybrid_backlog_pc.json](results/hybrid_backlog_pc.json), [cuda-native-optimizations.md](docs/cuda-native-optimizations.md) |
| `v0.3.8` and `v0.3.9` (Blood `0.0.30`) | ONNX persistent GPU session + CUDA Graph (`97.5x` `resnet18`, `51.0x` `bge_small`), `M=2..32` `dp4a`, symmetric paged `q4_0` KV (`-2,111 MiB` VRAM, `221.0 tok/s` `C=32`), live GBNF + multi-LoRA, bundled `marrow_dlpack`, fatbin-to-cubin auto-sync, VRAM auto-budget, native `qwen35`/`qwen35moe` hybrid serving, version 2 MoE packs and ONNX vision operators | COMPLETE | [CHANGELOG.md](CHANGELOG.md), [benchmarks.md](docs/benchmarks.md), [cuda-native-optimizations.md](docs/cuda-native-optimizations.md) |

## Milestones for `v0.2.0`

- **Phase 7**: fixed pinned-grad and tape-gen bugs, added analytic backwards, and added `linalg`, `fft`, `special`, and `marrow_distributions` (`15/15` vs PyTorch `float64`).
- **Phase 8**: added containers, vision, recurrent, transformer, `KVCache`, `MoELayer`, `EMA`, and `einops` (`22/22` parity across six architectures).
- **Phase 9**: wired all `197/197` `.pt2` ops, fixed grouped Conv+BN folding, and added persistent GPU graph sessions (`17/17` PASS cross-OS after Phase 15).
- **Phase 10**: wired `DeviceTransfer` and `StorageBuf.External` reclamation. Built native CUDA and Metal training engines with AMP FP16 (`73/73` core tests PASS cross-OS after Phase 15).
- **Phase 11**: bumped manifests to `0.2.0`, added four runnable examples, rewrote docs, and added CI and release workflows.
- **Phase 12**: locked fair methodology in `docs/benchmark-methodology.md` and recorded baselines vs PyTorch, ONNX Runtime, MLX, and Candle (`c4614b4`).
- **Phase 13**: fixed the CUDA shared-memory race and accelerated CUDA and Metal graphs and training (`453fcfe`).
- **Phase 14**: updated `README.md`, `docs/benchmarks.md`, `CHANGELOG.md`, and `ROADMAP.md` with Phase 13 results (`8e65234`).
- **Phase 15**: added `tests/regression_guard.py`, new unit and GPU tests (`73/73` core, `17/17` Phase 9), `marrow_run` flags, CI fixes, and `v0.2.0`.
- **Fairness and Metal/CUDA follow-up (post-`v0.2.0`)**: exported frozen competitor weights and added `effective_precision`, `used_static_graph`, CV guard, and MLX `MiniResNet` training. Added native `FP16` Metal arenas, `MPSGraphExecutable` Conv2D, and `commitAndContinue` wall-clock fallback. Added CUDA NHWC ResNet training, fused `bias+act` and `SiLU*Mul` graph kernels, `nax_bench` reconciliation, and docs/JSON consistency checks.

## Long-term upgrade triggers

| Seam | Current approach | Upgrade trigger |
| --- | --- | --- |
| Mutable context | Explicit `mut ctx: Context` (`key_raw: u64`) | Re-evaluate if Blood adds borrow-capturing `layer` blocks without `Mutex` |
| CUDA kernels | `cublasLt` FFI plus `--emit ir -> llc -march=nvptx64` | Switch to native `--target nvptx64` when `anomalyco/blood#267` merges |
| Metal/MPS | Thin Objective-C `c_sources` shim | Depend on `pkg/gpu/metal` and `pkg/gpu/mps` once `#274` merges |
| SIMD width | `f32x4`/`f32x8` | Adopt `f32x16`/`f64x8` when `anomalyco/blood#2509` merges |
| Quantized training | `F32`/`TF32`/`FP16` | Add direct quantized matmul and QLoRA in `v0.3.0` |
| Distributed | Single-node only | Reopen after Blood networking and TLS audits |
