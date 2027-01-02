# Inference, Hybrid Qwen3.5/MoE, Serving, MCP, and AOT

## 1. Daily CLI Workflow

Run `marrow_run doctor --json` and `marrow_run models --json`. Replace example names with a unique local match or a path. Use [Hub](../../docs/model-hub.md) for downloads. Each pull fetches one file. Check that the tokenizer, configuration and all weight shards are present.

```sh
marrow_run fit qwen3.5-9b --view fit.html --json
marrow_run generate qwen3.5-9b --prompt "Explain gravity in one sentence." --no-think --max-tokens 64 --trace trace.json --view report.html
marrow_run chat qwen3.5-35b-a3b --no-think --system "Answer concisely."
```

Use `marrow_run generate --help` and `marrow_run hybrid --help` to check the active backend's options.

- `--no-think`: appends `<think>\n\n</think>\n` using native Qwen3.5 special token IDs (`248045`, `248046`, `248068`, `248069`) so answers start immediately.
- `--temp <F>`, `--top-k <K>`, `--top-p <P>`, `--seed <N>`: switch from greedy (`--temp 0`) to sampling.
- `--max-tokens <N>`, `--max-seq <T>`, `--ignore-eos`, `--json`, `--bench`.
- `--trace <FILE>`: records Perfetto JSON phase spans and `gpu_mem_info` VRAM counter samples (`allocated_bytes`, `reserved_bytes`, `peak_bytes`) across `.pt2`, `.onnx`, `generate`, `hybrid`, `train`, and `finetune`.
- `--view <FILE>`: renders a self-contained, caps-empty 3-level semantic HTML visualizer (`pkg/marrow_prof/visualizer.blood`) showing Level 1 Architecture Blocks, Level 2 Expanded Block and Bottleneck Overlay, and Level 3 Kernel and VRAM Timeline across `.pt2`, `.onnx`, `generate`, `hybrid`, `fit`, and `--inspect --view` (not supported on `train` or `finetune`).
- `--mtp-draft-k <K>`: enables native MTP draft-head speculative decode with exact DeltaNet state snapshot/rollback and `MtpAdaptiveGate` auto-disable.
- Standard chat accepts `/reset` and `/quit`. Hybrid commands include `/clear` (reset KV + DeltaNet state), `/think` (toggle thinking), `/stats` (KV length, last tok/s, free VRAM), `/exit` or `/quit`.

With plain streaming, read generated text from stdout and diagnostics from stderr. For structured output, use `--json`. A generation constraint such as `--json-schema @schema.json` or `--grammar schema.json` (JSON Schema file) applies to the generated content.

### Weight and cache memory

For a CPU generation baseline with a BF16 safetensors checkpoint, start with a small context and check `weight_bytes`, `kv_bytes`, `kv_dtype` and `token_ids` separately.

```sh
marrow_run generate MODEL --device cpu --quant auto --prompt "Hello" --max-seq 512 --max-tokens 12 --temp 0 --bench --json
```

Both `auto` and `f16` keep BF16 matrices packed and widen them during computation. Use `--quant f32` to compare expanded weights with exactly the same token IDs as input. The CPU decoder uses an FP32 KV cache. Weight storage alone does not measure process memory.

On AMD, check `marrow_run doctor --json` and follow the [experimental ROCm checks](../../docs/agent-quickstart.md#experimental-rocm-offload) before using `--device rocm`. Dense HF generation keeps FP32 weights on the host and copies projections to the GPU. Check `rocm_gemm_calls`, `rocm_weight_bytes` and `rocm_weight_uploads`.

1. Inspect `marrow_run fit MODEL --json`. Reduce `--max-seq` or use `--gpu-layers N` on supported decoders if memory is tight.
2. Quantize into a new file. Use `marrow_run quantize model.safetensors --mode i4 --group-size 64 --out weights.safetensors --json`, or emit native GGUF quantization with `--mode q8_0`, `q4_0`, `q4_k`, or `iq4_xs` (native `IQ4_XS` GPU GEMV executes directly on CUDA via `t_gemv_iq4_xs_f32`).
3. Check the output with `marrow_hub inspect weights.safetensors`. Compare output quality on fixed prompts before changing the original model.

Current source supports GGUF output with `--mode q8_0`, `q4_0`, `q4_k` or `iq4_xs` and a `.gguf` destination while preserving GGUF tokenizer KV metadata. An optional `--imatrix PATH` supplies importance weights. On compatible GPU decoders (Metal and symmetric CUDA `t_kv_*_q4_sym` kernels), `--kv-dtype q4_0 --kv-quant-start 128` preserves an initial FP16 cache segment. This option changes the KV cache independently of weight quantization. MarrowSSD uses FP32 cache and CPU inference.

## 2. How Native Hybrid Qwen3.5 & Qwen3.5-MoE Work

`marrow_run generate|chat` automatically inspects `general.architecture` in GGUF headers and routes `qwen35` and `qwen35moe` models to the native hybrid engine (`tools/marrow_run/hybrid_cli.blood` + `pkg/marrow_cuda/marrow_hybrid_shim.c`):

- **Dense `Qwen3.5-9B-Q4_K_M.gguf`**: keeps `embed_tokens` in `Q4_K` on GPU (`h_embed_q4_k`, saves `3.50 GB` VRAM), runs `devpos` CUDA Graph decode (`mh_forward_decode1_devpos_graph`) with pinned host IDs and async `H2D`/`DtoD` copies, batched `m=2..8` split-K `dp4a` GEMM for short prefills and `cublasLt` FP16 for `m > 8`, register-resident `h_gated_delta_net_seq_kd128_opt`, and `q8_0` KV cache (`16/16` parity, `49.49` to `49.66 tok/s` `tg128` and `1,150.75 tok/s` `pp512` on idle RTX 3060).
- **MoE `Qwen3.5-35B-A3B-Q4_K_M.gguf` (`22.02 GB`, `256` experts, `top_k=8`)**: keeps `embed_tokens` in `Q8_0` on GPU (`h_embed_q8_0`, saves `1.50 GB` VRAM), keeps all 3D routed expert weights in host RAM (`0` expert VRAM), runs the router and gated shared expert on GPU, and evaluates selected experts with pure-C AVX2+FMA GGML `Q8_0`/`Q4_K`/`Q5_K`/`Q6_K` kernels across an SRWLOCK/pthread worker pool (`20-23 tok/s` decode on RTX 3060 + i7-14700KF).

## 3. OpenAI HTTP/SSE Server (`marrow_serve`)

```sh
marrow_serve qwen3-0.6b --host 127.0.0.1 --port 8080 --max-batch 1 --max-seq 2048 --kv-dtype fp16
```

Check `GET /health`, then `GET /v1/models` before sending a prompt. For a GGUF file that needs a tokenizer, pass `--tokenizer PATH`. On Metal, start with FP16 KV for paged prefill on 128-wide full-context heads without logit softcapping. On CUDA, verify that the E4 module is present. See [backend errors and memory limits](../../docs/agent-quickstart.md#generate-text-and-serve-chat-requests).

For chat streams, parse every SSE data event. Report any `error` even when HTTP status is 200 and the stream ends with `[DONE]`. Treat a missing terminator as incomplete. For tool calls, use the declared function name, parse the JSON string in `function.arguments` and validate it against the schema before dispatch. Never execute model text as shell code. For an independent prefill measurement, start a fresh server and confirm `cached_tokens` is zero.

On CUDA, `marrow_serve` activates `paged_only` KV allocation (`act_seq = min(max_seq, 512)` scratch cap, saving `903 MiB` VRAM on Qwen3-4B at `max-seq 4608`), symmetric paged `q4_0` KV (`--kv-dtype q4_0`, saving `2,111 MiB` vs `int8` at `4608x16` with `e4_kv_paged_flash_tc_q4`), batched `M=2..32` `dp4a` tiling (`221.0 tok/s` at `C=32`, `512x32 q4_0`), and automatic VRAM page budgeting via `cuMemGetInfo_v2` (clamping `total_pages` with `max(10% free, 256 MiB)` headroom so oversized `--max-seq`/`--max-batch` configs avoid WDDM paging).

It also wires live streaming GBNF prefix/EOS logit masking (`"grammar"` in request JSON), multi-LoRA PEFT hot-swap (`--lora name=dir` up to 8 adapters, `"lora_adapter": "name"`, isolated from the radix prefix cache with zero CUDA Graph overhead on base steps), and native `qwen35`/`qwen35moe` hybrid DeltaNet/MoE GGUF serving (`tools/marrow_serve/hybrid_serve.blood`, supporting `"enable_thinking": false`, ChatML special token IDs, and sync + SSE on `/v1/chat/completions`, `/v1/completions`, and `/v1/messages`). For example, run these commands in a second Bash shell.

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/metrics
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-0.6b","messages":[{"role":"user","content":"Hello"}],"max_tokens":16}'
```

Use the served model ID. For SSE, add `"stream":true` and use `curl -N`. `StreamDetokenizer.flush()` and `ReasoningStreamParser.flush()` drain trailing UTF-8 bytes and reasoning deltas cleanly before emitting `tool_calls` or `[DONE]`, and the JSON parser tolerates OpenAI SDK explicit `null` optional fields. Malformed `Content-Length`, oversized headers (`> 64 KiB`), truncated/oversized bodies (`> 16 MiB`), or invalid chunked framing return `400` or `413` with `Connection: close`. Set `--api-key` and pass a bearer token for authenticated requests.

| Purpose | Routes |
| --- | --- |
| Generation | POST `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/responses` |
| Embeddings and token IDs | POST `/v1/embeddings`, `/v1/tokenize`, `/v1/detokenize` |
| Manage batches | POST `/v1/batch_decode`, `/v1/batch_fork`, `/v1/batch_reset` |
| Monitor | GET `/metrics` (Prometheus histograms `marrow_ttft_seconds`, `marrow_tpot_seconds`, `marrow_e2e_seconds`, `marrow_queue_depth`, `marrow_http_errors_total`, and live VRAM gauges), `/health`, `/v1/models` |

Check [the request handlers](../../tools/marrow_serve/main.blood) before relying on a provider-specific field.

## 4. Zero-Python MCP Server (`marrow_mcp`)

Use `tools/list` on the running server to choose arguments. For example, call `marrow_quantize` with `{"model_path":"model.safetensors","out_path":"weights-i4.safetensors","mode":"i4","group_size":64}`. Use the CLI for GGUF output. Check [the input size and grouping limits](../../docs/agent-quickstart.md#connect-an-mcp-client) before converting weights.

`marrow_mcp` speaks JSON-RPC 2.0 over stdio with 7 tools (`marrow_info`, `marrow_doctor`, `marrow_models`, `marrow_inspect`, `marrow_fit`, `marrow_generate`, `marrow_quantize`) and no Python, no `.Net`, and no `.Process`. Zero-arg tools accept `arguments: null`, and `marrow_fit` includes `q4_0` KV cache sizing. Point any MCP client at `build/marrow_mcp` (or globally installed `marrow_mcp`). See [client setup and tool arguments](../../docs/agent-quickstart.md#connect-an-mcp-client).

## 5. `.pt2`, ONNX, and `marrow_aot.py` v3

Check [ONNX coverage](../../docs/agent-quickstart.md#onnx-and-optional-matrix-backends) before selecting a backend. Supply every required input. Compare outputs against ONNX Runtime, including a second run with different values of the same shape. FP16 and BF16 casts round values. For quantized graphs, check zero point types, scale axes and the output shape after Resize. Integer convolutions and projections run on the host.

For repeated Blood calls, prepare an `OnnxDeviceSession`, call `update_inputs` for the next batch and check its Boolean result. If shapes change, close and prepare a new session. Call `run_dev_only`, pass its device tensors to `read_outputs` and close the session when done. See [API signatures](../marrow.sig).

```sh
marrow_run model.pt2 --inspect --view report.html
marrow_run model.pt2 --device auto --in input.npy --out output.npy --trace trace.json --view report.html --bench --format json
marrow_run model.onnx --inspect --view onnx_report.html
marrow_run model.onnx --device auto --in input.npy --out output.npy --trace onnx_trace.json --view onnx_report.html --format json
uv run --no-project python tools/marrow_aot.py model.pt2 out.blood --target cuda
```

`.pt2` CUDA Graph capture uses `skip_checked_classes` and `graph_capturing` guards across embedding-based models (`bge_small` `4.402 ms`, `llama_85m` `7.428 ms`, `resnet18` `1.691 ms` on idle RTX 3060, `cos=1.0000000`). `OnnxDeviceSession` (`pkg/marrow_io/onnx_session.blood`) adds persistent GPU sessions and CUDA Graph replay for static ONNX graphs (`resnet18_224_f32.onnx` `1.876 ms`, `97.5x` vs eager `182.859 ms`, `bge_small_en_v1_5_f32.onnx` `4.338 ms`, `51.0x` vs eager `221.429 ms`, both `cos=1.00000000`).

For Hugging Face downloads, use `marrow_hub` (`tools/marrow_hub`), which isolates `.Process` and `.Env` outside the pure core, preserves `@commit` (`@<40-hex-sha>`) revisions in cache keys, and validates `HF_ENDPOINT` HTTPS mirrors.
