---
name: marrow
description: "Use Marrow for installation and upgrades, CPU or GPU inference, ONNX, training, HTTP streaming, tool calls, MCP, Blood APIs and benchmarks. Dùng khi cài marrow, huấn luyện, lượng tử hóa hoặc chạy mô hình."
license: MIT
---

# marrow

## Choose the installation

1. Locate the bundle or checkout containing this file. Put its `build` directory first on PATH. Check `marrow_run --version` and confirm the location with `Get-Command marrow_run` or `command -v marrow_run`.
2. If a tool is missing, [install the full bundle](../docs/getting-started.md#run-a-prebuilt-executable). It includes `marrow`, the Hybrid trainer, native tools and GPU support. The separate executables omit CUDA modules and project files.
3. Run `marrow_run --info` and `marrow_run doctor --json`. Check formats, commands, backend and free memory. Use `marrow_run COMMAND --help` for installed flags.
4. For a Blood package or custom kernel change, [build from source](../docs/getting-started.md#build-from-source). For an existing release, use its binaries directly.

Use native commands outside a project. Inside a directory containing `marrow.json`, use `marrow` to apply the recipe and track runs. It needs Python 3.10+. The five native tools run independently. Check exit status and JSON error fields before using output. Run [MCP discovery](../docs/agent-quickstart.md#connect-an-mcp-client) for live schemas.

Before upgrading, check `marrow update --check --json` on a connected installation. For an approved upgrade, stop active jobs and follow the [bundle upgrade guide](../docs/getting-started.md#upgrade-an-existing-installation). Restart MCP and reopen this skill from the new bundle. Compare the version in MCP `initialize`, `marrow_info` and `marrow_run --version` before issuing model calls.

## Verify the setup without weights

Run in a fresh writable directory. Expect step 1, a checkpoint with `can_generate: false`, then step 2. The demo trains on synthetic data.

```sh
marrow_run train --demo --device cpu --steps 1 --save-ckpt first-run --json
marrow_run inspect first-run --json
marrow_run train --demo --device cpu --steps 1 --resume first-run --json
```

For text generation, [train the birds example](../docs/project-cli.md#try-a-byte-model) or load compatible weights and a tokenizer. A resume persists changes only when you supply `--save-ckpt` or use the project launcher.

## Choose a task

Read the linked section for the requested task. Resolve documentation and source paths relative to the extracted folder or checkout. Run project commands from the project directory.

| Task | Start here |
| --- | --- |
| Create a project, resume, export, register a model, compare checkpoints | [Project CLI](../docs/project-cli.md) and [dashboard](../docs/dashboard.md) |
| Train from JSONL, use LoRA or QLoRA, evaluate and merge | [Training recipes](recipes/custom-models-and-training.md) |
| Use `ModelCtx`, `GraphBuilder`, `CheckpointRunner` or custom gradients | [API signatures](marrow.sig), [model API](../docs/model-api.md), [custom training](../docs/custom-training.md) and [debugging](../docs/debug-training.md) |
| Build vision, sequence, transformer, MoE or multimodal models | [Architectures](../docs/architectures.md), [paired media](../docs/paired-media.md) and [examples](../examples/README.md) |
| Select a backend, train on GPU, shard or distribute | [Backends](../docs/gpu-and-backends.md), [decoder training](../examples/decoder_gpu/README.md), [DDP](../examples/ddp/README.md) and [Hybrid 25M](../examples/hybrid25/README.md) |
| Download or inspect weights, resolve model names | [Hub](../docs/model-hub.md) and [local models](../docs/getting-started.md#find-and-run-a-model) |
| Diagnose memory pressure, slow prefill, missing tool calls or truncated streams | [Generation and serving checks](../docs/agent-quickstart.md#generate-text-and-serve-chat-requests) |
| Chat, generate, constrain output, quantize, run hybrid GGUF, serve HTTP or connect MCP | [Inference and serving](recipes/inference-hybrid-and-serving.md) and [agent guide](../docs/agent-quickstart.md) |
| Import PyTorch or Keras, run ONNX or `.pt2`, generate Blood | [Migration](../docs/pytorch-migration.md), [Keras](../docs/keras.md) and [graph recipes](recipes/inference-hybrid-and-serving.md) |
| Export to browsers, C or Android | [WebGPU](../examples/webgpu/README.md) and [edge targets](../examples/edge/README.md) |
| Compare speed and verify precision | [Protocol](../docs/benchmark-methodology.md), [results](../docs/benchmarks.md) and [checks](../docs/verification.md) |
| Resolve compiler, CUDA or Metal problems | [Setup and Blood idioms](recipes/troubleshooting-and-blood-idioms.md) |

## Native command reference

Replace uppercase placeholders with local paths or values. Check exit status before parsing JSON. Preserve the original checkpoint until the resumed run passes inspection.

| Goal | Command |
| --- | --- |
| Discover weights and estimate memory | `marrow_run models --json`, then `marrow_run fit MODEL --view fit.html --json` |
| Generate or chat | `marrow_run generate MODEL --prompt "Hello" --max-tokens 32 --trace trace.json --view report.html --json` or `marrow_run chat MODEL` |
| Pack Qwen3.5 GGUF and inspect the result | `marrow_run pack MODEL.gguf -o model.marrow --json` then `marrow_run inspect model.marrow --json` |
| Run Qwen3.5 GGUF or .marrow on CUDA | `marrow_run hybrid MODEL --prompt "Hello" --trace trace.json --view report.html --bench --json` |
| Run Muse Glimmer 1.5 on Apple Silicon Metal | `marrow_run glimmer MODEL --prompt "Hello" --max-tokens 64 --json` (optional `--draft DFLASH.marrow`) |
| Train and export | `marrow_run train --data train.jsonl --steps 20 --trace trace.json --save-ckpt run --json`, then `marrow_run export run --out weights.safetensors --json` |
| Fine-tune | `marrow_run finetune HF_DIR --data sft.jsonl --out adapter --qlora --pack --bf16 --trace trace.json` |
| Evaluate, then merge | `marrow_run eval HF_DIR --data val.jsonl --adapter adapter --json`, then `marrow_run merge-lora HF_DIR --adapter adapter --out merged` |
| Score text | `marrow_run perplexity MODEL --file eval.txt --json` |
| Quantize weights | `marrow_run quantize MODEL --mode iq4_xs --out weights.gguf --json` (or `--mode i4`, `q4_0`, `q4_k`, `q8_0`) |
| Inspect or profile a graph | `marrow_run model.pt2 --inspect --view report.html` or `marrow_run model.onnx --trace trace.json --view report.html` |
| Read weight metadata | `marrow_hub inspect weights.safetensors` |
| Serve locally | `marrow_serve MODEL --host 127.0.0.1 --port 8080 --max-batch 1 --max-seq 2048 --kv-dtype fp16` (or `int8`, `q4_0`, `--lora name=dir`, GBNF `grammar`, native Qwen3.5 hybrid GGUF, `/metrics`) |
| Connect an MCP client | Launch `marrow_mcp` over stdio, initialize and call `tools/list` (7 tools) |
| Measure CPU operations | `marrow_bench timings.json --host-tag local` in a fresh directory |

## Editing the workspace

Keep the 8 highlighted pure core packages (`marrow_core`, `marrow_autograd`, `marrow_nn`, `marrow_optim`, `marrow_io`, `marrow_tokenizer`, `marrow_grammar`, `marrow_prof`) along with `marrow_distributions`, `marrow_test`, and `marrow_cblas` in `workspace.blood` at `caps: []` with zero unsafe code. Keep FFI in opt-in backend packages (`marrow_cblas_sys`, `marrow_cuda`, `marrow_metal`, `marrow_cuda_nn`, `marrow_metal_nn`). Use `marrow_hub` for downloads, `marrow_serve` for networking and `marrow_mcp` for local stdio. Check each package manifest before adding a capability.

```sh
blood check --frozen --all-errors
blood test --frozen
uv run --no-project python tests/regression_guard.py
uv run --no-project --with numpy python tests/test_benchmark_fairness.py
```
