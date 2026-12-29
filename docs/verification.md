# Verification checklist

Use this checklist for the source tree. A checked box records a run on the named target. It does not certify the published binaries or every model that uses the same file format. Reopen affected rows when a kernel, model, dependency or test input changes.

For each rerun, record the commit or source tree hash, toolchain, device, input revision, command, exit status and raw output. Keep failed attempts alongside the passing rerun. Link public results from the relevant row after removing local paths and credentials. Compare timings only under the [benchmark protocol](benchmark-methodology.md).

## Start with the CPU checks

Use Blood 0.0.25, a C toolchain and uv. Run these commands from the source root. Fetching dependencies needs network access on a fresh machine. The versions in the [original specifications](../specs/README.md) describe the initial implementation.

~~~sh
blood --version
blood pkg fetch
blood check --frozen
blood test --frozen
uv run --no-project python tests/regression_guard.py
uv run --no-project python tests/new_project.py
uv run --no-project python tests/hybrid25_consumer.py
uv run --no-project python tests/ddp_processes.py
~~~

- [x] Windows ran 391 native tests with zero skipped, refused or failed. All nine checks in the regression guard passed. Update the count in the [quickstart](../README.md#quickstart) when adding tests.
- [x] A new project built and generated tokens. The standalone [Hybrid 25M example](../examples/hybrid25/README.md) passed its small CPU fixture on Windows and Linux. The fixture checks reload, invalid input, output preservation and unchanged sources.
- [x] [Distributed training](../examples/ddp/README.md) passed with two and three CPU processes on Windows and Linux. Include the root `workspace.blood` when packaging this test.

## Project command and generation

Use the [current source installer](getting-started.md#build-from-source). The v0.3.5 downloads include `marrow_run` and `marrow_hub`. The project command and dashboard require the source tree. Use the executable names without the `.exe` suffix on Linux and macOS.

~~~sh
uv run --no-project python tests/ssd_route.py --runner build/marrow_run.exe
uv run --no-project python tests/train_cli_regression.py build/marrow_run.exe
uv run --no-project python tests/train_flow.py build/marrow_run.exe
uv run --no-project python tests/project_cli.py --runner build/marrow_run.exe --hub build/marrow_hub.exe
uv run --no-project python tests/dashboard_server.py --runner build/marrow_run.exe
uv run --no-project python tests/dashboard_tracking.py --runner build/marrow_run.exe
~~~

- [x] Windows ran the reference SSD recurrence, cached decoding, BOS handling and unsupported configuration checks. The small fixture runs without downloading weights.
- [x] Compare 48 greedy token IDs and decoded text for five prompts per model on Windows CPU. Both Hybrid 25M checkpoints matched with implicit and explicit BOS. Dense 25M matched with explicit BOS.
- [x] Create a [text project](project-cli.md), reproduce each sample sentence, resume with a custom data path, inspect two runs, compare aliases and export weights. Reject damaged checkpoints and input paths shared with quantization output.
- [x] Test the terminal at 48 columns with `NO_COLOR=1`, check light and dark colors, and pause, save, stop and resume a run. Check redirected JSON separately.
- [x] Train the full Hybrid 25M for one update and resume for one more on Windows CPU and RTX 3060. Check the exported weights and generate on CPU.
- [x] Watch [Hybrid 25M training](dashboard.md) in Chrome on Windows with an RTX 3060. Check 192 updates, resume to 288, compare runs, inspect a step, copy a command and verify both downloads byte for byte.
- [x] Read back all 288 steps from TensorBoard, offline W&B and MLflow SQLite against the project logs. The tracking test uses uv to load optional SDKs.
- [x] Verify CPU prefill with strided FP32 matrices, partial tiles and grouped quantization. Compare greedy IDs for Dense, both Hybrid 25M models, a small Qwen3 fixture and converted GGUF Q4_0 and Q8_0 files.
- [x] Verify SSD recurrence for prompts of 15, 16, 17, 31, 33 and 119 tokens. Include cached generation after the last partial panel.
- [x] Check CUDA prompt projections against NumPy FP64 on RTX 3060 with `uv run --no-project --with numpy python tests/cuda_prefill_tiles.py build/marrow_cuda_train_ops.cubin`. Check residual addition and guard rows for each shape. The FP16 kernel requires SM80 or newer.
- [x] [Compare resident generation](benchmark-methodology.md#9-autoregressive-prefill-and-decode) with eager PyTorch on RTX 3060 and Tesla T4. Check Dense 25M with FP32 and FP16 weights and KV. Verify the greedy IDs and ensure all layers stay on the GPU.
- [x] Run `uv run --no-project --with numpy python tests/cuda_kv_prefill.py build/marrow_cuda_train_ops.cubin` on RTX 3060 and Tesla T4. Check 171 cases per GPU covering attention, packed QKV, fused gate/up, RMSNorm conversion and single-token decode with split KV reads.
- [x] Run 252 FP16 kernel cases on Tesla T4, including 36 decode projection checks, gate/up against an FP32 reference and bitwise comparisons of packed and fused QKV. Run [graph replay](../tests/cuda_kv_replay.py) with the default head width and `--head-dim 128` using the current and previous CUDA modules. Check both sides of the RoPE table capacity limit.
- [x] On Tesla T4, compare FP32 results from the old and new CUDA modules bit for bit on 36 GEMV and 20 attention cases. Verify the greedy outputs on 52 additional prompts. The two load orders gave 161 decode wins across 192 pairs and a median throughput increase of 0.49% over the preceding development build. Two copies of the same release candidate differed by 0.11% across 96 pairs.
- [x] Match the previous build on 52 additional Qwen3 prompts up to 4096 tokens. Match both compiled PyTorch variants and the previous Marrow build on eight more 512-token prompts covering English, Vietnamese, code and structured output.
- [x] Compare resident FP16 Qwen3 0.6B on T4 with two torch.compile configurations, llama.cpp and vLLM. Verify the output IDs of 960 measured and 252 warm-up requests. Repeat the separate Marrow and PyTorch runs in reverse order.
- [x] Compare short prompts before and after fusing QKV and gate/up on T4. With the two load orders combined, 512-token prefill took 2.99% less time in 40 fixed-length pairs. Decode throughput fell 0.28%. The same binary in two sessions differed by 0.27% on decode.
- [ ] Close the 512-token prefill gap to torch.compile when lengths change. In the [v0.3.5 T4 comparison](../results/t4-035.json), Marrow won 20 of 20 fixed pairs per variant and 63 of 64 pairs on eight other prompts. When lengths rotated, it won 3 of 10 against GQA and 9 of 10 against expanded SDPA. GQA led both separate runs.
- [ ] Speed up uninterrupted 4096 to 512 transitions. When each engine served both requests back to back, Marrow lost all 24 prefill pairs per variant. Paired prefill latency rose 14.42% against GQA and 13.03% against expanded SDPA. Total time for 16 tokens fell 20.27% and 21.11% respectively. The GPU clock sampled before the short prompt was lower for Marrow. Keep this case separate from interleaved engines.
- [ ] Make 1024-token prefill consistently faster than torch.compile GQA. Marrow won 9 of 10 rotating pairs and 18 of 20 fixed pairs. Each engine led one of the two separate runs.
- [ ] Repeat the expanded suite, output checks and four-length comparison with torch.compile, llama.cpp and vLLM on an idle RTX 3060. Verify the fallback when the Turing kernels are absent.
- [x] Compare [resident FP16 engines](benchmark-methodology.md#comparing-resident-cuda-engines) on Dense 25M and Qwen3 0.6B using torch.compile, llama.cpp and vLLM. Check greedy tokens after changing the prompt and resetting the cache. Use a community vLLM build for native Windows.
- [x] Verify Qwen3 0.6B with 512, 1024, 2048 and 4096 input tokens, plus 16 generated tokens. Check all 20 additional prompts against the previous build on RTX 3060 and Tesla T4. Test the old cubin with the new Windows runner.
- [x] Test short CUDA prompts on Windows using the new executable with the previous cubin. Compare the output with the previous executable and the new cubin at 4, 17 and 96 tokens.
- [x] Compare CUDA partial offload on Dense 25M with FP32, FP16 and INT8 KV caches and on Qwen3 0.6B with 26 layers on the GPU. Check the sliding-window route with a Gemma 2 fixture.
- [ ] Verify these changes on hosted Linux, Windows and macOS CI, then repeat the download checks on the next tagged build.
- [ ] Implement and validate Hybrid 25M generation on CUDA in the general runner. Keep rejecting unsupported routes until they match the reference.

## Contracts to preserve

Keep the core, autograd, neural network, optimizer, I/O and tokenizer packages at `caps: []` with zero unsafe blocks. Keep host access and foreign calls in the opt-in packages. The [roadmap](../ROADMAP.md) tracks implementation milestones.

| Area | Required behavior | Regression entry points |
| --- | --- | --- |
| [Storage and dtype](../specs/01-core-memory-and-tensor.md) | Preserve integer IDs above 2²⁴. Clearing a gradient must leave other owners valid. | [Gradient lifetime](../pkg/marrow_core/grad_lifetime_tests.blood), [typed indices](../pkg/marrow_core/index_contract_tests.blood) |
| [Tensor operations](../specs/02-core-aten-197-op-matrix.md) | Use the index extent for partial gather and scatter. Reject out-of-range indices before writing. Check masks, padding, empty axes and backward shapes. | [GPU indexing](../tests/gpu_index_contracts.blood), [attention](../tests/gpu_sdpa.blood), [spatial operators](../tests/gpu_spatial.blood) |
| [Autograd and training](../specs/03-autograd-nn-optim-data.md) | Reject stale handles, preserve accumulated gradients and advance each optimizer clock only when its parameter updates. A failed forward releases temporaries and truncates its tape. BatchNorm statistics and random number state can still advance. | [Tape](../pkg/marrow_autograd/tape_tests.blood), [optimizer](../pkg/marrow_optim/step_contract_tests.blood), [graph](../pkg/marrow_nn/graph_contract_tests.blood), [debugging](debug-training.md) |
| [Paired media](paired-media.md) | Preserve PNG and PCM16 WAV pairing, label precision and row order. Release pinned buffers on a failed batch. | [Media](../pkg/marrow_data/media_contract_tests.blood), [datasets](../pkg/marrow_data/dataset_contract_tests.blood) |
| [Serialization and devices](../specs/04-serialization-pt2-interop-and-gpu.md) | Validate tensor headers and shard ownership. Reject unsupported operations in strict device mode. Treat a missing GPU module as a load failure. | [Safetensors](../pkg/marrow_io/safetensors_contract_tests.blood), [decoder](../pkg/marrow_nn/decoder_loader_tests.blood), [device checks](../tests/gpu_device_contracts.blood) |

## GPU training and evaluation

With nvcc and an NVIDIA driver, build for the installed device. The RTX 3060 run used `sm_86`. On macOS skip the CUDA build and run the general GPU test to select Metal. Use a disposable checkout for tests that write to `results/`.

~~~sh
uv run --no-project python tools/build_cuda_train.py --arch sm_86
uv run --no-project python tests/gpu_general_autograd_gate.py
~~~

- [x] RTX 3060 passed all 21 combinations of seven architectures and FP32, FP16 or BF16. Check the per-case results, strict placement and allocation counters in the [GPU test](../tests/gpu_general_autograd_gate.py).
- [x] The full [custom model](../examples/hybrid25/app/model.blood) alternates four attention blocks and four gated recurrent blocks. Each update covers 74 tensors and 25,174,528 parameters. Use little-endian uint16 IDs below 8,192. For batch 1 and sequence length 128, 256 updates require at least 32,769 IDs.
- [x] On the same 8,192 held-out TinyStories targets, cross-entropy fell from 8.305085 after four updates to 4.853247 after 256. Two CPU builds produced identical weights after four updates. The largest CPU to CUDA absolute difference was 0.000102. These observations apply to that input stream and seed.
- [x] A Windows RTX 3060 and a Linux T4 matched a full-batch CPU reference within 0.000001 over eight SGD and eight sharded AdamW steps. A test relay transferred files between hosts. This checks correctness on a small network. It gives no estimate of scaling or NCCL throughput.

To resume training, use [the Hybrid checkpoint workflow](../examples/hybrid25/README.md#continue-training). A `.mckpt` file includes the AdamW moments, global and per-parameter steps, constant learning rate, schedule position, Philox state and token cursor. The example checks the batch shape, token count and stream checksum. `--weights` still starts a fresh optimizer at the beginning of the stream.

Use the same tokenizer and recurrent layout for scoring. Compare different tokenizers on the same UTF-8 bytes. Divide the total negative log likelihood in nats by the byte count and ln(2).

## Import, serving and deployment

Create `build/` first. These commands use Unix executable names. On Windows add `.exe` to both output names and their arguments. The Hub online test fetches pinned public files. Omit `--online` for local fixtures.

~~~sh
blood build marrow_run.main --release --frozen -o build/marrow_run
blood build marrow_hub_bin.main --release --frozen -o build/marrow_hub
uv run --no-project python tests/train_cli_regression.py build/marrow_run
uv run --no-project python tests/hub_cli.py --hub build/marrow_hub --online
uv run --no-project --with numpy --with onnx python tests/onnx_axis_gate.py --runner build/marrow_run
uv run --no-project --with keras --with jax --with scipy --with h5py --with onnx --with numpy python tests/keras_import_gate.py --runner build/marrow_run
~~~

- [x] [Hub](model-hub.md) pinned downloads and offline reload passed. Single-file and two-shard Llama checkpoints generated the same seven token IDs. CLI training, queued chat, streaming stop conditions and MCP error handling passed.
- [x] ONNX passed 27 output comparisons and 16 rejection cases. The [Keras importer](keras.md) matched 20 CPU outputs within 0.00000024 and rejected seven invalid or unsupported models.
- [x] [C and JNI](../examples/edge/README.md) ran on the host. Android ARM64 and Cortex-M4F ran in emulation. iOS ARM64 compiled to an object file.
- [x] [WebGPU](../examples/webgpu/README.md) in Chrome matched CPU predictions for 357 of 357 digits. Of those, 341 matched the labels. Also check seven residual inputs and the bias cancellation case. Export shader, manifest and weights together.

To repeat the browser comparison, use a fresh output directory and open the local address printed by the second command in a WebGPU browser. Record the adapter, errors, class agreement and label accuracy separately.

~~~sh
uv run --no-project python tests/edge_deploy.py --webgpu-dir build/browser-check
uv run --no-project python tests/webgpu_parity.py build/browser-check --extra
~~~

## Release checks

- [x] Compare continuous and resumed [Hybrid training](../tests/hybrid25_consumer.py). A full-size CPU run reproduced every byte after one update, save, reload and one more update. The test suite also checks split training, incompatible inputs and damaged state on a smaller model.
- [x] Validate both members of a training checkpoint before allocating weights. The [ZIP tests](../pkg/marrow_io/mckpt_regression_tests.blood) cover invalid optimizer data with pinned and unpinned memory. Directory metadata uses a separate format.
- [x] Exercise the [fixed-batch measurement](../tests/ddp_scaling.py) against an independent double-precision reference. The [distributed example](../examples/ddp/README.md) describes the model, clock boundaries and device setup.
- [x] Add runner and Hub checks to [CI](../.github/workflows/ci.yml) and the [release workflow](../.github/workflows/release.yml). Both jobs check the reported versions, train, inspect a checkpoint and exercise standalone projects. The release job verifies six executables and their checksums before publishing.

### Measured training checks

The [training results](../results/training-continuity-v034.json) include raw times, sampled device memory and numerical errors. Hybrid 25M ran four updates on an RTX 3060 using 128 tokens per update. Saving and reloading halfway changed individual weights by at most 0.000000373 compared with continuous training. Two independent continuous runs differed by up to 0.000000393. The optimizer counters, random state and stream position matched.

The distributed test used a small linear model, 256 examples per batch and 64 validation examples. Each process warmed up for three steps and timed twelve more. A test relay copied gradient files over SSH between Windows and Linux. The table reports medians over three trials.

| Configuration | Examples per second | Peak device usage, MiB |
| --- | ---: | ---: |
| RTX 3060 | 2,849,986 | 9647 |
| T4 | 3,307,764 | 588 |
| RTX 3060 and T4 | 506 | 9660 and 588 |

Memory samples include other applications. The RTX 3060 was shared. Validation mean squared error fell from 0.718548 to 0.012866. Differences between one and two GPUs stayed below 0.000001 for gradients, weights and loss. Synchronization took over 97% of each worker's timed interval. For this workload a single GPU was faster. These numbers cannot predict the speed of training a large model with a local GPU interconnect.

### Verify a published build

For the published build, match the tag to the merged commit and check [the Actions runs](https://github.com/codepawl/marrow/actions). Download [both executables](https://github.com/codepawl/marrow/releases/tag/v0.3.5) in an empty directory. Follow the [installation and checkpoint steps](getting-started.md#run-a-prebuilt-executable), then generate text from a compatible language model. Record the commit, run URLs, checksums, device and generated token IDs in the release notes.

## Hybrid 25M synchronization

- [x] Compare legacy and bucketed updates on two real CUDA workers. The [benchmark guide](../examples/ddp/README.md#measure-hybrid-25m-across-two-hosts) covers model initialization, data, timing and validation.
- [x] Check identical distributed weights on a tiny CPU fixture. CI and release jobs run this check on Windows and Linux.
- [x] Verify strided views, offsets, unused parameters, mixed dtypes and ranks that disagree about the reduction mode.
- [x] Check CPU softmax and log-softmax against a 32,000-class distribution with a long tail.
- [ ] Repeat on an idle pair of GPUs with a local interconnect and compare different bucket sizes. The numbers below include an internet link.

Each update used four sequences of 128 targets. Each GPU trained alone on the whole batch.
Together they split the same batch equally and exchanged all 25,174,528 FP32 gradients over SSH.
Both distributed runs used the updated Files backend and the same binary relay.

| Configuration | Collectives per update | Global tokens/s | Rank synchronization time, % |
| --- | ---: | ---: | ---: |
| RTX 3060 | 0 | 6,854 | 0 |
| T4 | 0 | 5,635 | 0 |
| RTX 3060 and T4, per tensor | 75 | 12.56 | 99.73 / 99.80 |
| RTX 3060 and T4, bucketed | 2 | 19.04 | 99.05 / 99.69 |

The [raw results](../results/hybrid-sync.json) include per-step clocks, input and weight hashes, and validation losses.
Each single-GPU rate is the median of three trials. Each distributed mode ran once, bucketed first, with one warmup and three measured updates.
The RTX 3060 was shared. Timing includes device synchronization and optimizer work.
The slowest worker averaged 40.76 seconds per update without grouping and 26.89 seconds with grouping.
Each worker still sent 100,698,112 gradient bytes per update.

Within each distributed run the ranks saved byte-identical weights. Between the two modes the largest absolute weight difference was 0.000000138.
Across all runs the validation loss range was below 0.0000024. These short runs measure step time and numerical agreement.
Use a trained checkpoint to measure language quality.

The 32-weight regression control isolated the change in relay behavior.
With the same worker binaries, simultaneous binary exchange increased median throughput from 536 to 1,041 examples per second over three trials per relay.
The largest error relative to the double-precision reference was below 0.000000052.

## Open hardware checks

- [ ] Run the modified kernels on Apple hardware. Compare partial gather and scatter, repeated indices, invalid bounds and gradients against CPU. Check allocation counts after teardown. Affine scan currently has CPU and CUDA implementations.
- [ ] On physical Android and iOS devices, run the digit, residual and cancellation fixtures. Save logits, memory use, latency and device details. Keep object compilation and emulation results separate.
