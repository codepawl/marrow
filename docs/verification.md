# Verification checklist for v0.3.4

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

- [x] Windows ran 378 native tests with zero skipped, refused or failed. All nine checks in the regression guard passed. Update the count in the [quickstart](../README.md#quickstart) when adding tests.
- [x] A new project built and generated tokens. The standalone [Hybrid 25M example](../examples/hybrid25/README.md) passed its small CPU fixture on Windows and Linux. The fixture checks reload, invalid input, output preservation and unchanged sources.
- [x] [Distributed training](../examples/ddp/README.md) passed with two and three CPU processes on Windows and Linux. Include the root `workspace.blood` when packaging this test.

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

For the published build, match the tag to the merged commit and check [the Actions runs](https://github.com/codepawl/marrow/actions). Download [both executables](https://github.com/codepawl/marrow/releases/tag/v0.3.4) in an empty directory. Follow the [installation and checkpoint steps](getting-started.md#run-a-prebuilt-executable), then generate text from a compatible language model. Record the commit, run URLs, checksums, device and generated token IDs in the release notes.

## Open hardware checks

- [ ] Run the modified kernels on Apple hardware. Compare partial gather and scatter, repeated indices, invalid bounds and gradients against CPU. Check allocation counts after teardown. Affine scan currently has CPU and CUDA implementations.
- [ ] On physical Android and iOS devices, run the digit, residual and cancellation fixtures. Save logits, memory use, latency and device details. Keep object compilation and emulation results separate.
