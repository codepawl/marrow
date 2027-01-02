# Fair cross-framework benchmarks

`tools/bench_competitors.py` measures warm inference, training and cold process launches in separate tracks.
Use `tools/compare_benchmarks.py` to compare each eligible marrow row with its fastest measured peer on the same accelerator.
The comparison includes eager and compiled implementations. Read each row's execution tier before drawing a conclusion about a framework.

For a balanced run, the command validates launch orders and recomputes medians from the primary timings. It reports wins, ties and losses against the fastest measured peer on that accelerator. Previous binaries and hybrid CoreML runs stay in the detailed tables. They do not enter this ranking. A noisy process in either selected runner flags the pair. A missing process, inconsistent sampling, failed validation or an unbalanced schedule stops the comparison.

```sh
uv run --no-project python tools/compare_benchmarks.py results/metal4-final-training-macos.json results/cuda-prefill-pc.json results/cuda-strided-f32-pc.json
```

Protocol 2 adds output magnitude checks, loss trajectories, optimizer step counts and per-row sample counts.
Earlier receipts lack some of this evidence. The comparison tool lists exclusions on standard error.

## 1. Frozen models, weights and inputs

`tools/export_competitor_models.py` exports the model formats, input and reference output from one PyTorch instance per model.
`tests/phase10_gpu_train_gate.py` writes the shared training parameters, inputs and targets.

### Inference (`build/competitor_models/`)

| Model | Params | Input | Output | Weights source |
| --- | ---: | --- | --- | --- |
| `bge_small_en_v1_5` | `33,212,160` | `int64` `[1, 128]` | `float32` `[1, 384]` (L2-norm CLS) | Real HF `BAAI/bge-small-en-v1.5` |
| `llama_85m_prefill` | `124,668,672` | `int64` `[1, 128]` | `float32` `[1, 128, 32000]` | Seeded synthetic (`seed=2026`, untied head) |
| `resnet18_224` | `11,689,512` | `float32` `[1, 3, 224, 224]` | `float32` `[1, 1000]` | Seeded synthetic (`seed=2026`) |

### Training (`build/phase10_gate/`)

| Model | Shape | Weights source |
| --- | --- | --- |
| `llama_4l` | `4` layers, `B=4`, `S=64`, `D=256`, `H=4`, `KV=2`, `HD=64`, `FFN=688`, `vocab=1024` | Seeded `.bin` tensors (`seed=7`) |
| `MiniResNet` | `B=16`, `C_in=3`, `C_hid=32`, `32x32`, `10` classes | Seeded `.bin` tensors (`seed=9`) |

## 2. Accuracy checks

Inference uses a PyTorch F32 reference with TF32 disabled.
Outputs must match the reference shape and contain finite values.
The native warm graph returns a flat vector, so the runner checks its length and restores the reference dimensions.
A cosine check alone accepts logits scaled by a positive constant.
The second check divides the L2 norm of the difference by the reference L2 norm.

| Inference mode | Minimum cosine | Maximum relative L2 |
| --- | ---: | ---: |
| F32 | 0.9999 | 0.02 |
| TF32 or FP16 | 0.999 | 0.05 |

Training compares each model against PyTorch F32 on the same device using the identical saved batch throughout.
Define `scale = max(1, abs(reference_loss0))`.
The initial absolute loss difference must stay within `1e-4` for F32 or `0.001 * scale` for reduced precision.
Every measured pre-update loss must stay within `0.01 * scale` of its reference at the same step.
The fixed denominator avoids division by a nearly zero loss after convergence.

A missing reference, nonfinite observation, missing sample or skipped update invalidates the comparison.
These are short trajectory checks. They provide no evidence about final model quality on unseen data.

## 3. What the timers include

Compare `host_med_ms` across frameworks. Each sample includes host dispatch and waits for device completion.
Warm GPU inference starts with resident inputs. It leaves outputs on the device until verification.
ONNX Runtime CoreML uses host arrays and permits multiple compute units, so the report keeps it separate.
Training includes scalar loss retrieval after each optimizer step.

Device timings are diagnostics where available. CUDA uses events.
The Metal backend can span multiple command buffers. The cross-framework runner omits device time for marrow on Metal because the backend can return elapsed step time.
The comparison tool never ranks rows by device timing.

## 4. Execution tiers and providers

The runner records eager dispatch, compiled execution, static graphs or native binaries in `tier`.
It excludes failed static graph capture from graph comparisons.
For ONNX Runtime, the runner verifies that the requested execution provider is active.
It profiles a separate CoreML session after timing and records node counts by provider.
An all-CPU fallback fails the CoreML check.

## 5. Precision

F32 disables TF32 in PyTorch and ONNX Runtime CUDA. The runner sets `MLX_ENABLE_TF32=0` before importing MLX.
[Reduced precision on M5](https://github.com/ml-explore/mlx/issues/3860) can otherwise change the result even with F32 inputs.

The CUDA TF32 row enables reduced precision on the same F32 model.
The runner checks both graph capture settings and [ONNX Runtime CUDA TF32 options](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#use_tf32).
These options allow specific math modes. They do not establish the precision of every operation.

FP16 training uses F32 master parameters and optimizer state.
Operator precision and layouts can differ by backend.
The native runner records `f16_hits`, `f32_hits` and `effective_precision`.

Each compiled Metal training step counts once in the selected precision. Independent kernels record their own hits.
The compiled MiniResNet path casts filters and activations for convolution and uses F32 for BatchNorm and residuals.
A request with no FP16 hits produces `f32_routed` and cannot compete as FP16.

## 6. Training step

All implementations compute mean cross-entropy, backpropagate and apply bias-corrected AdamW.
The learning rate is `0.001`, betas are `(0.9, 0.999)`, epsilon is `1e-8` and weight decay is `0.01`.
The runner explicitly enables bias correction in [MLX AdamW](https://ml-explore.github.io/mlx/build/html/python/optimizers/_autosummary/mlx.optimizers.AdamW.html).
MLX compiles the training step and evaluates parameter, optimizer and BatchNorm state each iteration.
PyTorch and MLX use native scaled dot product attention and prepare rotary tables before timing.

Plain FP16 runs without scaling.
AMP FP16 starts with loss scale 128 and checks for overflow.
The runner disables scaler growth for the measured run and rejects skipped updates.
Only Llama has a matched native AMP row.

### Timing variation

Run `bench_cuda_transformers.py` or `bench_metal_order.py` with `--steady` for 240 warmups followed by 360 synchronized measurements per process. This preset keeps the same request boundaries as the short run. It saves the individual host times for runners that expose them. The older executable and Candle expose only aggregate timings. The Metal clock uses monotonic uptime. A Metal graph can span several command buffers, so the trace omits device time on Metal.

Use `tools/analyze_timing_noise.py` with one or more steady JSON files and `--out build/noise.json`. Read the three kinds of variation separately.

* Request CV measures jitter within one process. The comparison keeps its original warning when any process exceeds 10%.
* Window CV measures how much mean latency changes across twelve consecutive windows of thirty requests each. Every request counts, including stalls.
* Launch CV measures how much the median changes between fresh processes and different positions in the launch order.

For CUDA event pairs the report includes the host and device correlation. It also scans 20 to 300 Hz for periodic slowdowns. Each sample contributes the positive part of device time above the median, weighted by the phase of its approximate finish time. A peak near the desktop refresh rate suggests periodic contention. It cannot identify the responsible process. Cumulative host time omits bookkeeping between replays.

### Balanced Transformer inference

Pass `--long` to `bench_cuda_transformers.py` or `bench_metal_order.py` for 40 warmups and 180 timed iterations per process. The default is 10 and 30. Aggregate the host median from each fresh process with equal weight. Count paired wins within launch orders.

The 10% coefficient of variation flag still applies to individual processes. Longer sampling can expose more stalls. Keep every valid run, including noisy ones.

`bench_metal_order.py` compares marrow, PyTorch MPS and both MLX execution modes in four orders. Use `--extended` to include Candle Metal and ONNX Runtime CoreML in six orders. Use `--prefill-pair` to isolate Llama F32 against PyTorch MPS, with each runner first three times.

Use `--encoder-baseline PATH` to compare FP16 BGE with a previous marrow binary, PyTorch MPS and ORT CoreML. Use `--encoder-six` for the same input across all six current implementations. Use `--prefill-baseline PATH` to test both prefill precisions against PyTorch MPS, both MLX modes, Candle and an earlier marrow build.

CoreML node counts reflect execution providers. They cannot identify the compute unit inside CoreML.

`bench_cuda_transformers.py` compares current and previous marrow binaries with PyTorch and ONNX Runtime in four orders. All four use CUDA Graph replay. Choose `--precision f32`, `--precision tf32` or `--precision fp16`. F32 and TF32 use the same saved model and input arrays. The current runner fingerprints the exported graph, state dictionary, reference output and ONNX model alongside the input.

The `--resnet` and `--prefill` options add eager and compiled PyTorch to that comparison for a single model. Six orders put each runner in every position once and each ordered pair of runners next to each other once. Each process records 10 warmups and 30 timed iterations. The table reports the median of the six process medians.

A single process above 10% host CV flags that runner as noisy. Compilation and capture finish before the timed iterations. Eager and compiled results have separate columns from explicit CUDA Graph replay.

The CUDA compiler sweep runs three precisions in fixed order. It is a diagnostic for choosing what to investigate. Use the counterbalanced runs to compare warm timings.

Add `--startup` to measure process lifetime for both marrow binaries in a separate alternating test. This includes graph capture, a single replay and file output. The JSON records executable, cubin and input hashes. Each framework runs in a fresh process. This also isolates the different CUDA major versions used by PyTorch and ONNX Runtime on the test PC.

Both scripts report the median of the per-process medians. They keep every process and flag any implementation with a process above 10% CV. A change of rank between sessions matters even when the variation within a process is low.

### Balanced training repeats on Metal

`bench_metal_training.py` starts a separate process for each framework in each position. It tries all six orders with three frameworks. A previous marrow executable adds a fourth runner. Four balanced orders then place each implementation in every position once and follow each predecessor once.

Use `--amp-only` for six paired processes per implementation with three starts in each position. The Llama trainer scales the loss by 128, unscales gradients and checks for overflow. The harness requires all 40 optimizer updates. It excludes MLX from this test because the measured MLX path has no matched overflow handling.

The runner fingerprints the saved inputs and parameters before and after the experiment. The configuration file changes with the requested precision and is excluded. A separate PyTorch F32 process supplies the reference trajectory. The runner rejects a mismatched precision, a missed optimizer update or an invalid loss trajectory. All timed processes contribute to the reported median. A process with more than 10% CV flags the corresponding result as noisy.

The Metal decoder reports `mpp_hits` for completed forward and backward encodings. The count includes the initial loss and gradient check, warmups and measured updates. The [numerical test](../tests/metal_decoder_parity.py) runs both the Metal 4 and MPSGraph implementations against the same PyTorch F32 initialization. It checks relative L2 errors for each tensor and for the full set. It also checks each loss separately.

The timed workload keeps the batch resident, includes the synchronized scalar loss and excludes model setup and weight downloads. The comparison measures the low-level runtime. The convenience trainer checks gradients for overflow even when loss scaling is off.

## 7. Cold start and footprint

Each launch starts a fresh process, loads weights, performs one evaluation and writes the full output to disk.
The parent verifies each output after timing. The default is five launches per model and runtime.
The runner rotates the launch order and leaves the OS file cache intact.
The Candle binary also reads the reference file and computes cosine inside its process. This adds work to its cold time.

The report includes per-launch times and peak resident memory in MiB.
On Windows this is the peak working set.
Disk footprint measures the named executable or installed package directory in MiB.
It excludes shared dependencies outside that path. The values do not represent complete deployment sizes.

## 8. Sampling and reporting

Warm runs default to 10 warmups and 30 timed samples for every implementation.
All rows report the median, nearest-rank p95 and sample coefficient of variation (CV). Most include the minimum.
When host CV exceeds 10%, the runner waits three seconds and tries once more.
The first observation remains primary. The JSON keeps the diagnostic retry, including any error.

The report pairs rows with equal sample counts, warmups, precision and accelerator.
It labels a comparison noisy if either primary CV exceeds 10%, even when a retry is faster or steadier.
It reports equal medians as ties. It flags rows as `close` when the gap divided by the faster median falls within the larger CV.

These labels describe variation within one run. Statistical significance requires repeated, independent trials.
For partial runs, use a fresh `--out` path or append a track with matching environment and sampling metadata.

## 9. Autoregressive prefill and decode

Use `tools/bench_prefill.py` to compare two local marrow builds with Hugging Face Transformers on eager PyTorch using SDPA. This is a separate batch-one generation test. It does not rank compiled runtimes.
Keep each executable beside its own CUDA kernels. Use a local checkpoint that both engines support and a JSON array of single-line raw prompts. Include any BOS token explicitly. Choose prompts that fit the context and generate the requested number of tokens before EOS.

```sh
uv run --no-project --with torch --with transformers python tools/bench_prefill.py \
  --baseline previous/marrow_run --runner build/marrow_run \
  --model models/dense --prompts prompts.json --device cpu --threads 3 \
  --context 128 --tokens 48 --rounds 3 --passes 2 --output cpu.json
```

For CUDA, use a CUDA-enabled PyTorch build and set `--device cuda --dtype f16` or `--device cuda --dtype f32`. The runner checks model placement, records weight and KV cache sizes and rejects partial offload. FP16 selects half weights and KV storage. marrow retains FP32 normalization and accumulation where needed.

Each round rotates the process order. Each process loads the model once, runs every prompt three times to warm up and then repeats the prompt set for the requested passes. marrow resets the chat cache between prompts. PyTorch starts each prompt with an empty cache. Resident builds must report the number of processed and reused tokens. Missing evidence, prefix reuse or differences in prompt length, input token digest or greedy output IDs fail the comparison. Inspect the saved samples for variance and check that every engine completed all rounds.

* `first_ms` measures the first prompt in a process after loading. It includes lazy initialization.
* `prefill_ms` measures the model step through the first greedy token. It excludes tokenization and model loading.
* `decode_tok_s` counts only subsequent tokens. `generation_ms` adds their compute time to prefill per sample. Both engines omit text rendering. CUDA timings wait for results on the host.
* `--native-only` compares the marrow builds alone. Add `--single` for a fresh `generate` process per prompt, including a separate `wall_ms` for startup through exit. Every prompt starts a new process. This mode has no resident warmup. Use even round counts for two builds.

### Comparing resident CUDA engines

For a batch of one, match the checkpoint, raw input IDs, context limit, KV precision and number of greedy tokens. Verify the weights and KV cache are on the GPU. Disable prefix caching and compare every output ID. Run prompts of equal length with different content to check for accidental reuse. Record first use separately. marrow can capture up to eight CUDA graphs in a resident session with an empty FP16 KV cache at the start of each request. Replay uses the current input tokens. The first occurrence of a length runs without capture.

When using separate engine harnesses, report the timing boundary for each engine. A compiled PyTorch loop can preallocate inputs and replay CUDA graphs. A vLLM engine step includes scheduling. For llama.cpp, verify complete layer offload, including the embedding table, and inspect the model and KV buffer locations. Use server timings without HTTP latency, check the prompt count and count only the tokens after the first for decode. Report results by prompt length. A single stream does not measure concurrent serving capacity.

#### Paired Qwen3 prefill

Run both peers on one otherwise idle GPU. Use a release build of `marrow_run` and its matching cubin from the checked out commit. Use the files from [Qwen3-0.6B revision c1899de](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca). The examples assume CUDA PyTorch, safetensors and tokenizers 0.22.2. The compiled peers require TorchInductor and CUDA Graph support. Each invocation needs a fresh output path.

```sh
uv run --no-project --with torch --with safetensors --with tokenizers==0.22.2 python tests/cuda_qwen_precision.py
for peer in gqa sdpa
do
  uv run --no-project --with torch --with safetensors --with tokenizers==0.22.2 python tools/bench_cuda_prefill.py \
    --runner build/marrow_run --cubin build/marrow_cuda_train_ops.cubin \
    --model models/Qwen3-0.6B --peer "$peer" --passes 24 --seed 38179 \
    --out "results/prefill-$peer.json"
done
uv run --no-project --with tokenizers==0.22.2 python tools/check_cuda_prefill.py \
  --model models/Qwen3-0.6B --gqa results/prefill-gqa.json --sdpa results/prefill-sdpa.json
```

Both compiled peers use `emulate_precision_casts=True` for every shape. This preserves FP16 rounding between RMS normalization and scaling when Inductor fuses operations. The CUDA test uses exact sums of squares to isolate rounding at both normalization widths. The option can change kernel fusion and latency. Report default Inductor timings separately.

Both runtimes tie identical output and embedding weights, leaving 596,049,920 parameters. They use FP16 projections and a 471,597,056-byte FP16 KV cache. Torch stores all weights in FP16 (1,192,099,840 bytes). Marrow keeps 65,536 normalization scales in FP32 (1,192,230,912 bytes total). These sizes exclude temporary buffers and runtime overhead.

The two peers use the same compiled FP16 decoder. GQA requests grouped attention from PyTorch. SDPA explicitly repeats the key and value heads for prefill. The backend may choose different kernels on different GPUs. Both peers copy host input IDs to the GPU inside the timer and return the first greedy ID to the host. The CLI reports its model step in milliseconds rounded to two decimals. The Torch timer includes CUDA Graph replay and the first host read. Model load, tokenization, compilation and IPC sit outside both timers. Use the wall times only to audit the model timings. The two paths have different host overheads.

Each process runs 13 prompts with a one-token output budget. These include 127, 511, 512 and 513 tokens, paired near-duplicates, multilingual text, code, JSON and longer inputs up to 4096. A second batch repeats the four sequence prompts with 16 output tokens to check the first-token result under decode load. Only prefill is scored in either batch. The full output must agree. The CLI processes each prompt from position zero after a reset. Torch overwrites all live KV positions and masks future slots during decode. Neither engine has to clear the entire allocation before each request.

Strict mode stops on any output mismatch. For diagnosis, add `--by-case` to both measurements and the checker. The same prompts run in the same order. A challenge prompt with different but internally repeatable outputs is listed in `failed_cases` with both ID sequences and no speed comparison. The report carries `parity_pass: false` and cannot support a suite ranking. A wrong reference sequence, an unstable output within an engine or an invalid sample still stops the run.

When repeating a session, pass `--prior previous-gqa.json previous-sdpa.json` to the checker. It checks the earlier one-token batch, including a complete warmup rejected before timing. A different greedy ID across sessions disqualifies that prompt even if both engines now agree. Reuse the same binaries, Torch implementation, workloads and seed.

The first four rounds check warmup parity and prime the seven input lengths. Each subsequent pair of rounds contains both orders for every prompt, with the starting order and case order chosen from the recorded seed. No clock settings or sample filters are applied. Check both the raw pairs and the SM clock readings before interpreting small differences. A missing row, token mismatch, partial prefill, nonfinite time or unequal configuration prevents joint scoring.

`median_delta_ms` is the median of paired marrow minus Torch times. A negative value favors marrow. The reported sign interval uses the two-sided binomial order statistics for a nominal 95% interval on this median. `stable_win` requires a negative upper endpoint and a negative median in both orders. This flag describes a single prompt in one session. Repeated GPU samples can be correlated, and the interval has no correction for multiple comparisons. Report every case, including losses and inconclusive pairs.

#### Long prompts

For Qwen3 0.6B, set the context to at least 4112 and feed exactly 512, 1024, 2048 and 4096 tokens. Generate 16 tokens each time. Reserve room for the output even in the longest case. Count 15 steps for decode. Compute total latency on each request before aggregating the samples. Use a representative mix of prompt lengths and report how often the process restarts.

When comparing two builds, keep both runners resident if memory permits. Send one request at a time, alternate which build goes first at each length and report the median change across pairs. Keep the single-runner results separate. Compare close results again with interleaved requests to check for changes in GPU speed.

For a repeatable short-prompt comparison, test 512 and 1024 separately as well. Warm up each length with three pairs, then measure 20 pairs with each runner going first ten times. Report the median of the per-pair changes and how often each runner wins. A change in the ranking across runs is a reason to report both results.

Packed FP16 prefill with 64 or 128 values per head can store queries in FP16 after normalization and RoPE. The attention kernel already rounds its inputs to this precision. Check both FP16 and FP32 attention outputs against the previous query loader. From 128 tokens, the runner can reuse the unused rows of the normalization buffer for a table of sines and cosines. Test both sides of the space limit and repeat with the previous CUDA module. The table is rebuilt for each prompt, including its position offset.

The Turing FP16 path processes aligned tiles of 128 rows at a time. At 256, 384 and 512 rows, one kernel computes gate/up and SwiGLU before writing the FP16 input of the down projection. The input width must be divisible by 32 and the hidden width by 64. For packed 128-wide heads, the QKV projection can also apply Q/K normalization and RoPE and update the KV cache. This requires a rotation table and two to eight full tiles. Other shapes and older CUDA modules use the previous path.

Run [the prefill tests](../tests/cuda_kv_prefill.py) on a T4. Compare gate/up with an FP32 reference. Use exactly representable products and sums to compare rotated Q, K and cached V bit for bit with the packed kernel. Check the prefix and unused cache slots too. Run the replay test with its default settings and with `--head-dim 128`. The second run exercises both projections at 512 tokens and falls back when there is too little space for the angle table at 1024. Repeat with the previous CUDA module.

For the four-length comparison, rotate the order of lengths on each pass. Warm up each engine for three passes, then measure eight. Repeat marrow and both compiled PyTorch variants in reverse order. In a separate run, interleave ten pairs per length and alternate the first engine. For the fixed-length comparison of two marrow versions, swap the binary load order and repeat the 20 pairs. Run two copies of the same binary to measure variation. Compare fresh 512-token prompts separately so the repeated prompt cannot determine the result by itself.

To isolate a switch from 4096 to 512 tokens, keep both runners resident and serve one request at a time. Include all four lengths once per pass and put 512 immediately after 4096. After three warm-up passes, run 24 more. For each length in the transition, independently choose which engine goes first. Use each of the four order combinations six times. Record the GPU clock before each request and compare paired prefill times, decode rates and winning counts. Keep these results separate from the rotating and fixed-length runs.

The GPU clock can differ depending on which runner finished the long prompt. Group the measurements by the last engine to run 4096 and the first engine to run 512. Also run 4096 and 512 back to back on the same engine before switching engines. Alternate the engine order across passes. In compiled PyTorch, time cache clearing separately from the graph replay and repeat with the live prefix overwritten and future positions masked. Report both runs.

For packed FP16 prompts of 256 tokens or more, next-token generation can limit the last layer's output projection and feed-forward work to the last 64 to 127 rows. It still writes every key and value. Calls that return all hidden states or verify multiple tokens use a separate graph at the same length. Alternate both modes in one session with [the replay test](../tests/cuda_kv_replay.py) to check that they stay independent.

Read `weight_bytes` as the logical size of the weights. A projection group that mixes FP16 and quantized matrices can leave unused slots in a shared allocation. Measure peak device memory separately when comparing such models.

Inspect the attention implementation behind each compiled graph. When native grouped-query attention materializes a full score matrix, compare it with SDPA using explicit KV head expansion for prefill. During single-token decode, group queries by KV head and restrict attention to each case's input plus output budget. Report both configurations. Avoid sizing the decode work for every prompt to the longest context.

Compare against a prior build on extra prompts with different content at the same length and on either side of a tile boundary. Include short inputs with the long cache capacity. Some splits can contain no live rows, so the merge must give those splits zero weight.

#### Measure the GPU clock between requests

Put two single-line strings in a JSON array, long prompt first. Use the same prompts for both builds. On a machine with one NVIDIA GPU, put `marrow_cuda_train_ops.cubin` beside the runner and run the [transition benchmark](../tools/bench_cuda_transition.py).

```sh
uv run --no-project python tools/bench_cuda_transition.py \
  --runner build/marrow_run --model path/to/model \
  --prompts prompts.json --output transition.json \
  --context 4112 --tokens 16 --warmups 3 --passes 24
```

Check the reported prompt lengths. For the T4 comparison they must be 4096 and 512. The tool resets the conversation between prompts and keeps the weights and KV allocation on the GPU. It checks that each prompt reproduces its output token hash on every pass. Compare hashes across builds as well. A result file contains the raw requests, including warm-ups, and medians for measured passes only.

`sm_mhz` samples the SM clock just before sending a request. `probe_ms` measures the time spent reading NVML. `gap_ms` covers the interval from receiving the previous response to sending the next prompt, including the probe. A snapshot cannot describe the entire prefill. Use `--reasons` in a separate run to record the [NVML clock event flags](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlClocksEventReasons.html). Reading power can let the clock recover between requests, so the tool reads power and temperature only before and after the loop. Include any intentional delay in the cost of the transition.

#### Measure decode energy on T4

Measure energy in a separate process so that sampling cannot change the gap between prompts in the latency benchmark. Use the same weights, KV capacity, prompt and CUDA module. Check the generated token IDs and launch counts before comparing energy.

For the [4K decode measurements](../results/t4-energy.json), the diagnostic runner captured the GPU work at position 4103 and repeated it without advancing the position. The complete graph includes argmax and excludes host token staging. The GEMV graph replays 28 sets of QKV, gate/up, output and down projections plus the vocabulary projection. The attention graph replays 28 attention calls and their merges. Each graph runs independently. Its cache behavior and clock can differ from those of the complete step, so the group measurements do not add up to the full measurement.

Read the [NVML total energy counter](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlDeviceQueries.html) in a separate thread. For each counter change, use CUDA events to count finished replays. Discard the first 130 ms and the last 25 ms, then divide the difference between the first and last remaining readings in millijoules by the number of completed replays between them. This measures board energy per replay. A single decode step can be shorter than the interval between updates.

Run both builds in both orders with four repeats per build per order. Report median changes for each order as well as the eight pairs together. Check the result against uninterrupted requests. A reduction in watts can coincide with a longer step and more energy per token.

#### Locked-clock T4 prefill profiling

When comparing two engines under a tight board power limit such as the 70 W Tesla T4, uninterrupted default-clock transitions reflect both kernel efficiency and power-cap recovery during the preceding decode phase. Run a companion locked-clock suite (`nvidia-smi -lgc 900,900`, restored with `nvidia-smi -rgc`) alongside the default-clock run so kernel improvements remain visible without clock asymmetry. Capture per-kernel timings inside CUDA Graph replay with CUPTI in a separate diagnostic pass from the latency comparison. Always report both default-clock uninterrupted numbers and locked-clock numbers together.
