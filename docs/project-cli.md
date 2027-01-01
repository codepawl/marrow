# Train and compare local models

Install the [full bundle](getting-started.md#run-a-prebuilt-executable) and keep its `build` directory first on PATH. Check `marrow --version` and `marrow --help` before starting. The launcher uses Python 3.10+ and can also use uv on Windows. The native `marrow_run` binary works without Python.

The standalone `marrow_run` v0.3.5 and later support Hybrid 25M inference on CPU. Upgrade older runners before using Hybrid weights. Version 0.3.4 can silently treat SSD layers as attention.

The [portable launcher](getting-started.md#upgrade-an-existing-installation) checks for new releases in the background during interactive use. Run `marrow update` to install or `marrow update --check --json` to see the installed and latest versions. Set `MARROW_NO_UPDATE_CHECK=1` to turn off reminders.

## Try a byte model

Start outside the checkout in a writable directory. Choose a new directory name.

```sh
marrow templates
marrow new birds
cd birds
marrow train
marrow inspect
marrow generate "A red bird" --max-tokens 24
marrow resume --steps 5
marrow inspect --json
marrow export --format safetensors --out birds.safetensors
```

After 120 updates, the model should complete the prompt with ` built a little nest.` The last inspection should show step 125. This checks whether the model can memorize three sentences. Evaluate generalization on unseen text. For your own project, replace `train.jsonl` with one UTF-8 record per line, such as `{"text":"A red bird landed on a branch."}`. To use a larger byte model, create another project with `marrow new flock --arch small`.

- Edit `marrow.json` to set the default update count and sequence length. Use `marrow train --help` inside the project for recipe options.
- Start a new run with `train`. Continue the latest successful run with `resume`. The step count means additional optimizer updates. Resume remembers a custom `--data` path and device. Keep the original data and training settings.
- Every run has its own directory. The last successful run is recorded in `runs/current.json`. Keep old runs to compare checkpoints. A failed run leaves the previous selection intact.
- Export writes weights only. Keep the original run directory for generation and optimizer state. Choose a fresh export path.

### Follow training

On a terminal, the byte trainer shows trainable parameters, loss, tokens per second, time remaining and GPU memory when available. Use `--progress` in a log or `--no-progress` to hide the display. Use `--json` to read the result from stdout. Each project run writes live step telemetry to `runs/run-*.jsonl`. Open the [dashboard](dashboard.md) with `marrow dashboard` in a second terminal. Use `--name` to label runs and `--track` to select optional local exports.

Run `marrow resume --steps 500 --interactive` in a terminal. Press **P** to pause or resume, **S** to save, or **Q** to save and finish. The trainer handles keys between optimizer updates. Hybrid training uses its own step log.

Run `marrow` with no arguments to see commands for the current project. The terminal highlights generated text after the prompt. Narrow windows keep the numeric loss and drop the chart. Set `NO_COLOR=1` for plain output. Terminals that report a light background through `COLORFGBG` use darker red text.

### Run without a project

With the current native runner, use a real JSONL file for a text checkpoint.

```sh
marrow_run train --data train.jsonl --steps 20 --save-ckpt first
marrow_run generate first --prompt "A red bird" --max-tokens 24
marrow_run train --resume first --data train.jsonl --steps 5 --save-ckpt second
marrow_run inspect second
```

Byte checkpoints generate greedily on CPU, with a sliding context window and valid UTF-8 output. A `--demo` checkpoint uses synthetic tokens. It supports resume and inspection. Train on JSONL to generate text.

## Train Hybrid 25M

Use an existing unsigned 16-bit little-endian token stream and its matching 8,192-token BPE tokenizer. The project copies both inputs. Token IDs 0, 1 and 2 represent `<|pad|>`, `<|beginoftext|>` and `<|endoftext|>`. The default batch size is 1 and the default sequence length is 128. Two steps need at least 257 IDs. The stream must cover all updates, including resumed steps.

```sh
marrow new stories --arch hybrid --params 25M --tokens train.bin --tokenizer tokenizer.json
cd stories
marrow train --device cpu --steps 1
marrow resume --steps 1
marrow inspect
marrow generate "Once upon a time" --device cpu --max-tokens 24
```

For Hybrid training on macOS use `--device cpu`. For NVIDIA training use `--device cuda` with the Windows or Linux bundle. Each archive includes a compiled trainer. Rerun the installer after changing the native code. The [standalone example](../examples/hybrid25/README.md) can also build from a separate checkout.

Each run stores training state in `state.mckpt` and prepares a model directory containing `config.json`, `tokenizer.json` and `model.safetensors`. Keep all three for inference. The CPU FP32 decoder uses SSD in layers 1, 3, 5 and 7. Keep the architecture set to `marrow_ssd`. With raw prompts the decoder adds BOS if absent. Keep the prompt and output within 128 positions. The project supports CPU generation for Hybrid. Explicit CUDA generation and chat return an error for this model.

## Use a packed Qwen3.5 model

With a local Qwen3.5 or Qwen3.5-MoE GGUF, pack and inspect on CPU before running on CUDA. Registering a file saves its path without duplicating the weights.

```sh
marrow pack model.gguf -o model.marrow --json
marrow register local-qwen model.marrow
marrow inspect "@local-qwen" --json
marrow fit "@local-qwen" --max-seq 768 --json
marrow generate "@local-qwen" --prompt "The capital of France is" --max-tokens 12 --deterministic --json
marrow chat "@local-qwen" --no-think
```

In hybrid chat, use `/stats` for timing and memory, `/clear` to reset state and `/exit` to stop. Use `generate --json` for a machine-readable response. See [pack validation and startup measurements](agent-quickstart.md#pack-and-inspect-qwen35-models) for cache settings and timing definitions.

## Compare two checkpoints

After a successful train, register the directory printed by the trainer. Replace `runs/run-abc` below with that directory. Registration saves an absolute path under `~/.marrow/models` or `$MARROW_HOME/models`. Moving that directory breaks the alias.

```sh
marrow register first runs/run-abc
marrow registry
marrow resume --steps 5
marrow generate "@first" --prompt "A red bird"
marrow benchmark --against "@first" --prompt "A red bird" --runs 3
```

The benchmark warms each model once, rotates their order and checks that each model repeats its own token IDs. Median time and output bytes per second include native process startup, model loading and prompt processing. The Prefill column shows median prompt processing time in milliseconds. Decode tokens per second exclude prefill. Tokenizers can split the same text differently. Use `--json` for samples, IDs and generated text. These numbers measure speed. Check output quality separately on held-out examples.

For source code, use `marrow new my-net --example quickstart` outside the checkout. Edit `app/main.blood` in the new directory, then run `blood run --release marrow_quickstart.main` there. The [model API](model-api.md) covers regression, classification and next-token prediction.
