# Watch training in marrow

Use the [full bundle](getting-started.md#run-a-prebuilt-executable) and open two terminals in the same project directory. The dashboard needs the project launcher and Python 3.10 or later. The charts work offline and use the standard library server.

In the first terminal, start the viewer. It opens a local browser tab.

```sh
marrow dashboard
```

In the second terminal, start a run and continue it. These commands also work with an existing [Hybrid 25M project](project-cli.md#train-hybrid-25m) once its tokens and tokenizer are in place.

```sh
marrow train --name "First run" --steps 120
marrow resume --name "Continued" --steps 60
```

The dashboard polls twice a second while the tab is visible. Closing the tab or pressing Ctrl+C in the viewer terminal leaves training alone. To view another project, pass its directory. Use `--no-open` to print the address or `--port 0` to pick a free port. The default is `127.0.0.1:7331`. Anyone with local access to this port can read the project's metrics and download completed weights.

## Read the charts

- **Follow latest** switches to a newly started run. Selecting an older run or a comparison keeps your selection. On a narrow screen, open **Runs** to find a run.
- **Compare** overlays a second run. The default horizontal axis shows completed optimizer steps. **Align starts** compares the first update of each run. A resumed run still starts from its saved weights.
- **Smooth** uses 85% of the previous displayed average and 15% of the next displayed value. Point at the plot or focus it and use the arrow keys to read the raw values.
- **Export JSONL** downloads the log, including steps omitted from long charts. The viewer keeps endpoints and local loss extrema when it samples long histories. Raw log indices start at zero. The dashboard and tracker step numbers start at one.

Throughput for Hybrid 25M is the cumulative training token count for this invocation divided by its elapsed training time. Its gradient count is the number of parameter elements. The gradient norm and GPU memory plots appear only when the trainer records those measurements. A falling training loss alone cannot tell you which model generalizes better.

## Checkpoints

**Checkpoints** shows the selected run, the run it resumed from and a command to generate text. Downloading weights gives you a safetensors file. Keep the project for the optimizer, configuration and tokenizer. A successful run updates `runs/current.json`. A failed run leaves the previous checkpoint current. Selecting a run in the browser never changes the resume target.

## Optional integrations

Use `--track` on project training or resume. The first use needs uv and access to the package index unless the selected packages are already cached. marrow starts an isolated worker, so the base installation needs no tracking SDKs. Omit the option on a fresh run to keep only the local dashboard. A resume inherits the previous selection. Use `--track none` to clear it.

```sh
marrow train --track tensorboard,wandb,mlflow
marrow resume --steps 10 --track none
```

`--track all` enables the same three writers. **Integrations** shows the local paths, run IDs and number of exported steps. Start these viewers from the project directory.

| Tool | Where to find metrics |
| --- | --- |
| TensorBoard | Event files in `runs/tracking/tensorboard/<run>` |
| Weights & Biases | Offline history under `runs/tracking/wandb/<run>`. marrow never syncs it to a hosted account. |
| MLflow | Local experiment history in `runs/tracking/mlflow.db` |

```sh
uv run --no-project --with tensorboard==2.22.0 tensorboard --logdir runs/tracking/tensorboard --host 127.0.0.1
uv run --no-project --with mlflow==3.19.0 mlflow ui --backend-store-uri sqlite:///runs/tracking/mlflow.db --host 127.0.0.1
```

SDK imports and the first MLflow database migration can take longer than a short training run. The checkpoint becomes available before the worker finishes flushing. Wait for the training command to exit to verify the export. If the worker fails or falls behind its 4,096-row queue, check `runs/<run>/tracking.json` and the original `runs/<run>.jsonl`. A tracking error does not invalidate a completed checkpoint.

The tracking worker waits for a complete JSONL line before exporting a step. It counts malformed records as dropped and continues with later steps. Invalid numbers are skipped. The original log stays intact, including a partial final line after an interruption.

## Native commands

For a separate stream from `marrow_run train` or `marrow_run finetune`, pass `--live-telemetry FILE` with a new filename. The trainer flushes each row and keeps completed rows on interruption. The existing `--telemetry FILE` publishes the finished log atomically. Use different filenames if you request both. The dashboard discovers project runs under `runs/`. A standalone log elsewhere is independent of the project.
