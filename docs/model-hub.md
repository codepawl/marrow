# Download and inspect a checkpoint

`marrow_hub` downloads one file per call. It returns JSON with the local path, file size in bytes and cache status.

## Try a pinned public model

1. Preview the URL and cache path without making a request.

   ```sh
   marrow_hub resolve hf://hf-internal-testing/tiny-random-bert --revision f171d7baecaf37b5da5a3616d8833b9969753535
   ```

2. Download the default file, `model.safetensors`.

   ```sh
   marrow_hub pull hf://hf-internal-testing/tiny-random-bert --revision f171d7baecaf37b5da5a3616d8833b9969753535
   ```

3. Inspect the cached file. This checkpoint contains 100 tensors and 126,851 stored elements.

   ```sh
   marrow_hub inspect hf://hf-internal-testing/tiny-random-bert --revision f171d7baecaf37b5da5a3616d8833b9969753535
   ```

4. Repeat the pull offline. The response should contain `"cache_hit":true`.

   ```sh
   marrow_hub pull hf://hf-internal-testing/tiny-random-bert --revision f171d7baecaf37b5da5a3616d8833b9969753535 --offline
   ```

## Cache behavior

Use `hf://org/repo:relative/file` for a specific file. For example, append `:onnx/model.onnx` to the model URI above. Each path component accepts ASCII letters, digits, periods, underscores and hyphens. Nested paths keep their directories. Pull nested files again if an older Hub flattened them into names with underscores.

Use a [full Hugging Face commit ID](https://huggingface.co/docs/huggingface_hub/guides/download) to keep every file in a model directory on the same revision. The default `main` reuses its existing cached copy. A pinned revision gets a separate `org--repo@commit` directory. Only a successful transfer publishes the target file. A failed transfer restarts on the next pull.

The Hub checks `MARROW_CACHE_DIR`, then `HF_HOME`. The default root is `~/.cache/marrow_hf`. The Hub stores model directories under `hub/` inside this root. Private downloads read `HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN` through [curl variables](https://curl.se/docs/manpage.html#--variable), available since curl 8.3.

Set [`HF_HUB_OFFLINE=1`](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables#hfhuboffline) to keep every pull offline. An offline miss exits with code 5 and prints the missing path. An empty file or directory also fails the cache check.

Match the capitalization of the cached repository and file names. On a case-insensitive volume, the Hub reports a spelling mismatch if the requested path aliases a different name. Use a separate `MARROW_CACHE_DIR` for files that differ only in capitalization.

## Inspect a local file

Run `marrow_hub inspect path/to/model.safetensors`. Inspection works offline and reads the header through a read-only mapping. The JSON includes each tensor name, shape and dtype. The check catches malformed dimensions, duplicate names, overlapping ranges, missing data and unclaimed bytes. It does not verify tensor values or a cryptographic digest.

The model loader uses the same header checks for streamed files. A sharded checkpoint must store each indexed tensor in the file named by `weight_map`.
