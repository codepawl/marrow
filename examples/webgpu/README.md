# Run a Marrow classifier in a browser

After [training the digits example](../digits/README.md), run the following inside the generated project.

```bash
blood run --release --frozen marrow_digits.main -- export-webgpu
```

Serve `data/model.json`, `data/model.wgsl` and `data/weights.bin` together under a URL such as `./data/`. Copy [marrow.mjs](marrow.mjs) beside your page. Use HTTPS or localhost and load bundles from a trusted source.

```js
import { loadModel } from "./marrow.mjs"
const adapter = await navigator.gpu.requestAdapter()
const device = await adapter.requestDevice()
const model = await loadModel(device, "./data/")
try {
  const input = Float32Array.from(pixels, value => value / 16)
  const scores = await model.predict(input)
  console.log(scores.indexOf(Math.max(...scores)))
} finally {
  model.close()
  device.destroy()
}
```

The example takes 64 grayscale values in row order, each between 0 and 16. Await each prediction before starting another. The runtime reuses its storage buffers and pipelines.

Keep the comment at the end of `model.wgsl`. The loader checks the manifest against the buffer sizes, output offset and dispatch counts in that comment. If the comment is missing or the values differ, export all three files again.

For another graph, put the model in evaluation mode and call `marrow_nn.export_webgpu(m, g, input_shape)?`. Write its `manifest`, `shader` and `weights` bytes to the three files above. The exporter uses the [static C target's graph and shape rules](../edge/README.md) and F32 storage. Each layer runs one compute dispatch. Limits include 128 MiB per storage buffer and 65,535 workgroups per dispatch.

## Check the exported model

From the repository root, run `uv run --no-project python tests/webgpu_parity.py path/to/project/data` with the data directory that contains the training outputs and WebGPU files. Open the printed loopback URL within two minutes. The check compares all 3,570 logits with the saved Marrow reference, counts matching classes separately from correct labels and rejects invalid inputs or a closed model.

To include residual branches, padded pooling and a case where large products cancel, use the [edge test](../edge/README.md#verify). Choose a new output directory and run both commands from the repository root.

```sh
uv run --no-project python tests/edge_deploy.py --webgpu-dir ../marrow-check
uv run --no-project python tests/webgpu_parity.py ../marrow-check --extra
```

Open the printed URL. A successful check shows `PASS` with separate `residual` and `cancellation` results.
