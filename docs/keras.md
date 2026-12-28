# Run a Keras 3 classifier

Save a built-in Sequential or Functional model to a local `.keras` archive. Keep the original input order, channels-last image layout and preprocessing when preparing a float32 NumPy batch.

```bash
uv run --no-project --with numpy --with h5py --with onnx python tools/marrow_import_keras.py model.keras model.onnx
marrow_run model.onnx --device cpu --in batch.npy --out predictions.npy
```

The converter reads named HDF5 weights once per shared layer. Output order follows the model, even when inference skips a Dropout layer and two outputs share a value. Supply one `--in` per input and one `--out` per output.

A dynamic batch size can vary between calls. If the saved model specifies a fixed batch size, use that value. Other dimensions must be static. Last-axis normalization supports disabled `scale` and `center`. Softmax can use any single axis.

The [converter](../tools/marrow_import_keras.py) lists supported layers and rejects unsupported configurations. Custom layers, TensorFlow SavedModel and optimizer restoration are outside this importer.

To compare predictions with Keras, build `marrow_run` from this checkout, then run the following from the repository root.

```bash
uv run --no-project --with "keras>=3.10,<4" --with "onnx>=1.16" --with h5py --with numpy --with scipy --with jax python tests/keras_import_gate.py --runner build/marrow_run
```

The test compares float32 predictions with Keras and checks that invalid archives return an error. On Windows, append `.exe` to the runner path.

The standalone ONNX check covers tensor axes, padding, malformed input and numerical agreement with NumPy.

```bash
uv run --no-project --with numpy --with onnx python tests/onnx_axis_gate.py --runner build/marrow_run
```
