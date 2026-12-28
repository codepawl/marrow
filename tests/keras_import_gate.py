"""Run real Keras 3 -> ONNX -> native Marrow CPU parity and rejection checks.

    blood build marrow_run.main --release --frozen -o build/marrow_run
    uv run --no-project --with keras --with jax --with scipy --with h5py --with onnx --with numpy python tests/keras_import_gate.py
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

os.environ["KERAS_BACKEND"] = "jax"
os.environ["JAX_PLATFORMS"] = "cpu"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import keras
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMPORTER = ROOT / "tools" / "marrow_import_keras.py"
RUNNER = ROOT / "build" / ("marrow_run.exe" if os.name == "nt" else "marrow_run")
L = keras.layers


def image_model():
    net = keras.Sequential([
        keras.Input((8, 6, 2)),
        L.Conv2D(4, 3, activation="relu", padding="same"),
        L.BatchNormalization(),
        L.MaxPooling2D(2),
        L.Conv2D(3, (2, 1), use_bias=False, activation="silu"),
        L.AveragePooling2D((2, 1)),
        L.Flatten(),
        L.Dense(4, activation="softmax"),
    ])
    net.layers[1].set_weights([np.linspace(i, i + 1, 4, dtype=np.float32) for i in (1, -1, 0.5, 2)])
    return net


def branches():
    x = keras.Input((5,), name="left")
    y = keras.Input((5,), name="right")
    shared = L.Dense(5, use_bias=False, name="reuse", activation="tanh")
    a = shared(x)
    b = shared(L.Dense(5, name="other")(y))
    merged = L.Add()([a, b])
    normalized = L.LayerNormalization()(merged)
    dropped = L.Dropout(0.2)(normalized)
    both = L.Concatenate()([dropped, L.Multiply()([a, b])])
    out = L.Activation("sigmoid")(L.Dense(3)(both))
    return keras.Model([y, x], [out, L.Subtract()([a, b])])


def tokens():
    x = keras.Input((3, 5))
    y = L.Dense(7)(x)
    y = L.ReLU()(y)
    y = L.Dense(4, use_bias=False)(y)
    return keras.Model(x, L.Softmax()(y))


def pool():
    return keras.Sequential([
        keras.Input((5, 3, 2)),
        L.Conv2D(3, 1),
        L.GlobalAveragePooling2D(),
        L.Dense(2),
    ])


def aliases():
    x = keras.Input((3, 7), name="v0")
    y = L.Dense(5, name="p1_0")(x)
    return keras.Model(x, [y, L.Dropout(0.5)(y), L.Activation("linear")(y)])


def affine():
    x = keras.Input((3, 7), name="input0")
    y = L.LayerNormalization(center=False)(x)
    y = L.BatchNormalization(scale=False)(y)
    y = L.LayerNormalization(center=False, scale=False)(y)
    return keras.Model(x, L.Softmax(axis=1)(y))


def odd():
    x = keras.Input((7, 5, 3))
    shared = L.Conv2D(3, (3, 1), padding="same", use_bias=False, name="v1")
    y = L.Add()([shared(x), shared(shared(x))])
    y = L.BatchNormalization()(y)
    return keras.Model(x, L.GlobalAveragePooling2D(keepdims=True)(y))


def convert(source, target, error=None):
    proc = subprocess.run([sys.executable, IMPORTER, source, target], text=True, capture_output=True)
    if error is None:
        assert proc.returncode == 0, proc.stderr
    else:
        assert proc.returncode == 2 and error in proc.stderr and "Traceback" not in proc.stderr, proc.stderr
        assert not target.exists(), f"left a partial model at {target}"


def compare(runner, folder, name, model, rng):
    source, target = folder / f"{name}.keras", folder / f"{name}.onnx"
    model.save(source)
    convert(source, target)
    for batch in (1, 4):
        command = [runner, target, "--device", "cpu", "--threads", "1", "--format", "json"]
        inputs = []
        for i, tensor in enumerate(model.inputs):
            path = folder / f"input_{i}.npy"
            x = rng.normal(size=(batch, *tensor.shape[1:])).astype(np.float32)
            inputs.append(x)
            np.save(path, x)
            command.extend(["--in", path])
        expected = model(inputs[0] if len(inputs) == 1 else inputs, training=False)
        if not isinstance(expected, list):
            expected = [expected]
        outputs = [folder / f"{name}_{batch}_{i}.npy" for i in range(len(expected))]
        for path in outputs:
            command.extend(["--out", path])
        proc = subprocess.run(command, text=True, capture_output=True)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        receipt = json.loads(proc.stdout)
        assert receipt["format"] == "onnx" and receipt["device"] == "cpu"
        assert receipt["outputs"] == len(expected)
        for path, want in zip(outputs, expected):
            actual = np.load(path)
            want = np.asarray(want)
            assert actual.shape == want.shape and actual.dtype == want.dtype == np.float32
            assert np.isfinite(actual).all()
            np.testing.assert_allclose(actual, want, rtol=2e-5, atol=2e-6)
            print(f"PASS {path.stem} shape={actual.shape} max_abs={np.abs(actual - want).max():.8g}")


def reject(folder):
    target = folder / "rejected.onnx"
    source = folder / "unsupported.keras"
    keras.Sequential([keras.Input((4, 4, 2)), L.Conv2D(3, 2, padding="same")]).save(source)
    convert(source, target, "same padding")
    keras.Sequential([keras.Input((5,)), L.Dense(3, dtype="float16")]).save(source)
    convert(source, target, "float32")
    keras.Sequential([keras.Input((5,)), L.ELU()]).save(source)
    convert(source, target, "unsupported layer")
    with zipfile.ZipFile(folder / "tokens.keras") as archive:
        config = json.loads(archive.read("config.json"))
        weights = archive.read("model.weights.h5")
    layer = config["config"]["layers"][1]
    for field, value, message in [
        ("inbound_nodes", [], "missing input"),
        ("module", "outside", "custom layer"),
        ("class_name", "Lambda", "unsupported learned parameters"),
    ]:
        original = layer[field]
        layer[field] = value
        with zipfile.ZipFile(source, "w") as archive:
            archive.writestr("model.weights.h5", weights)
            archive.writestr("config.json", json.dumps(config))
        convert(source, target, message)
        layer[field] = original
    source.write_bytes(b"invalid")
    convert(source, target, "Keras import failed")
    print("PASS rejected 7 unsupported or corrupt models")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", type=Path, default=RUNNER)
    args = parser.parse_args()
    keras.utils.set_random_seed(1917)
    rng = np.random.default_rng(1917)
    print(f"Keras {keras.__version__} {keras.backend.backend()} CPU reference")
    with tempfile.TemporaryDirectory(prefix="marrow-keras-") as temp:
        folder = Path(temp)
        for make in (image_model, branches, tokens, pool, odd, aliases, affine):
            compare(args.runner.resolve(), folder, make.__name__, make(), rng)
        reject(folder)


if __name__ == "__main__":
    main()
