"""Compare single-node ONNX input, layout and axis handling with NumPy."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from onnx import TensorProto, helper, numpy_helper


def run(runner, folder):
    failures = []
    x = np.arange(12, dtype=np.float32).reshape(2, 2, 3)

    def check(op, want, *parameters, value=x, opset=17, damage=None, **attrs):
        args = [runner, folder / "model.onnx", "--device", "cpu", "--threads", "1", "--format", "json"]
        np.save(folder / "x.npy", value)
        args.extend(["--in", folder / "x.npy"])
        target = folder / "y.npy"
        args.extend(["--out", target])
        inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, value.shape)]
        shape = None if want is None else want.shape
        outputs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)]
        initializers = []
        for index, parameter in enumerate(parameters):
            array = np.asarray(parameter, dtype=None if isinstance(parameter, np.ndarray) else np.int64)
            initializers.append(numpy_helper.from_array(array, f"p{index}"))
        node = helper.make_node(op, ["x", *(t.name for t in initializers)], ["y"], **attrs)
        graph = helper.make_graph([node], "probe", inputs, outputs, initializers)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=8)
        if damage is not None:
            damage(model.graph.initializer[0])
        (folder / "model.onnx").write_bytes(model.SerializeToString())
        if target.exists():
            target.unlink()
        proc = subprocess.run(args, text=True, capture_output=True, timeout=15)
        action = "reject" if want is None else "compare"
        case = f"{action} {op} {attrs} {value.shape}"
        try:
            if want is None:
                assert proc.returncode in (6, 7), f"exit {proc.returncode} {proc.stderr[:90]}"
                assert not target.exists(), "rejected input left an output file"
            else:
                assert proc.returncode == 0, proc.stderr[:130]
                actual = np.load(target)
                assert actual.shape == want.shape, f"expected {want.shape}, got {actual.shape}"
                np.testing.assert_allclose(actual, want, rtol=2e-5, atol=2e-6, equal_nan=False)
            print("PASS", case)
        except (AssertionError, ValueError) as exc:
            print("FAIL", case, str(exc).strip()[:130])
            failures.append(case)

    weights = np.exp(x - x.max(axis=1, keepdims=True))
    check("Softmax", weights / weights.sum(axis=1, keepdims=True), axis=1)
    check("Flatten", x.reshape(4, 3), axis=-1)
    check("Flatten", x.reshape(1, -1), axis=0)
    check("GlobalAveragePool", x.mean(axis=-1, keepdims=True))
    check("Gather", x[:, :, [-1, 0]], [-1, 0], axis=-1)
    check("Gather", x[1], 1)
    check("Gather", x[np.array([[0], [-1]])], [[0], [-1]])
    check("Slice", x[:, :, ::2], [0], [3], [2], [2])
    check("Slice", x[:, ::-1], [-1], [-10], [1], [-1])
    check("ReduceMean", x.mean(axis=(0, 2)), axes=[0, -1], keepdims=0)
    check("ReduceMean", x.mean(keepdims=True))
    check("Reshape", x.reshape(2, 6), [0, -1])
    check("Reshape", None, [-1, -1])
    check("Reshape", None, [5, -1])
    check("Squeeze", None, [1])
    check("Unsqueeze", None, [0, 0])
    check("Transpose", None, perm=[0, 1])
    check("Transpose", None, perm=[0, 0, 2])
    check("Gather", None, [2])
    check("Slice", None, [0], [2], [1], [0])
    check("Concat", None, x[:1], axis=-1)
    check("BatchNormalization", None, *(np.ones(1, np.float32) for _ in range(4)))
    image = np.array([[[[1, 2, 3], [4, 5, 6], [7, 8, 9]]]], dtype=np.float32)
    check("AveragePool", np.array([[[[3, 4], [6, 7]]]], dtype=np.float32), value=image, kernel_shape=[2, 2])
    check("MaxPool", np.array([[[[5, 6], [8, 9]]]], dtype=np.float32), value=image, kernel_shape=[2, 2])
    check("AveragePool", None, value=image, kernel_shape=[2, 2], strides=[0, 1])
    check("MaxPool", None, kernel_shape=[2, 2])
    check("AveragePool", np.array([[[[1, 1.5, 2.5], [2.5, 3, 4], [5.5, 6, 7]]]], dtype=np.float32),
          value=image, kernel_shape=[2, 2], pads=[1, 1, 0, 0])
    check("AveragePool", np.array([[[[1, 1.5, 2.5, 3], [2.5, 3, 4, 4.5],
                                     [5.5, 6, 7, 7.5], [7, 7.5, 8.5, 9]]]], dtype=np.float32),
          value=image, kernel_shape=[2, 2], pads=[1, 1, 1, 1])
    check("AveragePool", np.array([[[[.25, .75, 1.25, .75], [1.25, 3, 4, 2.25],
                                     [2.75, 6, 7, 3.75], [1.75, 3.75, 4.25, 2.25]]]], dtype=np.float32),
          value=image, kernel_shape=[2, 2], pads=[1, 1, 1, 1], count_include_pad=1)
    check("Conv", np.array([[[[1, 3, 5], [5, 12, 16], [11, 24, 28]]]], dtype=np.float32),
          np.ones((1, 1, 2, 2), np.float32), value=image, pads=[1, 1, 0, 0])
    check("Conv", np.array([[[[1, 3, 5], [5, 12, 16], [11, 24, 28]]]], dtype=np.float32),
          np.ones((1, 1, 2, 2), np.float32), value=image, auto_pad="SAME_LOWER")
    check("MaxPool", np.array([[[[5, 6], [8, 9]]]], dtype=np.float32), value=image, kernel_shape=[2, 2],
          strides=[2, 2], ceil_mode=1)
    check("MaxPool", np.array([[[[9]]]], dtype=np.float32), value=image, kernel_shape=[2, 2], dilations=[2, 2])
    check("BatchNormalization", None)
    check("Add", x + 1, np.ones((1,), np.float32))
    check("ReduceMean", x.mean(), keepdims=0)
    check("Reshape", np.float32(7), [], value=np.array([7], np.float32))
    values = np.linspace(-4, 4, 27, dtype=np.float32)
    erf = np.vectorize(math.erf)(values / np.sqrt(2.0))
    check("Gelu", 0.5 * values * (1 + erf), value=values, opset=20)
    tanh = np.tanh(np.sqrt(2 / np.pi) * (values + 0.044715 * values**3))
    check("Gelu", 0.5 * values * (1 + tanh), value=values, opset=20, approximate="tanh")

    def truncate(tensor):
        tensor.raw_data = tensor.raw_data[:-4]

    def trailing(tensor):
        tensor.raw_data += b"!"

    def mixed(tensor):
        tensor.float_data.extend([1, 1, 1])

    check("Add", None, np.ones((3,), np.float32), damage=mixed)
    check("Add", None, np.ones((3,), np.float32), damage=truncate)
    check("Add", None, np.ones((3,), np.float32), damage=trailing)
    check("Gather", None, [0, 1], damage=truncate)
    check("Relu", x)
    if failures:
        raise SystemExit(f"{len(failures)} failed checks")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True, type=Path)
    with tempfile.TemporaryDirectory(prefix="marrow-onnx-") as tmp:
        run(parser.parse_args().runner.resolve(), Path(tmp))
