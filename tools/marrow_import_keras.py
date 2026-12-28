"""Convert Keras 3 inference graphs to ONNX for the native marrow_run CPU runner.

    uv run --no-project --with numpy --with h5py --with onnx python tools/marrow_import_keras.py model.keras model.onnx
    marrow_run model.onnx --device cpu --in batch.npy --out predictions.npy

Reads config.json and named float32 HDF5 weights directly from a local Keras 3
archive. Conversion needs no Keras/TensorFlow runtime. Only inference is exported.

Supports built-in Sequential and Functional models, including shared layers
and flat input/output lists. Use channels-last arrays in Keras input order.
The batch size may vary. Other dimensions must be static. Supported layers
include Dense, basic activations, Add, Subtract, Multiply, Concatenate, Dropout,
Flatten, last-axis LayerNormalization and BatchNormalization, Conv2D (valid
or odd stride-one same), valid 2D pooling and GlobalAveragePooling2D.
Custom objects, training-time calls and unnamed weight groups are rejected.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import onnx
from onnx import helper, numpy_helper


def require(condition, message):
    if not condition:
        raise ValueError(message)


def child(group, key):
    require(isinstance(group.get(key, getlink=True), h5py.HardLink), f"missing or linked HDF5 entry {key!r}")
    return group[key]


def named_weights(store):
    """Match the saved variable name, not the class ordinal or topology order."""
    weights = {}
    layers = child(store, "layers")
    for key in layers:
        variables = child(child(layers, key), "vars")
        if not len(variables):
            continue
        name = variables.attrs.get("name")
        require(name and name not in weights, f"missing or duplicate layer name in {key}/vars")
        tensors = []
        for index in range(len(variables)):
            item = child(variables, str(index))
            require(isinstance(item, h5py.Dataset) and item.dtype == np.float32, f"{name}: expected float32 weights")
            require(not item.external and not item.is_virtual and item.chunks is None, f"{name}: expected inline weights")
            tensors.append(item[()])
        weights[name] = tensors
    return weights


def read_archive(source):
    with zipfile.ZipFile(source) as archive:
        for key in ("config.json", "model.weights.h5"):
            require(archive.namelist().count(key) == 1, f"expected exactly one {key} in the .keras archive")
        model = json.loads(archive.read("config.json"))
        with h5py.File(io.BytesIO(archive.read("model.weights.h5")), "r") as store:
            return model, named_weights(store)


@dataclass(frozen=True)
class Value:
    name: str
    shape: tuple

    def spec(self):
        return helper.make_tensor_value_info(self.name, onnx.TensorProto.FLOAT, self.shape)


class Graph:
    def __init__(self):
        self.nodes = []
        self.params = {}

    def param(self, name, value):
        if name not in self.params:
            self.params[name] = numpy_helper.from_array(np.ascontiguousarray(value), name)
        return name

    def op(self, op, inputs, shape, **attrs):
        result = Value(f"v{len(self.nodes)}", tuple(shape))
        self.nodes.append(helper.make_node(op, inputs, [result.name], **attrs))
        return result

    def export(self, inputs, outputs):
        graph = helper.make_graph(self.nodes, "keras", [x.spec() for x in inputs],
                                  [y.spec() for y in outputs], list(self.params.values()))
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
        onnx.checker.check_model(model, full_check=True)
        return model.SerializeToString()


def activate(g, x, name):
    if name == "linear":
        return x
    if name in ("swish", "silu"):
        gate = g.op("Sigmoid", [x.name], x.shape)
        return g.op("Mul", [x.name, gate.name], x.shape)
    ops = {"sigmoid": "Sigmoid", "relu": "Relu", "tanh": "Tanh", "softmax": "Softmax"}
    require(isinstance(name, str) and name in ops, f"unsupported activation {name!r}")
    return g.op(ops[name], [x.name], x.shape)


def transpose(g, x, perm):
    return g.op("Transpose", [x.name], [x.shape[i] for i in perm], perm=perm)


def flatten(g, x):
    return g.op("Flatten", [x.name], (x.shape[0], math.prod(x.shape[1:])), axis=1)


def checked_params(g, index, weights, shapes):
    require([v.shape for v in weights] == shapes, f"expected weight shapes {shapes}")
    return [g.param(f"p{index}_{i}", w) for i, w in enumerate(weights)]


def dense(g, index, x, cfg, weights):
    width = cfg["units"]
    shapes = [(x.shape[-1], width)]
    if cfg["use_bias"]:
        shapes.append((width,))
    params = checked_params(g, index, weights, shapes)
    y = g.op("MatMul", [x.name, params[0]], (*x.shape[:-1], width))
    if len(params) == 2:
        y = g.op("Add", [y.name, params[1]], y.shape)
    return activate(g, y, cfg["activation"])


def normalize(g, index, x, cfg, weights, kind):
    axis = cfg["axis"]
    require(axis in (-1, len(x.shape) - 1, [-1], [len(x.shape) - 1]), "only last-axis normalization supported")
    batch = kind == "BatchNormalization"
    shape = (x.shape[-1],)
    # Keras omits disabled affine parameters from its weight list. ONNX
    # still needs them in fixed slots before the running statistics.
    count = int(cfg["scale"]) + int(cfg["center"]) + (2 if batch else 0)
    require(len(weights) == count, f"expected {count} normalization parameters")
    saved = iter(weights)
    gamma = next(saved) if cfg["scale"] else np.ones(shape, dtype=np.float32)
    beta = next(saved) if cfg["center"] else np.zeros(shape, dtype=np.float32)
    params = checked_params(g, index, [gamma, beta, *saved], [shape] * (4 if batch else 2))
    if not batch:
        return g.op(kind, [x.name, *params], x.shape, epsilon=cfg["epsilon"])
    rank = len(x.shape)
    if rank > 2:
        x = transpose(g, x, [0, rank - 1, *range(1, rank - 1)])
    y = g.op(kind, [x.name, *params], x.shape, epsilon=cfg["epsilon"])
    return transpose(g, y, [0, *range(2, rank), 1]) if rank > 2 else y


def spatial(g, index, x, cfg, weights, kind):
    require(len(x.shape) == 4, "expected NHWC tensor")
    n, h, w, c = x.shape
    x = transpose(g, x, [0, 3, 1, 2])
    if kind == "GlobalAveragePooling2D":
        y = g.op("GlobalAveragePool", [x.name], (n, c, 1, 1))
        return transpose(g, y, [0, 2, 3, 1]) if cfg["keepdims"] else flatten(g, y)
    conv = kind == "Conv2D"
    kh, kw = cfg["kernel_size" if conv else "pool_size"]
    sh, sw = cfg["strides"]
    require(min(kh, kw, sh, sw) > 0, "invalid kernel or stride")
    ph = pw = 0
    if cfg["padding"] == "same":
        # Marrow's native CPU Conv2D uses symmetric padding.
        require(conv and sh == sw == 1 and kh % 2 and kw % 2, "same padding needs an odd Conv2D kernel and stride 1")
        ph, pw = kh // 2, kw // 2
    else:
        require(cfg["padding"] == "valid", "unsupported padding")
    oh = (h + 2 * ph - kh) // sh + 1
    ow = (w + 2 * pw - kw) // sw + 1
    require(min(oh, ow) > 0, "kernel exceeds input")
    attrs = dict(kernel_shape=[kh, kw], strides=[sh, sw], pads=[ph, pw, ph, pw])
    if conv:
        require(cfg["groups"] == 1 and cfg["dilation_rate"] == [1, 1], "expected non-grouped, undilated Conv2D")
        filters = cfg["filters"]
        shapes = [(filters, c, kh, kw)]
        if cfg["use_bias"]:
            shapes.append((filters,))
        kernel = weights[0].transpose(3, 2, 0, 1)
        params = checked_params(g, index, [kernel, *weights[1:]], shapes)
        y = g.op("Conv", [x.name, *params], (n, filters, oh, ow), **attrs)
    else:
        op = "MaxPool" if kind == "MaxPooling2D" else "AveragePool"
        y = g.op(op, [x.name], (n, c, oh, ow), **attrs)
    y = transpose(g, y, [0, 2, 3, 1])
    return activate(g, y, cfg["activation"]) if conv else y


def combine(g, xs, cfg, kind):
    x = xs[0]
    require(len(xs) >= 2 and all(v.shape[:-1] == x.shape[:-1] for v in xs), "expected matching non-channel dimensions")
    if kind == "Concatenate":
        axis = len(x.shape) - 1
        require(cfg["axis"] in (-1, axis), "only last-axis concatenation supported")
        width = sum(v.shape[-1] for v in xs)
        return g.op("Concat", [v.name for v in xs], (*x.shape[:-1], width), axis=axis)
    require(all(v.shape == x.shape for v in xs), "merge input shapes must match")
    require(kind != "Subtract" or len(xs) == 2, "Subtract expects two operands")
    for rhs in xs[1:]:
        op = {"Add": "Add", "Subtract": "Sub", "Multiply": "Mul"}[kind]
        x = g.op(op, [x.name, rhs.name], x.shape)
    return x


def layer(g, index, xs, cfg, weights, kind):
    require(cfg.get("data_format", "channels_last") == "channels_last", "expected channels_last")
    if kind in ("Dense", "Conv2D"):
        require(weights, "missing named weights")
    elif kind not in ("BatchNormalization", "LayerNormalization"):
        require(not weights, "unsupported learned parameters")
    if kind in ("Concatenate", "Add", "Subtract", "Multiply"):
        return combine(g, xs, cfg, kind)
    require(len(xs) == 1, "expected a single input")
    x = xs[0]
    if kind == "Dense":
        return dense(g, index, x, cfg, weights)
    if kind in ("BatchNormalization", "LayerNormalization"):
        return normalize(g, index, x, cfg, weights, kind)
    if kind in ("Conv2D", "MaxPooling2D", "AveragePooling2D", "GlobalAveragePooling2D"):
        return spatial(g, index, x, cfg, weights, kind)
    if kind == "Flatten":
        return flatten(g, x)
    if kind == "Dropout":
        return x
    if kind == "Activation":
        return activate(g, x, cfg["activation"])
    if kind == "ReLU":
        require(cfg["threshold"] == cfg["negative_slope"] == 0 and cfg["max_value"] is None, "expected plain ReLU")
        return activate(g, x, "relu")
    if kind == "Softmax":
        axis = cfg["axis"]
        if isinstance(axis, list) and len(axis) == 1:
            axis = axis[0]
        require(isinstance(axis, int) and -len(x.shape) <= axis < len(x.shape), "expected one valid softmax axis")
        return g.op("Softmax", [x.name], x.shape, axis=axis)
    raise ValueError(f"unsupported layer {kind}")


def refs(raw):
    if isinstance(raw, list) and len(raw) == 3 and isinstance(raw[0], str):
        raw = [raw]
    require(isinstance(raw, list) and raw, "expected a tensor or flat tensor list")
    result = []
    for name, call, output in raw:
        require(isinstance(name, str) and isinstance(call, int) and call >= 0 and output == 0, "invalid tensor reference")
        result.append((name, call))
    return result


def call_inputs(node):
    kwargs = node["kwargs"]
    for key, value in kwargs.items():
        require(key in ("training", "mask") and value in (False, None), f"unsupported call argument {key}={value}")
    args = node["args"]
    require(len(args) == 1, "expected one positional argument")
    values = args[0] if isinstance(args[0], list) else args
    require(all(v["class_name"] == "__keras_tensor__" for v in values), "expected Keras tensor inputs")
    return refs([v["config"]["keras_history"] for v in values])


def input_value(index, cfg):
    require(not any(cfg.get(k) for k in ("ragged", "sparse", "optional")), "expected dense, required input")
    shape = cfg["batch_shape"]
    require(2 <= len(shape) <= 8 and (shape[0] is None or shape[0] > 0), "expected rank 2..8 with batch dimension")
    require(all(isinstance(d, int) and d > 0 for d in shape[1:]), "only the batch axis can be dynamic")
    return Value(f"input{index}", tuple(shape))


def convert(source):
    doc, weights = read_archive(source)
    kind = doc["class_name"]
    require(kind in ("Sequential", "Functional") and doc["module"] in ("keras", "keras.src.models.functional"),
            "expected a built-in Sequential or Functional Keras 3 model")
    sequential = kind == "Sequential"
    cfg = doc["config"]
    graph = Graph()
    values = {}
    calls = {}
    names = set()
    previous = None
    for index, descriptor in enumerate(cfg["layers"]):
        op, options = descriptor["class_name"], descriptor["config"]
        name = options["name"]
        require(descriptor["module"] == "keras.layers" and not descriptor.get("registered_name"), f"{name}: custom layer")
        require(name not in names, f"duplicate layer name {name}")
        names.add(name)
        dtype = options["dtype"]
        if isinstance(dtype, dict):
            dtype = dtype["config"]["name"]
        require(dtype == "float32", f"{name}: only float32 supported")
        if op == "InputLayer":
            require(name not in weights, "unexpected input weights")
            values[name, 0] = input_value(index, options)
        else:
            nodes = [[previous]] if sequential else [call_inputs(node) for node in descriptor["inbound_nodes"]]
            require(nodes and (not sequential or previous is not None), f"{name}: missing input")
            for call, args in enumerate(nodes):
                calls[name, call] = (index, args, options, op)
        previous = name, 0

    inputs = list(values) if sequential else refs(cfg["input_layers"])
    outputs = [previous] if sequential else refs(cfg["output_layers"])
    require(len(inputs) == len(values) and set(inputs) == set(values) and inputs, "input declaration mismatch")
    require(not sequential or len(inputs) == 1, "expected a single Sequential input")
    require(weights.keys() <= names, "weight names do not match model layers")
    # A shared layer can depend on a later branch on its second or subsequent call.
    while calls:
        count = len(calls)
        for key, (index, args, options, op) in list(calls.items()):
            if not all(ref in values for ref in args):
                continue
            try:
                values[key] = layer(graph, index, [values[a] for a in args], options, weights.get(key[0], []), op)
            except ValueError as exc:
                raise ValueError(f"{key[0]} ({op}): {exc}") from exc
            del calls[key]
        require(len(calls) < count, "missing tensor or cyclic graph")
    require(all(k in values for k in outputs), "missing output")
    # Inference-only layers can yield the same value for several outputs.
    # Give each occurrence its own graph output without copying the weights.
    emitted = set()
    results = []
    for key in outputs:
        value = values[key]
        if value.name in emitted:
            value = graph.op("Identity", [value.name], value.shape)
        results.append(value)
        emitted.add(value.name)
    return graph.export([values[k] for k in inputs], results)


def main():
    parser = argparse.ArgumentParser(description="Convert a float32 Keras 3 .keras model for marrow_run CPU inference.")
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    if args.target.suffix.lower() != ".onnx" or args.source.resolve() == args.target.resolve():
        parser.error("choose a separate .onnx output path")
    try:
        data = convert(args.source)
        args.target.write_bytes(data)
    except (OSError, zipfile.BadZipFile, ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError,
            onnx.checker.ValidationError, onnx.shape_inference.InferenceError) as exc:
        parser.error(f"Keras import failed: {exc}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
