"""Reproduce issue 17 with synthetic exports, matching IR/opsets and relevant tensor shapes.

Run with a release runner followed by one or more target devices. This checks
operator compatibility and outputs. The generated graphs are not speed tests.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnxruntime as ort
from onnx import TensorProto as T, helper as h, numpy_helper as nh


def raw(name, data, dtype=np.float32):
    return nh.from_array(np.asarray(data, dtype=dtype), name)


def chain(count, start="x"):
    """Preserve the reported node index without copying an unavailable model."""
    nodes = []
    for i in range(count):
        key = f"p{i}"
        nodes.append(h.make_node("Identity", [start], [key]))
        start = key
    return nodes, start


def fixtures():
    # 346 raw initializers including 6831 one-byte booleans and scalars.
    weights = [raw("gate", True, bool), raw("mask", np.arange(6831) % 3 != 1, bool),
               raw("zero", 0), raw("index", 1, np.int64)]
    weights += [raw(f"pad{i}", i) for i in range(346 - len(weights))]
    yield "1-raw", 17, {"x": np.arange(6831, dtype=np.float32)}, [
        h.make_node("Gather", ["x", "index"], ["selected"]),
        h.make_node("Where", ["gate", "selected", "zero"], ["fill"]),
        h.make_node("Where", ["mask", "x", "fill"], ["y"])], weights

    # Out-of-order Cast. Run the long dependency chain on a scalar to limit memory.
    x = (np.arange(3 * 224 * 224).reshape(1, 3, 224, 224) % 31 - 15).astype(np.float32)
    filters = np.zeros((1, 3, 16, 16), np.float16)
    filters[0, 1, 0, 0] = 0.5
    weights = [nh.from_array(filters, "w"), raw("axis", 1, np.int64)]
    weights += [raw(f"param{i}", i, np.float16) for i in range(197)]
    identities, scalar = chain(1271 - 7, "channels")
    yield "2-late-cast", 14, {"x": x}, [
        h.make_node("Shape", ["graph_input_cast_0"], ["dims"]),
        h.make_node("Conv", ["graph_input_cast_0", "w"], ["conv"], strides=[16, 16]),
        h.make_node("Cast", ["conv"], ["patches"], to=T.FLOAT),
        h.make_node("Gather", ["dims", "axis"], ["count"]),
        h.make_node("Cast", ["count"], ["channels"], to=T.FLOAT),
        *identities,
        h.make_node("Add", ["patches", scalar], ["y"]),
        h.make_node("Cast", ["x"], ["graph_input_cast_0"], to=T.FLOAT16)], weights

    a = np.array([[-200, -1.25, -0.75, -0.25, 0.25, 0.75, 1.25, 200]], np.float32)
    for tp in (T.UINT8, T.INT8):
        weight = h.make_tensor("q", tp, [8], [0, 1, 2, 3, 4, 5, 6, 255 if tp == T.UINT8 else -128])
        z = h.make_tensor("z", tp, [], [103 if tp == T.UINT8 else 0])
        yield f"3-typed-{tp}", 14, {"x": a}, [
            h.make_node("DequantizeLinear", ["q", "s", "z"], ["b"]),
            h.make_node("Add", ["x", "b"], ["y"])], [weight, z, raw("s", 0.5)]
        yield f"3-qdq-{tp}", 14, {"x": a}, [
            h.make_node("QuantizeLinear", ["x", "s", "z"], ["q"]),
            h.make_node("DequantizeLinear", ["q", "s", "z"], ["y"])], [z, raw("s", 0.5)]

    features = ((np.arange(768) * 17 + np.arange(197)[:, None] * 7) % 256 - 128)[None].astype(np.float32)
    matrix = (np.arange(768 * 4) % 17 - 8).astype(np.int8)
    for name, value in (("normal", features), ("zero", np.zeros_like(features))):
        yield f"3-dynamic-{name}", 14, {"x": value}, [
            h.make_node("DynamicQuantizeLinear", ["x"], ["q", "s", "z"]),
            h.make_node("MatMulInteger", ["q", "w", "z", "wz"], ["acc"]),
            h.make_node("Cast", ["acc"], ["f"], to=T.FLOAT),
            h.make_node("Mul", ["s", "ws"], ["gain"]),
            h.make_node("Mul", ["f", "gain"], ["y"])], [
                h.make_tensor("w", T.INT8, [768, 4], matrix.tolist()),
                h.make_tensor("wz", T.INT8, [], [-2]), raw("ws", 0.25)]

    for label, values in (("zero", [0] * 4), ("mixed", [-0.25, 0.125, 1.125, 1.5])):
        yield f"3-params-{label}", 14, {"x": np.array(values, np.float32)}, [
            h.make_node("DynamicQuantizeLinear", ["x"], ["q", "s", "z"]),
            h.make_node("DequantizeLinear", ["q", "s", "z"], ["f"]),
            h.make_node("Add", ["f", "s"], ["y"])], []

    # Quantized detector with asymmetric padding and a depthwise filter.
    detector = np.arange(40, dtype=np.float32).reshape(1, 2, 4, 5) - 18
    for kind in ("QLinearConv", "ConvInteger", "Conv"):
        q = h.make_node("QuantizeLinear", ["x", "xs", "xz"], ["q"])
        w = h.make_tensor("w", T.UINT8, [2, 1, 2, 2], [7, 8, 4, 5, 6, 2, 7, 8])
        params = [w, raw("xs", 0.5), raw("xz", 103, np.uint8), raw("wz", 5, np.uint8)]
        attrs = {"pads": [1, 0, 1, 1], "group": 2}
        if kind == "QLinearConv":
            params += [raw("ws", 0.25), raw("ys", 1), raw("yz", 88, np.uint8), raw("b", [8, -4], np.int32)]
            op = h.make_node(kind, ["q", "xs", "xz", "w", "ws", "wz", "ys", "yz", "b"], ["p"], **attrs)
            nodes = [q, op, h.make_node("DequantizeLinear", ["p", "ys", "yz"], ["y"])]
        elif kind == "ConvInteger":
            op = h.make_node(kind, ["q", "w", "xz", "wz"], ["p"], **attrs)
            nodes = [q, op, h.make_node("Cast", ["p"], ["y"], to=T.FLOAT)]
        else:
            params += [raw("ws", 0.25)]
            nodes = [q, h.make_node("DequantizeLinear", ["q", "xs", "xz"], ["f"]),
                     h.make_node("DequantizeLinear", ["w", "ws", "wz"], ["wf"]),
                     h.make_node("Conv", ["f", "wf"], ["y"], **attrs)]
        yield f"3-{kind}", 14, {"x": detector}, nodes, params

    yield "3-signed-detector", 14, {"x": detector}, [
        h.make_node("QuantizeLinear", ["x", "xs", "xz"], ["q"]),
        h.make_node("QLinearConv", ["q", "xs", "xz", "w", "ws", "wz", "ys", "yz"], ["p"]),
        h.make_node("DequantizeLinear", ["p", "ys", "yz"], ["y"])], [
            raw("xs", 0.5), raw("xz", 103, np.uint8), raw("ws", [0.25, 0.5]), raw("wz", [0, 0], np.int8),
            raw("ys", 0.5), raw("yz", 93, np.uint8), raw("w", np.array([-9, 8, 2, 3]).reshape(2, 2, 1, 1), np.int8)]

    yield "3-quant-projection", 14, {"x": a}, [
        h.make_node("QuantizeLinear", ["x", "xs", "xz"], ["q"]),
        h.make_node("QLinearMatMul", ["q", "xs", "xz", "w", "ws", "wz", "ys", "yz"], ["proj"]),
        h.make_node("DequantizeLinear", ["proj", "ys", "yz"], ["y"])], [
            raw("xs", 0.5), raw("xz", 117, np.uint8), raw("ws", 0.25), raw("wz", 0, np.int8),
            raw("ys", 2), raw("yz", 93, np.uint8), raw("w", (np.arange(24) % 9 - 4).reshape(8, 3), np.int8)]

    yield "3-per-axis", 14, {"x": a.reshape(2, 2, 2)}, [
        h.make_node("QuantizeLinear", ["x", "s", "z"], ["q"], axis=-2),
        h.make_node("DequantizeLinear", ["q", "s", "z"], ["y"], axis=-2)], [
            raw("s", [0.25, 0.5]), raw("z", [-8, 4], np.int8)]

    image = np.arange(20, dtype=np.float32).reshape(1, 1, 4, 5) - 23
    prefix, key = chain(47)
    yield "4-reduce", 17, {"x": image}, [
        *prefix, h.make_node("ReduceMax", [key], ["y"], axes=[2, 3], keepdims=0)], []

    prefix, key = chain(120)
    for mode in ("nearest", "linear"):
        yield f"5-resize-{mode}", 17, {"x": image}, [
            *prefix, h.make_node("Resize", [key, "", "scales"], ["y"], mode=mode)], [
                raw("scales", [1, 1, 1.5, 1.4])]

    # Exercise both sides of a dimension boundary. A blanket epsilon would
    # incorrectly round up the scale one F32 step below the boundary.
    grid = np.arange(10 * 15, dtype=np.float32).reshape(1, 1, 10, 15)
    for label, target in (("below", 0), ("at", None), ("above", np.inf)):
        scales = np.array([7 / 10, 19 / 15], dtype=np.float32)
        if target is not None:
            scales = np.nextafter(scales, np.float32(target))
        yield f"5-resize-boundary-{label}", 17, {"x": grid}, [
            h.make_node("Resize", ["x", "", "s"], ["y"], mode="linear")], [
                raw("s", [1, 1, *scales])]

    for transform, nearest, width, out in (("asymmetric", "floor", 9, 3), ("asymmetric", "ceil", 9, 15),
                                           ("half_pixel", "round_prefer_floor", 18, 21)):
        line = np.arange(width, dtype=np.float32).reshape(1, 1, 1, width)
        yield f"5-nearest-{nearest}", 17, {"x": line}, [
            h.make_node("Resize", ["x", "", "s"], ["y"], mode="nearest", nearest_mode=nearest,
                        coordinate_transformation_mode=transform)], [raw("s", [1, 1, 1, out / width])]

    yield "5-nearest-round_prefer_floor-sizes", 17, {"x": np.arange(18, dtype=np.float32).reshape(1, 1, 1, 18)}, [
        h.make_node("Resize", ["x", "", "", "sizes"], ["y"], mode="nearest", nearest_mode="round_prefer_floor",
                    coordinate_transformation_mode="half_pixel")], [raw("sizes", [1, 1, 1, 21], np.int64)]

    prefix, key = chain(48)
    yield "6-mod", 17, {"x": image}, [
        *prefix, h.make_node("Cast", [key], ["xi"], to=T.INT64),
        h.make_node("Mod", ["xi", "divisor"], ["r"]),
        h.make_node("Cast", ["r"], ["y"], to=T.FLOAT)], [
            raw("divisor", [2, -3, 4, -5, 7], np.int64)]

    # Exercise both CLI input dtypes and an actual GEMM on the selected backend.
    feeds = {"ids": np.array([[1, 2, 55, 196]], np.int64), "x": features + np.arange(197, dtype=np.float32)[None, :, None]}
    yield "7-decoder", 14, feeds, [
        h.make_node("ReduceMax", ["x"], ["rows"], axes=[2], keepdims=0),
        h.make_node("Gather", ["rows", "ids"], ["tokens"], axis=1),
        h.make_node("Reshape", ["tokens", "dims"], ["v"]),
        h.make_node("MatMul", ["v", "w"], ["y"])], [
            raw("dims", [1, 4, 1], np.int64), raw("w", (np.arange(11331) % 13).reshape(1, -1))]


def half_pixel_floor_reference(image, ort_result):
    # Exact round_prefer_floor for half_pixel is ceil((x + 0.5) * width / out) - 1.
    # At x=17 this maps 14.5 to pixel 14. ORT 1.19.2 and 1.22.1 can choose 15
    # after F32 division. Require the same integer result from Marrow on all versions.
    width, out = image.shape[-1], 21
    indices = ((2 * np.arange(out) + 1) * width - 1) // (2 * out)
    exact = image[..., indices]
    if not np.array_equal(exact, ort_result):
        legacy = exact.copy()
        legacy[..., 17] = image[..., 15]
        np.testing.assert_array_equal(ort_result, legacy)
        print("ORT", ort.__version__, "chooses pixel 15 at x=17. Checking Marrow against exact pixel 14.")
    return exact


def invoke(*cmd):
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    if res.returncode:
        raise AssertionError((res.stderr or res.stdout)[:350].strip())
    return json.loads(res.stdout)


def run(runner, devices, tmp):
    info = invoke(runner, "--info")
    print("runner", info["version"], "devices", info["devices"], "onnxruntime", ort.__version__)
    backends = {"cpu": "marrow_cpu_mt", "metal": "marrow_metal", "cuda": "marrow_cuda",
                "accelerate": "Accelerate"}
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    failures = []
    cases = 0
    for name, opset, feeds, nodes, weights in fixtures():
        ir = 7 if opset == 14 else 8
        args = []
        inputs = []
        for key, data in feeds.items():
            inputs.append(h.make_tensor_value_info(key, h.np_dtype_to_tensor_dtype(data.dtype), data.shape))
            path = tmp / f"{key}.npy"
            np.save(path, data)
            args += ["--in", path]
        graph = h.make_graph(nodes, name, inputs, [h.make_tensor_value_info("y", T.FLOAT, None)], weights)
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", opset)], ir_version=ir)
        path = tmp / f"{name}.onnx"
        path.write_bytes(model.SerializeToString())
        expected = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"]).run(None, feeds)[0]
        if name.startswith("5-nearest-round_prefer_floor"):
            expected = half_pixel_floor_reference(feeds["x"], expected)
        try:
            inspection = invoke(runner, path, "--inspect", "--json")
            fields = ("status", "format", "ir_version", "opset", "nodes", "inputs", "outputs")
            if tuple(inspection[k] for k in fields) != ("ok", "onnx", ir, opset, len(nodes), len(inputs), 1):
                raise AssertionError(inspection)
        except (AssertionError, KeyError, ValueError) as exc:
            failures.append((name, "inspect"))
            print("FAIL", name, "inspect", str(exc)[:260])
            continue
        if name == "7-decoder" and "accelerate" not in info["devices"]:
            res = subprocess.run([runner, path, "--device", "accelerate", "--json"],
                                 capture_output=True, text=True, timeout=30)
            if res.returncode != 4 or "Accelerate unavailable" not in res.stdout + res.stderr:
                failures.append((name, "unavailable Accelerate"))
        for device in devices:
            dest = tmp / f"{name}-{device}.npy"
            try:
                result = invoke(runner, path, "--device", device, "--threads", "2", *args,
                                "--out", dest, "--warmup", "1", "--iters", "2", "--json")
                if device not in info["devices"] or result["device"] != device or result["backend"] != backends[device]:
                    raise AssertionError(result)
                actual = np.load(dest)
                if actual.shape != expected.shape:
                    raise AssertionError((actual.shape, expected.shape))
                np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6, equal_nan=False)
                print("PASS", name, device, result["backend"], actual.shape, flush=True)
                cases += 1
            except (AssertionError, KeyError, ValueError, OSError) as exc:
                failures.append((name, device))
                print("FAIL", name, device, str(exc)[:260])
    print("passed executions", cases, "failures", failures)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(sys.argv[1]).resolve(), sys.argv[2:] or ["cpu"], Path(tmp))
