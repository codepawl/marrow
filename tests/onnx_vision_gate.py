"""Parity and rejection tests for exported vision and decoder graphs (issue 17)."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnxruntime as ort
from onnx import TensorProto as T, helper as h, numpy_helper as nh


def fixtures():
    x = np.arange(12, dtype=np.float32).reshape(1, 1, 3, 4) - 8
    for shape in ((), (6831,)):
        mask = np.asarray(np.arange(np.prod(shape, dtype=int)) % 2 == 0, bool).reshape(shape)
        value = np.ones(shape or (2,), dtype=np.float32)
        yield f"bool_{mask.size}", value, [h.make_node("Where", ["cond", "x", "zero"], ["y"])], [
            nh.from_array(mask, "cond"), nh.from_array(np.array(0, np.float32), "zero")]
    for dtype, tp in [(np.uint8, T.UINT8), (np.int8, T.INT8)]:
        for typed in (True, False):
            vals = [0, 1, 255] if tp == T.UINT8 else [-128, 0, 127]
            bias = (h.make_tensor("b", tp, [3], vals) if typed else nh.from_array(np.array(vals, dtype), "b"))
            yield f"byte_{tp}_{typed}", np.ones(3, np.float32), [
                h.make_node("Cast", ["b"], ["f"], to=T.FLOAT), h.make_node("Add", ["x", "f"], ["y"])], [bias]
        for per_axis in (False, True):
            shape = (2, 3, 2)
            scale = np.array([0.25, 2, 0.5] if per_axis else 0.125, np.float32)
            zeros = np.array([3, 5, 1] if per_axis else 7, dtype)
            q = np.array(vals * 4, dtype).reshape(shape)
            yield f"dequant_{tp}_{per_axis}", np.ones(shape, np.float32), [
                h.make_node("DequantizeLinear", ["q", "scale", "zeros"], ["f"], axis=1),
                h.make_node("Add", ["x", "f"], ["y"])], [
                nh.from_array(q, "q"), nh.from_array(scale, "scale"), nh.from_array(zeros, "zeros")]
    for tp in (T.FLOAT16, T.BFLOAT16):
        values = np.array([1.0008, -0.33337, 2049, 4095.9], np.float32)
        yield f"round_{tp}", values, [
            h.make_node("Cast", ["small"], ["y"], to=T.FLOAT),
            h.make_node("Cast", ["x"], ["small"], to=tp)], []
    yield "late_cast", x, [
        h.make_node("Shape", ["half"], ["dims"]),
        h.make_node("Conv", ["half", "weights"], ["conv"]),
        h.make_node("Reshape", ["conv", "dims"], ["flat"]),
        h.make_node("Cast", ["flat"], ["y"], to=T.FLOAT),
        h.make_node("Cast", ["x"], ["half"], to=T.FLOAT16),
    ], [nh.from_array(np.array([[[[0.5]]]], np.float16), "weights")]
    yield "max_axes", x, [h.make_node("ReduceMax", ["x"], ["y"], axes=[-1, 2], keepdims=0)], []
    yield "max_all", x, [h.make_node("ReduceMax", ["x"], ["y"])], []
    yield "fmod", x + 0.25, [h.make_node("Mod", ["x", "divisor"], ["y"], fmod=1)], [
        nh.from_array(np.array([2, -3, 4, -5], np.float32), "divisor")]
    yield "mod", x, [
        h.make_node("Cast", ["x"], ["xi"], to=T.INT64),
        h.make_node("Mod", ["xi", "divisor"], ["r"]),
        h.make_node("Cast", ["r"], ["y"], to=T.FLOAT),
    ], [nh.from_array(np.array([2, -3, 4, -5], np.int64), "divisor")]
    for mode, transform in [("nearest", "asymmetric"), ("nearest", "half_pixel"),
                            ("linear", "align_corners"), ("linear", "half_pixel")]:
        attrs = {"mode": mode, "coordinate_transformation_mode": transform}
        if transform == "asymmetric":
            attrs["nearest_mode"] = "floor"
        for size in (True, False):
            arg = (np.array([1, 1, 5, 7], np.int64) if size else np.array([1, 1, 1.5, 2.25], np.float32))
            names = ["x", "", "", "arg"] if size else ["x", "", "arg"]
            yield f"{mode}_{transform}_{size}", x, [h.make_node("Resize", names, ["y"], **attrs)], [
                nh.from_array(arg, "arg")]


def graph_bytes(x, nodes, weights):
    graph = h.make_graph(nodes, "vision", [h.make_tensor_value_info("x", T.FLOAT, x.shape)],
                         [h.make_tensor_value_info("y", T.FLOAT, None)], weights)
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8).SerializeToString()


def run(runner, folder, devices):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    model, source, dest = [folder / name for name in ("model.onnx", "x.npy", "y.npy")]
    failures = []
    for name, x, nodes, weights in fixtures():
        raw = graph_bytes(x, nodes, weights)
        model.write_bytes(raw)
        np.save(source, x)
        session = ort.InferenceSession(raw, options, providers=["CPUExecutionProvider"])
        want = session.run(None, {"x": x})[0]
        if name.startswith("round_") and np.array_equal(want, x):
            raise AssertionError(f"Reference skipped the narrowing cast in {name}")
        for device in devices:
            dest.unlink(missing_ok=True)
            cmd = [runner, model, "--device", device, "--in", source, "--out", dest, "--json"]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
            try:
                assert res.returncode == 0, (res.stderr or res.stdout).strip()[:240]
                actual = np.load(dest)
                assert want.shape == actual.shape, (want.shape, actual.shape)
                np.testing.assert_allclose(actual, want, rtol=2e-5, atol=2e-6)
            except (AssertionError, OSError) as exc:
                print("FAIL", name, device, str(exc)[:260], flush=True)
                failures.append((name, device))
    x = np.ones(1, np.float32)
    cycle = [h.make_node("Add", ["x", "back"], ["y"]), h.make_node("Identity", ["y"], ["back"])]
    model.write_bytes(graph_bytes(x, cycle, []))
    res = subprocess.run([runner, model, "--inspect", "--json"], capture_output=True, timeout=10)
    if res.returncode == 0 or b"cycle" not in (res.stdout + res.stderr):
        failures.append(("cycle", "inspect"))
    print("cases", len(list(fixtures())) * len(devices) + 1, "failures", len(failures))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(sys.argv[1]).resolve(), Path(tmp), sys.argv[2:] or ["cpu"])
