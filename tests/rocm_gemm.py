"""Exercise the optional ROCm host-tensor provider. Use --require-gpu on AMD hosts."""
from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from onnx import TensorProto, helper, numpy_helper


def execute(*cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    result = json.loads(proc.stdout or proc.stderr)
    return proc.returncode, result


def test(runner, root, require_gpu, pt2):
    info_rc, info = execute(runner, "--info")
    doctor_rc, doctor = execute(runner, "doctor", "--json")
    assert info_rc == doctor_rc == 0
    gpu = "rocm" in info["devices"]
    assert gpu == doctor["rocm"]
    rng = np.random.default_rng(1729)
    m, n, k = 13, 17, 37
    lhs = rng.standard_normal((m, k), np.float32)
    rhs = rng.standard_normal((k, n), np.float32)
    bias = rng.standard_normal(n, np.float32)
    want = 0.75 * (lhs @ rhs) + 0.5 * bias
    model, source, out = [root / f for f in ("gemm.onnx", "input.npy", "out.npy")]
    cmd = [runner, model, "--in", source, "--out", out, "--warmup", "1", "--iters", "2", "--json"]

    def compare(expected, calls):
        for device in ["cpu", "rocm"]:
            out.unlink(missing_ok=True)
            rc, result = execute(*cmd, "--device", device)
            if device == "rocm" and not gpu:
                assert rc == 4 and "ROCm unavailable" in result["message"] and not out.exists(), result
                continue
            assert rc == 0 and result["device"] == device, result
            assert result["rocm_gemm_calls"] == (3 * calls if device == "rocm" else 0), result
            np.testing.assert_allclose(np.load(out), expected, rtol=2e-5, atol=2e-5)

    for ta, tb in ((0, 0), (0, 1), (1, 0), (1, 1)):
        x, w = (lhs.T if ta else lhs), (rhs.T if tb else rhs)
        np.save(source, np.ascontiguousarray(x))
        node = helper.make_node("Gemm", ["a", "b", "bias"], ["y"], transA=ta, transB=tb, alpha=0.75, beta=0.5)
        graph = helper.make_graph([node], "gemm", [helper.make_tensor_value_info("a", TensorProto.FLOAT, x.shape)],
                                  [helper.make_tensor_value_info("y", TensorProto.FLOAT, want.shape)],
                                  [numpy_helper.from_array(w, "b"), numpy_helper.from_array(bias, "bias")])
        model.write_bytes(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)],
                                            ir_version=8).SerializeToString())
        compare(want, 1)

    # Growing outputs, changing inner dimensions and repeated reuse in one session.
    x = np.ascontiguousarray(lhs)
    np.save(source, x)
    wide = rng.standard_normal((n, 61), np.float32) * 0.1
    nodes = [helper.make_node("Gemm", ["a", "b"], ["hidden"]),
             helper.make_node("Gemm", ["hidden", "w"], ["y"])]
    expected = (x @ rhs) @ wide
    graph = helper.make_graph(nodes, "chain", [helper.make_tensor_value_info("a", TensorProto.FLOAT, x.shape)],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, expected.shape)],
                              [numpy_helper.from_array(rhs, "b"), numpy_helper.from_array(wide, "w")])
    model.write_bytes(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)],
                                        ir_version=8).SerializeToString())
    compare(expected, 2)
    if pt2:
        import torch

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        from marrow_export import export_module_to_pt2

        linear = torch.nn.Linear(k, n).eval()
        with torch.no_grad():
            linear.weight.copy_(torch.from_numpy(rhs.T))
            linear.bias.copy_(torch.from_numpy(bias))
        archive = root / "linear.pt2"
        export_module_to_pt2(linear, (torch.from_numpy(x),), archive)
        cmd[1] = archive
        compare(x @ rhs + bias, 1)
        cmd[1] = model
        print("PASS .pt2 linear reference and device selection")
    if not gpu:
        if require_gpu:
            raise RuntimeError("AMD GPU with HIP and rocBLAS required")
        print("PASS CPU reference and ROCm unavailable path. AMD execution untested.")
        return
    # Reject a graph with no offload. A CPU-only result cannot be reported as an AMD run.
    graph = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "relu",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, x.shape)],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, x.shape)])
    model.write_bytes(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)],
                                        ir_version=8).SerializeToString())
    out.unlink(missing_ok=True)
    rc, result = execute(*cmd, "--device", "rocm")
    assert rc == 7 and "no ROCm-compatible" in result["message"] and not out.exists(), result
    print("PASS ROCm SGEMM on four transpose cases and two chained GEMMs with CPU-only rejection")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--pt2", action="store_true", help="Also exercise a PyTorch export. Requires torch.")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        test(args.runner.resolve(), Path(temp), args.require_gpu, args.pt2)
