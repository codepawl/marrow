"""Check CUDA prefill projections against NumPy FP64, including partial tiles.

uv run --no-project --with numpy python tests/cuda_prefill_tiles.py marrow_cuda_train_ops.cubin
"""

import argparse
import ctypes as c
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np


# M covers both sides of the 16 and 32 row boundaries. K and N include
# narrow projections, long accumulations and a wide feed-forward branch.
SHAPES = (
    (4, 32, 16), (7, 128, 48), (15, 32, 32), (16, 64, 64), (17, 96, 80),
    (31, 128, 512), (32, 512, 512), (33, 1280, 512), (65, 512, 1280),
    (96, 1024, 2048), (113, 3072, 1024), (127, 1024, 3072), (128, 32, 4096),
)


def run_case(call, rng, kernel, dtype, m, n, k, residual):
    x = (rng.standard_normal((m, k)) / np.sqrt(k)).astype(dtype)
    w = rng.standard_normal((n, k)).astype(dtype)
    bias = rng.standard_normal((m, n)).astype(np.float32)
    reference = x.astype(np.float64) @ w.T.astype(np.float64)
    if residual:
        reference += bias

    # Leave a full extra tile at the end to catch writes by inactive rows.
    guard = np.float32(-127.625)
    output = np.full((m + 33, n), guard, dtype=np.float32)
    output[1:m + 1] = bias
    with ExitStack() as stack:
        params = []
        for host in (x, w, output):
            device = c.c_uint64()
            size = c.c_size_t(host.nbytes)
            call("cuMemAlloc_v2", c.byref(device), size)
            stack.callback(call, "cuMemFree_v2", device)
            call("cuMemcpyHtoD_v2", device, c.c_void_p(host.ctypes.data), size)
            params.append(device)
        allocation = params[2]
        params[2] = c.c_uint64(allocation.value + output.strides[0])
        params.extend((c.c_uint32(m), c.c_uint32(n), c.c_uint32(k), c.c_int32(residual)))
        args = (c.c_void_p * len(params))(*(c.addressof(v) for v in params))
        rows = 16 if dtype is np.float16 else 32
        call("cuLaunchKernel", kernel, n // 32, (m + rows - 1) // rows, 1,
             rows * 4, 1, 1, 0, None, args, None)
        call("cuCtxSynchronize")
        call("cuMemcpyDtoH_v2", c.c_void_p(output.ctypes.data), allocation, c.c_size_t(output.nbytes))

    case = f"{dtype.__name__} {m=} {n=} {k=} {residual=}"
    np.testing.assert_array_equal(output[0], guard, err_msg=case)
    np.testing.assert_array_equal(output[m + 1:], guard, err_msg=case)
    actual = output[1:m + 1]
    np.testing.assert_allclose(actual, reference, rtol=2e-5, atol=2e-5, err_msg=case)
    return float(np.abs(actual - reference).max())


def check(cubin):
    driver = c.WinDLL("nvcuda.dll") if sys.platform == "win32" else c.CDLL("libcuda.so.1")

    def call(name, *args):
        status = getattr(driver, name)(*args)
        if status:
            raise RuntimeError(name, status)

    rng = np.random.default_rng(118)
    context = c.c_void_p()
    module = c.c_void_p()
    major = c.c_int()
    call("cuInit", 0)
    call("cuDeviceGetAttribute", c.byref(major), 75, 0)  # COMPUTE_CAPABILITY_MAJOR
    with ExitStack() as stack:
        call("cuDevicePrimaryCtxRetain", c.byref(context), 0)
        stack.callback(call, "cuDevicePrimaryCtxRelease_v2", 0)
        call("cuCtxSetCurrent", context)
        call("cuModuleLoadData", c.byref(module), cubin.read_bytes())
        stack.callback(call, "cuModuleUnload", module)
        for name, dtype in ((b"t_prefill_f32", np.float32), (b"t_prefill_f16", np.float16)):
            if dtype is np.float16 and major.value < 8:
                print("SKIP t_prefill_f16 requires SM80 or newer")
                continue
            kernel = c.c_void_p()
            call("cuModuleGetFunction", c.byref(kernel), module, name)
            errors = [
                run_case(call, rng, kernel, dtype, m, n, k, residual)
                for m, n, k in SHAPES
                for residual in (False, True)
            ]
            print(f"PASS {name.decode()} cases={len(errors)} max_error={max(errors):.9g}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cubin", type=Path)
    check(parser.parse_args().cubin)
