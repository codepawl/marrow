"""Check CUDA KV prefill and decode against NumPy attention, RMS normalization and RoPE.

uv run --no-project --with numpy python tests/cuda_kv_prefill.py build/marrow_cuda_train_ops.cubin
"""

import argparse
import ctypes as c
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np


# Sequence length, cached prefix, query heads, KV heads. Exercise a partial
# final tile, both sides of exact tile boundaries and several GQA ratios.
CASES = (
    (16, 0, 8, 2), (17, 15, 4, 4),
    (31, 3, 6, 2), (32, 0, 4, 1), (33, 31, 8, 2),
    (63, 0, 8, 4), (64, 7, 4, 4), (65, 32, 8, 2),
    (113, 0, 16, 8), (127, 1, 4, 1), (128, 0, 8, 2),
    (129, 63, 6, 2), (241, 0, 16, 8), (255, 17, 4, 2),
    (256, 0, 4, 4), (257, 129, 8, 2),
    (512, 0, 4, 2), (1024, 17, 2, 1),
)


def reference(query, keys, values, prefix, scale):
    # Inputs are head-major. Expand GQA heads explicitly, keeping only the
    # initialized KV cache. Query i attends to positions 0 through prefix + i.
    heads, seq, _ = query.shape
    group = heads // keys.shape[0]
    live = prefix + seq
    k = np.repeat(keys[:, :live].astype(np.float32), group, axis=0)
    v = np.repeat(values[:, :live].astype(np.float32), group, axis=0)
    scores = (query @ k.transpose(0, 2, 1)) * scale
    future = np.arange(live)[None, :] > prefix + np.arange(seq)[:, None]
    scores[:, future] = -np.inf
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    return (probs @ v).transpose(1, 0, 2)


def upload(call, stack, host):
    device = c.c_uint64()
    size = c.c_size_t(host.nbytes)
    call("cuMemAlloc_v2", c.byref(device), size)
    stack.callback(call, "cuMemFree_v2", device)
    call("cuMemcpyHtoD_v2", device, c.c_void_p(host.ctypes.data), size)
    return device


def execute(call, kernel, params, grid_x, grid_y, threads=128):
    args = (c.c_void_p * len(params))(*(c.addressof(p) for p in params))
    call("cuLaunchKernel", kernel, grid_x, grid_y, 1, threads, 1, 1, 0, None, args, None)
    call("cuCtxSynchronize")


def launch(call, kernel, query, keys, values, output, prefix, scale, skip=0):
    heads, seq, dim = query.shape
    kv_heads, capacity, _ = keys.shape
    with ExitStack() as stack:
        params = [upload(call, stack, host) for host in (query, keys, values, output)]
        # Advance the kernel pointer past the guard row, leaving the original
        # device allocation available for checking the complete output.
        allocation = params[3]
        params[3] = c.c_uint64(allocation.value + output.strides[0])
        params.extend(c.c_uint64(x) for x in (heads, kv_heads, seq, dim, prefix, capacity))
        params.append(c.c_float(scale))
        execute(call, kernel, params, heads * ((seq - skip + 63) // 64), 1)
        call("cuMemcpyDtoH_v2", c.c_void_p(output.ctypes.data), allocation, c.c_size_t(output.nbytes))


def run_case(call, kernel, rng, dim, seq, prefix, heads, kv_heads, half_out, half_in, both):
    live = prefix + seq
    capacity = live if seq in (32, 65, 128) else live + 37
    query = rng.standard_normal((heads, seq, dim), dtype=np.float32)
    keys = np.full((kv_heads, capacity, dim), np.nan, dtype=np.float16)
    values = np.full_like(keys, np.nan)
    for cache in (keys, values):
        cache[:, :live] = rng.standard_normal((kv_heads, live, dim), dtype=np.float32)
    # A non-default scale catches hard-coded 1/sqrt(dim) in the kernel.
    scale = np.float32((0.75 if prefix else 1.0) / np.sqrt(dim))
    expected = reference(query, keys, values, prefix, scale)
    guard = np.float32(-113.25)
    output = np.full((1 + seq + 64, heads, dim), guard, dtype=np.float32)
    actual = output[1:seq + 1]
    actual.fill(np.nan)
    launch(call, kernel, query, keys, values, output, prefix, scale)

    case = f"{dim=} {seq=} {prefix=} {heads=} {kv_heads=} {capacity=}"
    np.testing.assert_array_equal(output[0], guard, err_msg=case)
    np.testing.assert_array_equal(output[seq + 1:], guard, err_msg=case)
    # Tensor Cores round Q and unnormalized softmax probabilities to FP16.
    # The oracle keeps both in FP32. Check every component and the RMS error.
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1.5e-3, equal_nan=False, err_msg=case)
    rounded = np.full(output.shape, guard, dtype=np.float16)
    rounded[1:seq + 1].fill(np.nan)
    launch(call, half_out, query, keys, values, rounded, prefix, scale)
    np.testing.assert_array_equal(rounded, output.astype(np.float16), err_msg=case)
    # Round Q at the earlier store and check both FP32 and FP16 outputs.
    for entry, target in ((half_in, output), (both, rounded)):
        check = np.full_like(target, guard)
        check[1:seq + 1].fill(np.nan)
        launch(call, entry, query.astype(np.float16), keys, values, check, prefix, scale)
        np.testing.assert_array_equal(check, target, err_msg=case)
    if seq >= 256:
        skip = seq - (64 + seq % 64)
        for entry, source in ((half_out, query), (both, query.astype(np.float16))):
            partial = np.full_like(rounded, guard)
            launch(call, entry, source, keys, values, partial, prefix, scale, skip)
            np.testing.assert_array_equal(partial[:skip + 1], guard, err_msg=case)
            np.testing.assert_array_equal(partial[skip + 1:], rounded[skip + 1:], err_msg=case)
    error = actual - expected
    rms = float(np.sqrt(np.mean(error ** 2)))
    if rms > 3e-4:
        raise AssertionError(f"{case} {rms=}")
    return float(np.abs(error).max()), rms


def norm_rope(x, weight, eps, angles, mscale):
    # FP64 reference with split-half complex rotation. Use the actual FP32
    # phase argument so long-prefix tests measure sin/cos and normalization.
    data = x.astype(np.float64)
    rms = np.sqrt((data ** 2).mean(axis=-1, keepdims=True) + float(eps))
    real, imag = np.split(data / rms * weight, 2, axis=-1)
    phase = np.exp(1j * angles.astype(np.float64)) * float(mscale)
    rotated = (real + 1j * imag) * phase[:, None, :]
    return np.concatenate((rotated.real, rotated.imag), axis=-1).transpose(1, 0, 2)


def launch_norm(call, kernel, inputs, buffers, offset, freq, mscale, weights, eps, packed, device_pos, angles=None):
    seq, heads, dim = inputs[0].shape
    kv_heads = inputs[1].shape[1]
    capacity = (buffers[1].shape[0] - 8) // kv_heads
    with ExitStack() as stack:
        sources = (np.concatenate(inputs, axis=1),) if packed else inputs
        params = [upload(call, stack, x) for x in sources]
        allocations = [upload(call, stack, x) for x in buffers]
        for device, host in zip(allocations, buffers):
            params.append(c.c_uint64(device.value + 4 * host.strides[0]))
        if device_pos:
            pos = upload(call, stack, np.array([offset], dtype=np.uint64))
            params.extend(c.c_uint64(v) for v in (heads, kv_heads, dim))
            params.extend((pos, c.c_uint64(capacity)))
        else:
            params.extend(c.c_uint64(v) for v in (seq, heads, kv_heads, dim, offset, capacity))
        frequencies = upload(call, stack, freq)
        if angles is not None:
            table = upload(call, stack, np.full((seq, dim), np.nan, dtype=np.float32))
            execute(call, angles, [table, frequencies, c.c_uint64(dim), c.c_uint64(offset),
                                   c.c_float(mscale)], seq, 1, dim // 2)
            frequencies = table
        params.extend((frequencies, c.c_float(mscale)))
        params.extend(upload(call, stack, x) for x in weights)
        params.append(c.c_float(eps))
        execute(call, kernel, params, (seq + 3) // 4, heads + kv_heads, 32 if device_pos else 128)
        for device, host in zip(allocations, buffers):
            call("cuMemcpyDtoH_v2", c.c_void_p(host.ctypes.data), device, c.c_size_t(host.nbytes))


def run_norm_case(call, kernel, rng, dim, seq, offset, heads, kv_heads, packed=False, device_pos=False, variants=()):
    capacity = offset + seq + (0 if seq in (32, 65, 128) else 11)
    eps = np.float32(1e-6 if offset else 1e-5)
    mscale = np.float32(1.125 if offset else 1.0)
    freq = np.geomspace(1.0, 0.00017, dim // 2, dtype=np.float32)
    angles = np.arange(offset, offset + seq, dtype=np.float32)[:, None] * freq
    qw, kw = rng.uniform(-1.5, 1.5, size=(2, dim)).astype(np.float32)
    q = rng.standard_normal((seq, heads, dim), dtype=np.float32)
    k = rng.standard_normal((seq, kv_heads, dim), dtype=np.float32)
    v = rng.standard_normal(k.shape, dtype=np.float32)
    if seq >= 3:
        for rows in (q, k):
            rows[1, 0].fill(0)
            rows[2, 0] *= np.sqrt(eps)
    # The value path must preserve signed zero and round ties to even.
    v[0, 0, :4] = (-0.0, 1 + 2**-11, 1 + 3 * 2**-11, -2**-24)
    expected_q = norm_rope(q, qw, eps, angles, mscale)
    expected_k = norm_rope(k, kw, eps, angles, mscale)
    expected_v = v.transpose(1, 0, 2).astype(np.float16)

    # Each flat allocation has four guard rows on either side. The kernel
    # writes head-major Q and only the new positions of each KV head.
    def guarded(nheads, length, dtype, start):
        store = rng.standard_normal((nheads * length + 8, dim), dtype=np.float32).astype(dtype)
        content = store[4:-4].reshape(nheads, length, dim)
        active = content[:, start:start + seq]
        active.fill(np.nan)
        return store, active, store.copy()

    outputs = [guarded(heads, seq, np.float32, 0),
               guarded(kv_heads, capacity, np.float16, offset),
               guarded(kv_heads, capacity, np.float16, offset)]
    buffers, active, originals = zip(*outputs)
    launch_norm(call, kernel, (q, k, v), buffers, offset, freq, mscale, (qw, kw), eps, packed, device_pos)
    case = f"{dim=} {seq=} {offset=} {heads=} {kv_heads=} {capacity=}"
    for store, original in zip(buffers, originals):
        keep = ~np.isnan(original)
        np.testing.assert_array_equal(store[keep].view(np.uint8), original[keep].view(np.uint8), err_msg=case)

    for entry, table in variants:
        probe = [store.astype(np.float16 if i == 0 else store.dtype)
                 for i, store in enumerate(originals)]
        launch_norm(call, entry, (q, k, v), probe, offset, freq, mscale, (qw, kw), eps, True, False, table)
        for got, ref in zip(probe, buffers):
            expected = ref.astype(got.dtype).view(np.uint8)
            np.testing.assert_array_equal(got.view(np.uint8), expected, err_msg=case)
    actual_q, actual_k, actual_v = active
    np.testing.assert_allclose(actual_q, expected_q, rtol=1e-6, atol=2e-6, equal_nan=False, err_msg=case)
    np.testing.assert_array_equal(actual_v.view(np.uint16), expected_v.view(np.uint16), err_msg=case)
    # Allow half a binary16 spacing for round-to-nearest plus the FP32
    # arithmetic tolerance. An absolute floor covers cancellation near zero.
    spacing = np.spacing(np.abs(expected_k).astype(np.float16)).astype(np.float64)
    limit = spacing * 0.5 + 2e-6 + 1e-6 * np.abs(expected_k)
    key_error = np.abs(actual_k - expected_k)
    if not np.all(key_error <= limit):
        raise AssertionError(f"{case} K exceeded tolerance by {np.max(key_error - limit)}")
    return float(np.abs(actual_q - expected_q).max()), float(key_error.max())


# Active length includes the query's own KV entry. Short cases leave idle
# warps, while long prefixes require many updates of each online softmax.
DECODE_LENGTHS = (
    1, 2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65,
    113, 127, 128, 129, 241, 255, 256, 257, 1009, 1024, 1025, 2049,
)


def decode_reference(query, keys, values, live, scale):
    # Direct FP64 softmax per query head, with no split into warp strips.
    group = query.shape[0] // keys.shape[0]
    expected = np.empty(query.shape, dtype=np.float64)
    for head, q in enumerate(query.astype(np.float64)):
        k = keys[head // group, :live].astype(np.float64)
        v = values[head // group, :live].astype(np.float64)
        logits = (k @ q) * float(scale)
        weights = np.exp(logits - logits.max())
        expected[head] = (weights / weights.sum()) @ v
    return expected


def run_decode_case(call, kernel, rng, live, heads, kv_heads, merge=None):
    dim = 128
    capacity = live if live in (16, 128, 1024) else live + 29
    scale = np.float32((1.0 if live % 2 else 0.875) / np.sqrt(dim))
    query = rng.standard_normal((heads, dim), dtype=np.float32)
    keys = np.full((kv_heads, capacity, dim), np.nan, dtype=np.float16)
    values = np.full_like(keys, np.nan)
    for cache in (keys, values):
        cache[:, :live] = rng.standard_normal((kv_heads, live, dim), dtype=np.float32)
    # Exercise a uniform softmax and a late change of maximum in the same launch.
    query[-1].fill(0)
    keys[0, live - 1] = query[0]
    expected = decode_reference(query, keys, values, live, scale)
    position = np.array([live - 1], dtype=np.uint64)
    output = np.full((heads + 2, dim), -110.5, dtype=np.float32)
    actual = output[1:-1]
    actual.fill(np.nan)

    with ExitStack() as stack:
        inputs = (query, keys, values, position)
        pointers = [upload(call, stack, x) for x in inputs]
        allocation = upload(call, stack, output)
        dest = c.c_uint64(allocation.value + output.strides[0])
        params = [*pointers[:3], dest, c.c_uint64(heads), c.c_uint64(kv_heads),
                  c.c_uint64(dim), pointers[3], c.c_uint64(capacity), c.c_float(scale)]
        if merge is None:
            execute(call, kernel, params, heads, 1, threads=512)
        else:
            guarded = np.full((heads * 8 + 2, 132), -110.5, dtype=np.float32)
            scratch = upload(call, stack, guarded)
            params[3] = c.c_uint64(scratch.value + guarded.strides[0])
            execute(call, kernel, params, heads, 8, threads=512)
            execute(call, merge, [params[3], dest], heads, 1)
            call("cuMemcpyDtoH_v2", c.c_void_p(guarded.ctypes.data), scratch, c.c_size_t(guarded.nbytes))
            np.testing.assert_array_equal(guarded[[0, -1]], -110.5)
            # Run the single-head path with identical K/V rows. Check the actual
            # FP32 split results, including the maxima and denominators, before
            # the merge can hide a different fused multiply-add rounding order.
            if heads == 2 * kv_heads:
                repeated = [np.repeat(cache, 2, axis=0) for cache in (keys, values)]
                reference = np.full_like(guarded, -110.5)
                storage = upload(call, stack, reference)
                alternate = params.copy()
                alternate[1:3] = [upload(call, stack, x) for x in repeated]
                alternate[3] = c.c_uint64(storage.value + reference.strides[0])
                alternate[5] = c.c_uint64(heads)
                execute(call, kernel, alternate, heads, 8, threads=512)
                call("cuMemcpyDtoH_v2", c.c_void_p(reference.ctypes.data), storage, c.c_size_t(reference.nbytes))
                np.testing.assert_array_equal(guarded.view(np.uint32), reference.view(np.uint32),
                                              err_msg=f"{live=} {heads=} {kv_heads=}")
        call("cuMemcpyDtoH_v2", c.c_void_p(output.ctypes.data), allocation, c.c_size_t(output.nbytes))
        case = f"{live=} {heads=} {kv_heads=} {capacity=}"
        for host, device in zip(inputs, pointers):
            after = np.empty_like(host)
            call("cuMemcpyDtoH_v2", c.c_void_p(after.ctypes.data), device, c.c_size_t(host.nbytes))
            np.testing.assert_array_equal(host.view(np.uint8), after.view(np.uint8), err_msg=case)

    np.testing.assert_array_equal(output[[0, -1]], -110.5, err_msg=case)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=4e-6, equal_nan=False, err_msg=case)
    return float(np.abs(actual - expected).max())


def check_norm_cast(call, kernel, original, rng, seq, dim):
    x = rng.standard_normal((seq, dim), dtype=np.float32)
    w = rng.uniform(-1.5, 1.5, size=dim).astype(np.float32)
    eps = np.float32(1e-6)
    x[0] = 0
    x[1] *= np.sqrt(eps)
    x[2, 0] = 100.0
    baseline = np.full_like(x, np.nan)
    guard = np.float16(-113.25)
    output = np.full((seq + 2, dim), guard, dtype=np.float16)
    output[1:-1].fill(np.nan)
    with ExitStack() as stack:
        source = upload(call, stack, x)
        scale = upload(call, stack, w)
        old = upload(call, stack, baseline)
        sums = upload(call, stack, np.zeros(seq, dtype=np.float32))
        execute(call, original, [source, scale, old, sums, c.c_uint64(seq),
                                  c.c_uint64(dim), c.c_float(eps)], seq, 1, 256)
        call("cuMemcpyDtoH_v2", c.c_void_p(baseline.ctypes.data), old, c.c_size_t(baseline.nbytes))
        allocation = upload(call, stack, output)
        dest = c.c_uint64(allocation.value + output.strides[0])
        execute(call, kernel, [source, scale, dest, c.c_uint64(dim), c.c_float(eps)], seq, 1, 256)
        call("cuMemcpyDtoH_v2", c.c_void_p(output.ctypes.data), allocation, c.c_size_t(output.nbytes))
    np.testing.assert_array_equal(output[[0, -1]], guard)
    np.testing.assert_array_equal(np.isfinite(output), True)
    np.testing.assert_array_equal(output[1:-1].view(np.uint16), baseline.astype(np.float16).view(np.uint16),
                                  err_msg=f"RMSNorm + cast {seq=} {dim=}")


def check_packed_swiglu(call, kernel, rng, seq, hidden):
    # A partial last vector block and a row-dependent offset catch a
    # flattened split at seq * hidden instead of a split within each row.
    pair = rng.standard_normal((seq, 2, hidden), dtype=np.float32)
    pair[0, 0, :8] = (0, -0., 12, -12, 1, -1, 0.125, -0.125)
    gate = pair[:, 0].astype(np.float64)
    reference = gate / (1.0 + np.exp(-gate)) * pair[:, 1]
    guard = np.float16(-113.25)
    output = np.full((seq + 2, hidden), guard, dtype=np.float16)
    output[1:-1].fill(np.nan)
    with ExitStack() as stack:
        src = upload(call, stack, pair)
        allocation = upload(call, stack, output)
        dest = c.c_uint64(allocation.value + output.strides[0])
        width = hidden // 4
        execute(call, kernel, [src, dest, c.c_uint32(width)], (width + 255) // 256, seq, 256)
        call("cuMemcpyDtoH_v2", c.c_void_p(output.ctypes.data), allocation, c.c_size_t(output.nbytes))
    np.testing.assert_array_equal(output[[0, -1]], guard)
    error = np.abs(output[1:-1] - reference)
    spacing = np.spacing(np.abs(reference).astype(np.float16)).astype(np.float64)
    limit = spacing * 0.5 + 1e-6 * np.abs(reference)
    if not np.all(error <= limit):
        raise AssertionError(f"packed SwiGLU {seq=} {hidden=} max_excess={np.max(error - limit)}")
    return float(error.max())


def check_turing_gate(call, kernel, rng, rows, dim, hidden):
    # Exercise both shared buffers, a partially reused panel and the exact
    # Qwen3 shape. The reference keeps both projections in FP32.
    x = rng.standard_normal((rows, dim), dtype=np.float32).astype(np.float16)
    w = rng.standard_normal((2 * hidden, dim), dtype=np.float32)
    w = (w / np.sqrt(np.float32(dim))).astype(np.float16)
    x[0].fill(0)
    proj = x.astype(np.float32) @ w.astype(np.float32).T
    gate, up = np.split(proj, 2, axis=1)
    expected = (gate / (1.0 + np.exp(-gate))) * up
    guard = np.float16(-73.25)
    result = np.full((rows + 2, hidden), guard, dtype=np.float16)
    result[1:-1].fill(np.nan)
    with ExitStack() as stack:
        allocation = upload(call, stack, result)
        params = [upload(call, stack, x), upload(call, stack, w),
                  c.c_uint64(allocation.value + result.strides[0]), c.c_uint32(dim), c.c_uint32(hidden)]
        execute(call, kernel, params, hidden // 64, rows // 128)
        call("cuMemcpyDtoH_v2", c.c_void_p(result.ctypes.data), allocation, c.c_size_t(result.nbytes))
    np.testing.assert_array_equal(result[[0, -1]], guard)
    actual = result[1:-1].astype(np.float32)
    np.testing.assert_allclose(actual, expected, rtol=6e-4, atol=2e-5)
    return float(np.sqrt(np.mean(np.square(actual - expected))))


def check_turing_qkv(call, kernel, reference, rng, seq, width, heads, kv_heads, offset):
    # Use exactly representable products and sums to check the same RMSNorm
    # reduction and RoPE rounding as the packed projection, bit for bit.
    dim = 128
    capacity = seq + offset + 11
    x = rng.integers(-8, 9, size=(seq, width)).astype(np.float16) / np.float16(8)
    x[1].fill(0)
    nheads = heads + 2 * kv_heads
    w = rng.integers(-8, 9, size=(nheads * dim, width)).astype(np.float16) / np.float16(32)
    packed = x.astype(np.float32) @ w.astype(np.float32).T
    table = rng.standard_normal((seq, dim), dtype=np.float32)
    qw, kw = rng.standard_normal((2, dim), dtype=np.float32)
    buffers = [np.full((n + 8, dim), -73.25, dtype=np.float16)
               for n in (heads * seq, kv_heads * capacity, kv_heads * capacity)]
    for b, start, count in zip(buffers, (0, offset, offset), (heads, kv_heads, kv_heads)):
        b[4:-4].reshape(count, -1, dim)[:, start:start + seq].fill(np.nan)
    with ExitStack() as stack:
        angles = upload(call, stack, table)
        norm = [upload(call, stack, qw), upload(call, stack, kw), c.c_float(1e-6)]

        def compute(fn, prefix, shape, suffix, gx, gy):
            targets = [upload(call, stack, b) for b in buffers]
            pointers = [c.c_uint64(p.value + 4 * b.strides[0]) for p, b in zip(targets, buffers)]
            execute(call, fn, prefix + pointers + shape + [angles] + suffix + norm, gx, gy)
            result = [np.empty_like(b) for b in buffers]
            for b, p in zip(result, targets):
                call("cuMemcpyDtoH_v2", c.c_void_p(b.ctypes.data), p, c.c_size_t(b.nbytes))
                assert np.isfinite(b).all()
            return result

        dims = [c.c_uint64(n) for n in (seq, heads, kv_heads, dim, offset, capacity)]
        expected = compute(reference, [upload(call, stack, packed)], dims,
                           [c.c_float(1.0)], seq // 4, heads + kv_heads)
        dims = [c.c_uint32(n) for n in (width, seq, heads, kv_heads, offset, capacity)]
        actual = compute(kernel, [upload(call, stack, x), upload(call, stack, w)],
                         dims, [], nheads, seq // 128)
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a.view(np.uint16), b.view(np.uint16))


def check_decode_projections(call, module):
    # Exact binary products isolate tail handling from summation order.
    rng = np.random.default_rng(241)
    rows, q, kv = 2, 17, 9

    def run(name, inputs, outputs, shape, blocks):
        kernel = c.c_void_p()
        call("cuModuleGetFunction", c.byref(kernel), module, name)
        with ExitStack() as stack:
            args = [upload(call, stack, a) for a in inputs]
            targets = [upload(call, stack, a) for a in outputs]
            execute(call, kernel, args + targets + shape, blocks, rows)
            for dst, src in zip(outputs, targets):
                call("cuMemcpyDtoH_v2", c.c_void_p(dst.ctypes.data), src, c.c_size_t(dst.nbytes))

    def empty(n):
        return np.full((rows, n), np.nan, dtype=np.float32)

    widths = (8, 248, 256, 264, 768, 1024, 1032, 2048, 3072)
    for width in widths:
        x = rng.integers(-4, 5, (rows, width)).astype(np.float32) / np.float32(8)
        weights = [rng.integers(-4, 5, (n, width)).astype(np.float16) / np.float16(32)
                   for n in (q, kv, kv)]
        expected = [x @ w.astype(np.float32).T for w in weights]
        for add in (0, 1):
            dest = np.ones((rows, q), dtype=np.float32) if add else empty(q)
            shape = [c.c_uint64(q), c.c_uint64(width), c.c_int32(add)]
            run(b"t_gemv_f16w_f32", [x, weights[0]], [dest], shape, (q + 7) // 8)
            np.testing.assert_array_equal(dest, expected[0] + add)

        outputs = [empty(n) for n in (q, kv, kv)]
        shape = [c.c_uint64(n) for n in (q, width, kv)]
        run(b"t_gemv_qkv_f16w_f32", [x, *weights], outputs, shape, (q + 2 * kv + 3) // 4)
        for actual, target in zip(outputs, expected):
            np.testing.assert_array_equal(actual, target)

        dest = empty(kv)
        shape = [c.c_uint64(kv), c.c_uint64(width)]
        run(b"t_gemv_swiglu_f16w_f32", [x, *weights[1:]], [dest], shape, (kv + 3) // 4)
        gate, up = expected[1:]
        np.testing.assert_allclose(dest, gate / (1 + np.exp(-gate)) * up, rtol=1e-6, atol=1e-7)
    print(f"PASS FP16 decode projections cases={4 * len(widths)}")


def check(cubin):
    driver = c.WinDLL("nvcuda.dll") if sys.platform == "win32" else c.CDLL("libcuda.so.1")

    def call(name, *args):
        status = getattr(driver, name)(*args)
        if status:
            raise RuntimeError(name, status)

    call("cuInit", 0)
    major, minor = c.c_int(), c.c_int()
    call("cuDeviceGetAttribute", c.byref(major), 75, 0)
    call("cuDeviceGetAttribute", c.byref(minor), 76, 0)
    if (major.value, minor.value) < (7, 5):
        print("SKIP CUDA KV prefill checks require SM75 or newer")
        return

    rng = np.random.default_rng(330)
    context = c.c_void_p()
    module = c.c_void_p()
    kernel = c.c_void_p()
    with ExitStack() as stack:
        call("cuDevicePrimaryCtxRetain", c.byref(context), 0)
        stack.callback(call, "cuDevicePrimaryCtxRelease_v2", 0)
        call("cuCtxSetCurrent", context)
        call("cuModuleLoadData", c.byref(module), cubin.read_bytes())
        stack.callback(call, "cuModuleUnload", module)
        half_out = c.c_void_p()
        call("cuModuleGetFunction", c.byref(half_out), module, b"t_kv_flash_attn2_halfout")
        half_in = c.c_void_p()
        both = c.c_void_p()
        call("cuModuleGetFunction", c.byref(half_in), module, b"t_kv_flash_q16")
        call("cuModuleGetFunction", c.byref(both), module, b"t_kv_flash_q16_halfout")
        call("cuModuleGetFunction", c.byref(kernel), module, b"t_kv_flash_attn2_f16")
        for dim in (64, 128):
            errors = [run_case(call, kernel, rng, dim, *case, half_out, half_in, both) for case in CASES]
            maximum, rms = zip(*errors)
            print(f"PASS t_kv_flash_attn2_f16 {dim=} cases={len(errors)} "
                  f"max_error={max(maximum):.9g} max_rms={max(rms):.9g}")

        # Cross the 64-query and 32-key boundaries independently. In
        # particular, a full prompt tile can still end in a partial KV tile.
        aligned_rng = np.random.default_rng(78351)
        full = both
        if (major.value, minor.value) == (7, 5):
            full = c.c_void_p()
            call("cuModuleGetFunction", c.byref(full), module, b"t_kv_flash_q16_full")
        for rows, prefix in ((511, 32), (512, 31), (512, 32), (512, 33), (513, 32), (1024, 0)):
            target = both if rows % 64 or prefix % 32 else full
            run_case(call, kernel, aligned_rng, 128, rows, prefix, 4, 2, half_out, half_in, target)
        print("PASS FP16 prefill around aligned queries and cached prefixes")

        call("cuModuleGetFunction", c.byref(kernel), module, b"t_kv_norm_rope_f16")
        for dim in (64, 128):
            errors = [run_norm_case(call, kernel, rng, dim, *case) for case in CASES]
            q_errors, k_errors = zip(*errors)
            print(f"PASS t_kv_norm_rope_f16 {dim=} cases={len(errors)} "
                  f"max_q_error={max(q_errors):.9g} max_k_error={max(k_errors):.9g}")

        check_decode_projections(call, module)
        call("cuModuleGetFunction", c.byref(kernel), module, b"t_kv_decode128_f16")
        groups = ((16, 8), (8, 2), (6, 2), (4, 4), (4, 1))
        errors = [run_decode_case(call, kernel, rng, live, *groups[i % len(groups)])
                  for i, live in enumerate(DECODE_LENGTHS)]
        print(f"PASS t_kv_decode128_f16 cases={len(errors)} max_error={max(errors):.9g}")

        merge = c.c_void_p()
        call("cuModuleGetFunction", c.byref(merge), module, b"t_kv_merge128_f16")
        errors = [run_decode_case(call, kernel, rng, live, *groups[i % len(groups)], merge=merge)
                  for i, live in enumerate(DECODE_LENGTHS + (4095, 4096, 4111, 8192))]
        # Each split shares K/V across two queries on SM75. Cover empty splits,
        # the 128-row stride, odd KV group counts and long contexts.
        paired_rng = np.random.default_rng(1875)
        for heads, kv_heads in ((10, 5), (32, 16)):
            for live in (1, 17, 127, 128, 129, 1023, 1024, 4095, 4096, 4111):
                errors.append(run_decode_case(call, kernel, paired_rng, live, heads, kv_heads, merge=merge))
        print(f"PASS t_kv_merge128_f16 cases={len(errors)} max_error={max(errors):.9g}")

        query_half = c.c_void_p()
        call("cuModuleGetFunction", c.byref(query_half), module, b"t_kv_norm_rope_q16")
        angles = c.c_void_p()
        table_norm = c.c_void_p()
        call("cuModuleGetFunction", c.byref(angles), module, b"t_kv_angles")
        call("cuModuleGetFunction", c.byref(table_norm), module, b"t_kv_packed_angles")
        variants = ((query_half, None), (table_norm, angles))
        # Cover the 16/8 GQA projection on either side of a full tile.
        # The 12/3 case exercises a grid with an odd number of packed heads.
        packed_cases = CASES + (
            (257, 31, 12, 3), (511, 1, 16, 8), (512, 0, 16, 8),
            (513, 7, 16, 8), (513, 127, 4, 2), (1024, 127, 16, 8), (4096, 9, 2, 1),
        )
        call("cuModuleGetFunction", c.byref(kernel), module, b"t_kv_packed_norm_rope_f16")
        for dim in (64, 128):
            errors = [run_norm_case(call, kernel, rng, dim, *case, packed=True, variants=variants)
                      for case in packed_cases]
            q_errors, k_errors = zip(*errors)
            print(f"PASS t_kv_packed_norm_rope_f16 {dim=} cases={len(errors)} "
                  f"max_q_error={max(q_errors):.9g} max_k_error={max(k_errors):.9g}")

        tail_rng = np.random.default_rng(11763)
        for rows, prefix in ((127, 0), (128, 5), (4096, 0)):
            run_norm_case(call, kernel, tail_rng, 128, rows, prefix, 16, 8, packed=True, variants=variants)
        print("PASS packed FP16 queries with and without an angle table")

        call("cuModuleGetFunction", c.byref(kernel), module, b"t_kv_packed_swiglu_f16")
        pairs = ((16, 16), (31, 752), (32, 1024), (33, 1040),
                 (113, 1344), (241, 3072), (511, 3072), (512, 3072),
                 (513, 3072), (1024, 3072), (4096, 256))
        errors = [check_packed_swiglu(call, kernel, rng, *case) for case in pairs]
        print(f"PASS t_kv_packed_swiglu_f16 cases={len(errors)} max_error={max(errors):.9g}")

        if (major.value, minor.value) == (7, 5):
            call("cuModuleGetFunction", c.byref(kernel), module, b"t_kv_gate_mma_f16")
            shapes = ((256, 32, 64), (256, 64, 128), (384, 96, 192), (512, 1024, 3072))
            errors = [check_turing_gate(call, kernel, rng, *case) for case in shapes]
            print(f"PASS t_kv_gate_mma_f16 cases={len(errors)} max_rms={max(errors):.9g}")

            call("cuModuleGetFunction", c.byref(kernel), module, b"t_kv_qkv_mma_f16")
            shapes = ((256, 32, 4, 1, 7), (384, 96, 12, 3, 0),
                      (512, 1024, 16, 8, 0), (1024, 1024, 16, 8, 127))
            for shape in shapes:
                check_turing_qkv(call, kernel, table_norm, rng, *shape)
            print(f"PASS t_kv_qkv_mma_f16 cases={len(shapes)} exact_half_bits")

        call("cuModuleGetFunction", c.byref(kernel), module, b"t_kv_norm_cast_f16")
        original = c.c_void_p()
        call("cuModuleGetFunction", c.byref(original), module, b"t_rmsnorm_fwd")
        shapes = ((16, 16), (17, 248), (31, 256), (32, 512), (63, 768), (127, 1008),
                  (241, 1024), (512, 1024), (1024, 1024), (2048, 1024), (4096, 1024), (37, 1032), (129, 2048))
        for seq, dim in shapes:
            check_norm_cast(call, kernel, original, rng, seq, dim)
        print(f"PASS t_kv_norm_cast_f16 cases={len(shapes)} exact_half_bits")

        call("cuModuleGetFunction", c.byref(kernel), module, b"t_kv_norm_devpos_f16")
        positions = ((0, 4, 4), (31, 4, 1), (512, 8, 2), (1023, 6, 2), (4096, 16, 8))
        for dim in (64, 128):
            errors = [run_norm_case(call, kernel, rng, dim, 1, *case, device_pos=True) for case in positions]
            q_errors, k_errors = zip(*errors)
            print(f"PASS t_kv_norm_devpos_f16 {dim=} cases={len(errors)} "
                  f"max_q_error={max(q_errors):.9g} max_k_error={max(k_errors):.9g}")

        call("cuModuleGetFunction", c.byref(kernel), module, b"t_kv_packed_swiglu_h16")
        h16_pairs = ((16, 16), (32, 1024), (241, 3072), (512, 3072), (1024, 3072), (4096, 256))
        h16_errs = []
        for rows, hid in h16_pairs:
            with ExitStack() as stack:
                inp = rng.standard_normal((rows, 2 * hid), dtype=np.float32).astype(np.float16)
                g, u = inp[:, :hid].astype(np.float32), inp[:, hid:].astype(np.float32)
                exp = ((g / (1.0 + np.exp(-g))) * u).astype(np.float16)
                out = np.empty_like(exp)
                di, do = upload(call, stack, inp), upload(call, stack, out)
                execute(call, kernel, [di, do, c.c_uint32(hid // 8)], (hid // 8 + 255) // 256, rows, 256)
                call("cuMemcpyDtoH_v2", c.c_void_p(out.ctypes.data), do, c.c_size_t(out.nbytes))
                err = float(np.max(np.abs(out.astype(np.float32) - exp.astype(np.float32))))
                assert err <= 4e-3, f"swiglu_h16 {rows=} {hid=} {err=}"
                h16_errs.append(err)
        print(f"PASS t_kv_packed_swiglu_h16 cases={len(h16_errs)} max_error={max(h16_errs):.9g}")

        call("cuModuleGetFunction", c.byref(kernel), module, b"t_kv_packed_angles_h16")
        pa_errs = []
        for dim in (64, 128):
            for seq, off, nh, nkh in ((16, 0, 4, 2), (512, 0, 16, 8), (129, 7, 12, 3)):
                with ExitStack() as stack:
                    cap = seq + off + 8
                    sh = nh + 2 * nkh
                    qkv = rng.standard_normal((seq, sh, dim), dtype=np.float32).astype(np.float16)
                    qw = rng.standard_normal((dim,), dtype=np.float32)
                    kw = rng.standard_normal((dim,), dtype=np.float32)
                    inv_f = (10000.0 ** (-np.arange(0, dim, 2, dtype=np.float32) / dim))
                    pos = (np.arange(seq, dtype=np.float32) + off)[:, None]
                    ang = pos * inv_f[None, :]
                    tbl = np.concatenate([np.cos(ang), np.sin(ang)], axis=1).astype(np.float32)
                    rot = np.empty((nh, seq, dim), dtype=np.float16)
                    kc = np.empty((nkh, cap, dim), dtype=np.float16)
                    vc = np.empty((nkh, cap, dim), dtype=np.float16)
                    dqkv, drot, dkc, dvc, dtbl, dqw, dkw = (
                        upload(call, stack, a) for a in (qkv, rot, kc, vc, tbl, qw, kw)
                    )
                    execute(call, kernel, [
                        dqkv, drot, dkc, dvc,
                        c.c_uint64(seq), c.c_uint64(nh), c.c_uint64(nkh), c.c_uint64(dim),
                        c.c_uint64(off), c.c_uint64(cap), dtbl, c.c_float(1.0), dqw, dkw, c.c_float(1e-6),
                    ], (seq + 3) // 4, nh + nkh, 128)
                    call("cuMemcpyDtoH_v2", c.c_void_p(rot.ctypes.data), drot, c.c_size_t(rot.nbytes))
                    call("cuMemcpyDtoH_v2", c.c_void_p(kc.ctypes.data), dkc, c.c_size_t(kc.nbytes))
                    call("cuMemcpyDtoH_v2", c.c_void_p(vc.ctypes.data), dvc, c.c_size_t(vc.nbytes))
                    q32 = qkv[:, :nh, :].astype(np.float32)
                    qn = q32 / np.sqrt(np.mean(q32 * q32, axis=-1, keepdims=True) + 1e-6) * qw
                    cs, sn = tbl[:, None, :dim // 2], tbl[:, None, dim // 2:]
                    q_ref = np.concatenate([qn[..., :dim // 2] * cs - qn[..., dim // 2:] * sn,
                                            qn[..., dim // 2:] * cs + qn[..., :dim // 2] * sn], axis=-1).transpose(1, 0, 2).astype(np.float16)
                    k32 = qkv[:, nh:nh + nkh, :].astype(np.float32)
                    kn = k32 / np.sqrt(np.mean(k32 * k32, axis=-1, keepdims=True) + 1e-6) * kw
                    k_ref = np.concatenate([kn[..., :dim // 2] * cs - kn[..., dim // 2:] * sn,
                                            kn[..., dim // 2:] * cs + kn[..., :dim // 2] * sn], axis=-1).transpose(1, 0, 2).astype(np.float16)
                    v_ref = qkv[:, nh + nkh:, :].transpose(1, 0, 2)
                    qe = float(np.max(np.abs(rot.astype(np.float32) - q_ref.astype(np.float32))))
                    ke = float(np.max(np.abs(kc[:, off:off + seq, :].astype(np.float32) - k_ref.astype(np.float32))))
                    np.testing.assert_array_equal(vc[:, off:off + seq, :], v_ref)
                    assert qe <= 4e-3 and ke <= 4e-3, f"angles_h16 {dim=} {seq=} {qe=} {ke=}"
                    pa_errs.append(max(qe, ke))
        print(f"PASS t_kv_packed_angles_h16 cases={len(pa_errs)} max_error={max(pa_errs):.9g}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cubin", type=Path)
    check(parser.parse_args().cubin)
