"""Exercise graph replay, speculative verification and hidden-state prefill together.

Build cuda_shim.c as a shared library and pass the library and training cubin.
For example, on Linux with a CUDA driver and cuBLASLt available, run

clang -O2 -shared -fPIC pkg/marrow_cuda/cuda_shim.c -o build/kv.so -lm -ldl
uv run --no-project --with numpy python tests/cuda_kv_replay.py build/kv.so build/marrow_cuda_train_ops.cubin
"""
import argparse
import ctypes as c
import sys
from pathlib import Path

import numpy as np


U = c.c_uint64
F = c.c_float


def ptr(x):
    assert x.flags.c_contiguous
    return c.c_void_p(x.ctypes.data)


def run(library, cubin, head_dim=64):
    api = c.CDLL(str(library.resolve()))

    api.marrow_cuda_kv_close.restype = None

    def call(name, *args):
        code = getattr(api, "marrow_cuda_" + name)(*args)
        if code:
            raise RuntimeError(name, code)

    path = bytes(cubin.resolve())
    call("train_init", path, U(len(path)))
    rng = np.random.default_rng(992)
    depth, hidden, heads, kv, vocab = 2, 512, 4, 2, 128
    dim = heads * head_dim
    lengths = (255, 256, 257, 1024) if head_dim == 64 else (255, 257, 512, 1024)
    eps = 1.0e-6
    session = U()
    call("kv_create", U(depth), U(dim), U(hidden), U(heads), U(kv), U(vocab),
         F(eps), F(10000), U(1100), 1, U(0), c.byref(session))

    def weight(index, shape, scale):
        x = rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)
        if x.ndim == 1:
            x += 1
        call("kv_set_weight_f32", session, U(index), ptr(x), U(x.size))
        return x

    try:
        call("kv_set_kv_dtype", session, 1)
        weight(0, (vocab, dim), 0.25)
        kv_dim = dim * kv // heads
        shapes = [(dim,), (dim, dim), (kv_dim, dim), (kv_dim, dim), (dim, dim),
                  (dim,), (hidden, dim), (hidden, dim), (dim, hidden)]
        for layer in range(depth):
            for i, shape in enumerate(shapes):
                weight(1 + 9 * layer + i, shape, 0.022)
            for kind in (0, 1):
                aux = np.ones(dim // heads, dtype=np.float32)
                call("kv_set_layer_aux", session, U(layer), kind, ptr(aux), U(aux.size))
        norm = weight(depth * 9 + 1, (dim,), 0.01)
        head = weight(depth * 9 + 2, (vocab, dim), 0.025).astype(np.float16).astype(np.float32)
        call("kv_finalize", session)

        def fresh(mode, tokens, shape, dtype=np.float32):
            call("kv_reset", session)
            result = np.zeros(shape, dtype=dtype)
            call("kv_" + mode, session, ptr(tokens), U(len(tokens)), ptr(result))
            return result

        # Alternate consumers at the same lengths. Change tokens during
        # graph capture and compare the original inputs after replay.
        reference = {}
        passed = 0
        for turn in range(4):
            for n in lengths:
                tokens = rng.integers(vocab, size=n, dtype=np.uint32)
                if turn == 3:
                    tokens = reference[n][0]
                logits = fresh("forward_logits", tokens, vocab)
                full = fresh("e4_forward_raw_hidden", tokens, (n, dim))
                if turn == 0:
                    reference[n] = (tokens, full.copy())
                if turn == 3:
                    np.testing.assert_array_equal(full, reference[n][1])
                inv = 1 / np.sqrt(np.mean(full * full, axis=1, keepdims=True) + eps)
                rows = full * inv * norm
                ref = rows @ head.T
                np.testing.assert_allclose(logits, ref[-1], rtol=0.002, atol=0.0015)
                if n == 257:
                    verify = fresh("verify_greedy", tokens, n, np.uint32)
                    best = np.partition(ref, -2, axis=1)[:, -2:]
                    certain = best[:, 1] - best[:, 0] > 0.003
                    assert np.sum(certain) > 0.8 * n
                    np.testing.assert_array_equal(verify[certain], ref[certain].argmax(axis=1))
                passed += 1
        # An instrumented test build can also expose its graph count.
        if hasattr(api, "captured_graphs"):
            count = api.captured_graphs(session)
            assert count >= 7, count
            print(f"Captured {count} graphs")
        # Fill the cache before switching to short prompts. On replay the
        # final layer must use exactly the rows used by the eager call, even
        # when a full 64-row tile would start before the input.
        for n in (16, 31, 63, 64, 65, 127, 128, 192, 255, 256, 512):
            tokens = rng.integers(vocab, size=n, dtype=np.uint32)
            other = rng.integers(vocab, size=n, dtype=np.uint32)
            expected = fresh("forward_logits", tokens, vocab)
            fresh("forward_logits", other, vocab)
            replay = fresh("forward_logits", tokens, vocab)
            np.testing.assert_array_equal(replay, expected)
            if hasattr(api, "has_prompt_graph"):
                assert api.has_prompt_graph(session, U(n), 1), n
            passed += 1
        print(f"PASS shared session cases={passed} verify_rows={4 * 257}")
    finally:
        api.marrow_cuda_kv_close(session)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("library", type=Path)
    p.add_argument("cubin", type=Path)
    p.add_argument("--head-dim", type=int, default=64, choices=(64, 128),
                   help="Use 128 to exercise fused QKV and gate/up together at 512 tokens on Turing")
    args = p.parse_args()
    run(args.library, args.cubin, args.head_dim)
