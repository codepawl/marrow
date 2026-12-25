"""Zero-copy differential parity oracle: marrow_py.dll vs torch 2.16.0+cpu."""

from __future__ import annotations

import ctypes
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
DLL_PATH = REPO_ROOT / "build" / "marrow_py.dll"
RECEIPT_PATH = REPO_ROOT / "results" / "phase1-oracle-parity.json"


class DLDevice(ctypes.Structure):
    _fields_ = [
        ("device_type", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
    ]


class DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


def bind_dll(path: Path) -> ctypes.CDLL:
    dll = ctypes.CDLL(str(path))
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)

    dll.blood_thread_enter.argtypes = []
    dll.blood_thread_enter.restype = ctypes.c_int32
    dll.blood_thread_leave.argtypes = []
    dll.blood_thread_leave.restype = None
    dll.blood_last_trap_code.argtypes = []
    dll.blood_last_trap_code.restype = ctypes.c_int32
    dll.blood_last_trap_msg.argtypes = []
    dll.blood_last_trap_msg.restype = ctypes.c_char_p

    for name in ("marrow_add_f32", "marrow_sub_f32", "marrow_mul_f32", "marrow_div_f32"):
        symbol = getattr(dll, name)
        symbol.argtypes = [c_f32_p, ctypes.c_size_t, c_f32_p, ctypes.c_size_t, c_f32_p, ctypes.c_size_t]
        symbol.restype = ctypes.c_int32

    dll.marrow_mm_f32.argtypes = [
        c_f32_p, ctypes.c_size_t,
        c_f32_p, ctypes.c_size_t,
        c_f32_p, ctypes.c_size_t,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
    ]
    dll.marrow_mm_f32.restype = ctypes.c_int32

    dll.marrow_bmm_f32.argtypes = [
        c_f32_p, ctypes.c_size_t,
        c_f32_p, ctypes.c_size_t,
        c_f32_p, ctypes.c_size_t,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
    ]
    dll.marrow_bmm_f32.restype = ctypes.c_int32

    dll.marrow_addmm_f32.argtypes = [
        c_f32_p, ctypes.c_size_t,
        c_f32_p, ctypes.c_size_t,
        c_f32_p, ctypes.c_size_t,
        c_f32_p, ctypes.c_size_t,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_float, ctypes.c_float,
    ]
    dll.marrow_addmm_f32.restype = ctypes.c_int32

    dll.marrow_rmsnorm_f32.argtypes = [
        c_f32_p, ctypes.c_size_t,
        c_f32_p, ctypes.c_size_t,
        c_f32_p, ctypes.c_size_t,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_float,
    ]
    dll.marrow_rmsnorm_f32.restype = ctypes.c_int32

    dll.marrow_layernorm_f32.argtypes = [
        c_f32_p, ctypes.c_size_t,
        c_f32_p, ctypes.c_size_t,
        c_f32_p, ctypes.c_size_t,
        c_f32_p, ctypes.c_size_t,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_float,
    ]
    dll.marrow_layernorm_f32.restype = ctypes.c_int32

    dll.marrow_softmax_f32.argtypes = [
        c_f32_p, ctypes.c_size_t,
        c_f32_p, ctypes.c_size_t,
        ctypes.c_uint64, ctypes.c_uint64,
    ]
    dll.marrow_softmax_f32.restype = ctypes.c_int32

    dll.marrow_embedding_f32.argtypes = [
        c_f32_p, ctypes.c_size_t,
        c_i64_p, ctypes.c_size_t,
        c_f32_p, ctypes.c_size_t,
        ctypes.c_uint64, ctypes.c_uint64,
    ]
    dll.marrow_embedding_f32.restype = ctypes.c_int32

    dll.marrow_bf16_roundtrip.argtypes = [
        c_f32_p, ctypes.c_size_t,
        c_u16_p, ctypes.c_size_t,
    ]
    dll.marrow_bf16_roundtrip.restype = ctypes.c_int32

    dll.marrow_dlpack_validate.argtypes = [
        ctypes.POINTER(DLDevice),
        ctypes.POINTER(DLDataType),
        ctypes.c_int32,
    ]
    dll.marrow_dlpack_validate.restype = ctypes.c_int32

    return dll


def f32_ptr(t: torch.Tensor):
    return ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_float))


def i64_ptr(t: torch.Tensor):
    return ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_int64))


def u16_ptr(t: torch.Tensor):
    return ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_uint16))


def check_trap(dll: ctypes.CDLL, rc: int, label: str) -> None:
    trap = dll.blood_last_trap_code()
    if trap != 0:
        message = dll.blood_last_trap_msg()
        raise RuntimeError(f"{label} trapped with code={trap} msg={message}")
    if rc != 0:
        raise RuntimeError(f"{label} returned non-zero rc={rc}")


def record_check(results: list[dict], name: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual, expected)
    max_abs = float((actual - expected).abs().max().item()) if actual.numel() > 0 else 0.0
    results.append({"case": name, "shape": list(actual.shape), "max_abs_diff": max_abs, "pass": True})


def main() -> int:
    torch.manual_seed(20261225)
    dll = bind_dll(DLL_PATH)
    enter_rc = dll.blood_thread_enter()
    if enter_rc != 0:
        raise RuntimeError(f"blood_thread_enter failed: {enter_rc}")

    results: list[dict] = []
    try:
        # Elementwise ops (lengths 7, 16, 1025 cover scalar tail, exact SIMD, SIMD + tail).
        for n in (7, 16, 1025):
            a = torch.randn(n, dtype=torch.float32).contiguous()
            b = torch.randn(n, dtype=torch.float32).contiguous()
            b_safe = torch.where(b.abs() < 0.1, torch.ones_like(b), b).contiguous()
            for op_name, dll_name, exp in (
                ("add", "marrow_add_f32", a + b),
                ("sub", "marrow_sub_f32", a - b),
                ("mul", "marrow_mul_f32", a * b),
                ("div", "marrow_div_f32", a / b_safe),
            ):
                rhs = b_safe if op_name == "div" else b
                out = torch.empty_like(a)
                rc = getattr(dll, dll_name)(f32_ptr(a), n, f32_ptr(rhs), n, f32_ptr(out), n)
                check_trap(dll, rc, f"{op_name}_{n}")
                record_check(results, f"{op_name}_f32_{n}", out, exp)

        # mm
        for rows, k, cols in ((17, 31, 23), (64, 128, 48)):
            a = torch.randn(rows, k, dtype=torch.float32).contiguous()
            b = torch.randn(k, cols, dtype=torch.float32).contiguous()
            out = torch.empty(rows, cols, dtype=torch.float32)
            rc = dll.marrow_mm_f32(f32_ptr(a), a.numel(), f32_ptr(b), b.numel(), f32_ptr(out), out.numel(), rows, cols, k)
            check_trap(dll, rc, f"mm_{rows}x{k}x{cols}")
            record_check(results, f"mm_f32_{rows}x{k}x{cols}", out, a @ b)

        # bmm
        batch, rows, k, cols = 5, 19, 29, 13
        a = torch.randn(batch, rows, k, dtype=torch.float32).contiguous()
        b = torch.randn(batch, k, cols, dtype=torch.float32).contiguous()
        out = torch.empty(batch, rows, cols, dtype=torch.float32)
        rc = dll.marrow_bmm_f32(
            f32_ptr(a), a.numel(), f32_ptr(b), b.numel(), f32_ptr(out), out.numel(), batch, rows, cols, k
        )
        check_trap(dll, rc, "bmm")
        record_check(results, f"bmm_f32_{batch}x{rows}x{k}x{cols}", out, torch.bmm(a, b))

        # addmm
        rows, k, cols = 32, 24, 48
        bias = torch.randn(rows, cols, dtype=torch.float32).contiguous()
        a = torch.randn(rows, k, dtype=torch.float32).contiguous()
        b = torch.randn(k, cols, dtype=torch.float32).contiguous()
        out = torch.empty(rows, cols, dtype=torch.float32)
        rc = dll.marrow_addmm_f32(
            f32_ptr(bias), bias.numel(),
            f32_ptr(a), a.numel(),
            f32_ptr(b), b.numel(),
            f32_ptr(out), out.numel(),
            rows, cols, k, 0.7, 1.5,
        )
        check_trap(dll, rc, "addmm")
        record_check(results, f"addmm_f32_{rows}x{k}x{cols}", out, torch.addmm(bias, a, b, beta=0.7, alpha=1.5))

        # rms_norm
        for rows, cols in ((7, 13), (16, 768)):
            x = torch.randn(rows, cols, dtype=torch.float32).contiguous()
            w = torch.randn(cols, dtype=torch.float32).contiguous()
            out = torch.empty_like(x)
            rc = dll.marrow_rmsnorm_f32(f32_ptr(x), x.numel(), f32_ptr(w), w.numel(), f32_ptr(out), out.numel(), rows, cols, 1e-5)
            check_trap(dll, rc, f"rmsnorm_{rows}x{cols}")
            exp = F.rms_norm(x, (cols,), weight=w, eps=1e-5)
            record_check(results, f"rmsnorm_f32_{rows}x{cols}", out, exp)

        # layer_norm
        for rows, cols in ((7, 13), (16, 768)):
            x = torch.randn(rows, cols, dtype=torch.float32).contiguous()
            w = torch.randn(cols, dtype=torch.float32).contiguous()
            b = torch.randn(cols, dtype=torch.float32).contiguous()
            out = torch.empty_like(x)
            rc = dll.marrow_layernorm_f32(
                f32_ptr(x), x.numel(), f32_ptr(w), w.numel(), f32_ptr(b), b.numel(), f32_ptr(out), out.numel(), rows, cols, 1e-5
            )
            check_trap(dll, rc, f"layernorm_{rows}x{cols}")
            exp = F.layer_norm(x, (cols,), weight=w, bias=b, eps=1e-5)
            record_check(results, f"layernorm_f32_{rows}x{cols}", out, exp)

        # softmax (including extreme logits)
        for rows, cols in ((7, 13), (16, 512)):
            x = torch.randn(rows, cols, dtype=torch.float32).contiguous()
            out = torch.empty_like(x)
            rc = dll.marrow_softmax_f32(f32_ptr(x), x.numel(), f32_ptr(out), out.numel(), rows, cols)
            check_trap(dll, rc, f"softmax_{rows}x{cols}")
            record_check(results, f"softmax_f32_{rows}x{cols}", out, torch.softmax(x, dim=-1))

        extreme = torch.tensor([[-1000.0, 0.0, 1000.0], [500.0, 500.0, -500.0]], dtype=torch.float32).contiguous()
        ext_out = torch.empty_like(extreme)
        rc = dll.marrow_softmax_f32(f32_ptr(extreme), extreme.numel(), f32_ptr(ext_out), ext_out.numel(), 2, 3)
        check_trap(dll, rc, "softmax_extreme")
        record_check(results, "softmax_f32_extreme", ext_out, torch.softmax(extreme, dim=-1))

        # embedding
        vocab, dim = 64, 19
        w = torch.randn(vocab, dim, dtype=torch.float32).contiguous()
        indices = torch.randint(0, vocab, (15,), dtype=torch.int64).contiguous()
        emb_out = torch.empty(15, dim, dtype=torch.float32)
        rc = dll.marrow_embedding_f32(f32_ptr(w), w.numel(), i64_ptr(indices), indices.numel(), f32_ptr(emb_out), emb_out.numel(), vocab, dim)
        check_trap(dll, rc, "embedding")
        record_check(results, "embedding_f32_64x19_15", emb_out, F.embedding(indices, w))

        # bf16 bit-exact RNE roundtrip
        specials = torch.tensor(
            [0.0, -0.0, 1.0, -1.5, 3.125, 42.0, 1e-38, 1e38, float("inf"), float("-inf"), float("nan")],
            dtype=torch.float32,
        )
        # Ties-to-even test bit patterns + random normals
        ties = torch.tensor([0x3F808000, 0x3F818000, 0xBF808000, 0xBF818000, 0x7FC01234], dtype=torch.uint32).view(torch.float32)
        bf_in = torch.cat([specials, ties, torch.randn(256, dtype=torch.float32)]).contiguous()
        bf_out = torch.empty(bf_in.numel(), dtype=torch.uint16)
        rc = dll.marrow_bf16_roundtrip(f32_ptr(bf_in), bf_in.numel(), u16_ptr(bf_out), bf_out.numel())
        check_trap(dll, rc, "bf16_roundtrip")
        bf_exp = bf_in.to(torch.bfloat16).view(torch.uint16)
        non_nan_mask = ~torch.isnan(bf_in)
        mismatches = int((bf_out[non_nan_mask] != bf_exp[non_nan_mask]).sum().item())
        if mismatches != 0:
            bad_indices = (non_nan_mask & (bf_out != bf_exp)).nonzero(as_tuple=True)[0].tolist()
            pairs = [(i, hex(int(bf_out[i])), hex(int(bf_exp[i]))) for i in bad_indices[:5]]
            raise RuntimeError(f"bf16 non-NaN bit mismatch count={mismatches} sample={pairs}")
        nan_out = bf_out[~non_nan_mask].tolist()
        if any(bits != 0x7FC0 for bits in nan_out):
            raise RuntimeError(f"bf16 NaN did not flush to Spec 01 canonical 0x7FC0: {[hex(v) for v in nan_out]}")
        results.append({
            "case": "bf16_rne_bit_exact",
            "count": int(bf_in.numel()),
            "non_nan_mismatches": 0,
            "nan_count": len(nan_out),
            "nan_canonical_hex": "0x7fc0",
            "torch_nan_hex": [hex(int(v)) for v in bf_exp[~non_nan_mask].tolist()],
            "pass": True,
        })

        # DLPack validation (including live torch tensor __dlpack_device__ + capsule smoke check)
        probe_t = torch.zeros(4, 4, dtype=torch.float32)
        dev_type, dev_id = probe_t.__dlpack_device__()
        _capsule = probe_t.__dlpack__()
        valid_cases = [
            (DLDevice(dev_type, dev_id), DLDataType(2, 32, 1), 2, 0),
            (DLDevice(2, 0), DLDataType(4, 16, 1), 3, 0),
            (DLDevice(8, 0), DLDataType(0, 64, 1), 1, 0),
            (DLDevice(1, 0), DLDataType(6, 8, 1), 0, 0),
            (DLDevice(99, 0), DLDataType(2, 32, 1), 1, 1),
            (DLDevice(1, 0), DLDataType(2, 32, 1), 9, 2),
            (DLDevice(1, 0), DLDataType(2, 32, 4), 1, 3),
        ]
        for dev, dt, ndim, want_rc in valid_cases:
            rc = dll.marrow_dlpack_validate(ctypes.byref(dev), ctypes.byref(dt), ndim)
            trap = dll.blood_last_trap_code()
            if trap != 0 or rc != want_rc:
                raise RuntimeError(f"dlpack_validate mismatch: got rc={rc} trap={trap}, want rc={want_rc}")
        results.append({"case": "dlpack_validate", "subcases": len(valid_cases), "pass": True})
    finally:
        dll.blood_thread_leave()

    receipt = {
        "schema": "marrow-phase1-oracle-parity/v1",
        "torch_version": torch.__version__,
        "dll_path": "build/marrow_py.dll",
        "total_cases": len(results),
        "all_pass": True,
        "cases": results,
    }
    RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"ORACLE PARITY PASS: {len(results)}/{len(results)} cases green (torch {torch.__version__})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
