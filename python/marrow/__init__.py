"""Thin zero-dependency Python wrapper around marrow native binaries and C ABI exports."""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
from pathlib import Path

__version__ = "0.3.6"


def default_binary(name: str = "marrow_run") -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    suffix = ".exe" if os.name == "nt" else ""
    return repo_root / "build" / f"{name}{suffix}"


def default_dlpack_lib() -> Path:
    env_lib = os.environ.get("MARROW_DLPACK_LIB")
    if env_lib:
        return Path(env_lib)
    repo_root = Path(__file__).resolve().parents[2]
    if os.name == "nt":
        return repo_root / "build" / "marrow_dlpack.dll"
    ext = "dylib" if os.uname().sysname == "Darwin" else "so"
    return repo_root / "build" / f"libmarrow_dlpack.{ext}"


def load_dlpack_bridge(lib_path: str | Path | None = None) -> ctypes.CDLL:
    """Load the thread-safe zero-copy DLPack bridge compiled from pkg/marrow_py/dlpack_bridge.c."""
    target = Path(lib_path) if lib_path is not None else default_dlpack_lib()
    if not target.exists():
        raise FileNotFoundError(
            f"marrow DLPack bridge not found at {target}. Set MARROW_DLPACK_LIB or compile pkg/marrow_py/dlpack_bridge.c."
        )
    lib = ctypes.CDLL(str(target))
    lib.marrow_py_live_handles.argtypes = []
    lib.marrow_py_live_handles.restype = ctypes.c_uint64
    lib.marrow_py_tensor_create_f32.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int64), ctypes.c_int32]
    lib.marrow_py_tensor_create_f32.restype = ctypes.c_uint64
    lib.marrow_py_tensor_free.argtypes = [ctypes.c_uint64]
    lib.marrow_py_tensor_free.restype = None
    lib.marrow_py_tensor_ndim.argtypes = [ctypes.c_uint64]
    lib.marrow_py_tensor_ndim.restype = ctypes.c_int32
    lib.marrow_py_tensor_shape.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_int64), ctypes.c_int32]
    lib.marrow_py_tensor_shape.restype = ctypes.c_int32
    lib.marrow_py_tensor_copy_f32.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_float), ctypes.c_uint64]
    lib.marrow_py_tensor_copy_f32.restype = ctypes.c_int32
    lib.marrow_py_tensor_add.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
    lib.marrow_py_tensor_add.restype = ctypes.c_uint64
    lib.marrow_py_tensor_matmul.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
    lib.marrow_py_tensor_matmul.restype = ctypes.c_uint64
    lib.marrow_py_to_dlpack.argtypes = [ctypes.c_uint64]
    lib.marrow_py_to_dlpack.restype = ctypes.c_void_p
    lib.marrow_py_from_dlpack.argtypes = [ctypes.c_void_p]
    lib.marrow_py_from_dlpack.restype = ctypes.c_uint64
    return lib


def fit_estimate_bytes(
    depth: int,
    dim: int,
    hidden: int,
    kv_heads: int,
    head_dim: int,
    vocab: int,
    max_seq: int,
    weight_bytes_per_elem: int = 2,
    kv_bytes_per_elem: int = 2,
    heads: int | None = None,
    tied_lm_head: bool = False,
) -> int:
    q_dim = dim if heads is None else heads * head_dim
    kv_dim = kv_heads * head_dim
    layer_elems = dim * q_dim + 2 * dim * kv_dim + q_dim * dim + 3 * dim * hidden
    emb_mult = 1 if tied_lm_head else 2
    total_params = emb_mult * vocab * dim + depth * layer_elems
    weight_bytes = total_params * weight_bytes_per_elem
    kv_bytes = 2 * depth * kv_heads * max_seq * head_dim * kv_bytes_per_elem
    return weight_bytes + kv_bytes


def run_cli(arguments: list[str], binary_name: str = "marrow_run") -> dict:
    binary = default_binary(binary_name)
    completed = subprocess.run(
        [str(binary), *arguments],
        capture_output=True,
        text=True,
        check=True,
    )
    last_line = completed.stdout.strip().splitlines()[-1]
    return json.loads(last_line)


class Tensor:
    """Zero-copy Python Tensor wrapper exposing `__dlpack__` and `__dlpack_device__`."""

    def __init__(self, handle: int, lib: ctypes.CDLL | None = None) -> None:
        self._lib = lib if lib is not None else load_dlpack_bridge()
        self._handle = int(handle)

    @classmethod
    def from_f32(cls, data: list[float], shape: list[int] | tuple[int, ...], lib: ctypes.CDLL | None = None) -> "Tensor":
        bridge = lib if lib is not None else load_dlpack_bridge()
        c_data = (ctypes.c_float * len(data))(*data)
        c_shape = (ctypes.c_int64 * len(shape))(*shape)
        h = int(bridge.marrow_py_tensor_create_f32(c_data, c_shape, len(shape)))
        if h == 0:
            raise RuntimeError("marrow_py_tensor_create_f32 returned null handle")
        return cls(h, bridge)

    @property
    def shape(self) -> tuple[int, ...]:
        ndim = int(self._lib.marrow_py_tensor_ndim(self._handle))
        if ndim <= 0:
            return ()
        buf = (ctypes.c_int64 * ndim)()
        rc = int(self._lib.marrow_py_tensor_shape(self._handle, buf, ndim))
        if rc != 0:
            raise RuntimeError(f"marrow_py_tensor_shape failed: {rc}")
        return tuple(int(buf[i]) for i in range(ndim))

    def to_list(self) -> list[float]:
        n = 1
        for d in self.shape:
            n *= d
        out = (ctypes.c_float * n)()
        rc = int(self._lib.marrow_py_tensor_copy_f32(self._handle, out, n))
        if rc != 0:
            raise RuntimeError(f"marrow_py_tensor_copy_f32 failed: {rc}")
        return [float(out[i]) for i in range(n)]

    def __add__(self, other: "Tensor") -> "Tensor":
        h = int(self._lib.marrow_py_tensor_add(self._handle, other._handle))
        if h == 0:
            raise RuntimeError("marrow_py_tensor_add failed")
        return Tensor(h, self._lib)

    def __matmul__(self, other: "Tensor") -> "Tensor":
        h = int(self._lib.marrow_py_tensor_matmul(self._handle, other._handle))
        if h == 0:
            raise RuntimeError("marrow_py_tensor_matmul failed")
        return Tensor(h, self._lib)

    def __dlpack_device__(self) -> tuple[int, int]:
        return (1, 0)  # kDLCPU, device 0

    def __dlpack__(self, stream: int | None = None):
        _ = stream
        cap = self._lib.marrow_py_to_dlpack(self._handle)
        if not cap:
            raise RuntimeError("marrow_py_to_dlpack returned null")
        return cap

    @classmethod
    def from_dlpack(cls, external, lib: ctypes.CDLL | None = None) -> "Tensor":
        bridge = lib if lib is not None else load_dlpack_bridge()
        cap = external.__dlpack__() if hasattr(external, "__dlpack__") else external
        h = int(bridge.marrow_py_from_dlpack(cap))
        if h == 0:
            raise RuntimeError("marrow_py_from_dlpack failed")
        return cls(h, bridge)

    def close(self) -> None:
        if getattr(self, "_handle", 0):
            self._lib.marrow_py_tensor_free(self._handle)
            self._handle = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
