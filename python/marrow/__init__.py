"""Thin zero-dependency Python wrapper around marrow native binaries and C ABI exports."""
from __future__ import annotations

import ctypes
import json
import math
import os
import subprocess
from pathlib import Path

__version__ = "0.3.12"

_DLPACK_NAME = b"dltensor"
_DLPACK_USED_NAME = b"used_dltensor"

_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
_PyCapsule_New.restype = ctypes.py_object

_PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
_PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
_PyCapsule_GetPointer.restype = ctypes.c_void_p

_PyCapsule_SetName = ctypes.pythonapi.PyCapsule_SetName
_PyCapsule_SetName.argtypes = [ctypes.py_object, ctypes.c_char_p]
_PyCapsule_SetName.restype = ctypes.c_int

_PyCapsule_IsValid = ctypes.pythonapi.PyCapsule_IsValid
_PyCapsule_IsValid.argtypes = [ctypes.py_object, ctypes.c_char_p]
_PyCapsule_IsValid.restype = ctypes.c_int

_PY_CAP_IS_VALID_ADDR = ctypes.cast(ctypes.pythonapi.PyCapsule_IsValid, ctypes.c_void_p)
_PY_CAP_GET_PTR_ADDR = ctypes.cast(ctypes.pythonapi.PyCapsule_GetPointer, ctypes.c_void_p)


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
    lib.marrow_py_tensor_device.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32)]
    lib.marrow_py_tensor_device.restype = ctypes.c_int32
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
    lib.marrow_py_dlpack_release.argtypes = [ctypes.c_void_p]
    lib.marrow_py_dlpack_release.restype = None
    lib.marrow_py_register_capsule_api.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.marrow_py_register_capsule_api.restype = None
    lib.marrow_py_register_capsule_api(_PY_CAP_IS_VALID_ADDR, _PY_CAP_GET_PTR_ADDR)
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
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    last_line = completed.stdout.strip().splitlines()[-1]
    return json.loads(last_line)


def doctor(binary_name: str = "marrow_run") -> dict:
    return run_cli(["doctor", "--json"], binary_name=binary_name)


def models(binary_name: str = "marrow_run") -> dict:
    return run_cli(["models", "--json"], binary_name=binary_name)


def inspect(model_path: str | Path, binary_name: str = "marrow_run") -> dict:
    return run_cli(["inspect", str(model_path), "--json"], binary_name=binary_name)


def fit(model_path: str | Path, max_seq: int | None = None, binary_name: str = "marrow_run") -> dict:
    args = ["fit", str(model_path)]
    if max_seq is not None:
        args.extend(["--max-seq", str(max_seq)])
    args.append("--json")
    return run_cli(args, binary_name=binary_name)


def train(
    steps: int = 1,
    data: str | Path | None = None,
    device: str = "cpu",
    save_ckpt: str | Path | None = None,
    resume: str | Path | None = None,
    extra_args: list[str] | None = None,
    binary_name: str = "marrow_run",
) -> dict:
    args = ["train", "--device", device, "--steps", str(steps)]
    if data is not None:
        args.extend(["--data", str(data)])
    else:
        args.append("--demo")
    if save_ckpt is not None:
        args.extend(["--save-ckpt", str(save_ckpt)])
    if resume is not None:
        args.extend(["--resume", str(resume)])
    if extra_args:
        args.extend(extra_args)
    args.append("--json")
    return run_cli(args, binary_name=binary_name)


class Tensor:
    """Zero-copy Python Tensor wrapper exposing `__dlpack__` and `__dlpack_device__`."""

    def __init__(self, handle: int, lib: ctypes.CDLL | None = None) -> None:
        self._lib = lib if lib is not None else load_dlpack_bridge()
        self._handle = int(handle)

    @classmethod
    def from_f32(cls, data: list[float], shape: list[int] | tuple[int, ...], lib: ctypes.CDLL | None = None) -> "Tensor":
        if any(int(d) < 0 for d in shape):
            raise ValueError(f"negative dimension in shape {tuple(shape)}")
        expected = math.prod(int(d) for d in shape) if shape else 1
        if len(data) != expected:
            raise ValueError(f"data length {len(data)} does not match shape {tuple(shape)} ({expected} elements)")
        bridge = lib if lib is not None else load_dlpack_bridge()
        c_data = (ctypes.c_float * len(data))(*data)
        c_shape = (ctypes.c_int64 * len(shape))(*shape)
        h = int(bridge.marrow_py_tensor_create_f32(c_data, c_shape, len(shape)))
        if h == 0:
            raise RuntimeError("marrow_py_tensor_create_f32 returned null handle")
        return cls(h, bridge)

    def _require_open(self) -> int:
        h = getattr(self, "_handle", 0)
        if not h:
            raise RuntimeError("Tensor is closed")
        return h

    @property
    def shape(self) -> tuple[int, ...]:
        h = self._require_open()
        ndim = int(self._lib.marrow_py_tensor_ndim(h))
        if ndim < 0:
            raise RuntimeError("Tensor handle is invalid or closed")
        if ndim == 0:
            return ()
        buf = (ctypes.c_int64 * ndim)()
        rc = int(self._lib.marrow_py_tensor_shape(h, buf, ndim))
        if rc != ndim:
            raise RuntimeError(f"marrow_py_tensor_shape failed: {rc}")
        return tuple(int(buf[i]) for i in range(ndim))

    def to_list(self) -> list[float]:
        h = self._require_open()
        n = 1
        for d in self.shape:
            n *= d
        out = (ctypes.c_float * n)()
        rc = int(self._lib.marrow_py_tensor_copy_f32(h, out, n))
        if rc != 0:
            raise RuntimeError(f"marrow_py_tensor_copy_f32 failed: {rc}")
        return [float(out[i]) for i in range(n)]

    def __add__(self, other: "Tensor") -> "Tensor":
        h = int(self._lib.marrow_py_tensor_add(self._require_open(), other._require_open()))
        if h == 0:
            raise RuntimeError("marrow_py_tensor_add failed")
        return Tensor(h, self._lib)

    def __matmul__(self, other: "Tensor") -> "Tensor":
        h = int(self._lib.marrow_py_tensor_matmul(self._require_open(), other._require_open()))
        if h == 0:
            raise RuntimeError("marrow_py_tensor_matmul failed")
        return Tensor(h, self._lib)

    def __dlpack_device__(self) -> tuple[int, int]:
        h = self._require_open()
        dev_type = ctypes.c_int32(0)
        dev_id = ctypes.c_int32(0)
        rc = int(self._lib.marrow_py_tensor_device(h, ctypes.byref(dev_type), ctypes.byref(dev_id)))
        if rc != 0:
            raise RuntimeError(f"marrow_py_tensor_device failed: {rc}")
        return (int(dev_type.value), int(dev_id.value))

    def __dlpack__(
        self,
        *,
        stream: int | None = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ):
        _ = (stream, max_version)
        h = self._require_open()
        cur_dev = self.__dlpack_device__()
        if dl_device is not None and tuple(dl_device) != cur_dev:
            raise BufferError(f"cross-device DLPack export unsupported: have {cur_dev}, requested {tuple(dl_device)}")
        export_h = h
        temp_clone: Tensor | None = None
        if copy is True:
            if cur_dev[0] != 1:
                raise BufferError("DLPack copy=True is only supported for CPU tensors")
            temp_clone = Tensor.from_f32(self.to_list(), self.shape, lib=self._lib)
            export_h = temp_clone._handle
        ptr = self._lib.marrow_py_to_dlpack(export_h)
        if temp_clone is not None:
            temp_clone.close()
        if not ptr:
            raise RuntimeError("marrow_py_to_dlpack returned null")
        destructor_ptr = ctypes.cast(self._lib.marrow_py_dlpack_capsule_destructor, ctypes.c_void_p)
        return _PyCapsule_New(ctypes.c_void_p(ptr), _DLPACK_NAME, destructor_ptr)

    @classmethod
    def from_dlpack(cls, external, lib: ctypes.CDLL | None = None) -> "Tensor":
        bridge = lib if lib is not None else load_dlpack_bridge()
        cap = external.__dlpack__() if hasattr(external, "__dlpack__") else external
        if isinstance(cap, int):
            h = int(bridge.marrow_py_from_dlpack(ctypes.c_void_p(cap)))
        else:
            if not _PyCapsule_IsValid(cap, _DLPACK_NAME):
                raise ValueError("invalid or already-consumed DLPack capsule")
            ptr = _PyCapsule_GetPointer(cap, _DLPACK_NAME)
            _PyCapsule_SetName(cap, _DLPACK_USED_NAME)
            h = int(bridge.marrow_py_from_dlpack(ctypes.c_void_p(ptr)))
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
            # The native library may already be unloaded during interpreter shutdown.
            pass
