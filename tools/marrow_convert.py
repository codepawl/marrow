"""Safe offline PyTorch `.pt`/`.pth` converter (`weights_only=True`) to `.safetensors` or `.mckpt`."""

from __future__ import annotations

import argparse
import json
import struct
import sys
import zipfile
from pathlib import Path

import torch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TORCH_DTYPE_TO_SAFETENSORS = {
    torch.float32: "F32",
    torch.float64: "F64",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
}


def encode_safetensors_bytes(state_dict: dict[str, torch.Tensor]) -> bytes:
    """Serialize a flat tensor dictionary into little-endian safetensors bytes."""
    header: dict[str, dict] = {}
    payload_chunks: list[bytes] = []
    offset = 0
    for name in sorted(state_dict):
        tensor = state_dict[name].detach().contiguous().cpu()
        if tensor.dtype not in TORCH_DTYPE_TO_SAFETENSORS:
            raise ValueError(f"Unsupported tensor dtype for {name}: {tensor.dtype}")
        raw_bytes = tensor.view(torch.uint8).numpy().tobytes() if False else tensor_to_raw_le_bytes(tensor)
        end_offset = offset + len(raw_bytes)
        header[name] = {
            "dtype": TORCH_DTYPE_TO_SAFETENSORS[tensor.dtype],
            "shape": list(tensor.shape),
            "data_offsets": [offset, end_offset],
        }
        payload_chunks.append(raw_bytes)
        offset = end_offset
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(payload_chunks)


def tensor_to_raw_le_bytes(tensor: torch.Tensor) -> bytes:
    """Convert a contiguous CPU tensor to raw little-endian bytes without requiring NumPy."""
    storage = tensor.untyped_storage()
    byte_count = tensor.numel() * tensor.element_size()
    start_byte = tensor.storage_offset() * tensor.element_size()
    return bytes(storage[start_byte : start_byte + byte_count])


def convert_checkpoint(input_path: Path, output_path: Path, output_format: str) -> int:
    loaded = torch.load(str(input_path), map_location="cpu", weights_only=True)
    if not isinstance(loaded, dict):
        raise ValueError("Expected checkpoint dict / state_dict from weights_only=True load")
    state_dict = loaded.get("state_dict", loaded) if "state_dict" in loaded and isinstance(loaded["state_dict"], dict) else loaded
    tensor_map = {key: value for key, value in state_dict.items() if isinstance(value, torch.Tensor)}
    if not tensor_map:
        raise ValueError("No tensor entries found in checkpoint")

    weights_blob = encode_safetensors_bytes(tensor_map)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_format == "safetensors":
        output_path.write_bytes(weights_blob)
    elif output_format == "mckpt":
        empty_optim = encode_safetensors_bytes({})
        meta_json = json.dumps(
            {
                "format": "mckpt",
                "version": 1,
                "step": int(loaded.get("step", 0)) if isinstance(loaded.get("step", 0), (int, float)) else 0,
                "epoch": int(loaded.get("epoch", 0)) if isinstance(loaded.get("epoch", 0), (int, float)) else 0,
                "lr": float(loaded.get("lr", 0.0)) if isinstance(loaded.get("lr", 0.0), (int, float)) else 0.0,
                "grad_scaler": 1.0,
                "philox_seed": 0,
                "philox_offset": 0,
                "scheduler_state": {"name": "none", "last_step": 0},
            },
            separators=(",", ":"),
        ).encode("utf-8")
        with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr("weights.safetensors", weights_blob)
            archive.writestr("optim.safetensors", empty_optim)
            archive.writestr("meta.json", meta_json)
    else:
        raise ValueError(f"Unsupported output format: {output_format}")
    return len(tensor_map)


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert .pt/.pth checkpoints safely into safetensors or .mckpt.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--format", choices=("safetensors", "mckpt"), default="safetensors")
    args = parser.parse_args()
    count = convert_checkpoint(args.input, args.output, args.format)
    print(f"Converted {count} tensors -> {args.output} ({args.format})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
