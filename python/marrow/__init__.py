"""Thin zero-dependency Python wrapper around marrow native binaries and C ABI exports."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

__version__ = "0.3.5"


def default_binary(name: str = "marrow_run") -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    suffix = ".exe" if Path("C:/").exists() else ""
    return repo_root / "build" / f"{name}{suffix}"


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
) -> int:
    kv_dim = kv_heads * head_dim
    layer_elems = dim * dim + 2 * dim * kv_dim + dim * dim + 3 * dim * hidden
    total_params = 2 * vocab * dim + depth * layer_elems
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
