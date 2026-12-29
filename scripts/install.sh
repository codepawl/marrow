#!/usr/bin/env bash
# One-command setup and verification helper for marrow on macOS and Linux.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if ! command -v blood >/dev/null 2>&1; then
    echo "Missing 'blood' CLI (requires v0.0.25+)."
    echo "Install Blood from https://github.com/anomalyco/blood/releases and add it to PATH."
    exit 1
fi

if ! command -v clang >/dev/null 2>&1; then
    echo "Missing 'clang' compiler (needed for FFI shims and linking)."
    exit 1
fi

echo "==> Blood version:"
blood --version || true

echo "==> Fetching dependencies, checking, and testing core workspace..."
blood pkg fetch
blood check
blood test

echo "==> Building release CLIs in build/"
mkdir -p build
blood build marrow_run.main --release -o build/marrow_run
blood build marrow_bench.main --release -o build/marrow_bench
blood build marrow_serve_bin.main --release -o build/marrow_serve
blood build marrow_mcp.main --release -o build/marrow_mcp
blood build marrow_hub_bin.main --release -o build/marrow_hub
# The Hybrid trainer links the CUDA shim even for CPU training.
if [[ "$(uname -s)" == Linux ]]; then
    python3 scripts/build_cli.py build --with-hybrid
else
    python3 scripts/build_cli.py build
fi

if command -v nvidia-smi >/dev/null 2>&1 && [[ "${MARROW_CPU_ONLY:-0}" != 1 ]]; then
    for tool in nvcc ptxas llc opt uv; do
        if ! command -v "$tool" >/dev/null 2>&1; then
            echo "Missing $tool for CUDA. Install the CUDA toolkit, LLVM and uv, or set MARROW_CPU_ONLY=1." >&2
            exit 1
        fi
    done
    uv run --no-project python tools/build_cuda_train.py --all
fi
echo "Done. Run build/marrow_run doctor to check your devices."
