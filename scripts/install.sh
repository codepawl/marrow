#!/usr/bin/env bash
# One-command setup and verification helper for marrow on macOS and Linux.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if ! command -v blood >/dev/null 2>&1; then
    echo "Missing 'blood' CLI (requires v0.0.22+)."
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

echo "==> Building release CLIs (build/marrow_run, build/marrow_bench)..."
mkdir -p build
blood build marrow_run.main --release -o build/marrow_run
blood build marrow_bench.main --release -o build/marrow_bench

echo "==> Detecting optional accelerators..."
OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"
if [[ "$OS_NAME" == "Darwin" && "$ARCH_NAME" == "arm64" ]]; then
    echo "Detected Apple Silicon ARM64 (Metal / MPS available)."
    echo "Run live Metal checks: /usr/bin/python3 tools/run_metal_checks.py"
fi
if command -v nvidia-smi >/dev/null 2>&1; then
    echo "Detected NVIDIA GPU (CUDA available)."
    echo "Run live CUDA checks: python3 tools/marrow_nvptx.py && python3 tools/run_cuda_checks.py"
fi

echo "Done! Binaries ready in build/marrow_run and build/marrow_bench."
