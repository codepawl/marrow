# One-command setup and verification helper for marrow on Windows (PowerShell 5.1+).
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$BloodCmd = Get-Command blood.exe -ErrorAction SilentlyContinue
if (-not $BloodCmd) {
    $BloodCmd = Get-Command blood -ErrorAction SilentlyContinue
}
if (-not $BloodCmd) {
    Write-Host "Missing 'blood' CLI (requires v0.0.22+)." -ForegroundColor Red
    Write-Host "Install Blood from https://github.com/anomalyco/blood/releases and add its bin folder to PATH."
    exit 1
}

if ($env:BLOOD_CC -and (Test-Path $env:BLOOD_CC -PathType Leaf)) {
    Write-Host "Using BLOOD_CC=$($env:BLOOD_CC)"
} else {
    $ClangCmd = Get-Command clang.exe -ErrorAction SilentlyContinue
    if (-not $ClangCmd) {
        if ($env:BLOOD_CC) {
            Write-Host "BLOOD_CC points to a missing file: $($env:BLOOD_CC)" -ForegroundColor Red
        }
        Write-Host "Missing 'clang.exe' (LLVM 21+ recommended for linking and NVPTX)." -ForegroundColor Red
        Write-Host "Set BLOOD_CC to your clang.exe path or add LLVM bin to PATH."
        exit 1
    }
    $env:BLOOD_CC = $ClangCmd.Source
}

Write-Host "==> Fetching dependencies, checking, and testing core workspace..."
& $BloodCmd.Source pkg fetch
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $BloodCmd.Source check
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $BloodCmd.Source test
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "==> Building release CLIs (build\marrow_run.exe, build\marrow_bench.exe)..."
New-Item -ItemType Directory -Force -Path (Join-Path $RepoRoot "build") | Out-Null
& $BloodCmd.Source build marrow_run.main --release -o (Join-Path $RepoRoot "build\marrow_run.exe")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $BloodCmd.Source build marrow_bench.main --release -o (Join-Path $RepoRoot "build\marrow_bench.exe")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$NvidiaSmi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
if ($NvidiaSmi) {
    Write-Host "Detected NVIDIA GPU (CUDA available)."
    Write-Host "Run live CUDA checks: uv run --no-project python tools/marrow_nvptx.py ; uv run --no-project python tools/run_cuda_checks.py"
}

Write-Host "Done! Binaries ready in build\marrow_run.exe and build\marrow_bench.exe." -ForegroundColor Green
