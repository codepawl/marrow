param(
    [switch]$Global,
    [switch]$CpuOnly,
    [string]$InstallDir = (Join-Path $env:USERPROFILE ".local\bin")
)
# One-command setup and verification helper for marrow on Windows (PowerShell 5.1+).
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$BloodCmd = Get-Command blood.exe -ErrorAction SilentlyContinue
if (-not $BloodCmd) {
    $BloodCmd = Get-Command blood -ErrorAction SilentlyContinue
}
if (-not $BloodCmd) {
    Write-Host "Missing 'blood' CLI (requires v0.0.30+)." -ForegroundColor Red
    Write-Host "Install Blood from https://github.com/anomalyco/blood/releases and add its bin folder to PATH."
    exit 1
}

if ($env:BLOOD_CC -and (Test-Path $env:BLOOD_CC -PathType Leaf)) {
    Write-Host "Using BLOOD_CC=$($env:BLOOD_CC)"
    $env:Path = "$(Split-Path -Parent $env:BLOOD_CC);$env:Path"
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

& $BloodCmd.Source --version
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "==> Fetching dependencies, checking, and testing core workspace..."
& $BloodCmd.Source pkg fetch
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $BloodCmd.Source check
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $BloodCmd.Source test
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$Targets = [ordered]@{
    marrow_run   = "marrow_run.main"
    marrow_bench = "marrow_bench.main"
    marrow_serve = "marrow_serve_bin.main"
    marrow_mcp   = "marrow_mcp.main"
    marrow_hub   = "marrow_hub_bin.main"
}
$Build = Join-Path $RepoRoot "build"
New-Item -ItemType Directory -Force -Path $Build | Out-Null
$Files = @()
foreach ($Name in $Targets.Keys) {
    $File = Join-Path $Build "$Name.exe"
    & $BloodCmd.Source build $Targets[$Name] --release -o $File
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $Files += $File
}

Write-Host "==> Building the marrow project command..."
$CliArgs = @($Build, "--with-hybrid")
if (-not $Global) { $CliArgs += "--portable" }
& uv run --no-project python "$PSScriptRoot/build_cli.py" @CliArgs
if ($LASTEXITCODE -ne 0) { throw "Could not build marrow.exe. Check uv and Clang." }
$Files += (Join-Path $Build "marrow.exe")
$Files += (Join-Path $Build "marrow_hybrid25.exe")

if (-not $CpuOnly -and (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue)) {
    foreach ($Tool in "nvcc", "ptxas", "llc", "opt", "uv") {
        if (-not (Get-Command $Tool -ErrorAction SilentlyContinue)) {
            throw "Missing $Tool for CUDA. Install the CUDA toolkit, LLVM and uv, or rerun scripts/install.ps1 -CpuOnly."
        }
    }
    & uv run --no-project python tools/build_cuda_train.py --all
    if ($LASTEXITCODE -ne 0) { throw "CUDA build failed. Set MARROW_GPU_ARCH if necessary, or rerun with -CpuOnly." }
    foreach ($Kernel in "train_ops", "graph_ops", "hybrid_ops", "e4_ops", "kernels") {
        $File = Join-Path $Build "marrow_cuda_$Kernel.cubin"
        if ((Get-Item -LiteralPath $File).Length -eq 0) { throw "Empty cubin $File" }
        $Files += $File
    }
} else {
    Write-Host "Skipping CUDA compilation. Run uv run --no-project python tools/build_cuda_train.py --all to add kernels."
}
if ($Global) {
    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    foreach ($File in $Files) { Copy-Item -LiteralPath $File -Destination $InstallDir -Force }
    Write-Host "Installed $($Files.Count) files to $InstallDir" -ForegroundColor Green
}
Write-Host "Built $($Files.Count) files in $Build" -ForegroundColor Green
