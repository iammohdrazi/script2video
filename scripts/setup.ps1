<#
.SYNOPSIS
    Sets up the local .venv environment for script2video on Windows 11 (RTX 50-series / CUDA 12.8+).

.DESCRIPTION
    - Creates a project-local virtual environment at .venv (never installs globally).
    - Upgrades pip/setuptools/wheel.
    - Installs PyTorch with CUDA 12.8+ wheels (required for NVIDIA Blackwell RTX 5060).
    - Installs script2video and its pinned dependencies in editable mode.
    - Points HF_HOME to models_cache/ inside the project.
#>

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
$VenvDir = Join-Path $ProjectRoot ".venv"
$ModelsCache = Join-Path $ProjectRoot "models_cache"

Push-Location $ProjectRoot
try {
    Write-Host "=== script2video Windows Setup ===" -ForegroundColor Cyan
    Write-Host "Project root: $ProjectRoot"

    # Prefer Python 3.12 or 3.11 if available via py launcher.
    $PythonCmd = $null
    if (Get-Command py -ErrorAction SilentlyContinue) {
        $prevErrorAction = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            foreach ($ver in @("-3.12", "-3.11")) {
                & py $ver --version 1>$null 2>$null
                if ($LASTEXITCODE -eq 0) {
                    $PythonCmd = "py $ver"
                    break
                }
            }
        }
        finally {
            $ErrorActionPreference = $prevErrorAction
        }
    }
    if (-not $PythonCmd) {
        if (Get-Command python -ErrorAction SilentlyContinue) {
            $PythonCmd = "python"
        } else {
            throw "Python 3.11 or 3.12 was not found. Install with: winget install Python.Python.3.12"
        }
    }

    Write-Host "Using Python: $PythonCmd" -ForegroundColor Green

    if (-not (Test-Path $VenvDir)) {
        Write-Host "Creating virtual environment at .venv..."
        Invoke-Expression "$PythonCmd -m venv `"$VenvDir`""
        if ($LASTEXITCODE -ne 0) { throw "Failed to create .venv." }
    } else {
        Write-Host "Virtual environment .venv already exists. Reusing it."
    }

    $ActivateScript = Join-Path $VenvDir "Scripts\Activate.ps1"
    if (-not (Test-Path $ActivateScript)) {
        throw "Could not find activation script: $ActivateScript"
    }
    . $ActivateScript

    # Keep all Hugging Face downloads strictly inside the project.
    New-Item -ItemType Directory -Force -Path $ModelsCache | Out-Null
    $env:HF_HOME = $ModelsCache
    $env:CUDA_VISIBLE_DEVICES = "0"

    Write-Host "Upgrading pip, setuptools, and wheel inside .venv..."
    python -m pip install --upgrade pip "setuptools==75.8.0" "wheel==0.45.1"
    if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }

    Write-Host "Installing PyTorch (CUDA 12.8+ for NVIDIA RTX 5060 / Blackwell)..." -ForegroundColor Cyan
    python -m pip install "torch==2.7.0" "torchvision==0.22.0" "torchaudio==2.7.0" `
        --index-url https://download.pytorch.org/whl/cu128
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to install PyTorch CUDA 12.8 wheels. Check your internet connection and NVIDIA driver."
    }

    Write-Host "Installing pinned script2video dependencies (editable + dev tools)..."
    python -m pip install -e ".[dev]"
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }

    if (-not (Test-Path (Join-Path $ProjectRoot ".env"))) {
        Write-Host ""
        Write-Host "Next step: Copy .env.example to .env and add your read-only HF_TOKEN:" -ForegroundColor Yellow
        Write-Host "  Copy-Item .env.example .env"
    }

    Write-Host ""
    Write-Host "Running system check..." -ForegroundColor Cyan
    python (Join-Path $ScriptDir "check_system.py")
    Write-Host ""
    Write-Host "Setup complete! Activate anytime with: .\.venv\Scripts\Activate.ps1" -ForegroundColor Green
}
finally {
    Pop-Location
}
