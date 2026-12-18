<#
.SYNOPSIS
    Windows task runner for script2video (equivalent of a Makefile).

.EXAMPLE
    .\tasks.ps1 setup
    .\tasks.ps1 check
    .\tasks.ps1 lint
    .\tasks.ps1 test
    .\tasks.ps1 run -Script data/scripts/sample.md -DryRun
#>
param(
    [Parameter(Position = 0, Mandatory = $true)]
    [ValidateSet("setup", "check", "lint", "format", "test", "run")]
    [string]$Task,

    [string]$Script = "data/scripts/sample.md",
    [string]$Out = "data/outputs",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$VenvRuff = Join-Path $ProjectRoot ".venv\Scripts\ruff.exe"
$VenvBlack = Join-Path $ProjectRoot ".venv\Scripts\black.exe"
$VenvPytest = Join-Path $ProjectRoot ".venv\Scripts\pytest.exe"

function Require-Venv {
    if (-not (Test-Path $VenvPython)) {
        throw "Virtual environment not found at .venv. Run '.\tasks.ps1 setup' first."
    }
}

Push-Location $ProjectRoot
try {
    switch ($Task) {
        "setup" {
            & (Join-Path $ProjectRoot "scripts\setup.ps1")
        }
        "check" {
            Require-Venv
            & $VenvPython (Join-Path $ProjectRoot "scripts\check_system.py")
        }
        "lint" {
            Require-Venv
            & $VenvRuff check src tests scripts
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            & $VenvBlack --check src tests scripts
            exit $LASTEXITCODE
        }
        "format" {
            Require-Venv
            & $VenvRuff check --fix src tests scripts
            & $VenvBlack src tests scripts
        }
        "test" {
            Require-Venv
            & $VenvPytest
            exit $LASTEXITCODE
        }
        "run" {
            Require-Venv
            $argsList = @("-m", "script2video.cli", "run", $Script, "--out", $Out)
            if ($DryRun) {
                $argsList += "--dry-run"
            }
            & $VenvPython @argsList
            exit $LASTEXITCODE
        }
    }
}
finally {
    Pop-Location
}
