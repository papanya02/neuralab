# Neural Lab test runner (PowerShell, Windows).
#
# Runs the backend numerical/API tests and the frontend unit tests.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts/test.ps1 [-SkipFrontend]

param(
    [switch]$SkipFrontend
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "Backend virtual environment missing. Run scripts/setup.ps1 first."
}

$env:PYTHONPATH = $Root

Write-Host "== Backend tests ==" -ForegroundColor Cyan
& $VenvPython -m pytest backend/tests -q
$backendExit = $LASTEXITCODE

if (-not $SkipFrontend) {
    Write-Host ""
    Write-Host "== Frontend tests ==" -ForegroundColor Cyan
    Push-Location (Join-Path $Root "frontend")
    try {
        npm test
        $frontendExit = $LASTEXITCODE
    } finally {
        Pop-Location
    }
} else {
    $frontendExit = 0
}

if ($backendExit -ne 0 -or $frontendExit -ne 0) {
    Write-Host "Tests failed (backend=$backendExit, frontend=$frontendExit)." -ForegroundColor Red
    exit 1
}

Write-Host "All tests passed." -ForegroundColor Green
