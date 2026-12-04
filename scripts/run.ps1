# Neural Lab production-style run script (PowerShell, Windows).
#
# Builds the frontend if needed, then starts the FastAPI backend which serves
# both the API and the built SPA from one origin.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts/run.ps1 [-Port 8000]

param(
    [int]$Port = 8000,
    [string]$HostAddress = "127.0.0.1"
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
$Python27 = Join-Path $Root ".runtime\python27\python.exe"

if (-not (Test-Path $VenvPython)) {
    throw "Backend virtual environment missing. Run scripts/setup.ps1 first."
}
if (-not (Test-Path $Python27)) {
    Write-Host "Warning: Python 2.7 runtime missing. Training and inspection will be unavailable." -ForegroundColor Yellow
}

$Dist = Join-Path $Root "frontend\dist"
if (-not (Test-Path $Dist)) {
    Write-Host "Building frontend ..."
    Push-Location (Join-Path $Root "frontend")
    try {
        npm run build
        if ($LASTEXITCODE -ne 0) { throw "Frontend build failed." }
    } finally {
        Pop-Location
    }
}

$env:PYTHONPATH = $Root
Write-Host ""
Write-Host "Neural Lab: http://${HostAddress}:$Port" -ForegroundColor Cyan
Write-Host "API docs:   http://${HostAddress}:$Port/docs" -ForegroundColor Cyan
Write-Host "Press Ctrl+C to stop."
Write-Host ""

& $VenvPython -m uvicorn backend.app.main:app --host $HostAddress --port $Port
