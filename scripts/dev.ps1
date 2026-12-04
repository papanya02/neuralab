# Neural Lab development script (PowerShell, Windows).
#
# Starts the FastAPI backend with auto-reload and the Vite dev server.
# The Vite dev server proxies /api to the backend (see frontend/vite.config.ts).
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts/dev.ps1 [-Port 8000]

param(
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "Backend virtual environment missing. Run scripts/setup.ps1 first."
}

$env:PYTHONPATH = $Root
$env:NEURALAB_BACKEND_PORT = "$Port"

Write-Host "Starting backend on http://127.0.0.1:$Port (reload) ..." -ForegroundColor Cyan
$backend = Start-Process -FilePath $VenvPython `
    -ArgumentList @("-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1", "--port", "$Port", "--reload") `
    -WorkingDirectory $Root -PassThru

try {
    Push-Location (Join-Path $Root "frontend")
    try {
        Write-Host "Starting Vite dev server ..." -ForegroundColor Cyan
        npm run dev
    } finally {
        Pop-Location
    }
} finally {
    if ($backend -and -not $backend.HasExited) {
        Write-Host "Stopping backend ..."
        Stop-Process -Id $backend.Id -Force -ErrorAction SilentlyContinue
    }
}
