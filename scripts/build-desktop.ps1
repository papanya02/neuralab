# Build the Neural Lab desktop application (Windows, PyInstaller onedir).
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts/build-desktop.ps1
#   powershell -ExecutionPolicy Bypass -File scripts/build-desktop.ps1 -Zip
#
# Output:
#   dist\NeuralLab\NeuralLab.exe

param(
    [switch]$SkipFrontend,
    [switch]$SkipInstall,
    [switch]$Zip
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
$Python27 = Join-Path $Root ".runtime\python27\python.exe"
$Frontend = Join-Path $Root "frontend"

if (-not (Test-Path $VenvPython)) {
    throw "Backend virtual environment missing. Run scripts/setup.ps1 first."
}
if (-not (Test-Path $Python27)) {
    throw "Python 2.7 runtime missing. Run scripts/setup.ps1 first."
}

if (-not $SkipInstall) {
    Write-Host "Installing build dependencies ..." -ForegroundColor Cyan
    & $VenvPython -m pip install -r requirements-backend.txt -r requirements-desktop.txt
    if ($LASTEXITCODE -ne 0) { throw "pip install failed." }
}

if (-not $SkipFrontend) {
    if (-not (Test-Path (Join-Path $Frontend "node_modules"))) {
        Write-Host "Installing frontend dependencies ..." -ForegroundColor Cyan
        Push-Location $Frontend
        try {
            npm ci
            if ($LASTEXITCODE -ne 0) { throw "npm ci failed." }
        } finally {
            Pop-Location
        }
    }
    Write-Host "Building frontend ..." -ForegroundColor Cyan
    Push-Location $Frontend
    try {
        npm run build
        if ($LASTEXITCODE -ne 0) { throw "Frontend build failed." }
    } finally {
        Pop-Location
    }
}

Write-Host "Running PyInstaller ..." -ForegroundColor Cyan
& $VenvPython -m PyInstaller --noconfirm --clean packaging\NeuralLab.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed." }

$Exe = Join-Path $Root "dist\NeuralLab\NeuralLab.exe"
if (-not (Test-Path $Exe)) { throw "Build finished without $Exe" }

if ($Zip) {
    $Archive = Join-Path $Root "dist\NeuralLab-win64.zip"
    if (Test-Path $Archive) { Remove-Item $Archive -Force }
    Write-Host "Creating $Archive ..." -ForegroundColor Cyan
    Compress-Archive -Path (Join-Path $Root "dist\NeuralLab\*") -DestinationPath $Archive
}

Write-Host ""
Write-Host "Desktop build ready:" -ForegroundColor Green
Write-Host "  $Exe"
if ($Zip) { Write-Host "  $Archive" }
