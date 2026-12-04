# Neural Lab setup (PowerShell, Windows).
#
# This script is idempotent: it checks for existing components and only installs
# what is missing. It never modifies the original src/ tree.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
#
# Prerequisites:
#   * Python 2.7.18 installed at .runtime/python27 (see the note below).
#   * Python 3.10+ on PATH (the backend venv uses 3.12).
#   * Node.js 20+ and npm on PATH.

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Python27 = Join-Path $Root ".runtime\python27\python.exe"
$Venv = Join-Path $Root ".venv"
$VenvPython = Join-Path $Venv "Scripts\python.exe"

Write-Host "== Neural Lab setup ==" -ForegroundColor Cyan
Write-Host "Repository: $Root"

# ---------------------------------------------------------------------------
# 1. Python 2.7 runtime
# ---------------------------------------------------------------------------
if (-not (Test-Path $Python27)) {
    Write-Host ""
    Write-Host "Python 2.7.18 was not found at:" -ForegroundColor Yellow
    Write-Host "  $Python27"
    Write-Host ""
    Write-Host "The original Legacy source is Python 2.6/2.7 and must run natively."
    Write-Host "Install the official Windows build into .runtime/python27, for example:"
    Write-Host ""
    Write-Host "  1. Download python-2.7.18.amd64.msi from https://www.python.org/downloads/release/python-2718/"
    Write-Host "  2. Run:  msiexec /a python-2.7.18.amd64.msi /qb TARGETDIR=`"$Root\.runtime\python27`""
    Write-Host "     (an administrative install is enough; no system-wide registration is needed)"
    Write-Host ""
    Write-Host "Then re-run this script."
    exit 1
}

$py27Version = & $Python27 -c "import sys; print(sys.version.split()[0])"
Write-Host "Python 2.7: $py27Version  ($Python27)"

# ---------------------------------------------------------------------------
# 2. Python 2.7 packages
# ---------------------------------------------------------------------------
Write-Host "Installing Legacy worker dependencies into .runtime/python27 ..."
& $Python27 -m pip install --disable-pip-version-check -r (Join-Path $Root "requirements-legacy.txt")
if ($LASTEXITCODE -ne 0) { throw "Failed to install Python 2.7 dependencies." }

# ---------------------------------------------------------------------------
# 3. Python 3 backend venv
# ---------------------------------------------------------------------------
if (-not (Test-Path $VenvPython)) {
    Write-Host "Creating Python 3 virtual environment at .venv ..."
    $py3 = Get-Command python -ErrorAction SilentlyContinue
    if (-not $py3) { $py3 = Get-Command py -ErrorAction SilentlyContinue }
    if (-not $py3) { throw "Python 3 was not found on PATH. Install Python 3.12 and retry." }
    & $py3.Source -m venv $Venv
    if ($LASTEXITCODE -ne 0) { throw "Failed to create the backend virtual environment." }
}

Write-Host "Installing backend dependencies ..."
& $VenvPython -m pip install --disable-pip-version-check --upgrade pip | Out-Null
& $VenvPython -m pip install --disable-pip-version-check -r (Join-Path $Root "requirements-backend.txt")
if ($LASTEXITCODE -ne 0) { throw "Failed to install backend dependencies." }

# ---------------------------------------------------------------------------
# 4. Frontend dependencies
# ---------------------------------------------------------------------------
Push-Location (Join-Path $Root "frontend")
try {
    if (-not (Test-Path "node_modules")) {
        Write-Host "Installing frontend dependencies ..."
        npm install
        if ($LASTEXITCODE -ne 0) { throw "npm install failed." }
    } else {
        Write-Host "Frontend dependencies already present."
    }
} finally {
    Pop-Location
}

# ---------------------------------------------------------------------------
# 5. Runtime directories
# ---------------------------------------------------------------------------
foreach ($dir in @(".neuralab", ".neuralab\artifacts", ".runtime\theano-cache")) {
    $path = Join-Path $Root $dir
    if (-not (Test-Path $path)) { New-Item -ItemType Directory -Path $path | Out-Null }
}

Write-Host ""
Write-Host "Setup complete." -ForegroundColor Green
Write-Host "Start the app with:  powershell -ExecutionPolicy Bypass -File scripts/run.ps1"
Write-Host "Or develop with:     powershell -ExecutionPolicy Bypass -File scripts/dev.ps1"
