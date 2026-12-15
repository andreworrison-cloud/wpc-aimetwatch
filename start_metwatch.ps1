param(
    [switch]$NoCatchup,
    [int]$MaxHours = 24
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

$venvAct = Join-Path $PSScriptRoot ".venv\Scripts\Activate.ps1"
if (Test-Path $venvAct) {
    . $venvAct
}

Write-Host "=== WPC MetWatch AI Flash Flood Co-Pilot (Laptop Launcher) ===" -ForegroundColor Cyan

if (-not $NoCatchup) {
    Write-Host "Running TLE Catch-Up Backfill (max ${MaxHours}h) + IEM FF.W Verification..." -ForegroundColor Yellow
    python tle_qpf_engine.py --catchup --max-hours $MaxHours --verify
}

Write-Host "Starting WPC MetWatch Web Dashboard at http://127.0.0.1:8765 ..." -ForegroundColor Green
python metwatch_web.py
