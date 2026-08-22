$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = "C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
$Script = Join-Path $Here "cosmetics_remind.py"

Set-Location $Here

Write-Host "============================================================"
Write-Host "SeeMe Route B - Roadshow Legacy Mode"
Write-Host "============================================================"
Write-Host "Current dir: $Here"
Write-Host "Python: $Python"
Write-Host "Script: $Script"
Write-Host ""

if (-not (Test-Path -LiteralPath $Python)) {
    Write-Host "[ERROR] Python not found: $Python"
    Read-Host "Press Enter to exit"
    exit 1
}

if (-not (Test-Path -LiteralPath $Script)) {
    Write-Host "[ERROR] Script not found: $Script"
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host "[START] Legacy vibration style: level + duration, no semantic double-tap patterns."
Write-Host "[PARAM] EMG lo/mid/hi = 1.8 / 2.2 / 2.4"
Write-Host "[PARAM] TAP lo/mid/hi = 7.0 / 9.5 / 11.0"
Write-Host "[EXIT] Press Ctrl+C while running. The script will send motor OFF."
Write-Host ""

& $Python $Script --mode both --baseline-s 3 --lo 1.8 --mid 2.2 --hi 2.4 --tap-lo 7.0 --tap-mid 9.5 --tap-hi 11.0 --emg-gate-ms 600 --haptic-style legacy --pulse-ms 250
$Code = $LASTEXITCODE

Write-Host ""
Write-Host "[DONE] Exit code: $Code"
Read-Host "Press Enter to exit"
exit $Code
