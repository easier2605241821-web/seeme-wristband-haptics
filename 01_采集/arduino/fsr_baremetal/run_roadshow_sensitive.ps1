$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = "C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
$Script = Join-Path $Here "cosmetics_remind.py"

Set-Location $Here

Write-Host "============================================================"
Write-Host "SeeMe Route B - Roadshow Sensitive Mode"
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

Write-Host "[START] Sensitive mode: easier EMG trigger, more demo-friendly but less clean."
Write-Host "[PARAM] EMG lo/mid/hi = 1.35 / 1.65 / 2.2"
Write-Host "[EXIT] Press Ctrl+C while running. The script will send motor OFF."
Write-Host ""

& $Python $Script --mode both --baseline-s 3 --lo 1.35 --mid 1.65 --hi 2.2 --min-uv 32 --confirm-ms 120 --release-ms 450 --min-hold-ms 550 --emg-sustain-level 2 --emg-sustain-output 3 --tap-lo 7.0 --tap-mid 9.3 --tap-hi 10.8 --rate-n 6 --emg-gate-ms 600 --haptic-style semantic --light-pulse-ms 150 --pulse-ms 700 --fast-pulse-ms 220 --fast-gap-ms 120 --tap-cooldown-ms 900 --system-ms 500
$Code = $LASTEXITCODE

Write-Host ""
Write-Host "[DONE] Exit code: $Code"
Read-Host "Press Enter to exit"
exit $Code
