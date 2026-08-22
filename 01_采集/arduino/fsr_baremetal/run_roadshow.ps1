$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = "C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
$Script = Join-Path $Here "cosmetics_remind.py"

Set-Location $Here

Write-Host "============================================================"
Write-Host "SeeMe Route B - Roadshow Mode"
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

Write-Host "[START] 3s resting baseline, then real-time reminder."
Write-Host "[PARAM] EMG top3 lo/mid/hi = 2.4 / 3.2 / 5.0, only level3 => sustained strong"
Write-Host "[PARAM] EMG valid baseline peak = 12..42uV, min active peak=55uV"
Write-Host "[PARAM] TAP lo/mid/hi = 12.5 / 15.0 / 17.0, rate-n=8"
Write-Host "[PATTERN] light=120ms, heavy tap=320ms, fast tap=140+80+140ms, cooldown=900ms"
Write-Host "[EXIT] Press Ctrl+C while running. The script will send motor OFF."
Write-Host ""

& $Python $Script --mode both --baseline-s 3 --lo 2.4 --mid 3.2 --hi 5.0 --min-uv 55 --emg-score top3 --max-base-uv 42 --smooth-ms 180 --confirm-ms 250 --release-ms 150 --min-hold-ms 250 --emg-sustain-level 3 --emg-sustain-output 3 --emg-motion-gate 2.5 --tap-lo 12.5 --tap-mid 15.0 --tap-hi 17.0 --rate-n 8 --emg-gate-ms 700 --haptic-style semantic --light-pulse-ms 120 --pulse-ms 320 --fast-pulse-ms 140 --fast-gap-ms 80 --tap-cooldown-ms 900 --system-ms 300
$Code = $LASTEXITCODE

Write-Host ""
Write-Host "[DONE] Exit code: $Code"
Read-Host "Press Enter to exit"
exit $Code
