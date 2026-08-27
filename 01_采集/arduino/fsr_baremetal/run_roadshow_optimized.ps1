$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = "C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
$Script = Join-Path $Here "cosmetics_remind.py"

Set-Location $Here

Write-Host "============================================================"
Write-Host "SeeMe Route B - Roadshow Optimized Stable Mode"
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

Write-Host "[START] 3s resting baseline, then optimized real-time reminder."
Write-Host "[PARAM] EMG top3 lo/mid/hi = 2.2 / 2.8 / 3.6, level3 => sustained strong"
Write-Host "[PARAM] EMG min active peak=50uV, valid baseline peak = 12..42uV"
Write-Host "[PARAM] TAP lo/mid/hi = 12.5 / 15.0 / 17.0, rate-n=7, cooldown=1000ms"
Write-Host "[GUARD] Motion gate=2.5m/s2, EMG gate after tap=800ms"
Write-Host "[EXIT] Press Ctrl+C while running. The script will send motor OFF."
Write-Host ""

& $Python $Script --mode both --baseline-s 3 --lo 2.2 --mid 2.8 --hi 3.6 --hyst 0.82 --min-uv 50 --emg-score top3 --min-base-uv 12 --max-base-uv 42 --window-frames 16 --smooth-ms 220 --confirm-ms 220 --release-ms 220 --min-hold-ms 350 --emg-sustain-level 3 --emg-sustain-output 3 --emg-motion-gate 2.5 --tap-lo 12.5 --tap-mid 15.0 --tap-hi 17.0 --tap-release 0.45 --rate-window-s 2 --rate-n 7 --emg-gate-ms 800 --haptic-style semantic --light-pulse-ms 100 --pulse-ms 300 --fast-pulse-ms 130 --fast-gap-ms 90 --tap-cooldown-ms 1000 --system-ms 250 @args
$Code = $LASTEXITCODE

Write-Host ""
Write-Host "[DONE] Exit code: $Code"
Read-Host "Press Enter to exit"
exit $Code
