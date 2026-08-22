$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = "C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
$Script = Join-Path $Here "cosmetics_remind.py"

Set-Location $Here

Write-Host "============================================================"
Write-Host "SeeMe Route B - Roadshow Restore 20260822_183635"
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

Write-Host "[RESTORE] Reconstructed from data\vib_log\cosmetic_20260822_183635_baseline.txt"
Write-Host "[PARAM] EMG lo/mid/hi = 1.6 / 1.8 / 2.4, max-channel score"
Write-Host "[PARAM] EMG smooth/confirm/release/hold = 150 / 40 / 250 / 300 ms"
Write-Host "[PARAM] TAP lo/mid/hi = 7.0 / 9.3 / 10.8, rate-n=6"
Write-Host "[PATTERN] light=150ms, heavy tap=700ms, fast tap=220+120+220ms, cooldown=900ms"
Write-Host "[EXIT] Press Ctrl+C while running. The script will send motor OFF."
Write-Host ""

& $Python $Script --mode both --baseline-s 3 --lo 1.6 --mid 1.8 --hi 2.4 --hyst 0.8 --min-uv 25 --emg-score max --min-base-uv 12 --max-base-uv 60 --window-frames 12 --smooth-ms 150 --confirm-ms 40 --release-ms 250 --min-hold-ms 300 --emg-sustain-level 2 --emg-sustain-output 3 --tap-lo 7.0 --tap-mid 9.3 --tap-hi 10.8 --tap-release 0.5 --pulse-ms 700 --light-pulse-ms 150 --fast-pulse-ms 220 --fast-gap-ms 120 --system-ms 500 --tap-cooldown-ms 900 --rate-window-s 2 --rate-n 6 --emg-gate-ms 600 --emg-motion-gate 0 --haptic-style semantic
$Code = $LASTEXITCODE

Write-Host ""
Write-Host "[DONE] Exit code: $Code"
Read-Host "Press Enter to exit"
exit $Code
