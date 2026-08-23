$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = "C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
$Launcher = Join-Path $Here "run_l2_reminder.py"

Set-Location $Here

Write-Host "============================================================"
Write-Host "SeeMe Level 2 - Real-time Reminder"
Write-Host "============================================================"
Write-Host "Current dir: $Here"
Write-Host "Python: $Python"
Write-Host "Launcher: $Launcher"
Write-Host ""

if (-not (Test-Path -LiteralPath $Python)) {
    Write-Host "[ERROR] Python not found: $Python"
    Read-Host "Press Enter to exit"
    exit 1
}

if (-not (Test-Path -LiteralPath $Launcher)) {
    Write-Host "[ERROR] Launcher not found: $Launcher"
    Read-Host "Press Enter to exit"
    exit 1
}

& $Python $Launcher @args
$Code = $LASTEXITCODE

Write-Host ""
Write-Host "[DONE] Exit code: $Code"
Read-Host "Press Enter to exit"
exit $Code
