$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Root = Resolve-Path (Join-Path $Here "..\..\..")
$Python = "C:\Users\26052\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
$Script = Join-Path $Root "03_推理\l2_realtime_reminder.py"
$Model = Join-Path $Root "03_推理\models\l2_reminder_s03_s04.json"

Set-Location $Here

Write-Host "============================================================"
Write-Host "SeeMe Level 2 - Real-time Reminder"
Write-Host "============================================================"
Write-Host "Current dir: $Here"
Write-Host "Python: $Python"
Write-Host "Script: $Script"
Write-Host "Model: $Model"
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

if (-not (Test-Path -LiteralPath $Model)) {
    Write-Host "[ERROR] Model not found: $Model"
    Write-Host "Run: cd ..\..\..\02_处理; python l2_train_deploy.py --names l2_s03 l2_s04"
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host "[START] 3s resting baseline, then model-based ok/remind prediction."
Write-Host "[MODEL] ok = rest/negative/light/normal; remind = heavy/fast"
Write-Host "[OUTPUT] p(remind)>=0.55 for 2 windows -> strong vibration; 1 ok window -> off"
Write-Host "[EXIT] Press Ctrl+C while running. The script will send motor OFF."
Write-Host ""

& $Python $Script --model $Model --emg-port COM4 --nano-port COM5
$Code = $LASTEXITCODE

Write-Host ""
Write-Host "[DONE] Exit code: $Code"
Read-Host "Press Enter to exit"
exit $Code
