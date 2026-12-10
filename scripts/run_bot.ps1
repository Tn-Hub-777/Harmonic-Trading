# Supervisor loop: keeps the bot running, restarts it 30 s after any crash.
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\run_bot.ps1 [-DryRun]
param([switch]$DryRun)
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }
New-Item -ItemType Directory -Force -Path (Join-Path $root "logs") | Out-Null
$botArgs = @("main.py", "live")
if ($DryRun) { $botArgs += "--dry-run" }
while ($true) {
    Add-Content -Path (Join-Path $root "logs\supervisor.log") -Value "$(Get-Date -Format o) starting bot $($botArgs -join ' ')"
    & $python @botArgs
    Add-Content -Path (Join-Path $root "logs\supervisor.log") -Value "$(Get-Date -Format o) bot exited with code $LASTEXITCODE; restarting in 30s"
    Start-Sleep -Seconds 30
}
