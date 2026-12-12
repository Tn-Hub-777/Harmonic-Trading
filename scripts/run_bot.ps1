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
    $code = $LASTEXITCODE
    if ($code -eq 2) {
        # Exit code 2 = refused for a safety/configuration reason (bad .env, real account without gates,
        # second instance). Restarting would not fix it - a human must look at logs\bot.log.
        Add-Content -Path (Join-Path $root "logs\supervisor.log") -Value "$(Get-Date -Format o) bot refused to start (exit 2); NOT restarting - see logs\bot.log"
        exit 2
    }
    Add-Content -Path (Join-Path $root "logs\supervisor.log") -Value "$(Get-Date -Format o) bot exited with code $code; restarting in 30s"
    Start-Sleep -Seconds 30
}
