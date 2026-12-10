# Registers two Windows Task Scheduler tasks that start at logon and restart on failure:
#   HarmonicBot          -> scripts\run_bot.ps1   (add -DryRun to install in dry-run mode)
#   HarmonicBotWatchdog  -> scripts\run_watchdog.ps1
# Run from an elevated or normal PowerShell:  powershell -ExecutionPolicy Bypass -File scripts\install_tasks.ps1
# Remove with: Unregister-ScheduledTask -TaskName HarmonicBot,HarmonicBotWatchdog -Confirm:$false
param([switch]$DryRun)
$root = Split-Path -Parent $PSScriptRoot
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -StartWhenAvailable
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$botArg = "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$root\scripts\run_bot.ps1`""
if ($DryRun) { $botArg += " -DryRun" }
$bot = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $botArg -WorkingDirectory $root
$dog = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$root\scripts\run_watchdog.ps1`"" `
    -WorkingDirectory $root
Register-ScheduledTask -TaskName "HarmonicBot" -Action $bot -Trigger $trigger -Settings $settings -Force | Out-Null
Register-ScheduledTask -TaskName "HarmonicBotWatchdog" -Action $dog -Trigger $trigger -Settings $settings -Force | Out-Null
Write-Host "Registered HarmonicBot and HarmonicBotWatchdog. Start now with: Start-ScheduledTask -TaskName HarmonicBot"
Write-Host "Keep MT5 open and logged in, and disable sleep: powercfg /change standby-timeout-ac 0"
