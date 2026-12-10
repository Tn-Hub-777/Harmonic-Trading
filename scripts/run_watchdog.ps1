# Independent heartbeat monitor (alerts via Telegram/Discord if the bot stops).
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }
while ($true) {
    & $python main.py watchdog
    Start-Sleep -Seconds 30
}
