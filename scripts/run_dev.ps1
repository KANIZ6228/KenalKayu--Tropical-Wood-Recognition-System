$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

Write-Host "Starting KenalKayu backend on http://127.0.0.1:8000 ..."
$backend = Start-Process `
    -FilePath "python" `
    -ArgumentList "-m", "uvicorn", "backend.app.main:app", "--reload", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $root `
    -PassThru

Write-Host "Starting KenalKayu frontend on http://127.0.0.1:5173 ..."
$frontend = Start-Process `
    -FilePath "npm.cmd" `
    -ArgumentList "run", "dev", "--", "--host", "127.0.0.1" `
    -WorkingDirectory (Join-Path $root "frontend") `
    -PassThru

Write-Host "Backend PID: $($backend.Id)"
Write-Host "Frontend PID: $($frontend.Id)"
Write-Host "Press Ctrl+C to stop this script. Stop the two listed processes when finished."
Wait-Process -Id $backend.Id, $frontend.Id
