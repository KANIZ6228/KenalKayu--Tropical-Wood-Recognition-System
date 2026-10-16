param(
    [int]$Port = 8000
)

$listeners = @(Get-NetTCPConnection -LocalAddress 127.0.0.1 -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
if ($listeners.Count -eq 0) {
    Write-Host "No process is listening on 127.0.0.1:$Port."
    exit 0
}

foreach ($listener in $listeners) {
    $process = Get-Process -Id $listener.OwningProcess -ErrorAction SilentlyContinue
    if ($null -eq $process) {
        Write-Host "PID $($listener.OwningProcess) is listening on 127.0.0.1:$Port."
    } else {
        Write-Host "PID $($process.Id) ($($process.ProcessName)) is listening on 127.0.0.1:$Port."
        Write-Host "Executable: $($process.Path)"
    }
}

try {
    $health = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 3
    Write-Host "Health response:"
    $health | ConvertTo-Json
} catch {
    Write-Host "The listener did not return a KenalKayu /health response: $($_.Exception.Message)"
}
