$ErrorActionPreference = 'Stop'

$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$RunDir = Join-Path $Root 'data\run'

function Stop-ServiceProcess {
    param([string]$Name)
    $pidFile = Join-Path $RunDir "$Name.pid"
    if (-not (Test-Path $pidFile)) {
        Write-Host "[$Name] not running (no PID file)" -ForegroundColor DarkGray
        return
    }
    $raw = (Get-Content $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($raw -and ($raw -match '^\d+$')) {
        $proc = Get-Process -Id ([int]$raw) -ErrorAction SilentlyContinue
        if ($proc) {
            Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
            Write-Host "[$Name] stopped (PID: $($proc.Id))" -ForegroundColor Green
        } else {
            Write-Host "[$Name] already exited (stale PID: $raw)" -ForegroundColor Yellow
        }
    }
    Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
}

Stop-ServiceProcess -Name 'web'
Stop-ServiceProcess -Name 'worker'
