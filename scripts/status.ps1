$ErrorActionPreference = 'Stop'

$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$RunDir = Join-Path $Root 'data\run'

function Show-ServiceStatus {
    param([string]$Name)
    $pidFile = Join-Path $RunDir "$Name.pid"
    if (-not (Test-Path $pidFile)) {
        Write-Host "[$Name] STOPPED" -ForegroundColor Red
        return
    }
    $raw = (Get-Content $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($raw -and ($raw -match '^\d+$')) {
        $proc = Get-Process -Id ([int]$raw) -ErrorAction SilentlyContinue
        if ($proc) {
            Write-Host "[$Name] RUNNING (PID: $($proc.Id))" -ForegroundColor Green
            return
        }
    }
    Write-Host "[$Name] STOPPED (stale PID file)" -ForegroundColor Yellow
}

Show-ServiceStatus -Name 'worker'
Show-ServiceStatus -Name 'web'
