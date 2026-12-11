param(
    [switch]$Foreground
)

$ErrorActionPreference = 'Stop'

$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $Root

# Resolve Python executable (.venv first, then PATH)
$Python = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) {
        $Python = $cmd.Source
    } else {
        Write-Error "Python not found. Create .venv or install Python and add it to PATH."
        exit 1
    }
}

# Read PORT from .env if present (default 8080)
$Port = '8080'
$EnvFile = Join-Path $Root '.env'
if (Test-Path $EnvFile) {
    foreach ($line in Get-Content $EnvFile) {
        if ($line -match '^\s*PORT\s*=\s*(.+?)\s*$') {
            $Port = $Matches[1].Trim('"', "'")
            break
        }
    }
}

# Environment setup matching scripts/launch.sh
$env:PYTHONUNBUFFERED = '1'
$env:HF_HOME = Join-Path $Root 'models\huggingface'

# Discover pip-packaged CUDA DLLs in .venv-stt if present
$SttLib = Join-Path $Root '.venv-stt\Lib\site-packages\nvidia'
if (Test-Path $SttLib) {
    $CudaBins = Get-ChildItem -Path $SttLib -Directory -Recurse -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -match 'nvidia\\(cublas|cudnn)\\bin$' } |
        Select-Object -ExpandProperty FullName
    if ($CudaBins) {
        $env:PATH = (($CudaBins -join ';') + ';' + $env:PATH)
    }
}

$RunDir = Join-Path $Root 'data\run'
$LogDir = Join-Path $Root 'data\logs'
New-Item -ItemType Directory -Force -Path $RunDir, $LogDir | Out-Null

function Get-RunningProcessFromPidFile {
    param([string]$PidFile)
    if (-not (Test-Path $PidFile)) { return $null }
    $raw = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($raw -and ($raw -match '^\d+$')) {
        return Get-Process -Id ([int]$raw) -ErrorAction SilentlyContinue
    }
    return $null
}

function Start-ServiceProcess {
    param(
        [string]$Name,
        [string]$Module
    )
    $pidFile = Join-Path $RunDir "$Name.pid"
    $existing = Get-RunningProcessFromPidFile $pidFile
    if ($existing) {
        Write-Host "[$Name] already running (PID: $($existing.Id))" -ForegroundColor Yellow
        return $existing
    }

    $outLog = Join-Path $LogDir "$Name.out.log"
    $errLog = Join-Path $LogDir "$Name.err.log"

    $proc = Start-Process -FilePath $Python `
        -ArgumentList @('-m', $Module) `
        -WorkingDirectory $Root `
        -RedirectStandardOutput $outLog `
        -RedirectStandardError $errLog `
        -WindowStyle Hidden `
        -PassThru

    Set-Content -Path $pidFile -Value $proc.Id -Encoding ASCII
    Write-Host "[$Name] started (PID: $($proc.Id))" -ForegroundColor Green
    return $proc
}

if ($Foreground) {
    Write-Host "Starting vietvoice-worker in background and vietvoice-web in foreground..." -ForegroundColor Cyan
    $worker = Start-ServiceProcess -Name 'worker' -Module 'app.runner'
    Start-Sleep -Seconds 2
    try {
        & $Python -m app.serve
    } finally {
        if ($worker -and -not $worker.HasExited) {
            Stop-Process -Id $worker.Id -Force -ErrorAction SilentlyContinue
            Remove-Item (Join-Path $RunDir 'worker.pid') -ErrorAction SilentlyContinue
        }
    }
    exit 0
}

# Start worker first so it initializes SQLite schema before web starts
$workerProc = Start-ServiceProcess -Name 'worker' -Module 'app.runner'
Start-Sleep -Seconds 2
$webProc = Start-ServiceProcess -Name 'web' -Module 'app.serve'

Write-Host ""
Write-Host "VDL services started:" -ForegroundColor Cyan
Write-Host "  Web UI : http://localhost:$Port"
Write-Host "  Logs   : $LogDir"
Write-Host "  Status : .\scripts\status.ps1"
Write-Host "  Stop   : .\scripts\stop.ps1"
