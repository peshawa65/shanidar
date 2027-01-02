# Start the whole prototype on this laptop: coordinator + GPU worker + CPU-only worker,
# and (if Tailscale is signed in) publish the coordinator to your tailnet.
#   powershell -ExecutionPolicy Bypass -File scripts\start.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\stop.ps1
param([switch]$NoCpuWorker, [switch]$NoTailscale, [switch]$NoDocker)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$py = Join-Path $root '.venv\Scripts\python.exe'
$logs = Join-Path $root 'data\logs'
New-Item -ItemType Directory -Force $logs | Out-Null
$pidFile = Join-Path $root 'data\pids.json'
. (Join-Path $PSScriptRoot 'pidfile.ps1')   # PID + start time, so a reboot can't fool stop.ps1

if (-not (Test-Path $py)) { Write-Host 'Installing dependencies (uv sync)...'; uv sync }
if (Test-Path $pidFile) { & (Join-Path $PSScriptRoot 'stop.ps1') }

# Docker is needed for batch jobs; Ollama for chat. Start them if they're installed but not running.
# (-NoDocker: skip it when RAM is tight; Docker Desktop itself takes ~2 GB and only batch jobs need it.)
$dockerUp = $false
try { $dockerUp = [bool](& docker version --format '{{.Server.Version}}' 2>$null) } catch { }  # not running: error text, not a crash
if (-not $dockerUp -and -not $NoDocker) {
    $dd = 'C:\Program Files\Docker\Docker\Docker Desktop.exe'
    if (Test-Path $dd) { Write-Host 'Starting Docker Desktop...'; Start-Process $dd }
}
try { Invoke-WebRequest 'http://127.0.0.1:11434/api/tags' -UseBasicParsing -TimeoutSec 3 | Out-Null }
catch { if (Get-Command ollama -ErrorAction SilentlyContinue) { Write-Host 'Starting Ollama...'; Start-Process ollama -ArgumentList 'serve' -WindowStyle Hidden } }

$env:PYTHONUNBUFFERED = '1'
function Launch($name, [string[]]$argv) {
    $p = Start-Process $py -ArgumentList $argv -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput "$logs\$name.log" -RedirectStandardError "$logs\$name.err.log"
    Write-Host ("  {0,-12} pid {1}  logs: data\logs\{0}.log" -f $name, $p.Id)
    return New-PidEntry $p
}

Write-Host 'Starting coordinator...'
$pids = [ordered]@{ coordinator = (Launch 'coordinator' @('-m', 'uvicorn', 'shanidar.coordinator.app:app', '--host', '127.0.0.1', '--port', '8000', '--timeout-graceful-shutdown', '3')) }
for ($i = 0; $i -lt 30; $i++) {
    try { Invoke-WebRequest 'http://127.0.0.1:8000/health' -UseBasicParsing -TimeoutSec 2 | Out-Null; break } catch { Start-Sleep 1 }
}
$env:SHANIDAR_API_KEY = (Get-Content (Join-Path $root 'data\admin.key') -Raw).Trim()

Write-Host 'Starting workers...'
$pids.gpu_worker = Launch 'gpu-worker' @('-m', 'shanidar.worker.agent', '--name', 'laptop-3070')
if (-not $NoCpuWorker) {
    $pids.cpu_worker = Launch 'cpu-worker' @('-m', 'shanidar.worker.agent', '--home', 'data\cpu-worker',
                                            '--name', 'cpu-sim', '--no-gpu', '--types', 'echo,batch')
}
Save-PidFile $pidFile $pids

$ts = 'C:\Program Files\Tailscale\tailscale.exe'
$remote = $null
if (-not $NoTailscale -and (Test-Path $ts)) {
    # Windows PowerShell stops at anything a program writes to its error output, and Tailscale writes warnings there
    $ErrorActionPreference = 'Continue'
    $st = & $ts status --json 2>$null | ConvertFrom-Json
    $ErrorActionPreference = 'Stop'
    if ($st.BackendState -eq 'Running') {
        & $ts serve --bg 8000 | Out-Null
        $remote = 'https://' + $st.Self.DNSName.TrimEnd('.')
    }
}
Write-Host ''
Write-Host 'Ready.'
Write-Host '  Web:        http://127.0.0.1:8000'
if ($remote) { Write-Host "  Tailnet:    $remote   (your Tailscale devices only)" }
Write-Host '  CLI:        .venv\Scripts\shanidar chat "hello"'
Write-Host '  Stop:       powershell -ExecutionPolicy Bypass -File scripts\stop.ps1'
