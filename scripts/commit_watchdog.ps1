# Stops the llama router and every model container it started if Windows commit headroom falls
# below a floor, then posts the stop to aify-comms so the service's users and owner hear of it.
# Router first, so its health monitor cannot restart a model behind us.
# Why commit: GPU memory in WSL containers is charged to Windows commit about 1:1
# (docs/MAINTENANCE.md, "Trap: VRAM in WSL costs Windows commit").
#
# Start detached:  Start-Process pwsh -WindowStyle Hidden -ArgumentList '-NoProfile','-File',
#                  'C:\Docker\aify-llamacpp-router\scripts\commit_watchdog.ps1','-FloorGB','3','-Minutes','720'
param(
    [double]$FloorGB = 3,
    [int]$Minutes = 720,
    [string[]]$NotifyTo = @('pc-manager', 'llama-manager'),
    [string]$Log = "$env:LOCALAPPDATA\aify-llamacpp-router\watchdog.log"
)
$ErrorActionPreference = 'Continue'
New-Item -ItemType Directory -Force (Split-Path $Log) | Out-Null
$notifier = Join-Path $PSScriptRoot 'notify_comms.mjs'

function Write-Log([string]$line) { "$(Get-Date -Format o) $line" | Add-Content $Log }

function Stop-Router {
    $models = docker ps --filter 'name=llamacpp-router-llm-' --format '{{.Names}}'
    docker stop -t 10 llamacpp-router-service 2>&1 | ForEach-Object { Write-Log "stopped: $_" }
    foreach ($m in $models) { docker stop -t 10 $m 2>&1 | ForEach-Object { Write-Log "stopped: $_" } }
    return @($models)
}

function Send-Trip([double]$freeGB, [string[]]$models) {
    $subject = 'Router down: commit watchdog tripped'
    $body = "The llama router's commit watchdog stopped llamacpp-router-service and " +
            "$(if ($models.Count) { $models -join ', ' } else { 'no running model' }) at $(Get-Date -Format o): " +
            "Windows commit free was $([math]::Round($freeGB,2)) GB, under the $FloorGB GB floor. " +
            "Anything using :11434 (CCR's local models, Opensky) fails until llama-manager restarts it and posts 'router up'. " +
            "Log: $Log"
    foreach ($to in $NotifyTo) {
        $out = node $notifier $to $subject $body 2>&1
        Write-Log "notify $to exit=$LASTEXITCODE $out"
    }
}

Write-Log "start floor=$FloorGB GB minutes=$Minutes notify=$($NotifyTo -join ',')"
$end = (Get-Date).AddMinutes($Minutes)
$lastLog = Get-Date '2000-01-01'
while ((Get-Date) -lt $end) {
    $freeGB = (Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB
    if ($freeGB -lt $FloorGB) {
        Write-Log "TRIP commit_free=$([math]::Round($freeGB,2)) GB"
        Send-Trip $freeGB (Stop-Router)
        'TRIPPED'
        exit 0
    }
    if (((Get-Date) - $lastLog).TotalSeconds -ge 60) {
        Write-Log "ok commit_free=$([math]::Round($freeGB,2)) GB"
        $lastLog = Get-Date
    }
    Start-Sleep -Seconds 5
}
Write-Log 'expired'
'EXPIRED'
