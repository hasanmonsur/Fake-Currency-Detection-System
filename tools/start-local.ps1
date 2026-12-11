param([switch]$RestartApi, [switch]$RestartPortal)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$logDir = Join-Path $projectRoot '.local/logs'
New-Item -ItemType Directory -Path $logDir -Force | Out-Null

$apiListeners = @(Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique)
if ($RestartApi) {
    foreach ($processId in $apiListeners) {
        $process = Get-CimInstance Win32_Process -Filter "ProcessId=$processId"
        if ($process.CommandLine -notmatch 'banknoteai\.api\.main:app') {
            throw "Port 8000 belongs to another application; it was not stopped."
        }
        Stop-Process -Id $processId
    }
    $apiListeners = @()
}
if ($apiListeners.Count -eq 0) {
    $api = Start-Process -FilePath (Get-Command python).Source -ArgumentList @('-m', 'uvicorn', 'banknoteai.api.main:app', '--host', '127.0.0.1', '--port', '8000') -WorkingDirectory (Join-Path $projectRoot 'backend') -WindowStyle Hidden -RedirectStandardOutput "$logDir/api.stdout.log" -RedirectStandardError "$logDir/api.stderr.log" -PassThru
    Write-Output "Started API process $($api.Id)"
}
$portalListeners = @(Get-NetTCPConnection -LocalPort 5080 -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique)
if ($RestartPortal) {
    foreach ($processId in $portalListeners) {
        $process = Get-CimInstance Win32_Process -Filter "ProcessId=$processId"
        if ($process.CommandLine -notmatch 'BankNoteAI\.Portal') { throw 'Port 5080 belongs to another application; it was not stopped.' }
        Stop-Process -Id $processId
    }
    $portalListeners = @()
}
if ($portalListeners.Count -eq 0) {
    $published = Join-Path $projectRoot 'portal/bin/publish'
    if (-not (Test-Path (Join-Path $published 'BankNoteAI.Portal.dll'))) {
        & dotnet publish (Join-Path $projectRoot 'portal/BankNoteAI.Portal.csproj') --configuration Release --output $published
        if ($LASTEXITCODE -ne 0) { throw 'Portal publish failed' }
    }
    $env:ASPNETCORE_ENVIRONMENT = 'Development'
    $testingConfig = Join-Path $projectRoot '.local/portal-development.json'
    if (Test-Path $testingConfig) { $env:BNAI_PORTAL_LOCAL_CONFIG = $testingConfig }
    $portal = Start-Process -FilePath (Get-Command dotnet).Source -ArgumentList @('BankNoteAI.Portal.dll', '--urls', 'http://127.0.0.1:5080') -WorkingDirectory $published -WindowStyle Hidden -RedirectStandardOutput "$logDir/portal.stdout.log" -RedirectStandardError "$logDir/portal.stderr.log" -PassThru
    Write-Output "Started portal process $($portal.Id)"
}
Write-Output 'Portal: http://127.0.0.1:5080 | API: http://127.0.0.1:8000/docs'
