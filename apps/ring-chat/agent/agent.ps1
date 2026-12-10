<#
Starts the Qwen agent (pi) on the ring, in the folder given (if none is given, the one it starts from).

    agent.ps1 [-Folder FOLDER]      starts the agent
    agent.ps1 -Stop                 stops the interface that the agent left running
    agent.ps1 -Check                says what is running and does not start the agent
    agent.ps1 -NoSupervisor         for trials: does not check or start this PC's ring program

First it makes sure that this PC's ring program is there (if the "mesh-moe ring" task is registered and not running, it
starts it) and the interface (ring_chat.py, on this PC only, address 127.0.0.1:8080; it starts it hidden if it is not
there and leaves it running when the agent ends: -Stop stops it). The agent asks for confirmation before every command
and every file it writes; it has no other isolation: an approved command has all of the user's permissions.
#>
param(
    [string]$Folder,
    [switch]$Stop,
    [switch]$Check,
    [switch]$NoSupervisor
)
$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
$RingHome = Join-Path $env:LOCALAPPDATA 'mesh-moe'
$Python = Join-Path $Root 'python\python.exe'
$Logs = Join-Path $RingHome 'logs'
$Port = 8080

function Fail($text) { Write-Host "ERROR: $text" -ForegroundColor Red; exit 1 }

function Test-Listening([int]$port) {
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $wait = $client.BeginConnect('127.0.0.1', $port, $null, $null)
        if ($wait.AsyncWaitHandle.WaitOne(500) -and $client.Connected) { return $true }
        return $false
    } catch { return $false } finally { $client.Close() }
}

function Get-OurProcesses([string]$like) {
    Get-CimInstance Win32_Process | Where-Object {
        $_.ExecutablePath -and $_.ExecutablePath.StartsWith($Root, [StringComparison]::OrdinalIgnoreCase) -and $_.CommandLine -and $_.CommandLine -like $like
    }
}

if ($Stop) {
    $found = @(Get-OurProcesses '*ring_chat.py*')
    $found | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
    Write-Host ("interface stopped ({0} process(es))." -f $found.Count)
    exit 0
}

$config = Join-Path $RingHome 'ring.json'
if (-not (Test-Path $config)) { Fail "this PC has no ring configuration ($config): run the installation again." }
$ring = (Get-Content -Raw -LiteralPath $config | ConvertFrom-Json).converse
if (-not $ring) { Fail "the ring configuration does not say where to ask (converse): run the installation again." }

# the ring's program of this PC
$supervisor = Join-Path $Root 'bin\qwen-ring-supervisor.exe'
if (-not $NoSupervisor -and -not (Get-OurProcesses '*qwen-ring-supervisor*')) {
    try {
        Start-ScheduledTask -TaskName 'mesh-moe ring' -ErrorAction Stop
        $until = (Get-Date).AddSeconds(15)
        while (-not (Get-OurProcesses '*qwen-ring-supervisor*') -and (Get-Date) -lt $until) { Start-Sleep -Milliseconds 500 }
    } catch { }
    if (-not (Get-OurProcesses '*qwen-ring-supervisor*')) {
        Write-Host "WARNING: this PC's ring program is not running ($supervisor). Without it, the agent does not find the ring." -ForegroundColor Yellow
    }
}

# the interface
if (-not (Test-Listening $Port)) {
    New-Item -ItemType Directory -Force -Path $Logs | Out-Null
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    Get-ChildItem -LiteralPath $Logs -Filter 'ring-chat-*' -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -Skip 7 | Remove-Item -Force -ErrorAction SilentlyContinue
    $out = Join-Path $Logs "ring-chat-$stamp.log"
    $err = Join-Path $Logs "ring-chat-$stamp.err"
    $arguments = '-I "{0}" --model "{1}" --ring {2}' -f (Join-Path $Root 'ring-chat\ring_chat.py'), (Join-Path $Root 'model'), $ring
    $started = Start-Process -FilePath $Python -ArgumentList $arguments -WorkingDirectory (Join-Path $Root 'ring-chat') -WindowStyle Hidden -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
    $until = (Get-Date).AddSeconds(40)
    while (-not (Test-Listening $Port) -and -not $started.HasExited -and (Get-Date) -lt $until) { Start-Sleep -Milliseconds 400 }
    if (-not (Test-Listening $Port)) {
        $said = if (Test-Path $err) { (Get-Content -LiteralPath $err -Tail 8) -join "`n" } else { '' }
        Fail "the interface did not start (see $err):`n$said"
    }
}
if ($Check) {
    Write-Host "interface listening on 127.0.0.1:$Port, ring asked at $ring."
    exit 0
}

# the agent, in the folder given
if ($Folder) { Set-Location -LiteralPath $Folder }
$env:PATH = (Join-Path $Root 'node') + ';' + $env:PATH
& $Python -I (Join-Path $Root 'ring-chat\pi\run_pi.py') --pi (Join-Path $Root 'pi') --url "http://127.0.0.1:$Port/v1"
exit $LASTEXITCODE
