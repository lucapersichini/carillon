#requires -Version 7.0
param(
    [Parameter(Mandatory)][string]$Source,
    [Parameter(Mandatory)][string]$Catalog,
    [Parameter(Mandatory)][string]$Output,
    [ValidateSet('tls','persistent','quic')][string]$Transport = 'persistent',
    [ValidateRange(1,2)][int]$Users = 1
)
$ErrorActionPreference = 'Stop'
if ($Users -gt 1 -and $Transport -ne 'tls') { throw 'Two-user trial requires per-request TLS: persistent/QUIC servers are sequential per connection.' }
$repo = Split-Path $PSScriptRoot -Parent
$binary = Join-Path $repo 'target/release/examples/full-model-peer.exe'
$peerBinary = Join-Path $repo 'target/release/mesh-peer.exe'
foreach ($path in $binary,$peerBinary) { if (-not (Test-Path -LiteralPath $path)) { throw 'Build release examples and mesh-peer first.' } }
$sourcePath = (Resolve-Path -LiteralPath $Source).Path
$catalogPath = (Resolve-Path -LiteralPath $Catalog).Path
$outPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
$privateRoot = [IO.Path]::GetFullPath((Join-Path $repo '.local-lab')) + [IO.Path]::DirectorySeparatorChar
if (-not $outPath.StartsWith($privateRoot,[StringComparison]::OrdinalIgnoreCase) -or (Test-Path -LiteralPath $outPath)) { throw 'Output must be a new directory within ignored .local-lab.' }
New-Item -ItemType Directory -Path $outPath | Out-Null
$serverIdentity = Join-Path $outPath 'server-identity'
$clientIdentity = Join-Path $outPath 'client-identity'
& $peerBinary init-identity $serverIdentity | Set-Content (Join-Path $outPath 'server-identity.json')
if ($LASTEXITCODE) { throw 'Server identity creation failed.' }
& $peerBinary init-identity $clientIdentity | Set-Content (Join-Path $outPath 'client-identity.json')
if ($LASTEXITCODE) { throw 'Client identity creation failed.' }
$children = [Collections.Generic.List[object]]::new()
function Start-LabChild([string[]]$Arguments,[string]$Label) {
    $info = [Diagnostics.ProcessStartInfo]::new()
    $info.FileName = $binary
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    foreach ($argument in $Arguments) { $info.ArgumentList.Add($argument) }
    $process = [Diagnostics.Process]::Start($info)
    $child = [pscustomobject]@{ Process=$process; Label=$Label; Out=$process.StandardOutput.ReadToEndAsync(); Err=$process.StandardError.ReadToEndAsync(); Peak=0L }
    $children.Add($child)
    return $child
}
$clock = [Diagnostics.Stopwatch]::StartNew()
try {
    # Reserve an ephemeral port, release it, then require readiness; bind races fail visibly.
    $reservation = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback,0)
    $reservation.Start(); $port = $reservation.LocalEndpoint.Port; $reservation.Stop()
    $endpoint = '127.0.0.1:' + $port
    # Read readiness asynchronously before draining the remainder of server stdout.
    $info = [Diagnostics.ProcessStartInfo]::new()
    $info.FileName=$binary; $info.UseShellExecute=$false; $info.CreateNoWindow=$true
    $info.RedirectStandardOutput=$true; $info.RedirectStandardError=$true
    foreach ($argument in @($sourcePath,$catalogPath,$serverIdentity,(Join-Path $clientIdentity 'cert.der'),'serve',$endpoint,$Transport)) { $info.ArgumentList.Add($argument) }
    $server = [Diagnostics.Process]::Start($info)
    $serverError = $server.StandardError.ReadToEndAsync()
    $ready = $server.StandardOutput.ReadLineAsync()
    $serverChild = [pscustomobject]@{ Process=$server; Label='server'; Out=$null; Err=$serverError; Peak=0L }
    $children.Add($serverChild)
    if (-not $ready.Wait(15000)) { throw 'Server readiness exceeded 15 seconds.' }
    $announcement = $ready.Result | ConvertFrom-Json
    if (-not $announcement.ready -or $announcement.address -ne $endpoint) { throw 'Invalid server readiness.' }
    $serverChild.Out = $server.StandardOutput.ReadToEndAsync()
    $clients = @()
    $launches = @()
    for ($i=0; $i -lt $Users; $i++) {
        $launches += $clock.Elapsed.TotalMilliseconds
        $clients += Start-LabChild -Arguments @($sourcePath,$catalogPath,$clientIdentity,(Join-Path $serverIdentity 'cert.der'),'check',$endpoint,$Transport) -Label ('client-' + $i)
    }
    $sampledCombinedPeak = 0L
    $deadline = $clock.Elapsed.TotalSeconds + 240
    while (@($clients | Where-Object { -not $_.Process.HasExited }).Count) {
        if ($clock.Elapsed.TotalSeconds -gt $deadline) { throw 'Trial exceeded 240-second client deadline.' }
        $combined = 0L
        foreach ($child in $children) {
            if (-not $child.Process.HasExited) {
                $child.Process.Refresh()
                $resident = $child.Process.WorkingSet64
                $combined += $resident
                $child.Peak = [Math]::Max($child.Peak,$resident)
            }
        }
        $sampledCombinedPeak = [Math]::Max($sampledCombinedPeak,$combined)
        Start-Sleep -Milliseconds 100
    }
    $elapsed = $clock.Elapsed.TotalMilliseconds
    $reports = @()
    foreach ($client in $clients) {
        $stdout=$client.Out.GetAwaiter().GetResult(); $stderr=$client.Err.GetAwaiter().GetResult()
        $stdout | Set-Content (Join-Path $outPath ($client.Label + '.json'))
        $stderr | Set-Content (Join-Path $outPath ($client.Label + '.stderr.txt'))
        if ($client.Process.ExitCode) { throw ($client.Label + ' failed; inspect retained stderr.') }
        $reports += $stdout | ConvertFrom-Json
    }
    $summary = [ordered]@{
        schema='full-model-process-trial-v1'; transport=$Transport; users=$Users
        scope='Windows processes on one physical host; loopback; no LAN or distributed capacity claim'
        wall_ms=$elapsed; launch_offsets_ms=$launches; resident_sample_interval_ms=100
        sampled_combined_peak_resident_bytes=$sampledCombinedPeak
        sampled_process_peaks=@($children | ForEach-Object { @{role=$_.Label;resident_bytes=$_.Peak} })
        reports=$reports; queue_wait_measured=$false; fairness_guaranteed=$false
    }
    $summary | ConvertTo-Json -Depth 50 | Set-Content (Join-Path $outPath 'summary.json')
    $summary | ConvertTo-Json -Depth 50
}
finally {
    # Only handles created above are stopped; no path search or external processes.
    foreach ($child in $children) {
        if (-not $child.Process.HasExited) { $child.Process.Kill(); $child.Process.WaitForExit() }
        if ($child.Out) { $child.Out.GetAwaiter().GetResult() | Set-Content (Join-Path $outPath ($child.Label + '.stdout.txt')) }
        $child.Err.GetAwaiter().GetResult() | Set-Content (Join-Path $outPath ($child.Label + '.stderr.txt'))
        $child.Process.Dispose()
    }
}
