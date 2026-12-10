param([int]$Runs = 10)
$ErrorActionPreference = 'Stop'
if ($Runs -lt 1 -or $Runs -gt 10000) { throw 'Runs must be 1..10000' }
cargo build --release --workspace
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
$binary = Join-Path $PSScriptRoot '../target/release/mesh-peer.exe'
$targetRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../target'))
$scratch = [IO.Path]::GetFullPath((Join-Path $targetRoot ('tls-benchmark-' + [Guid]::NewGuid().ToString('N'))))
if (-not $scratch.StartsWith($targetRoot + [IO.Path]::DirectorySeparatorChar,[StringComparison]::OrdinalIgnoreCase)) { throw 'Invalid scratch path' }
New-Item -ItemType Directory -Path $scratch | Out-Null
$a = Join-Path $scratch 'a'
$b = Join-Path $scratch 'b'
$server = $null
try {
    & $binary init-identity $a | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'Identity A generation failed' }
    & $binary init-identity $b | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'Identity B generation failed' }
    $ready = Join-Path $scratch 'ready.txt'
    $log = Join-Path $scratch 'server.log'
    $serverArgs = @('serve','127.0.0.1:0',($Runs*4),'--tls-cert',('"'+(Join-Path $b 'cert.der')+'"'),'--tls-key',('"'+(Join-Path $b 'key.der')+'"'),'--trust-cert',('"'+(Join-Path $a 'cert.der')+'"'))
    $server = Start-Process -FilePath $binary -ArgumentList $serverArgs -WindowStyle Hidden -PassThru -RedirectStandardOutput $ready -RedirectStandardError $log
    $startup = [Diagnostics.Stopwatch]::StartNew()
    do {
        if ($server.HasExited) { throw 'TLS server failed to start' }
        Start-Sleep -Milliseconds 50
        $line = Get-Content $ready -ErrorAction SilentlyContinue | Select-Object -First 1
    } while (-not $line -and $startup.Elapsed.TotalSeconds -lt 10)
    if (-not $line -or -not $line.StartsWith('READY ')) { throw 'TLS startup deadline' }
    $address = $line.Substring(6)
    $clientArgs = @('--tls-cert',(Join-Path $a 'cert.der'),'--tls-key',(Join-Path $a 'key.der'),'--trust-cert',(Join-Path $b 'cert.der'))
    $results = foreach ($run in 1..$Runs) {
        $line = & $binary compare $address @clientArgs
        if ($LASTEXITCODE -ne 0) { throw 'TLS comparison failed' }
        ($line | ConvertFrom-Json) | Add-Member -NotePropertyName run -NotePropertyValue $run -PassThru
    }
    $results | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $PSScriptRoot '../docs/benchmarks/tls-loopback-results.json')
} finally {
    if ($server) { if (-not $server.HasExited) { Stop-Process -Id $server.Id }; $server.WaitForExit() }
    # Delete only the two generated files in known scratch directories; no recursion.
    foreach ($identity in @($a,$b)) {
        foreach ($name in @('key.der','cert.der')) { [IO.File]::Delete((Join-Path $identity $name)) }
        if ([IO.Directory]::Exists($identity)) { [IO.Directory]::Delete($identity) }
    }
}
