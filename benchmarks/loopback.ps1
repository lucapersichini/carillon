param([int]$Runs = 10)
$ErrorActionPreference = 'Stop'
if ($Runs -lt 1 -or $Runs -gt 10000) { throw 'Runs must be in 1..10000' }
cargo build --release --workspace
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
$binary = Join-Path $PSScriptRoot '../target/release/mesh-peer.exe'
$ready = Join-Path $PSScriptRoot '../target/peer-ready.txt'
$log = Join-Path $PSScriptRoot '../target/peer-log.txt'
$server = Start-Process -FilePath $binary -ArgumentList @('serve','127.0.0.1:0',($Runs*4)) -WindowStyle Hidden -PassThru -RedirectStandardOutput $ready -RedirectStandardError $log
try {
    $startup = [Diagnostics.Stopwatch]::StartNew()
    do {
        if ($server.HasExited) { throw 'Server failed to start' }
        Start-Sleep -Milliseconds 50
        $line = Get-Content $ready -ErrorAction SilentlyContinue | Select-Object -First 1
    } while (-not $line -and $startup.Elapsed.TotalSeconds -lt 10)
    if (-not $line -or -not $line.StartsWith('READY ')) { throw 'Server startup deadline' }
    $address = $line.Substring(6)
    $results = foreach ($run in 1..$Runs) {
        $result = & $binary compare $address
        if ($LASTEXITCODE -ne 0) { throw 'Remote comparison failed' }
        ($result | ConvertFrom-Json) | Add-Member -NotePropertyName run -NotePropertyValue $run -PassThru
    }
    $results | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $PSScriptRoot '../docs/benchmarks/loopback-v2-results.json')
} finally {
    if (-not $server.HasExited) { Stop-Process -Id $server.Id }
    $server.WaitForExit()
}
