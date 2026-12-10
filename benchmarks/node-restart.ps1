param([int]$Iterations=5)
$ErrorActionPreference='Stop'
if ($Iterations -lt 3 -or $Iterations -gt 10) {throw 'Iterations must be 3..10'}
# Compile once; repeated executions below measure validation wall time only.
$artifacts=@(& cargo test -p mesh-peer --test node --offline --no-run --message-format=json | ForEach-Object {$_ | ConvertFrom-Json})
if ($LASTEXITCODE -ne 0) {throw 'Test compilation failed'}
$binaries=@($artifacts | Where-Object {$_.reason -eq 'compiler-artifact' -and $_.target.name -eq 'node' -and $_.target.kind -contains 'test' -and $_.profile.test -and $null -ne $_.executable})
if ($binaries.Count -ne 1) {throw 'Expected exactly one mesh-peer test executable'}
$binary=$binaries[0].executable
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot ('../target/node-restart-'+[Guid]::NewGuid().ToString('N'))))
New-Item -ItemType Directory -Path $root | Out-Null
$runs=[Collections.Generic.List[object]]::new()
$failed=$false
for ($i=1;$i -le $Iterations;$i++) {
    $stdout=Join-Path $root "run-$i.out";$stderr=Join-Path $root "run-$i.err"
    $watch=[Diagnostics.Stopwatch]::StartNew()
    $process=Start-Process -FilePath $binary -ArgumentList @('restart::crashed_provider_republishes','--nocapture','--test-threads','1') -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    $timedOut=-not $process.WaitForExit(60000)
    if ($timedOut) {$process.Kill();$process.WaitForExit()}
    $watch.Stop();$exitCode=$process.ExitCode
    $lines=@(Get-Content -LiteralPath $stdout)
    $events=@($lines | Where-Object {$_.Contains('RESTART_REPORT ')} | ForEach-Object {($_ -split 'RESTART_REPORT ',2)[1] | ConvertFrom-Json})
    $runs.Add([ordered]@{iteration=$i;exit=$exitCode;timed_out=$timedOut;validation_wall_ms=$watch.Elapsed.TotalMilliseconds;reports=$events;stdout=$lines;stderr=(Get-Content -LiteralPath $stderr -Raw)})
    if ($exitCode -ne 0 -or $timedOut -or $events.Count -ne 1 -or @($events | Where-Object {$_.result -ne 'pass'}).Count -ne 0) {$failed=$true;break}
}
$sourceHead=git rev-parse HEAD
if ($LASTEXITCODE -ne 0) {throw 'Cannot record source commit'}
$report=[ordered]@{
    attempt_id=(Split-Path -Leaf $root)
    utc=[DateTime]::UtcNow.ToString('o');source_head=$sourceHead;source_dirty=(@(git status --porcelain).Count -gt 0)
    profile='debug test executable';rust=(rustc --version);os=[Environment]::OSVersion.VersionString
    workload=@{experts=16;top_k=2;input_size=8;hidden_size=16;seed=42;backend='reference-rust-f32';quantization='none';memory_budget_bytes=1048576}
    cpu=(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)
    ram_bytes=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
    test_binary_sha256=(Get-FileHash -LiteralPath $binary -Algorithm SHA256).Hash.ToLowerInvariant()
    cargo_lock_sha256=(Get-FileHash -LiteralPath (Join-Path $PSScriptRoot '../Cargo.lock') -Algorithm SHA256).Hash.ToLowerInvariant()
    network='Independent production processes, loopback TCP/Noise/Yamux/Kademlia and mutual TLS'
    iterations_requested=$Iterations;validation_only=$true;latency_benchmark=$false
    runs=$runs.ToArray();failed=$failed
    limitations='Crash rejection includes process kill/wait and a timed inspect command. Rediscovery includes process startup and publication-progress wait; recovery includes rediscovery and inference. Nested times must not be summed. Fresh CLI queries, not persistent requester health recovery. No physical LAN, WAN loss, RSS or traffic measurement.'
}
$destination=Join-Path $PSScriptRoot '../docs/benchmarks/node-restart-results.json'
$history=@()
if (Test-Path -LiteralPath $destination) {$history=@((Get-Content -LiteralPath $destination -Raw | ConvertFrom-Json).attempts)}
[ordered]@{format_version=1;attempts=@($history)+@($report)} | ConvertTo-Json -Depth 22 | Set-Content -LiteralPath $destination -Encoding utf8
Write-Output "Validation evidence: $destination"
if ($failed) {throw 'Node restart validation failed; evidence retained'}

