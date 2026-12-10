param([int]$Iterations=20,[int]$Trials=3)
$ErrorActionPreference='Stop'
if ($Iterations -lt 5 -or $Iterations -gt 79) {throw 'Iterations must be 5..79 (one persistent session, <=240 frames)'}
if ($Trials -lt 3 -or $Trials -gt 9) {throw 'Trials must be 3..9'}
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot ('../target/local-remote-'+[Guid]::NewGuid().ToString('N'))))
New-Item -ItemType Directory -Path $root | Out-Null
$peer=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../target/release/mesh-peer.exe'))
$cli=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../target/release/mesh-cli.exe'))
$calls=[Collections.Generic.List[object]]::new()
$rows=[Collections.Generic.List[object]]::new()
$preparations=[Collections.Generic.List[object]]::new()
$ownedFiles=[Collections.Generic.List[string]]::new()
$ownedDirs=[Collections.Generic.List[string]]::new()
function Quote-Args($values) {
    @($values | ForEach-Object { $text=[string]$_; if ($text.Contains('"')) {throw 'Unexpected quote in argument'}; '"'+$text+'"' })
}
function Invoke-Measured($binary,$arguments,$label) {
    $stdout=Join-Path $root "$label.out"; $stderr=Join-Path $root "$label.err"
    $watch=[Diagnostics.Stopwatch]::StartNew()
    $process=Start-Process -FilePath $binary -ArgumentList (Quote-Args $arguments) -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    $timedOut=-not $process.WaitForExit(60000)
    if ($timedOut) {$process.Kill();$process.WaitForExit()}
    $watch.Stop()
    $calls.Add([ordered]@{label=$label;arguments=$arguments;exit=$process.ExitCode;timed_out=$timedOut;wall_ms=$watch.Elapsed.TotalMilliseconds;stdout=$stdout;stderr=$stderr})
    if ($timedOut -or $process.ExitCode -ne 0) {throw "Command failed: $label; $(Get-Content -LiteralPath $stderr -Raw)"}
    @(Get-Content -LiteralPath $stdout | ForEach-Object {$_ | ConvertFrom-Json})
}
function Check-Output($actual,$expected) {
    if ($actual.Count -ne $expected.Count) {throw 'Output length mismatch'}
    $errorMax=0.0
    for ($index=0;$index -lt $actual.Count;$index++) {
        if (-not [double]::IsFinite([double]$actual[$index])) {throw 'Nonfinite output'}
        $errorMax=[Math]::Max($errorMax,[Math]::Abs($actual[$index]-$expected[$index]))
    }
    if ($errorMax -gt 0.000001) {throw "Numerical mismatch: $errorMax"}
    $errorMax
}
$report=[ordered]@{
    format_version=1;utc=[DateTime]::UtcNow.ToString('o');source_head=(git rev-parse HEAD)
    source_dirty=(@(git status --porcelain).Count -gt 0);rust=(rustc --version)
    cpu=(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)
    ram_bytes=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
    os=[Environment]::OSVersion.VersionString;storage_inventory=@(Get-PhysicalDisk | Select-Object FriendlyName,MediaType,BusType)
    backend='reference-rust-f32';quantization='none';network='Two independent processes on one Windows host; loopback TCP / TLS 1.3 mutual authentication'
    iterations=$Iterations;trials=$Trials;order='Cyclic Latin order local,tls-one-shot,tls-persistent; rotate by trial; sizes ascending'
    page_cache='Uncontrolled; application-cache cold only. Same files for local and server, sequential runs; no duplicate expert bank.'
    scratch_directory=$root;failed=$false;error=$null
}
try {
    $build=[Diagnostics.Stopwatch]::StartNew()
    & cargo build --release --workspace --offline
    if ($LASTEXITCODE -ne 0) {throw 'Release build failed'}
    $build.Stop();$report.build_ms=$build.Elapsed.TotalMilliseconds
    $report.peer_sha256=(Get-FileHash -LiteralPath $peer -Algorithm SHA256).Hash
    $report.cli_sha256=(Get-FileHash -LiteralPath $cli -Algorithm SHA256).Hash
    $report.cargo_lock_sha256=(Get-FileHash -LiteralPath (Join-Path $PSScriptRoot '../Cargo.lock') -Algorithm SHA256).Hash
    $a=Join-Path $root 'identity-a';$b=Join-Path $root 'identity-b'
    foreach ($identity in @($a,$b)) {
        $null=Invoke-Measured $peer @('init-identity',$identity) ('init-'+(Split-Path -Leaf $identity))
        $ownedDirs.Add($identity)
        foreach ($name in @('cert.der','key.der')) {$ownedFiles.Add((Join-Path $identity $name))}
    }
    $clientTls=@('--tls-cert',(Join-Path $a 'cert.der'),'--tls-key',(Join-Path $a 'key.der'),'--trust-cert',(Join-Path $b 'cert.der'))
    $serverTls=@('--tls-cert',(Join-Path $b 'cert.der'),'--tls-key',(Join-Path $b 'key.der'),'--trust-cert',(Join-Path $a 'cert.der'))
    foreach ($shape in @(@(32,128),@(256,1024),@(1024,4096))) {
        $d,$h=$shape; $store=Join-Path $root "d$d-h$h-weights"; $manifest=Join-Path $root "d$d-h$h-manifest"
        $prepared=@(Invoke-Measured $cli @('prepare-cache','--cache-dir',$store,'--experts','16','--top-k','2','--input-size',$d,'--hidden-size',$h,'--seed','42','--disk-budget-mib','600','--memory-budget-mib','64') "prepare-$d")
        if ($prepared.Count -ne 1) {throw 'Missing preparation result'}
        $ownedDirs.Add($store)
        foreach ($file in Get-ChildItem -LiteralPath $store -File) {$ownedFiles.Add($file.FullName)}
        New-Item -ItemType Directory -Path $manifest | Out-Null
        $ownedDirs.Add($manifest);$ownedFiles.Add((Join-Path $manifest 'manifest.bin'))
        Copy-Item -LiteralPath (Join-Path $store 'manifest.bin') -Destination (Join-Path $manifest 'manifest.bin')
        $payload=$prepared[0].expert_payload_bytes; $budget=[int][Math]::Ceiling(2*$payload/1MB)
        $preparations.Add([ordered]@{input_size=$d;hidden_size=$h;experts=16;top_k=2;seed=42;expert_payload_bytes=$payload;cache_budget_mib=$budget;result=$prepared[0]})
        # Oracle from identical files/backend, outside sampled trial rows.
        $oracle=@(Invoke-Measured $cli @('run-cached','--cache-dir',$store,'--cache-budget-mib',$budget,'--memory-budget-mib','64','--backend','reference') "oracle-$d")
        if ($oracle.Count -ne 1) {throw 'Missing oracle'}
        $expected=$oracle[0].output
        $modes=@('local','tls-one-shot','tls-persistent')
        for ($trial=0;$trial -lt $Trials;$trial++) {
            for ($position=0;$position -lt $modes.Count;$position++) {
                $mode=$modes[($position+$trial)%$modes.Count]; $label="d$d-t$trial-$mode"
                Write-Output "Running $label" | Out-Host
                if ($mode -eq 'local') {
                    $local=@(Invoke-Measured $cli @('bench-cached','--cache-dir',$store,'--cache-budget-mib',$budget,'--memory-budget-mib','64','--backend','reference','--iterations',$Iterations) $label)
                    if ($local.Count -ne 1 -or $local[0].warm_samples_us.Count -ne $Iterations) {throw 'Local sample count mismatch'}
                    $value=$local[0];$errorMax=Check-Output $value.output $expected
                    if ($value.cache.loads -ne 2 -or $value.cache.evictions -ne 0 -or $value.cache.peak_payload_bytes -gt $budget*1MB) {throw 'Local cache invariant failed'}
                    $value.PSObject.Properties.Remove('output')
                    $rows.Add([ordered]@{input_size=$d;hidden_size=$h;trial=$trial;position=$position;mode=$mode;max_abs_error=$errorMax;local=$value})
                    continue
                }
                $count=$Iterations+1; $persistent=$mode -eq 'tls-persistent'
                $limit=if ($persistent) {1} else {$count*3}
                $serverArgs=@('serve','127.0.0.1:0',$limit,'all','--cache-dir',$store,'--cache-budget-mib',$budget,'--router-budget-mib','64')+$serverTls
                $clientArgs=@('--cache-dir',$manifest,'--cache-budget-mib',$budget,'--router-budget-mib','64','--iterations',$count)+$clientTls
                if ($persistent) {$serverArgs+='--persistent';$clientArgs+='--persistent'}
                $stdout=Join-Path $root "$label-server.out";$stderr=Join-Path $root "$label-server.err"
                $server=Start-Process -FilePath $peer -ArgumentList (Quote-Args $serverArgs) -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
                try {
                    $startup=[Diagnostics.Stopwatch]::StartNew();$ready=$null
                    do {
                        if ($server.HasExited) {throw "Server startup failed: $(Get-Content -LiteralPath $stderr -Raw)"}
                        $ready=Get-Content -LiteralPath $stdout -ErrorAction SilentlyContinue | Select-Object -First 1
                        if (-not $ready) {Start-Sleep -Milliseconds 10}
                    } while (-not $ready -and $startup.Elapsed.TotalSeconds -lt 10)
                    $startup.Stop()
                    if (-not $ready -or -not $ready.StartsWith('READY ')) {throw 'Server readiness deadline'}
                    $runs=@(Invoke-Measured $peer (@('run-distributed',$ready.Substring(6))+$clientArgs) $label)
                    if ($runs.Count -ne $count) {throw 'Remote sample count mismatch'}
                    $errorMax=0.0
                    foreach ($run in $runs) {
                        $errorMax=[Math]::Max($errorMax,(Check-Output $run.output $expected))
                        if ($run.remote_experts -ne 2 -or $run.cache.loads -ne 0) {throw 'Manifest-only requester executed a local expert'}
                        $run.PSObject.Properties.Remove('output')
                    }
                    if (-not $server.WaitForExit(10000)) {throw 'Server completion deadline'}
                    if ($server.ExitCode -ne 0) {throw 'Server failed'}
                    $summary=(Get-Content -LiteralPath $stdout | Select-Object -Last 1) | ConvertFrom-Json
                    if ($summary.cache.loads -ne 2 -or $summary.cache.evictions -ne 0 -or $summary.cache.peak_payload_bytes -gt $budget*1MB) {throw 'Server cache invariant failed'}
                    if ($persistent -and ($runs[-1].session.connections -ne 1 -or $runs[-1].session.requests -ne $count*3 -or $runs[-1].session.failures -ne 0)) {throw 'Persistent session invariant failed'}
                    $rows.Add([ordered]@{input_size=$d;hidden_size=$h;trial=$trial;position=$position;mode=$mode;max_abs_error=$errorMax;server_readiness_ms=$startup.Elapsed.TotalMilliseconds;server=$summary;first=$runs[0];warm=@($runs[1..($runs.Count-1)])})
                } finally {
                    if (-not $server.HasExited) {$server.Kill();$server.WaitForExit()}
                }
            }
        }
    }
} catch {
    $report.failed=$true;$report.error=$_.ToString()
} finally {
    # Only known generated files and empty directories; never recurse/delete logs.
    $cleaned=0L
    foreach ($file in $ownedFiles) {
        $resolved=[IO.Path]::GetFullPath($file)
        if (-not $resolved.StartsWith($root+[IO.Path]::DirectorySeparatorChar,[StringComparison]::OrdinalIgnoreCase)) {throw 'Cleanup escaped fixture root'}
        if (Test-Path -LiteralPath $resolved) {$cleaned+=(Get-Item -LiteralPath $resolved).Length;Remove-Item -LiteralPath $resolved}
    }
    for ($index=$ownedDirs.Count-1;$index -ge 0;$index--) {
        $directory=[IO.Path]::GetFullPath($ownedDirs[$index])
        if (-not $directory.StartsWith($root+[IO.Path]::DirectorySeparatorChar,[StringComparison]::OrdinalIgnoreCase)) {throw 'Cleanup directory escaped fixture root'}
        if ((Test-Path -LiteralPath $directory) -and @(Get-ChildItem -LiteralPath $directory -Force).Count -eq 0) {Remove-Item -LiteralPath $directory}
    }
    $report.removed_fixture_bytes=$cleaned;$report.preparations=$preparations.ToArray();$report.calls=$calls.ToArray();$report.measurements=$rows.ToArray()
    $destination=Join-Path $PSScriptRoot '../docs/benchmarks/local-remote-results.json'
    $history=@();if (Test-Path -LiteralPath $destination) {$history=@((Get-Content -LiteralPath $destination -Raw | ConvertFrom-Json).attempts)}
    [ordered]@{format_version=1;attempts=@($history)+@($report)} | ConvertTo-Json -Depth 22 | Set-Content -LiteralPath $destination -Encoding utf8
    Write-Output "Results: $destination"
}
if ($report.failed) {throw $report.error}
