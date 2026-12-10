param([int]$Iterations=20,[int]$Trials=3,[switch]$Online,[switch]$Refresh,[switch]$RefreshPolicy)
$ErrorActionPreference='Stop'
if ($Iterations -lt 5 -or $Iterations -gt 50 -or $Trials -lt 3 -or $Trials -gt 9) {throw 'Iterations must be 5..50, Trials 3..9'}
if ($Online -and $Iterations -gt 40) {throw 'Online mode permits <=40 iterations to stay within one 256-frame session'}
if ($Online -and $Refresh) {throw 'Choose either -Online or -Refresh'}
if ($RefreshPolicy -and -not $Refresh) {throw '-RefreshPolicy requires -Refresh'}
$command=if ($Refresh) {'bench-refresh'} elseif ($Online) {'bench-adaptive'} else {'bench-schedule'}
$calibrationCommand=if ($Online) {'adaptive-calibration'} else {'schedule-calibration'}
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot ('../target/scheduler-'+[Guid]::NewGuid().ToString('N'))))
New-Item -ItemType Directory -Path $root | Out-Null
$peer=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../target/release/mesh-peer.exe'))
$cli=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../target/release/mesh-cli.exe'))
$calls=[Collections.Generic.List[object]]::new();$runs=[Collections.Generic.List[object]]::new();$ownedFiles=[Collections.Generic.List[string]]::new();$ownedDirs=[Collections.Generic.List[string]]::new()
function Quote-Arguments($values) {@($values | ForEach-Object {$value=[string]$_;if ($value.Contains('"')) {throw 'Unexpected argument quote'};'"'+$value+'"'})}
function Invoke-Recorded($binary,$arguments,$label) {
    $stdout=Join-Path $root "$label.out";$stderr=Join-Path $root "$label.err";$watch=[Diagnostics.Stopwatch]::StartNew()
    $process=Start-Process -FilePath $binary -ArgumentList (Quote-Arguments $arguments) -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    $timedOut=-not $process.WaitForExit(60000)
    if ($timedOut) {$process.Kill();$process.WaitForExit()}
    $watch.Stop();$calls.Add([ordered]@{label=$label;exit=$process.ExitCode;timed_out=$timedOut;wall_ms=$watch.Elapsed.TotalMilliseconds;stdout=$stdout;stderr=$stderr})
    if ($timedOut -or $process.ExitCode -ne 0) {$calls[-1].partial_stdout=@(Get-Content -LiteralPath $stdout);throw "Command failed: $label; $(Get-Content -LiteralPath $stderr -Raw)"}
    @(Get-Content -LiteralPath $stdout | ForEach-Object {$_ | ConvertFrom-Json})
}
$report=[ordered]@{utc=[DateTime]::UtcNow.ToString('o');source_head=(git rev-parse HEAD);source_dirty=(@(git status --porcelain).Count -gt 0);cpu=(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name);ram_bytes=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory;os=[Environment]::OSVersion.VersionString;rust=(rustc --version);storage_inventory=@(Get-PhysicalDisk | Select-Object FriendlyName,MediaType,BusType);profile='release';backend='reference-rust-f32';quantization='none';network='Two processes on same Windows host; persistent mutual TLS over TCP loopback';iterations=$Iterations;trials=$Trials;failed=$false;error=$null;limitations='Fixed input. Three warm per-expert observations after one discarded first observation; costs frozen per process trial, queues assumed zero. Sizes ascending, strategy order rotates per iteration. Application caches warmed by calibration; OS pages uncontrolled. Payload accounting is not RSS. No physical LAN, heterogeneous CPU, concurrent clients, adaptive refresh or twenty-node scaling measured.'}
$report.command=$command
$report.refresh_policy=[bool]$RefreshPolicy
if ($Online) {$report.limitations='Fixed input, same initial calibration for frozen/online. Online consumes only verified jobs selected by itself, not baseline measurements. TTL 10000ms, EWMA 1/4 plus deviation, max 128 records, switch margin max(50us,5%). Unchosen expired lanes need explicit recalibration. Queues assumed zero, cache payload is not RSS, no LAN/heterogeneous CPUs/concurrent clients/twenty-node scaling measured.'}
if ($Refresh) {$report.iterations=1;$report.limitations='One explicit remote refresh followed by one adaptive inference per fresh process pair. Only local costs seeded. Fixed input, no artificial load change, OS pages uncontrolled. Local cache warmed during preparation; remote may be cold. Refresh is extra computation, not a speedup comparison. TTL recovery and rate limiting tested separately. Same-host persistent mTLS; no physical LAN or global admission.'}
try {
    $build=[Diagnostics.Stopwatch]::StartNew();& cargo build --release --workspace --offline
    if ($LASTEXITCODE -ne 0) {throw 'Release build failed'}
    $build.Stop();$report.build_ms=$build.Elapsed.TotalMilliseconds
    $report.peer_sha256=(Get-FileHash -LiteralPath $peer -Algorithm SHA256).Hash;$report.cli_sha256=(Get-FileHash -LiteralPath $cli -Algorithm SHA256).Hash
    $report.lock_sha256=(Get-FileHash -LiteralPath (Join-Path $PSScriptRoot '../Cargo.lock') -Algorithm SHA256).Hash
    $a=Join-Path $root 'a';$b=Join-Path $root 'b'
    foreach ($identity in @($a,$b)) {
        $null=Invoke-Recorded $peer @('init-identity',$identity) ('init-'+(Split-Path -Leaf $identity));$ownedDirs.Add($identity)
        foreach ($name in @('cert.der','key.der')) {$ownedFiles.Add((Join-Path $identity $name))}
    }
    $clientTls=@('--tls-cert',(Join-Path $a 'cert.der'),'--tls-key',(Join-Path $a 'key.der'),'--trust-cert',(Join-Path $b 'cert.der'))
    $serverTls=@('--tls-cert',(Join-Path $b 'cert.der'),'--tls-key',(Join-Path $b 'key.der'),'--trust-cert',(Join-Path $a 'cert.der'))
    foreach ($shape in @(@(32,128),@(256,1024),@(1024,4096))) {
        $d,$h=$shape;$store=Join-Path $root "d$d-h$h"
        $prepared=@(Invoke-Recorded $cli @('prepare-cache','--cache-dir',$store,'--experts','16','--top-k','2','--input-size',$d,'--hidden-size',$h,'--seed','42','--memory-budget-mib','64','--disk-budget-mib','600') "prepare-$d")
        $ownedDirs.Add($store);foreach ($file in Get-ChildItem -LiteralPath $store -File) {$ownedFiles.Add($file.FullName)}
        $budget=[int][Math]::Ceiling(2*$prepared[0].expert_payload_bytes/1MB)
        for ($trial=0;$trial -lt $Trials;$trial++) {
            $label="d$d-t$trial";Write-Output "Running $label"
            $stdout=Join-Path $root "$label-server.out";$stderr=Join-Path $root "$label-server.err"
            $serverArgs=@('serve','127.0.0.1:0','1','all','--persistent','--cache-dir',$store,'--cache-budget-mib',$budget)+$serverTls
            $server=Start-Process -FilePath $peer -ArgumentList (Quote-Arguments $serverArgs) -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
            try {
                $watch=[Diagnostics.Stopwatch]::StartNew();$ready=$null
                do {
                    if ($server.HasExited) {throw 'Server exited before READY'}
                    $ready=Get-Content -LiteralPath $stdout -ErrorAction SilentlyContinue | Select-Object -First 1
                    if (-not $ready) {Start-Sleep -Milliseconds 10}
                } while (-not $ready -and $watch.Elapsed.TotalSeconds -lt 10)
                if (-not $ready -or -not $ready.StartsWith('READY ')) {throw 'Readiness deadline'}
                $clientArgs=@($command,$ready.Substring(6),'--persistent','--cache-dir',$store,'--cache-budget-mib',$budget)+$clientTls
                if (-not $Refresh) {$clientArgs+=@('--iterations',$Iterations)}
                if ($RefreshPolicy) {$clientArgs+='--refresh-policy'}
                $rows=@(Invoke-Recorded $peer $clientArgs $label)
                if ($Refresh) {
                    if ($RefreshPolicy -and ($rows[0].policy -ne $true -or $rows[0].policy_attempts -ne 1 -or $rows[0].policy_charged_us -lt $rows[0].refresh_wall_us)) {throw 'Refresh policy accounting invariant failed'}
                    if ($rows.Count -ne 1 -or $rows[0].command -ne 'bench-refresh' -or -not $rows[0].matched -or $rows[0].initial_remote_samples -ne 0 -or $rows[0].refreshed_remote_samples -ne 1 -or $rows[0].observations_accepted -ne 2 -or $rows[0].observations_rejected -ne 0) {throw 'Refresh verification or feedback invariant failed'}
                    if (-not $server.WaitForExit(10000) -or $server.ExitCode -ne 0) {throw 'Refresh server completion failed'}
                    $summary=(Get-Content -LiteralPath $stdout | Select-Object -Last 1) | ConvertFrom-Json
                    if ($summary.cache.loads -lt 1 -or $summary.cache.loads -gt 2 -or $summary.cache.evictions -ne 0 -or $summary.cache.peak_payload_bytes -gt $budget*1MB) {throw 'Refresh server cache invariant failed'}
                    $runs.Add([ordered]@{input_size=$d;hidden_size=$h;trial=$trial;expert_payload_bytes=$prepared[0].expert_payload_bytes;cache_budget_mib=$budget;sample=$rows[0];server=$summary})
                    continue
                }
                if ($rows.Count -ne $Iterations+1 -or $rows[0].command -ne $calibrationCommand) {throw 'Calibration or sample count mismatch'}
                $samples=$rows[1..($rows.Count-1)]
                if (@($samples | Where-Object {-not $_.matched -or $_.static_remote_experts -ne 2}).Count -ne 0) {throw 'Unmatched or nonremote baseline'}
                if ($Online) {
                    for ($sampleIndex=0;$sampleIndex -lt $samples.Count;$sampleIndex++) {
                        $sample=$samples[$sampleIndex];$count=($sample.estimates | ForEach-Object {$_.estimate.samples} | Measure-Object -Sum).Sum
                        if ($sample.observations_accepted -ne 2 -or $sample.observations_rejected -ne 0 -or $sample.retained_entries -ne 4 -or $count -ne 4+2*($sampleIndex+1)) {throw 'Online feedback invariant failed'}
                    }
                }
                if ($rows[0].tasks.Count -ne 2 -or @($rows[0].tasks | Where-Object {$null -eq $_.remote_estimate_us}).Count -ne 0) {throw 'Missing measured expert costs'}
                if (-not $server.WaitForExit(10000) -or $server.ExitCode -ne 0) {throw 'Server completion failed'}
                $summary=(Get-Content -LiteralPath $stdout | Select-Object -Last 1) | ConvertFrom-Json
                if ($summary.cache.loads -ne 2 -or $summary.cache.evictions -ne 0 -or $summary.cache.peak_payload_bytes -gt $budget*1MB) {throw 'Server cache invariant failed'}
                if ($samples[-1].session.connections -ne 1 -or $samples[-1].session.failures -ne 0 -or $samples[-1].cache.loads -ne 2 -or $samples[-1].cache.evictions -ne 0 -or $samples[-1].cache.peak_payload_bytes -gt $budget*1MB) {throw 'Client cache/session invariant failed'}
                $runs.Add([ordered]@{input_size=$d;hidden_size=$h;trial=$trial;expert_payload_bytes=$prepared[0].expert_payload_bytes;cache_budget_mib=$budget;calibration=$rows[0];samples=$samples;server=$summary})
            } finally {if (-not $server.HasExited) {$server.Kill();$server.WaitForExit()}}
        }
    }
} catch {$report.failed=$true;$report.error=$_.ToString()} finally {
    $removed=0L
    foreach ($file in $ownedFiles) {
        $path=[IO.Path]::GetFullPath($file);if (-not $path.StartsWith($root+[IO.Path]::DirectorySeparatorChar,[StringComparison]::OrdinalIgnoreCase)) {throw 'Cleanup escaped owned root'}
        if (Test-Path -LiteralPath $path) {$removed+=(Get-Item -LiteralPath $path).Length;Remove-Item -LiteralPath $path}
    }
    for ($index=$ownedDirs.Count-1;$index -ge 0;$index--) {
        $path=[IO.Path]::GetFullPath($ownedDirs[$index]);if (-not $path.StartsWith($root+[IO.Path]::DirectorySeparatorChar,[StringComparison]::OrdinalIgnoreCase)) {throw 'Cleanup escaped owned root'}
        if ((Test-Path -LiteralPath $path) -and @(Get-ChildItem -LiteralPath $path -Force).Count -eq 0) {Remove-Item -LiteralPath $path}
    }
    $report.removed_fixture_bytes=$removed;$report.calls=$calls.ToArray();$report.runs=$runs.ToArray()
    $file=if ($RefreshPolicy) {'refresh-policy-results.json'} elseif ($Refresh) {'bounded-refresh-results.json'} elseif ($Online) {'scheduler-online-results.json'} else {'scheduler-results.json'}
    $destination=Join-Path $PSScriptRoot ('../docs/benchmarks/'+$file);$history=@()
    if (Test-Path -LiteralPath $destination) {$history=@((Get-Content -LiteralPath $destination -Raw | ConvertFrom-Json).attempts)}
    [ordered]@{format_version=1;attempts=@($history)+@($report)} | ConvertTo-Json -Depth 18 | Set-Content -LiteralPath $destination -Encoding utf8
    Write-Output "Evidence: $destination"
}
if ($report.failed) {throw $report.error}
