param([int]$Iterations=5)
$ErrorActionPreference='Stop'
if ($Iterations -lt 3 -or $Iterations -gt 10) {throw 'Iterations must be 3..10'}
cargo build --release --workspace --offline
if ($LASTEXITCODE -ne 0) {throw 'Build failed'}
$peer=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../target/release/mesh-peer.exe'))
$cli=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../target/release/mesh-cli.exe'))
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot ('../target/replica-health-'+[Guid]::NewGuid().ToString('N'))))
New-Item -ItemType Directory -Path $root | Out-Null
$children=[Collections.Generic.List[Diagnostics.Process]]::new()
function Start-Peer([string]$Name,[object[]]$PeerArgs) {
    $stdout=Join-Path $root "$Name.out";$stderr=Join-Path $root "$Name.err"
    $quoted=@($PeerArgs | ForEach-Object {'"'+[string]$_+'"'})
    $process=Start-Process -FilePath $peer -ArgumentList $quoted -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    $children.Add($process)
    return @{Process=$process;Output=$stdout;Error=$stderr}
}
function Wait-Line($Server,[string]$Prefix) {
    $watch=[Diagnostics.Stopwatch]::StartNew()
    do {
        $match=Get-Content -LiteralPath $Server.Output -ErrorAction SilentlyContinue | Where-Object { $_.StartsWith($Prefix) } | Select-Object -First 1
        if ($match) {return $match.Substring($Prefix.Length)}
        if ($Server.Process.HasExited) {throw (Get-Content -LiteralPath $Server.Error -Raw)}
        Start-Sleep -Milliseconds 50
    } while ($watch.Elapsed.TotalSeconds -lt 20)
    throw "Readiness deadline: $Prefix"
}
function Validate-Result($Run) {
    if ($Run.provider -ne $readyC.node_id -or $Run.remote_experts -ne 2 -or $Run.output.Count -ne $baseline.output.Count) {throw 'Invalid replica result'}
    $maxError=0.0
    for ($j=0;$j -lt $baseline.output.Count;$j++) {$maxError=[Math]::Max($maxError,[Math]::Abs($Run.output[$j]-$baseline.output[$j]))}
    if ($maxError -gt 0.000001) {throw 'Numerical mismatch'}
    $Run | Add-Member -NotePropertyName max_abs_error -NotePropertyValue $maxError
}
function Measure-Batch([string]$Mode) {
    $watch=[Diagnostics.Stopwatch]::StartNew()
    $raw=@(& $peer dht-infer @requestFlags --trusted-cert (Join-Path $b 'cert.der') --trusted-cert (Join-Path $c 'cert.der') --iterations $Iterations --health-cache $Mode)
    $watch.Stop()
    if ($LASTEXITCODE -ne 0 -or $raw.Count -ne $Iterations) {throw "Batch $Mode failed or returned incomplete JSONL"}
    $rawPath=Join-Path $root "health-$Mode.jsonl"
    $raw | Set-Content -LiteralPath $rawPath -Encoding utf8
    $runs=@($raw | ForEach-Object {$_ | ConvertFrom-Json})
    for ($i=0;$i -lt $runs.Count;$i++) {
        $run=$runs[$i];Validate-Result $run
        if ($run.iteration -ne ($i+1) -or $run.lookup_reused -ne ($i -gt 0) -or ($i -gt 0 -and $run.lookup_us -ne 0)) {throw 'Unexpected batch lookup accounting'}
        if ($run.health_cache -ne ($Mode -eq 'on')) {throw 'Unexpected health mode'}
        $skip=($Mode -eq 'on' -and $i -gt 0)
        $attempts=2;$failures=1;$skips=0
        if ($skip) {$attempts=1;$failures=0;$skips=1}
        if ($run.selection.probe_attempts -ne $attempts -or $run.selection.probe_failures -ne $failures -or $run.selection.cooldown_skips -ne $skips) {throw "Health selection behavior differed in $Mode iteration $($i+1), possibly cooldown expiry"}
        if ($null -eq $run.selection.probe_us) {throw 'Missing probe-only timing'}
    }
    return [ordered]@{mode=$Mode;batch_wall_ms=$watch.Elapsed.TotalMilliseconds;raw_jsonl=$rawPath;requests=$runs;mean_probe_us=($runs | ForEach-Object {$_.selection.probe_us} | Measure-Object -Average).Average;mean_inference_us=($runs | Measure-Object -Property inference_us -Average).Average}
}
try {
    foreach ($name in @('a','b','c','e')) {
        & $peer init-node (Join-Path $root $name) | Out-Null
        if ($LASTEXITCODE -ne 0) {throw 'Identity initialization failed'}
    }
    $a=Join-Path $root 'a';$b=Join-Path $root 'b';$c=Join-Path $root 'c';$e=Join-Path $root 'e'
    $storeB=Join-Path $root 'store-b';$storeC=Join-Path $root 'store-c'
    foreach ($store in @($storeB,$storeC)) {
        & $cli prepare-cache --cache-dir $store --experts 16 --input-size 8 --hidden-size 16 --seed 42 --disk-budget-mib 1 --memory-budget-mib 1 | Out-Null
        if ($LASTEXITCODE -ne 0) {throw 'Store preparation failed'}
    }
    $baseline=& $cli run-local --experts 16 --input-size 8 --hidden-size 16 --seed 42 --backend reference --memory-budget-mib 1 | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0) {throw 'Reference failed'}
    $catalog=Join-Path $root 'catalog';New-Item -ItemType Directory -Path $catalog | Out-Null
    Copy-Item -LiteralPath (Join-Path $storeB 'manifest.bin') -Destination (Join-Path $catalog 'manifest.bin')
    $bootstrapNode=Start-Peer 'root' @('dht-node','--node-dir',$a,'--catalog',$catalog,'--seconds','180','--ttl-secs','120')
    $bootstrap=Wait-Line $bootstrapNode 'DHT_READY '
    $common=@('--provide','all','--trusted-cert',(Join-Path $e 'cert.der'),'--bootstrap',$bootstrap,'--seconds','180','--ttl-secs','120','--cache-budget-mib','1')
    $nodeB=Start-Peer 'provider-b' (@('node','--node-dir',$b,'--catalog',$storeB)+$common)
    $null=Wait-Line $nodeB 'NODE_READY ';$null=Wait-Line $nodeB 'NODE_PUBLICATION_PROGRESS '
    $nodeC=Start-Peer 'provider-c' (@('node','--node-dir',$c,'--catalog',$storeC)+$common)
    $readyC=(Wait-Line $nodeC 'NODE_READY ') | ConvertFrom-Json
    $null=Wait-Line $nodeC 'NODE_PUBLICATION_PROGRESS '
    $requestFlags=@('--node-dir',$e,'--catalog',$catalog,'--bootstrap',$bootstrap,'--timeout-secs','8')
    $lookup=& $peer dht-lookup @requestFlags | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0 -or $lookup.provider_count -ne 2 -or $lookup.claims.Count -ne 2) {throw 'Both replica bindings must be discoverable before measurement'}
    $nodeB.Process.Kill();$nodeB.Process.WaitForExit()
    # Warm C's selected weights before BOTH matched batches. This request has
    # only C in its explicit trust list and is excluded from measurements.
    $warmup=& $peer dht-infer @requestFlags --trusted-cert (Join-Path $c 'cert.der') | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0) {throw 'C warmup failed'}
    Validate-Result $warmup
    $off=Measure-Batch 'off';$on=Measure-Batch 'on'
    $sourceHead=git -C (Join-Path $PSScriptRoot '..') rev-parse HEAD
    if ($LASTEXITCODE -ne 0) {throw 'Cannot record source commit'}
    $sourceStatus=@(git -C (Join-Path $PSScriptRoot '..') status --porcelain)
    if ($LASTEXITCODE -ne 0) {throw 'Cannot record source dirty status'}
    $report=[ordered]@{utc=[DateTime]::UtcNow.ToString('o');source_head=$sourceHead;source_dirty=($sourceStatus.Count -gt 0);source_status=$sourceStatus;cpu=(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name);ram_bytes=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory;os=[Environment]::OSVersion.VersionString;rust=(rustc --version);profile='release';backend='reference-rust-f32';quantization='none';network='loopback TCP/Noise DHT and one-shot mutual TLS inference; root A, B stopped, unified provider C, requester E';trust_order='B then C';provider_ttl_seconds=120;health_cooldown_seconds=10;experts=16;top_k=2;input_size=8;hidden_size=16;seed=42;iterations_per_batch=$Iterations;batches_per_mode=1;mode_order=@('off','on');lookup_policy='one new DHT lookup per batch, verified claims reused within batch; lookup_us=0 after first request';warmup='C selected expert weights warmed once before both batches; first measured request remains cold for requester health and DHT state';local_reference_us=$baseline.inference_us;cache_budget_mib=1;page_cache='uncontrolled';initial_lookup=$lookup;health_off=$off;health_on=$on;control_traffic_bytes=$null;rss_bytes=$null;limitations='Single ordered batch per mode, no confidence intervals; no fresh-process claim-cache comparison; loopback synthetic workload only';storage_inventory=@(Get-PhysicalDisk | Select-Object FriendlyName,MediaType,BusType)}
    $destination=Join-Path $PSScriptRoot '../docs/benchmarks/replica-health-loopback.json'
    $report['peer_binary_sha256']=(Get-FileHash -LiteralPath $peer -Algorithm SHA256).Hash.ToLowerInvariant()
    $report['cargo_lock_sha256']=(Get-FileHash -LiteralPath (Join-Path $PSScriptRoot '../Cargo.lock') -Algorithm SHA256).Hash.ToLowerInvariant()
    $report | ConvertTo-Json -Depth 14 | Set-Content -LiteralPath $destination -Encoding utf8
    Write-Output "Results: $destination"
} finally {
    foreach ($process in $children) {if (-not $process.HasExited) {$process.Kill();$process.WaitForExit()}}
}
# Known generated stores, identities and raw logs remain under ignored target/.
