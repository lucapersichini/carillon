param([int]$Iterations=5)
$ErrorActionPreference='Stop'
if ($Iterations -lt 3 -or $Iterations -gt 10) {throw 'Iterations must be 3..10'}
cargo build --release --workspace --offline
if ($LASTEXITCODE -ne 0) {throw 'Build failed'}
$peer=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../target/release/mesh-peer.exe'))
$cli=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../target/release/mesh-cli.exe'))
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot ('../target/discovery-phases-'+[Guid]::NewGuid().ToString('N'))))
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
function Validate-Phases($Run) {
    $p=$Run.lookup_phases
    if ($null -eq $p -or $null -eq $p.first_provider_us -or $null -eq $p.provider_tail_us) {throw 'Missing successful-query phase diagnostics'}
    if (($p.setup_us+$p.providers_us+$p.bindings_us+$p.shutdown_us) -gt ($Run.lookup_us+1)) {throw 'Overlapping phase accounting'}
    if ($p.first_provider_us -gt $p.providers_us -or $p.provider_tail_us -gt $p.providers_us) {throw 'Provider subphase exceeds query time'}
    if ($p.provider_requests -ne ($p.provider_successes+$p.provider_failures+$p.provider_pending)) {throw 'Invalid query counter snapshot'}
    if ($p.binding_attempts.Count -ne 2 -or @($p.binding_attempts | Where-Object {-not $_.success}).Count -ne 0) {throw 'Expected both descriptor lookups to succeed'}
}
function Invoke-Inference([string]$ExpectedProvider) {
    $line=& $peer dht-infer @requestFlags --trusted-cert (Join-Path $b 'cert.der') --trusted-cert (Join-Path $c 'cert.der')
    if ($LASTEXITCODE -ne 0) {throw 'Replica inference failed'}
    $run=$line | ConvertFrom-Json
    Validate-Phases $run
    if ($run.provider -ne $ExpectedProvider -or $run.remote_experts -ne 2 -or $run.output.Count -ne $baseline.output.Count) {throw 'Invalid replica result'}
    $maxError=0.0
    for ($j=0;$j -lt $baseline.output.Count;$j++) {$maxError=[Math]::Max($maxError,[Math]::Abs($run.output[$j]-$baseline.output[$j]))}
    if ($maxError -gt 0.000001) {throw 'Numerical mismatch'}
    $run | Add-Member -NotePropertyName max_abs_error -NotePropertyValue $maxError
    return $run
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
    $readyB=(Wait-Line $nodeB 'NODE_READY ') | ConvertFrom-Json
    $null=Wait-Line $nodeB 'NODE_PUBLICATION_PROGRESS '
    $nodeC=Start-Peer 'provider-c' (@('node','--node-dir',$c,'--catalog',$storeC)+$common)
    $readyC=(Wait-Line $nodeC 'NODE_READY ') | ConvertFrom-Json
    $null=Wait-Line $nodeC 'NODE_PUBLICATION_PROGRESS '
    $requestFlags=@('--node-dir',$e,'--catalog',$catalog,'--bootstrap',$bootstrap,'--timeout-secs','8')
    $lookup=& $peer dht-lookup @requestFlags | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0 -or $lookup.provider_count -ne 2 -or $lookup.claims.Count -ne 2) {throw 'Both replica bindings must be discoverable before measurement'}
    Validate-Phases $lookup
    $live=@(for($i=0;$i -lt $Iterations;$i++){Invoke-Inference $readyB.node_id})
    $nodeB.Process.Kill();$nodeB.Process.WaitForExit()
    $failover=@(for($i=0;$i -lt $Iterations;$i++){
        $run=Invoke-Inference $readyC.node_id
        if ($run.selection.probe_attempts -lt 2 -or $run.selection.probe_failures -lt 1) {throw 'Dead preferred provider was not exercised'}
        $run
    })
    $nodeC.Process.Kill();$nodeC.Process.WaitForExit()
    $watch=[Diagnostics.Stopwatch]::StartNew()
    $failed=& $peer dht-infer @requestFlags --trusted-cert (Join-Path $b 'cert.der') --trusted-cert (Join-Path $c 'cert.der') 2> (Join-Path $root 'expected-failure.txt')
    $watch.Stop();$failureExit=$LASTEXITCODE
    if ($failureExit -eq 0 -or $failed) {throw 'All-unavailable inference unexpectedly succeeded'}
    $report=[ordered]@{utc=[DateTime]::UtcNow.ToString('o');cpu=(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name);ram_bytes=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory;os=[Environment]::OSVersion.VersionString;rust=(rustc --version);profile='release';backend='reference-rust-f32';quantization='none';network='loopback TCP/Noise DHT and one-shot mutual TLS inference; root A, unified providers B/C, fresh requester E';trust_order='B then C';provider_ttl_seconds=120;requester_ttl_seconds=10;experts=16;top_k=2;input_size=8;hidden_size=16;seed=42;iterations=$Iterations;local_reference_us=$baseline.inference_us;cache_budget_mib=1;page_cache='uncontrolled; node preflight reads offered weights and clears decoded payload';initial_lookup=$lookup;both_live=$live;preferred_unavailable=$failover;all_unavailable_ms=$watch.Elapsed.TotalMilliseconds;all_unavailable_exit=$failureExit;control_traffic_bytes=$null;rss_bytes=$null;storage_inventory=@(Get-PhysicalDisk | Select-Object FriendlyName,MediaType,BusType)}
    $destination=Join-Path $PSScriptRoot '../docs/benchmarks/discovery-phases-loopback.json'
    $report['source_head']=git rev-parse HEAD
    $report['source_dirty']=(@(git status --porcelain).Count -gt 0)
    $report['peer_binary_sha256']=(Get-FileHash -LiteralPath $peer -Algorithm SHA256).Hash.ToLowerInvariant()
    $report['cargo_lock_sha256']=(Get-FileHash -LiteralPath (Join-Path $PSScriptRoot '../Cargo.lock') -Algorithm SHA256).Hash.ToLowerInvariant()
    $report['all_unavailable_stderr']=Get-Content -LiteralPath (Join-Path $root 'expected-failure.txt') -Raw
    $report | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $destination -Encoding utf8
    Write-Output "Results: $destination"
} finally {
    foreach ($process in $children) {if (-not $process.HasExited) {$process.Kill();$process.WaitForExit()}}
}
# Generated synthetic stores, owner-protected test identities and logs stay in ignored target/.
