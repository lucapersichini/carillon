param([int]$Iterations=5)
$ErrorActionPreference='Stop'
if ($Iterations -lt 3 -or $Iterations -gt 10) {throw 'Iterations must be 3..10'}
cargo build --release --workspace --offline
if ($LASTEXITCODE -ne 0) {throw 'Build failed'}
$peer=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../target/release/mesh-peer.exe'))
$cli=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../target/release/mesh-cli.exe'))
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot ('../target/early-discovery-'+[Guid]::NewGuid().ToString('N'))))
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
function Invoke-Sample([string]$Mode,[string]$Case,[int]$Index) {
    $watch=[Diagnostics.Stopwatch]::StartNew()
    $raw=@(& $peer dht-infer @requestFlags --trusted-cert (Join-Path $b 'cert.der') --trusted-cert (Join-Path $c 'cert.der') --discovery-mode $Mode --health-cache off)
    $watch.Stop()
    if ($LASTEXITCODE -ne 0 -or $raw.Count -ne 1) {throw "Inference failed: $Case/$Mode/$Index"}
    $rawPath=Join-Path $root "$Case-$Mode-$Index.jsonl"
    $raw | Set-Content -LiteralPath $rawPath -Encoding utf8
    $run=$raw[0] | ConvertFrom-Json
    $allowed=@($readyB.node_id,$readyC.node_id)
    if ($Case -eq 'preferred-dead') {$allowed=@($readyC.node_id)}
    if ($run.provider -notin $allowed -or $run.remote_experts -ne 2 -or $run.output.Count -ne $baseline.output.Count) {throw 'Invalid replica result'}
    if ($null -eq $run.request_us -or $run.request_us -le 0 -or $run.lookup_reused -ne $false) {throw 'Missing common request timing or unexpected lookup reuse'}
    $maxError=0.0
    for ($j=0;$j -lt $baseline.output.Count;$j++) {$maxError=[Math]::Max($maxError,[Math]::Abs($run.output[$j]-$baseline.output[$j]))}
    if ($maxError -gt 0.000001) {throw 'Numerical mismatch'}
    return [ordered]@{case=$Case;mode=$Mode;sample=$Index;cli_wall_us=($watch.Elapsed.TotalMilliseconds*1000);max_abs_error=$maxError;raw_jsonl=$rawPath;result=$run}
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
    $bootstrapNode=Start-Peer 'root' @('dht-node','--node-dir',$a,'--catalog',$catalog,'--seconds','300','--ttl-secs','120')
    $bootstrap=Wait-Line $bootstrapNode 'DHT_READY '
    $common=@('--provide','all','--trusted-cert',(Join-Path $e 'cert.der'),'--bootstrap',$bootstrap,'--seconds','300','--ttl-secs','120','--cache-budget-mib','1')
    $nodeB=Start-Peer 'provider-b' (@('node','--node-dir',$b,'--catalog',$storeB)+$common)
    $readyB=(Wait-Line $nodeB 'NODE_READY ') | ConvertFrom-Json
    $null=Wait-Line $nodeB 'NODE_PUBLICATION_PROGRESS '
    $nodeC=Start-Peer 'provider-c' (@('node','--node-dir',$c,'--catalog',$storeC)+$common)
    $readyC=(Wait-Line $nodeC 'NODE_READY ') | ConvertFrom-Json
    $null=Wait-Line $nodeC 'NODE_PUBLICATION_PROGRESS '
    $requestFlags=@('--node-dir',$e,'--catalog',$catalog,'--bootstrap',$bootstrap,'--timeout-secs','8')
    $lookup=& $peer dht-lookup @requestFlags | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0 -or $lookup.provider_count -ne 2 -or $lookup.claims.Count -ne 2) {throw 'Both replica bindings must be discoverable before measurement'}
    # Warm each provider independently before either mode is measured.
    foreach ($identity in @($b,$c)) {
        $warmup=& $peer dht-infer @requestFlags --trusted-cert (Join-Path $identity 'cert.der') --discovery-mode full | ConvertFrom-Json
        if ($LASTEXITCODE -ne 0 -or $warmup.remote_experts -ne 2) {throw 'Provider warmup failed'}
    }
    $samples=[Collections.Generic.List[object]]::new()
    foreach ($case in @('both-live','preferred-dead')) {
        if ($case -eq 'preferred-dead') {$nodeB.Process.Kill();$nodeB.Process.WaitForExit()}
        for ($i=1;$i -le $Iterations;$i++) {
            # Alternate order across matched pairs to reduce a fixed-order bias.
            $modes=@('full','early');if ($i % 2 -eq 0) {$modes=@('early','full')}
            foreach ($mode in $modes) {$samples.Add((Invoke-Sample $mode $case $i))}
        }
    }
    $sourceHead=git -C (Join-Path $PSScriptRoot '..') rev-parse HEAD
    if ($LASTEXITCODE -ne 0) {throw 'Cannot record source commit'}
    $sourceStatus=@(git -C (Join-Path $PSScriptRoot '..') status --porcelain)
    if ($LASTEXITCODE -ne 0) {throw 'Cannot record source dirty status'}
    $report=[ordered]@{utc=[DateTime]::UtcNow.ToString('o');source_head=$sourceHead;source_dirty=($sourceStatus.Count -gt 0);source_status=$sourceStatus;peer_binary_sha256=(Get-FileHash -LiteralPath $peer -Algorithm SHA256).Hash.ToLowerInvariant();cargo_lock_sha256=(Get-FileHash -LiteralPath (Join-Path $PSScriptRoot '../Cargo.lock') -Algorithm SHA256).Hash.ToLowerInvariant();cpu=(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name);ram_bytes=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory;os=[Environment]::OSVersion.VersionString;rust=(rustc --version);profile='release';backend='reference-rust-f32';quantization='none';network='loopback TCP/Noise DHT; one-shot mutual TLS; bootstrap A, providers B/C, fresh requester process E per sample';trust_order='B then C among currently known bindings; early can select C before B is discovered';provider_ttl_seconds=120;experts=16;top_k=2;input_size=8;hidden_size=16;seed=42;iterations_per_mode_per_case=$Iterations;health_cache='off';cache_budget_mib=1;warmup='Both providers selected weights warmed before measurement';page_cache='uncontrolled';local_reference_us=$baseline.inference_us;initial_lookup=$lookup;samples=$samples.ToArray();common_metric='request_us: DHT setup through numerical output ready, excluding identity/TLS/runtime/Peer construction; cli_wall_us includes full requester process';phase_warning='Early lookup includes metadata selection and early inference_us is execution only; full lookup precedes selection+execution. Do not compare unlike phases or sum overlapping nested timers.';control_traffic_bytes=$null;rss_bytes=$null;storage_inventory=@(Get-PhysicalDisk | Select-Object FriendlyName,MediaType,BusType)}
    $destination=Join-Path $PSScriptRoot '../docs/benchmarks/early-discovery-loopback.json'
    $report | ConvertTo-Json -Depth 18 | Set-Content -LiteralPath $destination -Encoding utf8
    Write-Output "Results: $destination"
} finally {
    foreach ($process in $children) {if (-not $process.HasExited) {$process.Kill();$process.WaitForExit()}}
}
# Known generated stores, identities and raw logs remain under ignored target/.
