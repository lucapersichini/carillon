param([int]$Iterations=10)
$ErrorActionPreference='Stop'
if ($Iterations -lt 3 -or $Iterations -gt 20) {throw 'Iterations must be 3..20'}
cargo build --release --workspace --offline
if ($LASTEXITCODE -ne 0) {throw 'Build failed'}
$peer=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../target/release/mesh-peer.exe'))
$cli=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../target/release/mesh-cli.exe'))
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot ('../target/discovery-'+[Guid]::NewGuid().ToString('N'))))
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
function Start-Dht([string]$Name,[string]$Bootstrap,[object[]]$Extra=@()) {
    $argsList=@('dht-node','--node-dir',(Join-Path $root $Name),'--catalog',$store,'--seconds','180','--ttl-secs','60')
    if ($Bootstrap) {$argsList+=@('--bootstrap',$Bootstrap)}
    return Start-Peer $Name ($argsList+$Extra)
}
try {
    $ids=@{}
    foreach ($name in @('a','b','c','d','e')) {
        $identity=& $peer init-node (Join-Path $root $name)
        if ($LASTEXITCODE -ne 0) {throw 'Identity initialization failed'}
        $ids[$name]=$identity | ConvertFrom-Json
    }
    $store=Join-Path $root 'store'
    & $cli prepare-cache --cache-dir $store --experts 16 --input-size 8 --hidden-size 16 --seed 42 --disk-budget-mib 1 --memory-budget-mib 1 | Out-Null
    if ($LASTEXITCODE -ne 0) {throw 'Store preparation failed'}
    $baseline=& $cli run-local --experts 16 --input-size 8 --hidden-size 16 --seed 42 --backend reference --memory-budget-mib 1 | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0) {throw 'Reference failed'}
    $requester=Join-Path $root 'catalog'
    New-Item -ItemType Directory -Path $requester | Out-Null
    Copy-Item -LiteralPath (Join-Path $store 'manifest.bin') -Destination (Join-Path $requester 'manifest.bin')
    $d=Join-Path $root 'd';$e=Join-Path $root 'e'
    $server=Start-Peer 'inference' @('serve','127.0.0.1:0','1000','all','--cache-dir',$store,'--tls-cert',(Join-Path $d 'cert.der'),'--tls-key',(Join-Path $d 'key.der'),'--trust-cert',(Join-Path $e 'cert.der'))
    $endpoint=Wait-Line $server 'READY '
    $a=Start-Dht 'a' '';$aAddress=Wait-Line $a 'DHT_READY '
    $b=Start-Dht 'b' $aAddress;$bAddress=Wait-Line $b 'DHT_READY '
    $c=Start-Dht 'c' $aAddress;$cAddress=Wait-Line $c 'DHT_READY '
    $dht=Start-Dht 'd' $bAddress @('--provide','all','--inference-address',$endpoint)
    $null=Wait-Line $dht 'DHT_READY '
    if ((Wait-Line $dht 'DHT_PUBLISHED ') -ne $ids['d'].node_id) {throw 'Wrong publishing identity'}
    $requestFlags=@('--node-dir',$e,'--catalog',$requester,'--bootstrap',$cAddress,'--timeout-secs','8')
    $lookups=@(for ($i=0;$i -lt $Iterations;$i++) {
        $line=& $peer dht-lookup @requestFlags
        if ($LASTEXITCODE -ne 0) {throw 'Lookup failed'}
        $record=$line | ConvertFrom-Json
        if ($record.claims.node_id -notcontains $ids['d'].node_id) {throw 'Provider missing'}
        $record
    })
    $maxError=0.0
    $inferences=@(for ($i=0;$i -lt 3;$i++) {
        $line=& $peer dht-infer @requestFlags --trusted-cert (Join-Path $d 'cert.der')
        if ($LASTEXITCODE -ne 0) {throw 'Discovered inference failed'}
        $record=$line | ConvertFrom-Json
        if ($record.remote_experts -ne 2 -or $record.provider -ne $ids['d'].node_id -or $record.output.Count -ne $baseline.output.Count) {throw 'Invalid inference result'}
        for ($j=0;$j -lt $baseline.output.Count;$j++) {$maxError=[Math]::Max($maxError,[Math]::Abs($record.output[$j]-$baseline.output[$j]))}
        $record
    })
    if ($maxError -gt 0.000001) {throw 'Numerical mismatch'}
    foreach ($process in @($dht.Process,$server.Process)) {$process.Kill();$process.WaitForExit()}
    $failureWatch=[Diagnostics.Stopwatch]::StartNew()
    $failed=& $peer dht-infer @requestFlags --trusted-cert (Join-Path $d 'cert.der') 2> (Join-Path $root 'expected-failure.txt')
    $failureWatch.Stop()
    $failureExit=$LASTEXITCODE
    if ($failureExit -eq 0 -or $failed) {throw 'Disconnected provider unexpectedly executed'}
    $sorted=@($lookups.lookup_us | Sort-Object)
    $report=[ordered]@{utc=[DateTime]::UtcNow.ToString('o');cpu=(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name);ram_bytes=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory;os=[Environment]::OSVersion.VersionString;rust=(rustc --version);profile='release';backend='reference-rust-f32';quantization='none';network='loopback; four persistent DHT processes plus one fresh requester per command; separate TLS inference process';topology='D -> B -> A <- C <- E; E bootstraps only C';libp2p='0.57.1; kad0.49.0; TCP/Noise/Yamux';experts=16;top_k=2;input_size=8;hidden_size=16;seed=42;provider_ttl_seconds=60;requester_ttl_seconds=10;storage_inventory=@(Get-PhysicalDisk | Select-Object FriendlyName,MediaType,BusType);page_cache='uncontrolled';lookup_p50_us=$sorted[[Math]::Ceiling($sorted.Count*0.5)-1];lookup_p95_us=$sorted[[Math]::Ceiling($sorted.Count*0.95)-1];max_abs_error=$maxError;lookups=$lookups;inferences=$inferences;disconnected_failure_ms=$failureWatch.Elapsed.TotalMilliseconds;disconnected_exit=$failureExit;control_traffic_bytes=$null;rss_bytes=$null}
    $destination=Join-Path $PSScriptRoot '../docs/benchmarks/discovery-loopback.json'
    $report | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $destination -Encoding utf8
    Write-Output "Results: $destination"
} finally {
    foreach ($process in $children) {if (-not $process.HasExited) {$process.Kill();$process.WaitForExit()}}
}
# Test identities, stores and logs remain under ignored target/ for inspection.
