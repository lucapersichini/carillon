param([int]$Iterations=20,[switch]$Tls,[switch]$Persistent,[switch]$Quic,[string]$ReportPrefix='cached-peers')
$ErrorActionPreference='Stop'
if ($ReportPrefix -notmatch '^[a-z0-9-]{1,40}$') {throw 'Invalid report prefix'}
if ($Quic -and $Persistent) {throw 'QUIC is inherently persistent; omit -Persistent'}
if ($Iterations -lt 2 -or $Iterations -gt 1000) { throw 'Iterations must be 2..1000' }
cargo build --release --workspace
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
$peer=Join-Path $PSScriptRoot '../target/release/mesh-peer.exe'
$cli=Join-Path $PSScriptRoot '../target/release/mesh-cli.exe'
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot ('../target/cached-peers-'+[Guid]::NewGuid().ToString('N'))))
New-Item -ItemType Directory -Path $root | Out-Null
$clientTls=@();$serverTls=@()
if ($Tls -or $Quic) {
    $a=Join-Path $root 'identity-a';$b=Join-Path $root 'identity-b'
    & $peer init-identity $a | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'Identity A failed' }
    & $peer init-identity $b | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'Identity B failed' }
    $clientTls=@('--tls-cert',(Join-Path $a 'cert.der'),'--tls-key',(Join-Path $a 'key.der'),'--trust-cert',(Join-Path $b 'cert.der'))
    $serverTls=@('--tls-cert',(Join-Path $b 'cert.der'),'--tls-key',(Join-Path $b 'key.der'),'--trust-cert',(Join-Path $a 'cert.der'))
}
$measurements=foreach ($shape in @(@(32,128),@(128,512),@(512,2048))) {
    $d,$h=$shape
    $baselineLine=& $cli run-local --experts 16 --input-size $d --hidden-size $h --seed 42 --backend reference --memory-budget-mib 256
    if ($LASTEXITCODE -ne 0) { throw 'Reference failed' }
    $baseline=$baselineLine | ConvertFrom-Json
    $parity=[int]$baseline.routes[0].expert % 2
    $remoteCount=@($baseline.routes | Where-Object {([int]$_.expert % 2) -eq $parity}).Count
    $subset=if ($parity -eq 0) {'even'} else {'odd'}
    $a=Join-Path $root "d$d-h$h-a";$b=Join-Path $root "d$d-h$h-b"
    foreach ($store in @($a,$b)) {
        $prepared=& $cli prepare-cache --cache-dir $store --experts 16 --input-size $d --hidden-size $h --seed 42 --disk-budget-mib 256 --memory-budget-mib 64
        if ($LASTEXITCODE -ne 0) { throw 'Store preparation failed' }
        foreach ($file in Get-ChildItem -LiteralPath $store -Filter '*.expert') {
            $stream=[IO.File]::OpenRead($file.FullName)
            try { $header=[byte[]]::new(10);$stream.ReadExactly($header,0,10) } finally {$stream.Dispose()}
            $id=[int]$header[6]*16777216+[int]$header[7]*65536+[int]$header[8]*256+[int]$header[9]
            $keep=if ($store -eq $b) {($id % 2) -eq $parity} else {($id % 2) -ne $parity}
            if (-not $keep) { Remove-Item -LiteralPath $file.FullName }
        }
    }
    $payload=($prepared | ConvertFrom-Json).expert_payload_bytes
    $budget=[Math]::Ceiling(2*$payload/1MB)
    $stdout=Join-Path $root "d$d-ready.txt";$stderr=Join-Path $root "d$d-server.log"
    # Quote individual path arguments for Start-Process; all paths are local generated files.
    $serverArgs=@('serve','127.0.0.1:0',($Iterations*(1+$remoteCount)),$subset,'--cache-dir',('"'+$b+'"'),'--cache-budget-mib',$budget)
    $clientMode=@()
    if ($Persistent) {$serverArgs[2]=[int][Math]::Ceiling($Iterations*(1+$remoteCount)/256);$serverArgs+='--persistent';$clientMode=@('--persistent')}
    if ($Quic) {$serverArgs[2]=[int][Math]::Ceiling($Iterations*(1+$remoteCount)/256);$serverArgs+='--quic';$clientMode=@('--quic')}
    foreach ($value in $serverTls) {$serverArgs+=('"'+$value+'"')}
    $server=Start-Process -FilePath $peer -ArgumentList $serverArgs -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    try {
        $watch=[Diagnostics.Stopwatch]::StartNew()
        do {
            if ($server.HasExited) { throw 'Server exited before READY' }
            Start-Sleep -Milliseconds 50
            $ready=Get-Content -LiteralPath $stdout -ErrorAction SilentlyContinue | Select-Object -First 1
        } while (-not $ready -and $watch.Elapsed.TotalSeconds -lt 10)
        if (-not $ready -or -not $ready.StartsWith('READY ')) {throw 'Server readiness deadline'}
        $lines=& $peer run-distributed $ready.Substring(6) --cache-dir $a --cache-budget-mib $budget --iterations $Iterations @clientTls @clientMode
        if ($LASTEXITCODE -ne 0) { throw 'Distributed execution failed' }
        $runs=@($lines | ForEach-Object {$_ | ConvertFrom-Json})
        if ($runs.Count -ne $Iterations) {throw 'Missing results'}
        $maxError=0.0
        foreach ($run in $runs) {
            if ($run.output.Count -ne $baseline.output.Count) {throw 'Output length mismatch'}
            for ($i=0;$i -lt $baseline.output.Count;$i++) {$maxError=[Math]::Max($maxError,[Math]::Abs($run.output[$i]-$baseline.output[$i]))}
            if ($run.cache.peak_payload_bytes -gt $budget*1MB) {throw 'Client payload budget exceeded'}
            $run.PSObject.Properties.Remove('output')
        }
        if ($maxError -gt 0.000001) {throw 'Numerical mismatch'}
        if (($Persistent -or $Quic) -and ($runs[-1].session.connections -ne [Math]::Ceiling($Iterations*(1+$remoteCount)/256) -or $runs[-1].session.failures -ne 0)) {throw 'Unexpected persistent connection count or failures'}
        if (-not $server.WaitForExit(10000)) {throw 'Server completion deadline'}
        if ($server.ExitCode -ne 0) {throw 'Server failed'}
        $summary=(Get-Content -LiteralPath $stdout | Select-Object -Last 1) | ConvertFrom-Json
        if ($summary.cache.peak_payload_bytes -gt $budget*1MB) {throw 'Server payload budget exceeded'}
        $sorted=@($runs[1..($runs.Count-1)].elapsed_us | Sort-Object)
        [ordered]@{input_size=$d;hidden_size=$h;experts=16;top_k=2;seed=42;remote_experts=$remoteCount;cache_budget_mib=$budget;expert_payload_bytes=$payload;local_reference_us=$baseline.inference_us;ram_cache_cold_us=$runs[0].elapsed_us;warm_mean_us=($runs[1..($runs.Count-1)] | Measure-Object elapsed_us -Average).Average;warm_p50_us=$sorted[[Math]::Ceiling($sorted.Count*0.5)-1];warm_p95_us=$sorted[[Math]::Ceiling($sorted.Count*0.95)-1];warm_p99_us=$sorted[[Math]::Ceiling($sorted.Count*0.99)-1];max_abs_error=$maxError;session_final=$runs[-1].session;client_final=$runs[-1].cache;server_final=$summary.cache;runs=$runs}
    } finally {if (-not $server.HasExited) {$server.Kill();$server.WaitForExit()}}
}
$transport=if ($Quic) {'quic-mtls'} elseif ($Tls) {'tls13-mtls'} else {'loopback-plaintext'}
$network=if ($Quic) {'two processes on one Windows host; UDP/QUIC loopback'} else {'two processes on one Windows host; TCP loopback'}
$report=[ordered]@{utc=[DateTime]::UtcNow.ToString('o');cpu=(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name);ram_bytes=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory;os=[Environment]::OSVersion.VersionString;rust=(rustc --version);backend='reference-rust-f32';quantization='none';transport=$transport;persistent=[bool]($Persistent -or $Quic);network=$network;quic_versions=if ($Quic) {'quinn 0.11.12; quinn-proto 0.11.19; quinn-udp 0.5.16; tokio 1.54.1'} else {$null};quic_worker_threads=if ($Quic) {2} else {0};page_cache='uncontrolled; first invocation has empty application RAM caches';iterations=$Iterations;storage_inventory=@(Get-PhysicalDisk | Select-Object FriendlyName,MediaType,BusType);measurements=@($measurements)}
$suffix=if ($Persistent -or $Quic) {'-persistent'} elseif ($ReportPrefix -eq 'cached-peers') {''} else {'-one-shot'}
$destination=Join-Path $PSScriptRoot "../docs/benchmarks/$ReportPrefix-$transport$suffix.json"
$report | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $destination -Encoding utf8
$measurements | ForEach-Object {[pscustomobject]$_} | Select-Object input_size,hidden_size,remote_experts,ram_cache_cold_us,warm_mean_us,max_abs_error | Format-Table
Write-Output "Results: $destination"
# Weight stores and test-only identities remain under ignored target/ for inspection.
