param(
    [Parameter(Mandatory)][string]$Address,
    [Parameter(Mandatory)][string]$IdentityDirectory,
    [Parameter(Mandatory)][string]$TrustedCertificate,
    [string]$PeerBinary=(Join-Path $PSScriptRoot '../target/release/mesh-peer.exe'),
    [string]$OutputDirectory=(Join-Path $PSScriptRoot ('../target/lan-peer-'+[Guid]::NewGuid().ToString('N'))),
    [string]$CacheDirectory,
    [int]$CacheBudgetMiB=65,
    [int]$Iterations=20,
    [int]$TimeoutSeconds=5,
    [int]$CommandDeadlineSeconds=300,
    [string]$NetworkDescription='unspecified by operator',
    [switch]$Persistent,
    [switch]$Quic,
    [switch]$RoundTripComparison
)
$ErrorActionPreference='Stop'
if($Persistent -and $Quic){throw 'Select persistent TCP or QUIC'}
if ($Iterations -lt 2 -or $Iterations -gt 50) {throw 'Iterations must be 2..50'}
if ($TimeoutSeconds -lt 1 -or $TimeoutSeconds -gt 60) {throw 'TimeoutSeconds must be 1..60'}
if ($CommandDeadlineSeconds -lt 5 -or $CommandDeadlineSeconds -gt 3600) {throw 'CommandDeadlineSeconds must be 5..3600'}
if ($CacheBudgetMiB -lt 1 -or $CacheBudgetMiB -gt 20480) {throw 'CacheBudgetMiB must be 1..20480; payload budget only'}
if ($NetworkDescription.Length -gt 512) {throw 'NetworkDescription exceeds 512 characters'}
$endpoint=[Net.IPEndPoint]::Parse($Address)
if ($endpoint.Port -eq 0 -or $endpoint.Address.Equals([Net.IPAddress]::Any) -or $endpoint.Address.Equals([Net.IPAddress]::IPv6Any)) {throw 'Use an explicit destination IP and nonzero port'}
$PeerBinary=(Resolve-Path -LiteralPath $PeerBinary).Path
$IdentityDirectory=(Resolve-Path -LiteralPath $IdentityDirectory).Path
$TrustedCertificate=(Resolve-Path -LiteralPath $TrustedCertificate).Path
$cert=(Resolve-Path -LiteralPath (Join-Path $IdentityDirectory 'cert.der')).Path
$key=(Resolve-Path -LiteralPath (Join-Path $IdentityDirectory 'key.der')).Path
if ($CacheDirectory) {$CacheDirectory=(Resolve-Path -LiteralPath $CacheDirectory).Path}
if (Test-Path -LiteralPath $OutputDirectory) {throw 'OutputDirectory must be new; existing evidence is never overwritten'}
New-Item -ItemType Directory -Path $OutputDirectory | Out-Null
$OutputDirectory=(Resolve-Path -LiteralPath $OutputDirectory).Path
$stdout=Join-Path $OutputDirectory 'samples.jsonl';$stderr=Join-Path $OutputDirectory 'stderr.log'
$command=if($RoundTripComparison){'bench-roundtrips'}else{'bench-peer'}
$arguments=@($command,$endpoint.ToString(),'--iterations',$Iterations,'--timeout-secs',$TimeoutSeconds,'--tls-cert',$cert,'--tls-key',$key,'--trust-cert',$TrustedCertificate)
if ($Persistent) {$arguments+='--persistent'}
if ($Quic) {$arguments+='--quic'}
if ($CacheDirectory) {$arguments+=@('--cache-dir',$CacheDirectory,'--cache-budget-mib',$CacheBudgetMiB)}
$quoted=@($arguments | ForEach-Object {$value=[string]$_;if ($value.Contains('"')) {throw 'Unexpected quote in argument'};'"'+$value+'"'})
$report=[ordered]@{
    format_version=1;utc=[DateTime]::UtcNow.ToString('o');destination=$endpoint.ToString()
    loopback=[Net.IPAddress]::IsLoopback($endpoint.Address);operator_network_description=$NetworkDescription
    cpu=(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)
    ram_bytes=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
    os=[Environment]::OSVersion.VersionString
    storage_inventory=@(Get-PhysicalDisk | Select-Object FriendlyName,MediaType,BusType)
    peer_binary_sha256=(Get-FileHash -LiteralPath $PeerBinary -Algorithm SHA256).Hash
    local_certificate_sha256=(Get-FileHash -LiteralPath $cert -Algorithm SHA256).Hash
    trusted_certificate_sha256=(Get-FileHash -LiteralPath $TrustedCertificate -Algorithm SHA256).Hash
    iterations_requested=$Iterations;operation_timeout_secs=$TimeoutSeconds;command_deadline_secs=$CommandDeadlineSeconds
    persistent=([bool]$Persistent -or [bool]$Quic);quic=[bool]$Quic;failed=$true;timed_out=$false;exit_code=$null;error=$null
    command_wall_scope='Process spawn through observed exit, including polling; excludes JSON parsing and report writing'
    sampled_requester_working_set_peak_bytes=$null;working_set_poll_interval_ms=100
    limitations='Independent of DHT. First row is first observed, not proof of physical or application cold state. Ping includes TLS setup when one-shot and is not raw link RTT. Phase timers are nested. Working set is sampled on requester only, not a hard cap or a complete system/server memory measurement. Remote host/version/topology require separate operator records. No speedup inferred automatically.'
}
$process=$null;$watch=[Diagnostics.Stopwatch]::StartNew();$rows=@()
try {
    $process=Start-Process -FilePath $PeerBinary -ArgumentList $quoted -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    while (-not $process.WaitForExit(100)) {
        try {
            $process.Refresh();$resident=$process.WorkingSet64
            if ($resident -gt 0) {$report.sampled_requester_working_set_peak_bytes=[Math]::Max([long]$report.sampled_requester_working_set_peak_bytes,$resident)}
        } catch {if (-not $process.HasExited) {throw}}
        if ($watch.Elapsed.TotalSeconds -ge $CommandDeadlineSeconds) {
            $report.timed_out=$true;$process.Kill();$process.WaitForExit();break
        }
    }
    $report.exit_code=$process.ExitCode
    $watch.Stop()
    # Save valid completed rows even if a later operation failed.
    foreach ($line in Get-Content -LiteralPath $stdout) {$rows+=($line | ConvertFrom-Json)}
    if ($report.timed_out -or $process.ExitCode -ne 0) {throw 'Peer command failed or reached its command deadline; inspect retained stderr and partial samples'}
    if ($rows.Count -ne $Iterations) {throw 'Unexpected sample count'}
    foreach ($row in $rows) {
        if ($row.command -ne $command -or -not $row.matched -or $row.max_abs_error -gt 0.000001) {throw 'Unverified benchmark row'}
        if ($row.remote_experts -ne $row.top_k) {throw 'LAN check requires all selected experts on the remote provider; inspect its serving subset'}
    }
    $warm=$rows[1..($rows.Count-1)]
    $summary=[ordered]@{repeat_samples=$warm.Count;first_observed=$rows[0];percentiles='nearest rank, small correlated sample; not tail confidence'}
    $metrics=if($RoundTripComparison){@('ping_us','local_us','baseline_us','cached_us','batched_us','metadata_prepare_us')}else{@('ping_us','local_us','distributed_us','discovery_us','execution_us')}
    foreach ($metric in $metrics) {
        $values=@($warm | ForEach-Object {$_.$metric} | Sort-Object)
        $summary[$metric]=@{mean=($values | Measure-Object -Average).Average;p50=$values[[Math]::Ceiling($values.Count*0.5)-1];p95=$values[[Math]::Ceiling($values.Count*0.95)-1];maximum=$values[-1]}
    }
    $report.summary=$summary
    $report.failed=$false
} catch {
    $report.failed=$true
    $report.error=$_.ToString()
} finally {
    if ($null -ne $process -and -not $process.HasExited) {$process.Kill();$process.WaitForExit()}
    $watch.Stop();$report.command_wall_ms=$watch.Elapsed.TotalMilliseconds;$report.samples=$rows
    $report | ConvertTo-Json -Depth 16 | Set-Content -LiteralPath (Join-Path $OutputDirectory 'report.json') -Encoding utf8
    Write-Output "Evidence: $OutputDirectory"
}
if ($report.failed) {throw $report.error}
