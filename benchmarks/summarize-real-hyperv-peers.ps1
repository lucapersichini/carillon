param([Parameter(Mandatory)][string]$EvidenceDirectory,[Parameter(Mandatory)][string]$OutputPath,[string]$WorkloadPath)
$ErrorActionPreference='Stop'
$workload=$null
if ($WorkloadPath) {
    if ((Get-Item -LiteralPath $WorkloadPath).Length -gt 65536) { throw 'Workload fixture too large.' }
    $workload=Get-Content -LiteralPath $WorkloadPath -Raw | ConvertFrom-Json
    if ($workload.schema -ne 'real-guest-workload-v1' -or $workload.routes.Count -ne 2 -or
        $workload.oracle_sha256 -notmatch '^[0-9A-Fa-f]{64}$') { throw 'Invalid workload fixture.' }
    foreach ($route in $workload.routes) {
        if ($route.Count -ne 8 -or @($route | Sort-Object -Unique).Count -ne 8 -or
            @($route | Where-Object { ($_ -isnot [int] -and $_ -isnot [long]) -or $_ -lt 0 -or $_ -ge 64 }).Count) { throw 'Invalid workload routes.' }
        if (@($route | Where-Object { $_%2 -eq 0 }).Count -eq 0 -or @($route | Where-Object { $_%2 -eq 1 }).Count -eq 0) { throw 'Workload needs both provider parities.' }
    }
}
$r=Get-Content -LiteralPath (Join-Path $EvidenceDirectory 'report.json') -Raw | ConvertFrom-Json
$transport=if($r.PSObject.Properties['transport']){[string]$r.transport}else{'tls'}
if ($transport -notin @('tls','quic')) { throw 'Unknown transport.' }
if ($r.status -ne 'passed' -or $r.error -or $r.physical_lan -ne $false -or $r.xdp -ne $false -or
    $r.binary_sha256 -notmatch '^[0-9A-Fa-f]{64}$' -or $r.cases.Count -ne 2 -or
    @($r.cases.server | Sort-Object -Unique).Count -ne 2) { throw 'Incomplete experiment.' }
$samples=0; $elements=0; $remote=0
foreach ($case in $r.cases) {
    if ($case.server -notin @(0,1)) { throw 'Unknown guest index.' }
    $expected=if($case.server -eq 0){@(3,6)}else{@(5,2)}
    if ($workload) { $expected=@(foreach($route in $workload.routes) { @($route | Where-Object { $_%2 -eq $case.server }).Count }) }
    $requests=if($case.server -eq 0){10}else{8}
    if ($workload) { $requests=1+($expected | Measure-Object -Sum).Sum }
    $v=$case.result
    if (($transport -eq 'quic' -and $v.transport -ne 'quic') -or
        ($v.PSObject.Properties['transport'] -and $v.transport -ne $transport)) { throw 'Transport evidence mismatch.' }
    if ($case.client -ne (1-$case.server) -or $v.status -ne 'passed' -or $v.connections -ne 1 -or
        $v.requests -ne $requests -or $v.reused_requests -ne ($requests-1) -or $v.samples.Count -ne 2) { throw 'Unexpected transport/case schema.' }
    for($i=0;$i -lt 2;$i++) {
        $s=$v.samples[$i]
        if ($s.output_elements -ne 2048 -or $s.remote_experts -ne $expected[$i] -or $null -eq $s.max_abs_error -or
            $s.max_abs_error -lt 0 -or $s.max_abs_error -gt 1e-5 -or $s.wall_ms -le 0) { throw 'Invalid oracle/sample evidence.' }
        $samples++; $elements+=$s.output_elements; $remote+=$s.remote_experts
    }
}
$copies=@($r.stages | Where-Object stage -EQ 'copy-hash-and-prepare' | Sort-Object guest)
if ($copies.Count -ne 2 -or $copies[0].guest -ne 0 -or $copies[1].guest -ne 1 -or
    $copies[0].file_hashes.'catalog.json' -ne $copies[1].file_hashes.'catalog.json') { throw 'Disjoint catalog inventory invalid.' }
if ($workload) {
    $union=@($workload.routes | ForEach-Object { $_ } | Sort-Object -Unique)
    foreach($copy in $copies) {
        $wanted=@($union | Where-Object { $_%2 -eq $copy.guest } | ForEach-Object { 'expert-'+$_+'.safetensors' } | Sort-Object)
        if (@(Compare-Object $wanted @($copy.expert_ids | Sort-Object)).Count -or
            $copy.file_hashes.'oracle.json' -ne $workload.oracle_sha256) { throw 'Workload/hash inventory mismatch.' }
    }
} elseif ($copies[0].expert_ids.Count -ne 8 -or $copies[1].expert_ids.Count -ne 6 -or
    @($copies.expert_ids | Sort-Object -Unique).Count -ne 14) { throw 'Legacy inventory mismatch.' }
foreach ($copy in $copies) {
    foreach ($name in @('catalog.json','router.safetensors','oracle.json')+$copy.expert_ids) {
        if ($copy.file_hashes.$name -notmatch '^[0-9A-Fa-f]{64}$') { throw 'Missing transfer hash.' }
    }
    foreach ($file in $copy.expert_ids) {
        if ($file -notmatch '^expert-(\d+)\.safetensors$' -or [int]$Matches[1]%2 -ne $copy.guest) { throw 'Wrong expert placement.' }
    }
}
if ($r.faults.Count -ne 3 -or @($r.faults.case | Sort-Object -Unique).Count -ne 3 -or
    @($r.faults | Where-Object {$_.exit_code -ne 2 -or $_.watchdog_killed -or $_.stdout_empty -ne $true -or $_.seconds -ge 10 -or -not $_.error}).Count) { throw 'Failure verification incomplete.' }
foreach ($f in $r.faults) {
    $expected=switch($f.case){'catalog-mismatch'{'remote model mismatch'} 'missing-remote-weights'{'remote expert error 1'} 'disconnected-peer'{if($transport -eq 'quic'){'QUIC request deadline'}else{'timed out|10060|10061|refused'}} default{throw 'Unknown failure case.'}}
    if ($f.error -notmatch $expected) { throw 'Unexpected failure cause.' }
}
if ($r.cleanup.Count -ne 2 -or @($r.cleanup | Where-Object {$_.result.remaining_processes -ne 0 -or $_.result.remaining_rules -ne 0 -or $_.result.remaining_listeners -ne 0}).Count -or
    $r.final_vm_states.Count -ne 2 -or @($r.final_vm_states | Where-Object state -NE Off).Count) { throw 'Cleanup/shutdown not verified.' }
$audit=Get-Content -LiteralPath (Join-Path $EvidenceDirectory 'host-audit.json') -Raw | ConvertFrom-Json
if ($audit.status -ne 'passed' -or $audit.switch_type -ne 'Private' -or $audit.physical_adapter -or
    $audit.supervisor_stopped -ne $true -or $audit.test_lock_present -ne $false -or
    $audit.guests.Count -ne 2 -or @($audit.guests | Where-Object {$_.state -ne 'Off' -or $_.network_adapter_count -ne 1 -or $_.disk_matches_manifest -ne $true}).Count) { throw 'Independent host audit incomplete.' }
[ordered]@{status='passed';transport=$transport;samples=$samples;checked_elements=$elements;remote_executions=$remote;faults=$r.faults.Count;physical_lan=$false;xdp=$false;binary_sha256=$r.binary_sha256;elapsed_seconds=$r.elapsed_seconds} | ConvertTo-Json | Set-Content -LiteralPath $OutputPath -Encoding utf8
