param([Parameter(Mandatory)][string]$ResultsDirectory,[Parameter(Mandatory)][string]$OutputPath)
$ErrorActionPreference='Stop'
$baseline=Get-Content -LiteralPath (Join-Path $ResultsDirectory 'network-tests.json') -Raw | ConvertFrom-Json
$faults=Get-Content -LiteralPath (Join-Path $ResultsDirectory 'fault-report.json') -Raw | ConvertFrom-Json
$audit=Get-Content -LiteralPath (Join-Path $ResultsDirectory 'final-audit.json') -Raw | ConvertFrom-Json
if ($baseline.failed -or $baseline.cases.Count -ne 6 -or $faults.failed -or $faults.cases.Count -ne 6) { throw 'Incomplete successful campaigns.' }
function Percentile($Values,[double]$Fraction) { $sorted=@($Values | Sort-Object); $sorted[[Math]::Max(0,[int][Math]::Ceiling($sorted.Count*$Fraction)-1)] }
$summary=[ordered]@{ topology='Two Windows11 Hyper-V guests, private virtual Ethernet'; physical_lan=$false; xdp=$false; peer_sha256=$baseline.peer_sha256; percentile_method='nearest rank, 20 samples per case'; ordinary=@(); faults=@(); verified_outputs=0; failed_watchdogs=0; cleanup_verified=$false }
$all=@(); $keys=@()
foreach ($case in $baseline.cases) {
    $key="$($case.mode)-$($case.server)"
    if ($key -in $keys -or $case.mode -notin @('tls','persistent-tls','quic') -or $case.server -notin @(0,1)) { throw 'Unexpected/duplicate ordinary case.' }
    $keys+=$key
    $path=Join-Path $ResultsDirectory $case.raw_file
    $rows=@(Get-Content -LiteralPath $path | ForEach-Object { $_ | ConvertFrom-Json })
    if ($rows.Count -ne 20 -or @($rows | Where-Object { $_.command -ne 'bench-peer' -or $_.protocol_version -ne 2 -or $_.matched -ne $true -or $_.max_abs_error -ne 0 -or $_.remote_experts -ne 2 -or $_.experts -ne 16 -or $_.top_k -ne 2 -or $_.input_size -ne 64 -or $_.hidden_size -ne 256 -or $_.seed -ne 42 }).Count) { throw 'Numerical/schema invariant failed.' }
    if (@($rows.iteration | Select-Object -Unique).Count -ne 20 -or @($rows.iteration | Where-Object { $_ -lt 0 -or $_ -gt 19 }).Count) { throw 'Iteration range/uniqueness failed.' }
    $summary.ordinary+= [ordered]@{ mode=$case.mode; server=$case.server; samples=20; mean_distributed_us=($rows | Measure-Object distributed_us -Average).Average; median_distributed_us=(Percentile $rows.distributed_us 0.5); p95_distributed_us=(Percentile $rows.distributed_us 0.95); mean_local_us=($rows | Measure-Object local_us -Average).Average; mean_ping_us=($rows | Measure-Object ping_us -Average).Average; raw_file=$case.raw_file; raw_sha256=(Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash }
    $summary.verified_outputs+=20; $all+=$rows
}
if (@($all.model_id | Select-Object -Unique).Count -ne 1 -or @($all.remote_peer_id | Select-Object -Unique).Count -ne 2) { throw 'Expected one model and two peer identities.' }
$keys=@()
foreach ($case in $faults.cases) {
    $key="$($case.kind)-$($case.server)"
    if ($key -in $keys -or $case.kind -notin @('tls-no-response','tls-disconnect','quic-no-response') -or $case.server -notin @(0,1)) { throw 'Unexpected/duplicate fault case.' }
    $keys+=$key
    $sample=$case.requester
    if ($sample.watchdog_killed -or $sample.exit_code -ne 2 -or $sample.stdout_bytes -ne 0 -or -not $sample.application_error -or $sample.elapsed_ms -ge 10000 -or $sample.elapsed_ms -lt 0) { throw 'Fault did not fail within its bound.' }
    if ($case.kind -ne 'quic-no-response') {
        $accepted=if ($case.accepted_tcp -is [bool]) { $case.accepted_tcp } else { $case.accepted_tcp.value }
        if ($accepted -ne $true) { throw 'Missing TCP accept proof.' }
    }
    $text=Get-Content -LiteralPath (Join-Path $ResultsDirectory $case.stderr_file) -Raw
    $expected=switch ($case.kind) { 'tls-no-response' {'10060'}; 'tls-disconnect' {'10054'}; 'quic-no-response' {'QUIC request deadline'} }
    if ($text -notmatch 'mesh-peer:' -or $text -notmatch $expected) { throw 'Fault error does not match the intended case.' }
    $summary.faults+= [ordered]@{ kind=$case.kind; server=$case.server; process_elapsed_ms=$sample.elapsed_ms; exit_code=$sample.exit_code; stderr_file=$case.stderr_file }
}
if ($audit.switch_type -ne 'Private' -or $audit.physical_adapter -or $audit.guests.Count -ne 2 -or @($audit.guests | Where-Object { $_.info.remaining_fault_rules -or $_.info.remaining_test_listeners -or $_.info.remaining_peer_processes -or $_.processors -ne 2 -or $_.memory_startup_bytes -ne 4GB }).Count -or @($audit.final_vm_states | Where-Object state -NE 'Off').Count -or $audit.final_vm_states.Count -ne 2) { throw 'Final isolation/cleanup audit failed.' }
$summary.cleanup_verified=$true
$publishedPath=Join-Path $ResultsDirectory 'summary.json'
if (Test-Path -LiteralPath $publishedPath) {
    $published=Get-Content -LiteralPath $publishedPath -Raw | ConvertFrom-Json
    foreach ($case in $summary.ordinary) {
        $expected=@($published.ordinary | Where-Object { $_.mode -eq $case.mode -and $_.server -eq $case.server })
        if ($expected.Count -ne 1 -or $expected[0].raw_sha256 -ne $case.raw_sha256) { throw 'Published raw-evidence checksum mismatch.' }
    }
}
$summary | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $OutputPath -Encoding utf8
Write-Output 'Validated: 120 exact outputs, 6 bounded faults, private topology and both guests Off.'
