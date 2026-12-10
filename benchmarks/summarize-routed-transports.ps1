param([string]$Results=(Join-Path $PSScriptRoot '../docs/benchmarks/routed-transport-results.json'))
$ErrorActionPreference='Stop'
$r=(Get-Content -LiteralPath $Results -Raw|ConvertFrom-Json).attempts[-1]
if($r.failed -or -not $r.transport_comparison -or -not $r.application_cleanup){throw 'Incomplete/failed transport comparison'}
if($r.runs.Count -ne 3*$r.trials*2){throw 'Missing shape/trial/transport runs'}
function Stats($values){
    $sorted=@($values|Sort-Object)
    @{count=$sorted.Count;mean_ms=($sorted|Measure-Object -Average).Average/1000;p50_ms=$sorted[[int][Math]::Ceiling($sorted.Count*0.5)-1]/1000;p95_ms=$sorted[[int][Math]::Ceiling($sorted.Count*0.95)-1]/1000}
}
$groups=[Collections.Generic.List[object]]::new();$outputs=0
foreach($dimension in @(32,256,1024)){
    $modelId=$null
    foreach($mode in @('persistent','quic')){
        $runs=@($r.runs|Where-Object {$_.input_size -eq $dimension -and $_.mode -eq $mode})
        if($runs.Count -ne $r.trials){throw 'Missing trials'}
        $warm=@();$first=@()
        foreach($run in $runs){
            $rows=@($run.report.samples)
            if($run.report.failed -or $rows.Count -ne $r.iterations -or $run.report.peer_binary_sha256 -ne $r.binary_sha256){throw 'Incomplete run/binary mismatch'}
            foreach($row in $rows){
                if($null -eq $modelId){$modelId=$row.model_id}
                if($row.model_id -ne $modelId -or $row.input_size -ne $dimension -or $row.hidden_size -ne 4*$dimension -or $row.experts -ne 16 -or $row.top_k -ne 2 -or $row.seed -ne 42 -or $row.quantization -ne 'none' -or $row.backend -ne 'reference-rust-f32'){throw 'Model/workload mismatch'}
                if(-not $row.matched -or $row.max_abs_error -ne 0 -or $row.remote_experts -ne 2 -or $row.protocol_version -ne 2){throw 'Wrong output/protocol/placement'}
                if($row.session.connections -ne 1 -or $row.session.failures -ne 0 -or $row.session.setup_us -le 0 -or $row.session.setup_us -ne $rows[0].session.setup_us){throw 'Invalid session setup/reuse'}
                if($mode -eq 'quic'){
                    if($row.transport -ne 'quic-mtls' -or $null -ne $row.session.tcp_connect_us){throw 'Wrong QUIC metadata'}
                }elseif($row.transport -ne 'tls13-mtls' -or $null -eq $row.session.tcp_connect_us -or $row.session.tcp_connect_us -gt $row.session.setup_us){throw 'Wrong TCP metadata'}
            }
            if($rows[0].ping_us -lt $rows[0].session.setup_us){throw 'Setup not nested in initial Ping'}
            if($rows[-1].session.requests -ne 4*$r.iterations -or $rows[-1].session.reused_requests -ne 4*$r.iterations-1){throw 'Wrong request counts'}
            if($rows[-1].cache.loads -ne 2 -or $rows[-1].cache.load_errors -ne 0 -or $rows[-1].cache.evictions -ne 0){throw 'Unexpected requester cache behavior'}
            $provider=@($run.provider_after.stdout -split '\r?\n'|Where-Object {$_ -like '{*'}|ForEach-Object {$_|ConvertFrom-Json})[-1]
            if($provider.cache.loads -ne 2 -or $provider.cache.load_errors -ne 0 -or $provider.cache.evictions -ne 0){throw 'Missing/invalid provider summary'}
            $first+=@{trial=$run.trial;setup_ms=$rows[0].session.setup_us/1000;tcp_connect_ms=if($null -ne $rows[0].session.tcp_connect_us){$rows[0].session.tcp_connect_us/1000}else{$null};post_tcp_setup_ms=if($null -ne $rows[0].session.tcp_connect_us){($rows[0].session.setup_us-$rows[0].session.tcp_connect_us)/1000}else{$null};first_ping_ms=$rows[0].ping_us/1000}
            $warm+=@($rows|Select-Object -Skip 1);$outputs+=$rows.Count
        }
        $groups.Add(@{input_size=$dimension;mode=$mode;first_connections=$first;warm_ping=(Stats $warm.ping_us);warm_inference=(Stats $warm.distributed_us);warm_describe=(Stats $warm.discovery_us);warm_execution=(Stats $warm.execution_us);local=(Stats $warm.local_us)})
    }
}
@{outputs=$outputs;harness_wall_ms=$r.harness_wall_ms;groups=$groups.ToArray();application_cleanup=$r.application_cleanup}|ConvertTo-Json -Depth 9
