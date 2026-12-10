param([string]$Results=(Join-Path $PSScriptRoot '../docs/benchmarks/routed-roundtrips-results.json'),[int]$AttemptIndex=0,[switch]$RequireProviderSummary)
$ErrorActionPreference='Stop'
$r=(Get-Content -LiteralPath $Results -Raw|ConvertFrom-Json).attempts[$AttemptIndex]
if($r.failed -or -not $r.roundtrip_comparison -or -not $r.application_cleanup){throw 'Incomplete roundtrip experiment'}
if($r.runs.Count -ne 3*$r.trials*2){throw 'Missing trials'}
function Stats($values){$v=@($values|Sort-Object);@{count=$v.Count;mean_ms=($v|Measure-Object -Average).Average/1000;p50_ms=$v[[int][Math]::Ceiling($v.Count*0.5)-1]/1000;p95_ms=$v[[int][Math]::Ceiling($v.Count*0.95)-1]/1000}}
$groups=[Collections.Generic.List[object]]::new();$outputs=0
foreach($dimension in @(32,256,1024)){
    $model=$null
    foreach($mode in @('persistent','quic')){
        $runs=@($r.runs|Where-Object {$_.input_size -eq $dimension -and $_.mode -eq $mode});if($runs.Count -ne $r.trials){throw 'Missing pairs'}
        $warm=@();$preparations=@();$first=@();$missing=0
        foreach($run in $runs){
            $rows=@($run.report.samples)
            if($run.report.failed -or $rows.Count -ne $r.iterations -or $run.report.peer_binary_sha256 -ne $r.binary_sha256){throw 'Bad run/binary'}
            $prepares=@($rows|Where-Object {$_.metadata_prepare_us -gt 0}).Count
            if($prepares -ne 1){throw 'Controlled run must fit within one metadata observation'}
            foreach($row in $rows){
                if($null -eq $model){$model=$row.model_id}
                if($row.command -ne 'bench-roundtrips' -or -not $row.matched -or $row.max_abs_error -ne 0 -or $row.input_size -ne $dimension -or $row.hidden_size -ne 4*$dimension -or $row.top_k -ne 2 -or $row.remote_experts -ne 2 -or $row.model_id -ne $model){throw 'Unverified workload/output'}
                if($row.session.connections -ne 1 -or $row.session.failures -ne 0){throw 'Connection error/rotation'}
                foreach($name in @('ping_us','local_us','baseline_us','cached_us','batched_us','metadata_prepare_us')){if($row.$name -lt 0 -or [double]::IsNaN($row.$name) -or [double]::IsInfinity($row.$name)){throw 'Invalid timing'}}
            }
            if($rows[-1].session.requests -ne 7*$r.iterations+1 -or $rows[-1].session.reused_requests -ne 7*$r.iterations){throw 'Wrong RPC accounting'}
            if($rows[-1].cache.loads -ne 2 -or $rows[-1].cache.load_errors -ne 0 -or $rows[-1].cache.evictions -ne 0){throw 'Wrong oracle cache'}
            $provider=@($run.provider_after.stdout -split '\r?\n'|Where-Object {$_ -like '{*'}|ForEach-Object {$_|ConvertFrom-Json})[-1].cache
            if($null -eq $provider){$missing++;if($RequireProviderSummary){throw 'Missing provider summary'}}
            elseif($provider.loads -ne 2 -or $provider.hits -ne 6*$r.iterations-2 -or $provider.load_errors -ne 0 -or $provider.evictions -ne 0){throw 'Wrong provider expert work/cache'}
            $first+=$rows[0];$preparations+=$rows[0].metadata_prepare_us
            $warm+=@($rows|Select-Object -Skip 1);$outputs+=3*$rows.Count
        }
        $groups.Add(@{input_size=$dimension;mode=$mode;provider_summaries_missing=$missing;baseline=(Stats $warm.baseline_us);cached=(Stats $warm.cached_us);batched=(Stats $warm.batched_us);ping=(Stats $warm.ping_us);describe=(Stats $warm.baseline_discovery_us);execution=(Stats $warm.baseline_execution_us);local=(Stats $warm.local_us);metadata_prepare=(Stats $preparations);first_rows=$first;amortized_metadata_ms=($preparations|Measure-Object -Average).Average/1000/$r.iterations})
    }
}
@{verified_outputs=$outputs;groups=$groups.ToArray();harness_wall_ms=$r.harness_wall_ms;application_cleanup=$r.application_cleanup}|ConvertTo-Json -Depth 10
