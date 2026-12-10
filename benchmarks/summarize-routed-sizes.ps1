param([string]$Path=(Join-Path $PSScriptRoot '../docs/benchmarks/routed-sizes-results.json'))
$ErrorActionPreference='Stop'
$attempts=@((Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json).attempts)
if(-not $attempts.Count -or $attempts[-1].failed){throw 'Latest attempt absent or failed; retain and inspect raw evidence'}
$r=$attempts[-1];$groups=@($r.runs | Group-Object input_size,mode)
if($groups.Count -ne 6 -or -not $r.application_cleanup){throw 'Incomplete shapes/modes or cleanup'}
$summaries=@(foreach($g in $groups){
    $runs=@($g.Group);if($runs.Count -ne $r.trials){throw 'Missing process trial'}
    $warm=@(foreach($run in $runs){
        $rows=@($run.report.samples)
        if($run.report.failed -or $rows.Count -ne $r.iterations -or @($rows|Where-Object {-not $_.matched -or $_.max_abs_error -gt 1e-6 -or $_.remote_experts -ne 2}).Count){throw 'Invalid numerical sample'}
        $budget=($r.preparations | Where-Object input_size -eq $run.input_size).cache_budget_mib*1MB
        $last=$rows[-1]
        $server=($run.provider_after.stdout.Trim() -split '\r?\n')[-1] | ConvertFrom-Json
        foreach($cache in @($last.cache,$server.cache)){
            if($cache.loads -ne 2 -or $cache.evictions -ne 0 -or $cache.peak_payload_bytes -gt $budget){throw 'Cache invariant failed'}
        }
        if($run.mode -eq 'persistent' -and ($last.session.connections -ne 1 -or $last.session.requests -ne $r.iterations*4 -or $last.session.failures -ne 0)){throw 'Unexpected persistent session'}
        $rows | Select-Object -Skip 1
    })
    $summary=[ordered]@{input_size=$runs[0].input_size;hidden_size=$runs[0].hidden_size;mode=$runs[0].mode;trials=$runs.Count;repeat_samples=$warm.Count;maximum_error=($warm.max_abs_error|Measure-Object -Maximum).Maximum}
    foreach($metric in @('local_us','distributed_us','ping_us','discovery_us','execution_us')){
        $values=@($warm.$metric | Sort-Object)
        $summary[$metric]=[ordered]@{mean=($values|Measure-Object -Average).Average;p50=$values[[Math]::Ceiling($values.Count*0.5)-1];p95=$values[[Math]::Ceiling($values.Count*0.95)-1];maximum=$values[-1]}
    }
    $summary
})
[ordered]@{utc=$r.utc;source_head=$r.source_head;source_dirty=$r.source_dirty;application_cleanup=$r.application_cleanup;limitations=$r.limitations;groups=$summaries} | ConvertTo-Json -Depth 10
