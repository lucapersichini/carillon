param([string]$Report=(Join-Path $PSScriptRoot '../docs/benchmarks/local-remote-results.json'))
$ErrorActionPreference='Stop'
$attempt=(Get-Content -LiteralPath $Report -Raw | ConvertFrom-Json).attempts[-1]
if ($attempt.failed) {throw "Latest attempt failed: $($attempt.error); inspect retained evidence"}
function Percentile($values,$fraction) {
    $sorted=@($values | Sort-Object)
    if ($sorted.Count -eq 0) {throw 'Empty sample group'}
    $sorted[[Math]::Ceiling($sorted.Count*$fraction)-1]
}
$summary=foreach ($group in $attempt.measurements | Group-Object input_size,mode) {
    $first=$group.Group[0]
    $samples=@($group.Group | ForEach-Object {if ($_.mode -eq 'local') {$_.local.warm_samples_us} else {$_.warm.elapsed_us}})
    $cold=@($group.Group | ForEach-Object {if ($_.mode -eq 'local') {$_.local.ram_cache_cold_us} else {$_.first.elapsed_us}})
    [ordered]@{
        input_size=$first.input_size;hidden_size=$first.hidden_size;mode=$first.mode
        independent_process_trials=$group.Count;warm_samples=$samples.Count
        warm_mean_us=($samples | Measure-Object -Average).Average
        warm_p50_us=(Percentile $samples 0.5);warm_p95_us=(Percentile $samples 0.95)
        warm_p99_us=(Percentile $samples 0.99);warm_max_us=($samples | Measure-Object -Maximum).Maximum
        first_median_us=(Percentile $cold 0.5)
        trial_warm_p50_us=@($group.Group | ForEach-Object {
            $values=if ($_.mode -eq 'local') {$_.local.warm_samples_us} else {$_.warm.elapsed_us}
            Percentile $values 0.5
        })
        # Phase medians are independent summaries, not additive to total medians.
        metadata_p50_us=if ($first.mode -eq 'local') {$null} else {Percentile @($group.Group.warm.discovery_us) 0.5}
        execution_p50_us=if ($first.mode -eq 'local') {$null} else {Percentile @($group.Group.warm.execution_us) 0.5}
    }
}
[ordered]@{source_report=$Report;attempt_utc=$attempt.utc;quantile='nearest rank; pooled samples are correlated within each process';summary=@($summary)} | ConvertTo-Json -Depth 10
