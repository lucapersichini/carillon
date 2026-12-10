param([string]$Path=(Join-Path $PSScriptRoot '../docs/benchmarks/bounded-refresh-results.json'))
$ErrorActionPreference='Stop'
$attempts=@((Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json).attempts)
if ($attempts.Count -eq 0 -or $attempts[-1].failed) {throw 'Latest refresh attempt absent or failed; inspect raw evidence'}
$report=$attempts[-1]
function Median($values) {
    $sorted=@($values | Sort-Object)
    if ($sorted.Count -eq 0) {throw 'No samples'}
    $middle=[int][Math]::Floor($sorted.Count/2)
    if ($sorted.Count%2 -eq 1) {return $sorted[$middle]}
    ($sorted[$middle-1]+$sorted[$middle])/2
}
$summaries=@(foreach ($group in ($report.runs | Group-Object input_size)) {
    $runs=@($group.Group)
    if ($runs.Count -ne $report.trials -or @($runs | Where-Object {-not $_.sample.matched -or $_.sample.refreshed_remote_samples -ne 1}).Count -gt 0) {throw 'Refresh sample invariant failed'}
    [ordered]@{
        input_size=[int]$group.Name
        hidden_size=$runs[0].hidden_size
        samples=$runs.Count
        refresh_median_us=(Median $runs.sample.refresh_wall_us)
        execution_median_us=(Median $runs.sample.refresh_execution_us)
        inference_median_us=(Median $runs.sample.inference_us)
        max_abs_error=($runs.sample.max_abs_error | Measure-Object -Maximum).Maximum
    }
})
[ordered]@{utc=$report.utc;source_head=$report.source_head;source_dirty=$report.source_dirty;cpu=$report.cpu;ram_bytes=$report.ram_bytes;os=$report.os;rust=$report.rust;network=$report.network;limitations=$report.limitations;shapes=$summaries} | ConvertTo-Json -Depth 8
