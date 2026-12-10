param([string]$Report=(Join-Path $PSScriptRoot '../docs/benchmarks/scheduler-online-results.json'))
$ErrorActionPreference='Stop'
$attempt=(Get-Content -LiteralPath $Report -Raw | ConvertFrom-Json).attempts[-1]
if ($attempt.failed) {throw "Latest attempt failed: $($attempt.error)"}
function Stats($values) {
    $sorted=@($values | Sort-Object);if ($sorted.Count -eq 0) {throw 'Empty group'}
    [ordered]@{count=$sorted.Count;mean=($sorted | Measure-Object -Average).Average;p50=$sorted[[Math]::Ceiling($sorted.Count*0.5)-1];p95=$sorted[[Math]::Ceiling($sorted.Count*0.95)-1];maximum=$sorted[-1]}
}
$summary=foreach ($group in $attempt.runs | Group-Object input_size) {
    $samples=@($group.Group.samples)
    if (@($samples | Where-Object {$null -eq $_.frozen_execution_us}).Count -ne 0) {throw 'Latest attempt lacks matched frozen forecast instrumentation'}
    [ordered]@{
        input_size=[int]$group.Name;hidden_size=$group.Group[0].hidden_size;trials=$group.Count
        local_us=(Stats $samples.local_us);static_us=(Stats $samples.static_remote_us);frozen_us=(Stats $samples.frozen_us);online_us=(Stats $samples.adaptive_us)
        frozen_forecast_absolute_error_us=(Stats @($samples | ForEach-Object {[Math]::Abs($_.frozen_execution_us-$_.frozen_predicted_critical_us)}))
        online_forecast_absolute_error_us=(Stats @($samples | ForEach-Object {[Math]::Abs($_.adaptive_execution_us-$_.predicted_critical_us)}))
        decisions=@($samples | Group-Object decision | ForEach-Object {@{reason=$_.Name;count=$_.Count}})
        remote_counts=@($samples | Group-Object adaptive_remote_experts | ForEach-Object {@{remote_experts=[int]$_.Name;count=$_.Count}})
        observations_accepted=($samples | Measure-Object observations_accepted -Sum).Sum
        observations_rejected=($samples | Measure-Object observations_rejected -Sum).Sum
    }
}
[ordered]@{attempt_utc=$attempt.utc;quantile='nearest rank; correlated within process';summary=@($summary)} | ConvertTo-Json -Depth 12
