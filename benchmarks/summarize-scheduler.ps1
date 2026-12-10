param([string]$Report=(Join-Path $PSScriptRoot '../docs/benchmarks/scheduler-results.json'))
$ErrorActionPreference='Stop'
$attempt=(Get-Content -LiteralPath $Report -Raw | ConvertFrom-Json).attempts[-1]
if ($attempt.failed) {throw "Latest attempt failed: $($attempt.error)"}
function Stats($values) {
    $sorted=@($values | Sort-Object);if ($sorted.Count -eq 0) {throw 'No samples'}
    [ordered]@{count=$sorted.Count;mean=($sorted | Measure-Object -Average).Average;p50=$sorted[[Math]::Ceiling($sorted.Count*0.5)-1];p95=$sorted[[Math]::Ceiling($sorted.Count*0.95)-1];maximum=$sorted[-1]}
}
$summary=foreach ($group in $attempt.runs | Group-Object input_size) {
    $samples=@($group.Group.samples)
    [ordered]@{
        input_size=[int]$group.Name;hidden_size=$group.Group[0].hidden_size;process_trials=$group.Count
        local_us=(Stats $samples.local_us);static_remote_us=(Stats $samples.static_remote_us)
        scheduled_us=(Stats $samples.scheduled_us);planning_including_routing_us=(Stats $samples.planning_us)
        absolute_forecast_error_us=(Stats @($samples | ForEach-Object {[Math]::Abs($_.scheduled_execution_us-$_.predicted_critical_us)}))
        remote_counts=@($samples | Group-Object scheduled_remote_experts | ForEach-Object {@{remote_experts=[int]$_.Name;samples=$_.Count}})
        trial_means=@($group.Group | ForEach-Object {@{trial=$_.trial;local_us=($_.samples | Measure-Object local_us -Average).Average;static_remote_us=($_.samples | Measure-Object static_remote_us -Average).Average;scheduled_us=($_.samples | Measure-Object scheduled_us -Average).Average;calibration_us=$_.calibration.calibration_us}})
    }
}
[ordered]@{attempt_utc=$attempt.utc;percentiles='nearest rank; samples correlated within process';summary=@($summary)} | ConvertTo-Json -Depth 12
