param([string]$Results=(Join-Path $PSScriptRoot '../docs/benchmarks/partial-capacity-results.json'))
$ErrorActionPreference='Stop'
$r=(Get-Content -LiteralPath $Results -Raw|ConvertFrom-Json).attempts[-1]
if($r.failed -or -not $r.application_cleanup -or -not $r.oracle_removed_before_inference -or -not $r.recovery_verified){throw 'Incomplete experiment'}
$oracle=@($r.oracle.stdout -split '\r?\n'|Where-Object {$_}|ForEach-Object {$_|ConvertFrom-Json})
$actual=@($r.distributed.stdout -split '\r?\n'|Where-Object {$_}|ForEach-Object {$_|ConvertFrom-Json})
$provider=@($r.provider_before_stop.stdout -split '\r?\n'|Where-Object {$_ -like '{*'}|ForEach-Object {$_|ConvertFrom-Json})[-1].cache
if($oracle.Count -ne $r.samples -or $actual.Count -ne $r.samples -or -not $provider){throw 'Missing samples or provider summary'}
$left=@($r.local_inventory|Where-Object {$_.Name -ne 'manifest.bin'})
$right=@($r.remote_preparation.inventory|Where-Object {$_.Name -ne 'manifest.bin'})
if($left.Count -ne 8 -or $right.Count -ne 8 -or @($left|Where-Object {$_.Name -in $right.Name}).Count){throw 'Stores are not disjoint halves'}
$localBytes=($r.local_inventory|Measure-Object Length -Sum).Sum
$remoteBytes=($r.remote_preparation.inventory|Measure-Object Length -Sum).Sum
if($localBytes -gt $r.disk_budget_bytes -or $remoteBytes -gt $r.disk_budget_bytes -or $r.quota_rejection.exit_code -eq 0){throw 'Quota mismatch'}
$seen=[Collections.Generic.HashSet[int]]::new();$remoteCount=0;$maxError=0.0
for($i=0;$i -lt $actual.Count;$i++){
    $a=$actual[$i];$o=$oracle[$i]
    if($a.trace_version -ne 1 -or $o.trace_version -ne 1 -or $a.input_index -ne $i -or $o.input_index -ne $i -or $a.model_id -ne $o.model_id -or ($a.routes -join ',') -ne ($o.routes -join ',') -or $a.output.Count -ne 256 -or $o.output.Count -ne 256){throw 'Invalid trace identity/shape'}
    $odd=@($a.routes|Where-Object {$_%2 -eq 1}).Count
    if($a.remote_experts -ne $odd){throw 'Unexpected placement'};$remoteCount+=$odd
    foreach($id in $a.routes){$null=$seen.Add($id)}
    foreach($cache in @($a.cache,$o.cache)){if($cache.peak_payload_bytes -gt $r.cache_payload_budget_bytes -or $cache.load_errors -ne 0){throw 'Cache bound/error violation'}}
    for($j=0;$j -lt 256;$j++){
        $error=[Math]::Abs($a.output[$j]-$o.output[$j]);if([double]::IsNaN($error) -or [double]::IsInfinity($error)){throw 'Invalid output'}
        $maxError=[Math]::Max($maxError,$error)
    }
}
if($maxError -gt 0.00001 -or ($r.samples -eq 128 -and $seen.Count -ne 16)){throw 'Wrong output/coverage'}
if($provider.loads+$provider.hits -ne $remoteCount -or $provider.load_errors -ne 0 -or $provider.peak_payload_bytes -gt $r.cache_payload_budget_bytes){throw 'Provider accounting mismatch'}
if($actual[-1].session.requests -ne $r.samples+$remoteCount -or $actual[-1].session.failures -ne 0){throw 'Session accounting mismatch'}
if($r.provider_offline.exit_code -eq 0 -or $r.provider_offline.stdout -or $r.provider_offline.wall_ms -gt 15000){throw 'Offline check failed'}
function Stats($rows){
    $sorted=@($rows.elapsed_us|Sort-Object);$warm=@($rows|Select-Object -Skip 1)
    @{mean_ms=($rows|Measure-Object elapsed_us -Average).Average/1000;p50_ms=$sorted[[int][Math]::Ceiling($sorted.Count*0.5)-1]/1000;p95_ms=$sorted[[int][Math]::Ceiling($sorted.Count*0.95)-1]/1000;first_ms=$rows[0].elapsed_us/1000;remaining_mean_ms=($warm|Measure-Object elapsed_us -Average).Average/1000;last_cache=$rows[-1].cache}
}
[ordered]@{outputs=$actual.Count;max_absolute_error=$maxError;experts_seen=$seen.Count;remote_executions=$remoteCount;local_executions=2*$r.samples-$remoteCount;bytes_per_store=$localBytes;remote_store_bytes=$remoteBytes;full_store_bytes=2*($localBytes-638)+638;local_ssd=(Stats $oracle);distributed=(Stats $actual);provider_cache=$provider;requester_sampled_peak_rss_bytes=$r.distributed.sampled_peak_working_set_bytes;provider_rss_available=($null -ne $r.provider_before_stop.metrics);offline_ms=$r.provider_offline.wall_ms;recovery_command_ms=$r.recovered.wall_ms;harness_ms=$r.harness_wall_ms;application_cleanup=$r.application_cleanup}|ConvertTo-Json -Depth 8
