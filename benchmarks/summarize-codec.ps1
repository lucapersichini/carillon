param([string]$Results=(Join-Path $PSScriptRoot '../docs/benchmarks/codec-results.json'),[int]$AttemptIndex=-1)
$ErrorActionPreference='Stop'
$a=(Get-Content -LiteralPath $Results -Raw|ConvertFrom-Json).attempts[$AttemptIndex]
if($a.failed -or $a.runs.Count -ne 2 -or -not $a.copied_binaries_removed -or $a.binary_hashes.latency -eq $a.binary_hashes.allocations){throw 'Incomplete codec experiment'}
function Stats($values){$v=@($values|Sort-Object);@{count=$v.Count;mean_us=($v|Measure-Object -Average).Average;p50_us=$v[[int][Math]::Ceiling($v.Count*.5)-1];p95_us=$v[[int][Math]::Ceiling($v.Count*.95)-1];max_us=$v[-1];zero_samples=@($v|Where-Object {$_ -eq 0}).Count}}
$timings=$null;$allocations=$null;$repetitions=1
foreach($kind in @('latency','allocations')){
    $runs=@($a.runs|Where-Object kind -eq $kind);if($runs.Count -ne 1){throw 'Wrong process count'}
    $r=$runs[0].result;if($r.exit_code -ne 0 -or $r.timed_out){throw 'Failed process'}
    $rows=@($r.stdout -split '\r?\n'|Where-Object {$_ -like '{*'}|ForEach-Object {$_|ConvertFrom-Json})
    $m=$rows[0];$rows=@($rows|Select-Object -Skip 1)
    $iterations=40;$trials=5;$command='codec-timing'
    if($kind -eq 'allocations'){$iterations=8;$trials=1;$command='codec-allocations'}
    if($m.command -ne 'codec-metadata' -or $m.wire_version -ne 2 -or $m.legacy_base -ne 'ed283e9' -or -not $m.samples_buffered -or $m.allocator_instrumented -ne ($kind -eq 'allocations') -or $m.trials -ne $trials -or $m.iterations -ne $iterations -or $rows.Count -ne 45*$iterations*$trials){throw 'Wrong experiment metadata'}
    $keys=[Collections.Generic.HashSet[string]]::new()
    foreach($row in $rows){
        if($row.command -ne $command -or $row.size -notin @(32,1024,32768) -or $row.kind -notin @('execute','output','batch') -or $row.candidate -notin @('legacy-encode','single-encode','reused-encode','owned-read','reused-read') -or $row.trial -lt 0 -or $row.trial -ge $trials -or $row.iteration -lt 0 -or $row.iteration -ge $iterations -or -not $keys.Add("$($row.size)/$($row.kind)/$($row.candidate)/$($row.trial)/$($row.iteration)")){throw 'Invalid/duplicate sample'}
        if($kind -eq 'latency' -and ($row.elapsed_us -lt 0 -or -not [double]::IsFinite($row.elapsed_us))){throw 'Invalid timing'}
        if($kind -eq 'allocations' -and $null -ne $row.elapsed_us){throw 'Instrumented time is not comparable'}
    }
    if($kind -eq 'latency'){$timings=$rows;if($null -ne $m.timing_repetitions){$repetitions=$m.timing_repetitions}}else{$allocations=$rows}
}
$groups=@(foreach($g in ($timings|Group-Object size,kind,candidate)){
    $first=$g.Group[0];$p=@($allocations|Where-Object {$_.size -eq $first.size -and $_.kind -eq $first.kind -and $_.candidate -eq $first.candidate})
    $profiles=@($p|Select-Object alloc,alloc_zeroed,realloc,dealloc,requested_bytes -Unique)
    if($profiles.Count -ne 1){throw 'Varying allocation profiles: report explicitly'}
    @{size=$first.size;kind=$first.kind;candidate=$first.candidate;timing=(Stats $g.Group.elapsed_us);trial_mean_us=@($g.Group|Group-Object trial|ForEach-Object {($_.Group.elapsed_us|Measure-Object -Average).Average});allocation_samples=$p.Count;allocation_profile=$profiles[0]}
})
@{groups=$groups;timing_repetitions=$repetitions;harness_wall_ms=$a.harness_wall_ms;builds=$a.builds;limitations='CPU codec only. If repetitions>1, times and percentiles are per-call averages of repeated-call groups, not single-call tail latency. Owned read is the current equivalent allocating wrapper, not a frozen historical decoder. GlobalAlloc requested bytes are not live memory. Submicrosecond samples include clock resolution effects; zeros are retained. No network speedup inferred.'}|ConvertTo-Json -Depth 12
