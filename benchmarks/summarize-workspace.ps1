param([string]$Results=(Join-Path $PSScriptRoot '../docs/benchmarks/workspace-results.json'),[int]$AttemptIndex=-1)
$ErrorActionPreference='Stop'
$attempts=@((Get-Content -LiteralPath $Results -Raw|ConvertFrom-Json).attempts)
if($AttemptIndex -eq -1){$AttemptIndex=$attempts.Count-1}
if($AttemptIndex -lt 0 -or $AttemptIndex -ge $attempts.Count){throw 'Invalid attempt'}
$a=$attempts[$AttemptIndex]
if($a.failed -or $a.runs.Count -ne 6 -or -not $a.copied_binaries_removed -or $a.binary_hashes.latency -eq $a.binary_hashes.allocations){throw 'Incomplete experiment'}
function Stats($values){$v=@($values|Sort-Object);@{count=$v.Count;mean_us=($v|Measure-Object -Average).Average;p50_us=$v[[int][Math]::Ceiling($v.Count*.5)-1];p95_us=$v[[int][Math]::Ceiling($v.Count*.95)-1]}}
$groups=[Collections.Generic.List[object]]::new();$processes=[Collections.Generic.List[object]]::new()
foreach($size in @(32,256,1024)){
    $timing=$null;$allocations=$null;$metadata=$null
    foreach($kind in @('latency','allocations')){
        $runs=@($a.runs|Where-Object {$_.input_size -eq $size -and $_.kind -eq $kind})
        if($runs.Count -ne 1){throw 'Missing or duplicate process'}
        $run=$runs[0];$r=$run.result
        if($r.exit_code -ne 0 -or $r.timed_out){throw 'Failed process'}
        $rows=@($r.stdout -split '\r?\n'|Where-Object {$_ -like '{*'}|ForEach-Object {$_|ConvertFrom-Json})
        $m=$rows[0];$rows=@($rows|Select-Object -Skip 1)
        if($m.command -ne 'workspace-metadata' -or $m.experts -ne 16 -or $m.top_k -ne 2 -or $m.seed -ne 42 -or $m.trace_inputs -ne 8 -or $m.input_size -ne $size -or $m.hidden_size -ne 4*$size -or $m.allocator_instrumented -ne ($kind -eq 'allocations')){throw 'Wrong workload/instrumentation'}
        if($null -ne $metadata -and ($m.weight_bytes -ne $metadata.weight_bytes -or $m.workspace_payload_bytes -ne $metadata.workspace_payload_bytes)){throw 'Different storage'}
        $metadata=$m
        $iterations=8;$trials=1;$command='workspace-allocations'
        if($kind -eq 'latency'){$iterations=$a.iterations;$trials=$a.trials;$command='workspace-timing'}
        if($rows.Count -ne 9*$iterations*$trials){throw 'Wrong sample count'}
        $keys=[Collections.Generic.HashSet[string]]::new()
        foreach($row in $rows){
            if($row.command -ne $command -or $row.trial -lt 0 -or $row.trial -ge $trials -or $row.iteration -lt 0 -or $row.iteration -ge $iterations -or $row.input_index -ne $row.iteration%8 -or $row.backend -notin @('rust-reference-f32','rust-blocked-f32','matrixmultiply-f32') -or $row.mode -notin @('owned','workspace','fused') -or -not $keys.Add("$($row.trial)/$($row.iteration)/$($row.backend)/$($row.mode)")){throw 'Invalid/duplicate sample'}
            if($kind -eq 'latency' -and ($row.elapsed_us -le 0 -or -not [double]::IsFinite($row.elapsed_us) -or $row.max_abs_error -lt 0 -or -not [double]::IsFinite($row.max_abs_error))){throw 'Invalid timing/error'}
            if($kind -eq 'allocations' -and $null -ne $row.elapsed_us){throw 'Instrumented latency must not be compared'}
        }
        $processes.Add(@{input_size=$size;kind=$kind;metadata=$m;wall_ms=$r.wall_ms;sampled_peak_working_set_bytes=$r.sampled_peak_working_set_bytes})
        if($kind -eq 'latency'){$timing=$rows}else{$allocations=$rows}
    }
    foreach($backend in @('rust-reference-f32','rust-blocked-f32','matrixmultiply-f32')){foreach($mode in @('owned','workspace','fused')){
        $t=@($timing|Where-Object {$_.backend -eq $backend -and $_.mode -eq $mode});$p=@($allocations|Where-Object {$_.backend -eq $backend -and $_.mode -eq $mode})
        $profiles=@($p|Select-Object alloc,alloc_zeroed,realloc,dealloc,requested_bytes -Unique)
        if($profiles.Count -ne 1){throw 'Varying allocation profile: report explicitly before summarizing'}
        $trialMeans=@($t|Group-Object trial|ForEach-Object {($_.Group.elapsed_us|Measure-Object -Average).Average})
        $groups.Add(@{input_size=$size;hidden_size=4*$size;backend=$backend;mode=$mode;timing=(Stats $t.elapsed_us);trial_mean_us=$trialMeans;max_abs_error=($t.max_abs_error|Measure-Object -Maximum).Maximum;allocation_samples=$p.Count;allocation_profile=$profiles[0]})
    }}
}
@{attempt_index=$AttemptIndex;utc=$a.utc;groups=$groups.ToArray();processes=$processes.ToArray();harness_wall_ms=$a.harness_wall_ms;builds=$a.builds;limitations='Requested bytes are cumulative allocator requests, not live/peak memory. RSS covers each whole process, not each candidate. Attempts use different output collection methods and must not be pooled.'}|ConvertTo-Json -Depth 12
