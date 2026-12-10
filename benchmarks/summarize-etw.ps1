param([int]$AttemptIndex=-1)
$ErrorActionPreference='Stop'
$file=Join-Path $PSScriptRoot '../docs/benchmarks/etw-results.json'
$a=(Get-Content -LiteralPath $file -Raw|ConvertFrom-Json).attempts[$AttemptIndex]
if($a.failed -or -not $a.active_capture_available -or $a.runs.Count -ne 2*$a.pairs -or $a.sessions.Count -ne $a.pairs){throw 'Incomplete enabled/disabled comparison'}
function Stats($values){$v=@($values|Sort-Object);@{count=$v.Count;mean_us=($v|Measure-Object -Average).Average;p50_us=$v[[int][Math]::Ceiling($v.Count*.5)-1];p95_us=$v[[int][Math]::Ceiling($v.Count*.95)-1];max_us=$v[-1]}}
$groups=[Collections.Generic.List[object]]::new();$captures=[Collections.Generic.List[object]]::new();$metadata=[Collections.Generic.List[object]]::new()
foreach($pair in 0..($a.pairs-1)){
    foreach($enabled in @($false,$true)){
        $mode=if($enabled){'enabled'}else{'disabled'}
        $runs=@($a.runs|Where-Object {$_.pair -eq $pair -and $_.mode -eq $mode})
        if($runs.Count -ne 1 -or $runs[0].result.exit_code -ne 0 -or $runs[0].result.timed_out){throw 'Missing/failed run'}
        $rows=@($runs[0].result.stdout -split '\r?\n'|Where-Object {$_ -like '{*'}|ForEach-Object {$_|ConvertFrom-Json})
        $m=$rows[0];$rows=@($rows|Select-Object -Skip 1);$modes=@('none','etw','tracing-filtered','format-sink');if($m.format_file){$modes+='format-file'}
        if($m.command -ne 'etw-metadata' -or $m.enabled -ne $enabled -or $m.trials -ne 5 -or $m.samples -ne 20 -or $m.repetitions -ne 64 -or $m.successful_etw_writes -ne $(if($enabled){12880}else{0}) -or $rows.Count -ne 200*$modes.Count){throw 'Wrong metadata/counts'}
        $keys=[Collections.Generic.HashSet[string]]::new()
        foreach($row in $rows){
            if($row.command -ne 'etw-timing' -or $row.mode -notin $modes -or $row.trial -lt 0 -or $row.trial -ge 5 -or $row.sample -lt 0 -or $row.sample -ge 20 -or $row.elapsed_us -lt 0 -or -not [double]::IsFinite($row.elapsed_us) -or -not $keys.Add("$($row.workload)/$($row.mode)/$($row.trial)/$($row.sample)")){throw 'Invalid/duplicate sample'}
        }
        foreach($g in ($rows|Group-Object workload,mode)){$first=$g.Group[0];$groups.Add(@{pair=$pair;enabled=$enabled;workload=$first.workload;mode=$first.mode;timing=(Stats $g.Group.elapsed_us);trial_mean_us=@($g.Group|Group-Object trial|ForEach-Object {($_.Group.elapsed_us|Measure-Object -Average).Average})})}
        if($m.format_file){$log=Join-Path $a.artifact_root "pair-$pair-$mode.log";if((Get-Item -LiteralPath $log).Length -ne $m.file_bytes -or @(Get-Content -LiteralPath $log).Count -ne 12880){throw 'Incomplete formatted file'} }
        $metadata.Add(@{pair=$pair;enabled=$enabled;metadata=$m;process_wall_ms=$runs[0].result.wall_ms})
    }
    $session=@($a.sessions|Where-Object pair -eq $pair)[0]
    if($session.start_code -ne 0 -or $session.stop_code -ne 0 -or -not $session.stopped -or $session.decode_code -ne 0){throw 'Session/capture failed'}
    [xml]$doc=Get-Content -LiteralPath $session.decoded_xml -Raw
    $events=@($doc.Events.Event|Where-Object {$_.System.Provider.Guid -eq '{f3b7288f-637b-4623-94a9-523cf7f8d3be}'})
    if($events.Count -ne 12880){throw 'ETL event count mismatch'}
    foreach($event in $events){
        $data=@{};foreach($field in $event.EventData.Data){$data[$field.Name]=$field.InnerText}
        if($data.Count -ne 2 -or $data.ElapsedUs -ne '23' -or [int]$data.RequestId -lt 0 -or [int]$data.RequestId -ge 64 -or [string]$event.RenderingInfo.Task -ne 'ExpertDone'){throw 'Wrong decoded event schema/data'}
    }
    $header=@{};foreach($field in $doc.Events.Event[0].EventData.Data){$header[$field.Name]=$field.InnerText.Trim()}
    if($header.EventsLost -ne '0' -or $header.BuffersLost -ne '0'){throw 'ETW loss'}
    $captures.Add(@{pair=$pair;verified_events=$events.Count;events_lost=0;buffers_lost=0;etl_bytes=$session.etl_bytes;etl_sha256=$session.etl_sha256;decoder_warning=$session.decode_output.Contains('Warning:');stopped=$session.stopped})
}
@{groups=$groups.ToArray();captures=$captures.ToArray();metadata=$metadata.ToArray();harness_wall_ms=$a.harness_wall_ms;build=$a.build;limitations='Per-call averages over64 calls, not individual-call tail percentiles. ETW uses asynchronous kernel buffers; formatted file uses synchronous cached writes with final sync measured separately. Format-sink discards output. CPU clock, caches and background work uncontrolled; enabled-session effects on other modes included. No production runtime telemetry change or network speedup measured.'}|ConvertTo-Json -Depth 12
