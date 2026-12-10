param([int]$AttemptIndex=-1)
$ErrorActionPreference='Stop'
$a=(Get-Content (Join-Path $PSScriptRoot '../docs/benchmarks/runtime-etw-results.json') -Raw|ConvertFrom-Json).attempts[$AttemptIndex]
if($a.failed -or $a.runs.Count -ne 6*$a.trials -or $a.hashes.baseline -eq $a.hashes.feature){throw 'Incomplete comparison'}
function Stats($values){$v=@($values|Sort-Object);@{count=$v.Count;mean_us=($v|Measure-Object -Average).Average;p50_us=$v[[int][Math]::Ceiling($v.Count*.5)-1];p95_us=$v[[int][Math]::Ceiling($v.Count*.95)-1];max_us=$v[-1]}}
function Fields($event){$f=@{};foreach($node in $event.EventData.Data){$f[$node.Name]=$node.InnerText};$f}
function Number($value){[double]::Parse($value,[Globalization.CultureInfo]::InvariantCulture)}
$groups=[Collections.Generic.List[object]]::new();$captures=[Collections.Generic.List[object]]::new()
foreach($trial in 0..($a.trials-1)){foreach($mode in @('baseline','feature-off','registered','active-1','active-8','active-16')){
    $runs=@($a.runs|Where-Object {$_.trial -eq $trial -and $_.mode -eq $mode});if($runs.Count -ne 1){throw 'Missing/duplicate run'};$run=$runs[0]
    if($run.client.exit_code -ne 0 -or $run.client.timed_out -or $run.provider.exit_code -ne 0 -or $run.provider_forced_stop -or -not $run.provider.exited){throw 'Process error'}
    $c=$run.client.stdout|ConvertFrom-Json
    if($c.command -ne 'runtime-etw-client' -or $c.requests -ne 105 -or $c.connections -ne 1 -or $c.verified_experts -ne 102 -or $c.verified_failures -ne 2 -or $c.samples_us.Count -ne 100){throw 'Unverified probe'}
    foreach($n in $c.samples_us){if($n -le 0 -or -not [double]::IsFinite($n)){throw 'Bad duration'}}
    $groups.Add(@{trial=$trial;mode=$mode;rpc=(Stats $c.samples_us);client_wall_ms=$run.client.wall_ms})
    if(-not $mode.StartsWith('active-')){continue}
    $every=[int]($mode -replace 'active-','');$expected=@(1,2)+@(0..101|Where-Object {$_%$every -eq 0}|ForEach-Object {if($_ -ge 100){$_+4}else{$_+3}})+@(103)
    $s=$run.session;if($s.start_code -ne 0 -or $s.stop_code -ne 0 -or $s.decode_code -ne 0){throw 'Trace capture error'}
    [xml]$doc=Get-Content -LiteralPath $s.xml -Raw
    $events=@($doc.Events.Event|Where-Object {$_.System.Provider.Guid -eq '{91e04e56-ee7a-4204-9724-442563e0a509}'})
    if(@($events.System.Execution.ProcessID|Select-Object -Unique).Count -ne 1){throw 'Unexpected provider process'}
    $requests=@{};$experts=[Collections.Generic.List[object]]::new();$requestTimes=@();$expertTimes=@();$residuals=@();$matchedServer=@();$matchedRpc=@()
    foreach($event in $events){
        $f=Fields $event;$id=[int]$f.TraceId;$elapsed=Number $f.ElapsedUs
        if($elapsed -lt 0 -or -not [double]::IsFinite($elapsed) -or $id -lt 1){throw 'Invalid event duration/id'}
        if([string]$event.RenderingInfo.Task -eq 'RequestCompleted'){
            $request=[int]$f.RequestId
            if($f.Count -ne 7 -or $request -notin $expected -or $requests.ContainsKey($id)){throw "Invalid request schema/sample/duplicate: mode=$mode trial=$trial id=$id request=$request fields=$($f.Count) expected=$($request -in $expected) duplicate=$($requests.ContainsKey($id))"}
            $status=if($request -eq 104){3}elseif($request -eq 105){1}else{0}
            $operation=if($request -eq 1){6}elseif($request -eq 2){4}elseif($request -eq 103){8}else{1}
            $count=if($request -le 2){0}elseif($request -eq 103){2}else{1}
            $elements=if($request -le 2){0}elseif($request -eq 105){1}else{64}
            if([int]$f.StatusCode -ne $status -or [int]$f.Operation -ne $operation -or [int]$f.ExpertCount -ne $count -or [int]$f.InputElements -ne $elements){throw 'Wrong request outcome/metadata'}
            $requests[$id]=$f;$requestTimes+=$elapsed
            if($request -ge 3 -and $request -le 102){$residual=$c.samples_us[$request-3]-$elapsed;if($residual -lt -0.001){throw 'Impossible duration nesting'};$residuals+=$residual;$matchedServer+=$elapsed;$matchedRpc+=$c.samples_us[$request-3]}
        } elseif([string]$event.RenderingInfo.Task -eq 'ExpertCompleted'){
            if($f.Count -ne 4){throw 'Wrong expert schema'};$experts.Add($f);$expertTimes+=$elapsed
        } else {throw 'Unexpected runtime event'}
    }
    if($requests.Count -ne $expected.Count -or @($requests.Values.RequestId|Select-Object -Unique).Count -ne $expected.Count){throw 'Missing requests'}
    $expectedPhases=0
    foreach($id in $requests.Keys){
        $request=[int]$requests[$id].RequestId;$phases=@($experts|Where-Object {[int]$_.TraceId -eq $id})
        $count=if($request -eq 103){2}elseif(($request -ge 3 -and $request -le 102) -or $request -eq 105){1}else{0};$expectedPhases+=$count
        if($phases.Count -ne $count){throw 'Missing expert phases'}
        $seen=[Collections.Generic.HashSet[int]]::new();$sum=0.0
        foreach($phase in $phases){$ordinal=[int]$phase.Ordinal;if($ordinal -lt 0 -or $ordinal -ge $count -or -not $seen.Add($ordinal) -or $phase.Success -ne $(if($request -eq 105){'0'}else{'1'})){throw 'Wrong expert outcome/ordinal'};$sum+=(Number $phase.ElapsedUs)}
        if($sum-(Number $requests[$id].ElapsedUs) -gt 0.001){throw 'Phase exceeds parent'}
    }
    if($experts.Count -ne $expectedPhases){throw 'Orphan expert phases'}
    $header=Fields $doc.Events.Event[0];if($header.EventsLost.Trim() -ne '0' -or $header.BuffersLost.Trim() -ne '0'){throw 'ETW loss'}
    if($run.provider.stderr -notmatch "sampled_requests=$($expected.Count) write_errors=0"){throw 'Provider counter mismatch'}
    $captures.Add(@{trial=$trial;mode=$mode;verified_requests=$requests.Count;verified_experts=$experts.Count;events_lost=0;buffers_lost=0;request_handler=(Stats $requestTimes);expert_execution=(Stats $expertTimes);unattributed_rpc=(Stats $residuals);matched_execute_handler=(Stats $matchedServer);matched_execute_rpc=(Stats $matchedRpc);etl_bytes=$s.etl_bytes;decoder_warning=$s.decode_output.Contains('Warning:')})
}}
@{groups=$groups.ToArray();captures=$captures.ToArray();verified_expert_outputs=102*$a.runs.Count;verified_error_replies=2*$a.runs.Count;harness_wall_ms=$a.harness_wall_ms;builds=$a.builds;limitations='One matched loopback TCP session per pair of processes, one affinity bit/BelowNormal. Sampled handler durations include expert ETW write, exclude decode/encode/network and RequestCompleted write. Residual RPC is unattributed, not pure wire latency. Timings noisy; INFO stderr is enabled for baseline/feature-off, WARN for registered/active. No TLS/QUIC/LAN/real-model timing claim.'}|ConvertTo-Json -Depth 12
