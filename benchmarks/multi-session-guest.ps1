# Three-lane shared-session guest supervisor; invoked by test-multi-session-hyperv.ps1.
param([Parameter(Mandatory)][string]$Root,[Parameter(Mandatory)][string]$Endpoint,
    [ValidateSet('tls','persistent','quic')][string]$Transport='tls',
    [Parameter(Mandatory)][ValidatePattern('^trial-[0-9a-f]{12}$')][string]$TrialPrefix)
$ErrorActionPreference='Stop'
$out=Join-Path $Root ($TrialPrefix+'-'+$Transport)
if(Test-Path -LiteralPath $out){throw 'Preserve existing trial.'}
$null=New-Item -ItemType Directory -Path $out
$children=New-Object Collections.Generic.List[object]
$watch=[Diagnostics.Stopwatch]::StartNew()
$samples=New-Object Collections.Generic.List[object]
$phase='startup'
function Sample {
    $resident=0L;$private=0L
    foreach($c in $children){if(-not $c.p.HasExited){$c.p.Refresh();$resident+=$c.p.WorkingSet64;$private+=$c.p.PrivateMemorySize64}}
    if($samples.Count -ge 4000){throw 'Sample bound exceeded.'}
    $samples.Add([pscustomobject]@{elapsed_ms=$watch.Elapsed.TotalMilliseconds;phase=$script:phase;resident_bytes=$resident;private_bytes=$private})
}
function Start-Child([string]$Label,[string[]]$Arguments,[bool]$Ready=$false,[string]$Executable="session-service.exe"){
    $stdout=Join-Path $out ($Label+'.stdout');$stderr=Join-Path $out ($Label+'.stderr')
    # All arguments are generated paths without spaces, validated by the host harness.
    $p=Start-Process (Join-Path $Root $Executable) -ArgumentList $Arguments -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    # Cache the native handle while alive: Windows PowerShell 5.1 can otherwise
    # lose ExitCode after a short-lived process exits between polling reads.
    $null=$p.Handle
    $child=[pscustomobject]@{p=$p;label=$Label;stdout=$stdout;stderr=$stderr;ready=$Ready}
    $children.Add($child)
    if($Ready){
        $timer=[Diagnostics.Stopwatch]::StartNew()
        do {
            $line=Get-Content -LiteralPath $stdout -ErrorAction SilentlyContinue | Select-Object -First 1
            if($line){if(-not ($line | ConvertFrom-Json).ready){throw 'Invalid readiness.'};break}
            if($p.HasExited -or $timer.Elapsed.TotalSeconds -gt 60){throw ('Readiness failure: '+$Label)}
            Sample;Start-Sleep -Milliseconds 200
        }while($true)
    }
    return $child
}
function Complete($Child){
    while(-not $Child.p.HasExited){if($watch.Elapsed.TotalSeconds -gt 840){throw 'Trial watchdog.'};Sample;Start-Sleep -Milliseconds 200}
    $Child.p.WaitForExit()
    if($null -eq $Child.p.ExitCode -or $Child.p.ExitCode -ne 0){throw ('Failed child '+$Child.label+'; exit='+$Child.p.ExitCode+': '+(Get-Content -LiteralPath $Child.stderr -Raw))}
    $lines=@(Get-Content -LiteralPath $Child.stdout)
    if($Child.ready){$lines=@($lines | Select-Object -Skip 1)}
    return (($lines -join "`n") | ConvertFrom-Json)
}
function Signal([string]$Value){
    [IO.File]::WriteAllText((Join-Path $out 'state'),$Value)
}
function Await([string]$File){
    $timer=[Diagnostics.Stopwatch]::StartNew()
    while(-not (Test-Path -LiteralPath (Join-Path $out $File))){if($timer.Elapsed.TotalSeconds -gt 45){throw 'Host coordination deadline.'};Sample;Start-Sleep -Milliseconds 200}
}
try {
    $control='127.0.0.1:17882';$serverCert=Join-Path $Root 'server/cert.der'
    $start=Join-Path $out 'start';$stop=Join-Path $out 'stop'
    $localEndpoint='127.0.0.1:17883'
    $localWorker=Start-Child local-worker @('serve',(Join-Path $Root 'catalog'),(Join-Path $Root 'expert0'),$serverCert,$localEndpoint,$Transport,'0','168') $true 'multi-model-peer.exe'
    $config=Join-Path $out 'providers.json'
    @{format='mesh-multi-provider-v1';transport=$Transport;workers=@(@{shard=0;address=$localEndpoint;trust_cert=(Join-Path $Root 'expert0/cert.der')},@{shard=2;address=$Endpoint;trust_cert=(Join-Path $Root 'expert2/cert.der')})} | ConvertTo-Json -Depth 5 | Set-Content $config
    $server=Start-Child server @('serve-load',(Join-Path $Root 'generation'),(Join-Path $Root 'server'),(Join-Path $Root 'a/cert.der'),(Join-Path $Root 'b/cert.der'),(Join-Path $Root 'c/cert.der'),$control,$stop,'--multi',(Join-Path $Root 'catalog'),$config,'336','parallel','--private-lab') $true

    $clients=@();$i=0
    foreach($name in 'a','b','c'){
        $delay=if($name -eq 'c'){1500}else{0}
        $clients+=Start-Child ('client-'+$name) @('load',(Join-Path $Root $name),$serverCert,$control,$start,'1',[string]$delay,[string](1+1000*$i)) $true
        $i++
    }
    $unknown=Start-Child untrusted @('untrusted',(Join-Path $Root 'unknown'),$serverCert,$control)
    $untrusted=Complete $unknown
    $script:phase='load';$loadWatch=[Diagnostics.Stopwatch]::StartNew();[IO.File]::WriteAllText($start,'start')
    $reports=@($clients | ForEach-Object {Complete $_});$loadMs=$loadWatch.Elapsed.TotalMilliseconds
    $script:phase='abandon-recovery'
    $abandon=Start-Child abandoned @('abandon-load',(Join-Path $Root 'c'),$serverCert,$control)
    $abandoned=Complete $abandon;$lease=[Diagnostics.Stopwatch]::StartNew()
    $recover=Start-Child recovery @('load',(Join-Path $Root 'b'),$serverCert,$control,$start,'1','0','8001') $true
    $recovery=Complete $recover
    while($lease.Elapsed.TotalSeconds -lt 6){Sample;Start-Sleep -Milliseconds 200}
    $probe=Start-Child probe @('probe-load',(Join-Path $Root 'c'),$serverCert,$control)
    $probeResult=Complete $probe
    $script:phase='worker-loss';Signal 'stop-worker';Await 'worker-stopped'
    $fault=Start-Child fault @('fault',(Join-Path $Root 'a'),$serverCert,$control)
    $faultResult=Complete $fault
    Signal 'restart-worker';Await 'worker-restarted'
    $script:phase='worker-recovery'
    $restart=Start-Child restarted @('load',(Join-Path $Root 'a'),$serverCert,$control,$start,'1','0','9501') $true
    $restarted=Complete $restart
    $script:phase='shutdown';[IO.File]::WriteAllText($stop,'stop')
    $result=Complete $server
    if($result.events.Count -ne 10 -or $result.final_sessions -ne 0 -or $result.final_kv_bytes -ne 0 -or $result.peak_contexts -ne 3 -or $result.peak_kv_bytes -gt 2MB -or $result.failed_steps -ne 1 -or $result.stats.replayed -ne 5 -or $result.stats.expired -lt 1 -or $result.stats.tls_failures -lt 1 -or $result.remote_calls -le (($result.events | Measure-Object remote_calls -Sum).Sum)){throw 'Incomplete guest evidence.'}
    if(@($result.multi_workers).Count -ne 2 -or @($result.multi_workers | Where-Object calls -le 0).Count){throw 'Both provider lanes must execute.'}
    if(@($result.events | Where-Object {$_.group_dispatch.groups -ne 16 -or $_.group_dispatch.parallel_groups -le 0}).Count){throw 'Parallel groups missing.'}
    [ordered]@{schema='private-multi-guest-session-v1';transport=$Transport;rounds=1;load_wall_ms=$loadMs;guest_wall_ms=$watch.Elapsed.TotalMilliseconds;clients=$reports;untrusted=$untrusted;abandoned=$abandoned;recovery=$recovery;probe=$probeResult;worker_loss=$faultResult;restarted=$restarted;server=$result;sample_count=$samples.Count;sampled_coordinator_peak_resident_bytes=($samples.resident_bytes | Measure-Object -Maximum).Maximum;sampled_coordinator_peak_private_bytes=($samples.private_bytes | Measure-Object -Maximum).Maximum} | ConvertTo-Json -Depth 60 | Set-Content -LiteralPath (Join-Path $out 'summary.json')
    Signal 'passed'
}catch{
    $_.Exception.Message | Set-Content -LiteralPath (Join-Path $out 'error.txt');Signal 'failed';throw
}finally{
    foreach($c in $children){if(-not $c.p.HasExited){$c.p.Kill();$c.p.WaitForExit()};$c.p.Dispose()}
    $samples | Export-Csv -NoTypeInformation -LiteralPath (Join-Path $out 'memory-samples.csv')
}
