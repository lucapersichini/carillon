#requires -Version 7.0
param([Parameter(Mandatory)][string]$Source,[Parameter(Mandatory)][string]$Catalog,[Parameter(Mandatory)][string]$Output,
    [ValidateSet('tls','persistent','quic')][string]$ExpertTransport='tls',
    [ValidateRange(1,3)][int]$Rounds=3)
$ErrorActionPreference='Stop'
$repo=Split-Path $PSScriptRoot -Parent
$binary=Join-Path $repo 'target/release/examples/session-service.exe'
$identityBinary=Join-Path $repo 'target/release/mesh-peer.exe'
foreach($path in $binary,$identityBinary){if(-not(Test-Path -LiteralPath $path)){throw 'Build release session-service and mesh-peer first.'}}
$sourcePath=(Resolve-Path -LiteralPath $Source).Path
$workerBinary=Join-Path $repo 'target/release/examples/full-model-peer.exe'
if($Catalog){$catalogPath=(Resolve-Path -LiteralPath $Catalog).Path;if(-not(Test-Path -LiteralPath $workerBinary)){throw 'Build full-model-peer first.'}}
$outPath=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
$privateRoot=[IO.Path]::GetFullPath((Join-Path $repo '.local-lab'))+[IO.Path]::DirectorySeparatorChar
if(-not $outPath.StartsWith($privateRoot,[StringComparison]::OrdinalIgnoreCase) -or (Test-Path -LiteralPath $outPath)){throw 'Output must be a new directory inside ignored .local-lab.'}
New-Item -ItemType Directory -Path $outPath | Out-Null
foreach($name in 'server','a','b','c','unknown','expert'){
    & $identityBinary init-identity (Join-Path $outPath $name) | Set-Content (Join-Path $outPath ($name+'-identity.json'))
    if($LASTEXITCODE){throw 'Identity creation failed.'}
}
$children=[Collections.Generic.List[object]]::new()
$runWatch=[Diagnostics.Stopwatch]::StartNew()
$samples=[Collections.Generic.List[object]]::new()
$phase='startup'
function Sample-Lab {
    if($samples.Count -ge 4000){throw 'Memory sample budget exceeded.'}
    $resident=0L;$private=0L
    foreach($child in $children){if(-not $child.Process.HasExited){$child.Process.Refresh();$resident+=$child.Process.WorkingSet64;$private+=$child.Process.PrivateMemorySize64}}
    $samples.Add([pscustomobject]@{elapsed_ms=$runWatch.Elapsed.TotalMilliseconds;phase=$script:phase;resident_bytes=$resident;private_bytes=$private})
}
function Start-Child([string]$Label,[string[]]$Arguments,[bool]$Ready=$false,[string]$Executable=$binary){
    $info=[Diagnostics.ProcessStartInfo]::new();$info.FileName=$Executable;$info.UseShellExecute=$false;$info.CreateNoWindow=$true
    $info.RedirectStandardOutput=$true;$info.RedirectStandardError=$true
    foreach($arg in $Arguments){$info.ArgumentList.Add($arg)}
    $process=[Diagnostics.Process]::Start($info)
    $child=[pscustomobject]@{Label=$Label;Process=$process;Out=$null;Err=$process.StandardError.ReadToEndAsync()}
    $children.Add($child)
    if($Ready){$readyLine=$process.StandardOutput.ReadLineAsync();if(-not $readyLine.Wait(30000)){throw 'Readiness timeout.'};$line=$readyLine.Result;if([string]::IsNullOrWhiteSpace($line)){throw ('Child exited before readiness: '+$Label+'; inspect retained stderr.')};$state=$line | ConvertFrom-Json;if(-not $state.ready){throw ('Invalid readiness: '+$Label)}}
    $child.Out=$process.StandardOutput.ReadToEndAsync();return $child
}
function Complete-Child($Child){
    $watch=[Diagnostics.Stopwatch]::StartNew()
    while(-not $Child.Process.HasExited){if($runWatch.Elapsed.TotalSeconds -gt 540){throw 'Client deadline exceeded.'};Sample-Lab;Start-Sleep -Milliseconds 200}
    $text=$Child.Out.GetAwaiter().GetResult();$errorText=$Child.Err.GetAwaiter().GetResult()
    $text | Set-Content (Join-Path $outPath ($Child.Label+'.json'));$errorText | Set-Content (Join-Path $outPath ($Child.Label+'.stderr.txt'))
    if($Child.Process.ExitCode){throw ('Failed child '+$Child.Label+'; retained stderr.')}
    return ($text | ConvertFrom-Json)
}
try {
    $reserve=[Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback,0);$reserve.Start();$endpoint='127.0.0.1:'+$reserve.LocalEndpoint.Port;$reserve.Stop()
    if($ExpertTransport -eq 'quic'){
        $reservation=[Net.Sockets.UdpClient]::new([Net.IPEndPoint]::new([Net.IPAddress]::Loopback,0));$expertEndpoint='127.0.0.1:'+$reservation.Client.LocalEndPoint.Port;$reservation.Dispose()
    } else {
        $reservation=[Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback,0);$reservation.Start();$expertEndpoint='127.0.0.1:'+$reservation.LocalEndpoint.Port;$reservation.Stop()
    }
    $serverIdentity=Join-Path $outPath 'server';$serverCert=Join-Path $serverIdentity 'cert.der';$expertIdentity=Join-Path $outPath 'expert'
    $stopFile=Join-Path $outPath 'stop';$startFile=Join-Path $outPath 'start'
    $worker=Start-Child -Label expert -Ready $true -Executable $workerBinary -Arguments @($sourcePath,$catalogPath,$expertIdentity,$serverCert,'serve-load',$expertEndpoint,$ExpertTransport)
    $server=Start-Child -Label server -Ready $true -Arguments @('serve-load',$sourcePath,$serverIdentity,(Join-Path $outPath 'a/cert.der'),(Join-Path $outPath 'b/cert.der'),(Join-Path $outPath 'c/cert.der'),$endpoint,$stopFile,$catalogPath,$serverIdentity,(Join-Path $expertIdentity 'cert.der'),$expertEndpoint,$ExpertTransport,'parallel')
    $clients=@()
    $index=0
    foreach($name in 'a','b','c'){
        $delay=if($name -eq 'c'){1500}else{0};$sequence=1+1000*$index;$index++
        $clients+=Start-Child -Label ('client-'+$name) -Ready $true -Arguments @('load',(Join-Path $outPath $name),$serverCert,$endpoint,$startFile,[string]$Rounds,[string]$delay,[string]$sequence)
    }
    $unknown=Start-Child -Label untrusted -Arguments @('untrusted',(Join-Path $outPath 'unknown'),$serverCert,$endpoint)
    $untrusted=Complete-Child $unknown
    $script:phase='load';$clock=[Diagnostics.Stopwatch]::StartNew();'start' | Set-Content $startFile
    $reports=@($clients | ForEach-Object {Complete-Child $_})
    $loadMs=$clock.Elapsed.TotalMilliseconds
    $script:phase='abandon-recovery'
    $abandon=Start-Child -Label abandoned -Arguments @('abandon-load',(Join-Path $outPath 'c'),$serverCert,$endpoint)
    $abandoned=Complete-Child $abandon;$leaseClock=[Diagnostics.Stopwatch]::StartNew()
    $recover=Start-Child -Label recovery -Ready $true -Arguments @('load',(Join-Path $outPath 'b'),$serverCert,$endpoint,$startFile,'1','0','8001')
    $recovery=Complete-Child $recover
    $idleAdded=[Diagnostics.Stopwatch]::StartNew()
    while($leaseClock.Elapsed.TotalSeconds -lt 6){Sample-Lab;Start-Sleep -Milliseconds 200}
    $idleGuardMs=$idleAdded.Elapsed.TotalMilliseconds
    $probe=Start-Child -Label probe -Arguments @('probe-load',(Join-Path $outPath 'c'),$serverCert,$endpoint)
    $probeResult=Complete-Child $probe
    $script:phase='worker-loss'
    $wasRunning=-not $worker.Process.HasExited
    if($wasRunning){$worker.Process.Kill();$worker.Process.WaitForExit()}
    $fault=Start-Child -Label fault -Arguments @('fault',(Join-Path $outPath 'a'),$serverCert,$endpoint)
    $faultResult=Complete-Child $fault
    $script:phase='shutdown';'stop' | Set-Content $stopFile
    $serverResult=Complete-Child $server
    $expected=6*$Rounds+2
    if($serverResult.events.Count -ne $expected -or $serverResult.final_sessions -ne 0 -or $serverResult.final_kv_bytes -ne 0 -or $serverResult.peak_contexts -ne 3 -or $serverResult.peak_kv_bytes -gt 2MB -or $serverResult.failed_steps -ne 1 -or $serverResult.stats.replayed -ne (3*$Rounds+1) -or $serverResult.stats.expired -lt 1 -or $serverResult.stats.tls_failures -lt 1){throw 'Incomplete load evidence.'}
    if($serverResult.remote_calls -ne (115*(3*$Rounds+1)+1)){throw 'Unexpected remote attempt count.'}
    if(@($serverResult.events | Where-Object {$_.group_dispatch.groups -ne 16 -or $_.group_dispatch.parallel_groups -le 0}).Count){throw 'Group path not exercised.'}
    if($serverResult.dispatch.Count -ne $serverResult.stats.processed -or $serverResult.dispatch.Count -gt 256){throw 'Dispatch trace mismatch.'}
    if($ExpertTransport -ne 'tls' -and $serverResult.transport_stats.connections -lt 2){throw 'Persistent rollover unexercised.'}
    $loadSamples=@($samples | Where-Object phase -eq 'load')
    $windows=@($loadSamples | Group-Object { [int][Math]::Floor($_.elapsed_ms/5000) } | ForEach-Object {
        [pscustomobject]@{window=[int]$_.Name;samples=$_.Count;min_resident_bytes=($_.Group.resident_bytes | Measure-Object -Minimum).Minimum;max_resident_bytes=($_.Group.resident_bytes | Measure-Object -Maximum).Maximum;min_private_bytes=($_.Group.private_bytes | Measure-Object -Minimum).Minimum;max_private_bytes=($_.Group.private_bytes | Measure-Object -Maximum).Maximum}
    } | Sort-Object window)
    $summary=@{schema='repeated-session-load-v1';scope='three Windows control clients, shared coordinator and one expert process on one physical host; loopback only';transport=$ExpertTransport;rounds=$Rounds;slow_client_delay_ms=1500;load_wall_ms=$loadMs;whole_harness_ms=$runWatch.Elapsed.TotalMilliseconds;resident_sample_interval_ms=200;sample_count=$samples.Count;sampled_combined_peak_resident_bytes=($samples.resident_bytes | Measure-Object -Maximum).Maximum;sampled_combined_peak_private_bytes=($samples.private_bytes | Measure-Object -Maximum).Maximum;load_memory_windows=$windows;clients=$reports;untrusted=$untrusted;abandoned=$abandoned;recovery=$recovery;probe=$probeResult;idle_guard_added_ms=$idleGuardMs;worker_running_before_stop=$wasRunning;worker_loss=$faultResult;server=$serverResult;kernel_preemption=$false;longer_context_test=$false}
    $samples | Export-Csv -NoTypeInformation -LiteralPath (Join-Path $outPath 'memory-samples.csv')
    $summary | ConvertTo-Json -Depth 60 | Set-Content (Join-Path $outPath 'summary.json')
    $summary | ConvertTo-Json -Depth 60
} finally {
    foreach($child in $children){if(-not $child.Process.HasExited){$child.Process.Kill();$child.Process.WaitForExit()};if($child.Out){$child.Out.GetAwaiter().GetResult() | Set-Content (Join-Path $outPath ($child.Label+'.stdout.txt'))};$child.Err.GetAwaiter().GetResult() | Set-Content (Join-Path $outPath ($child.Label+'.stderr.txt'));$child.Process.Dispose()}
    if($samples.Count){$samples | Export-Csv -NoTypeInformation -LiteralPath (Join-Path $outPath 'memory-samples.csv')}
}
