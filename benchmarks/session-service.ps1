#requires -Version 7.0
param([Parameter(Mandatory)][string]$Source,[Parameter(Mandatory)][string]$Output,
    [string]$Catalog,
    [ValidateSet('tls','persistent','quic')][string]$ExpertTransport='tls',
    [switch]$ParallelExperts,
    [switch]$TwoProviders,
    [ValidateRange(24,2016)][int]$LocalCacheMiB=840,
    [ValidateRange(24,2016)][int]$WorkerCacheMiB=420)
$ErrorActionPreference='Stop'
if(($ParallelExperts -or $TwoProviders) -and -not $Catalog){throw 'ParallelExperts requires Catalog.'}
if(-not $TwoProviders -and ($LocalCacheMiB -ne 840 -or $WorkerCacheMiB -ne 420)){throw 'Cache overrides require TwoProviders.'}
$repo=Split-Path $PSScriptRoot -Parent
$binary=Join-Path $repo 'target/release/examples/session-service.exe'
$identityBinary=Join-Path $repo 'target/release/mesh-peer.exe'
foreach($path in $binary,$identityBinary){if(-not(Test-Path -LiteralPath $path)){throw 'Build release session-service and mesh-peer first.'}}
$sourcePath=(Resolve-Path -LiteralPath $Source).Path
$workerBinary=Join-Path $repo $(if($TwoProviders){'target/release/examples/multi-model-peer.exe'}else{'target/release/examples/full-model-peer.exe'})
if($Catalog){$catalogPath=(Resolve-Path -LiteralPath $Catalog).Path;if(-not(Test-Path -LiteralPath $workerBinary)){throw 'Build full-model-peer first.'}}
$outPath=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
$privateRoot=[IO.Path]::GetFullPath((Join-Path $repo '.local-lab'))+[IO.Path]::DirectorySeparatorChar
if(-not $outPath.StartsWith($privateRoot,[StringComparison]::OrdinalIgnoreCase) -or (Test-Path -LiteralPath $outPath)){throw 'Output must be a new directory inside ignored .local-lab.'}
New-Item -ItemType Directory -Path $outPath | Out-Null
foreach($name in 'server','a','b','c','unknown','expert','expert2'){
    & $identityBinary init-identity (Join-Path $outPath $name) | Set-Content (Join-Path $outPath ($name+'-identity.json'))
    if($LASTEXITCODE){throw 'Identity creation failed.'}
}
$children=[Collections.Generic.List[object]]::new()
$peak=0L
function Sample-Lab {
    $combined=0L
    foreach($child in $children){if(-not $child.Process.HasExited){$child.Process.Refresh();$combined+=$child.Process.WorkingSet64}}
    $script:peak=[Math]::Max($script:peak,$combined)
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
    while(-not $Child.Process.HasExited){if($watch.Elapsed.TotalSeconds -gt 120){throw 'Client deadline exceeded.'};Sample-Lab;Start-Sleep -Milliseconds 100}
    $text=$Child.Out.GetAwaiter().GetResult();$errorText=$Child.Err.GetAwaiter().GetResult()
    $text | Set-Content (Join-Path $outPath ($Child.Label+'.json'));$errorText | Set-Content (Join-Path $outPath ($Child.Label+'.stderr.txt'))
    if($Child.Process.ExitCode){throw ('Failed child '+$Child.Label+'; retained stderr.')}
    return ($text | ConvertFrom-Json)
}
try {
    $reserve=[Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback,0);$reserve.Start();$port=$reserve.LocalEndpoint.Port;$reserve.Stop()
    $endpoint='127.0.0.1:'+$port;$stopFile=Join-Path $outPath 'stop';$startFile=Join-Path $outPath 'start'
    $serverIdentity=Join-Path $outPath 'server';$serverCert=Join-Path $serverIdentity 'cert.der'
    $serverArguments=@('serve',$sourcePath,$serverIdentity,(Join-Path $outPath 'a/cert.der'),(Join-Path $outPath 'b/cert.der'),(Join-Path $outPath 'c/cert.der'),$endpoint,$stopFile)
    if($Catalog){
        if($ExpertTransport -eq 'quic'){
            $reservation=[Net.Sockets.UdpClient]::new([Net.IPEndPoint]::new([Net.IPAddress]::Loopback,0))
            $expertEndpoint='127.0.0.1:'+$reservation.Client.LocalEndPoint.Port;$reservation.Dispose()
        } else {
            $reservation=[Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback,0);$reservation.Start();$expertEndpoint='127.0.0.1:'+$reservation.LocalEndpoint.Port;$reservation.Stop()
        }
        $expertIdentity=Join-Path $outPath 'expert'
        if($TwoProviders){
            $worker=Start-Child -Label expert -Ready $true -Executable $workerBinary -Arguments @('serve',$catalogPath,$expertIdentity,$serverCert,$expertEndpoint,$ExpertTransport,'0',"$WorkerCacheMiB")
            $reservation=[Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback,0);$reservation.Start();$secondEndpoint='127.0.0.1:'+$reservation.LocalEndpoint.Port;$reservation.Stop()
            $worker2=Start-Child -Label expert2 -Ready $true -Executable $workerBinary -Arguments @('serve',$catalogPath,(Join-Path $outPath 'expert2'),$serverCert,$secondEndpoint,$ExpertTransport,'2',"$WorkerCacheMiB")
            $configFile=Join-Path $outPath 'providers.json'
            @{format='mesh-multi-provider-v1';transport=$ExpertTransport;workers=@(@{shard=0;address=$expertEndpoint;trust_cert=(Join-Path $expertIdentity 'cert.der')},@{shard=2;address=$secondEndpoint;trust_cert=(Join-Path $outPath 'expert2/cert.der')})} | ConvertTo-Json -Depth 5 | Set-Content $configFile
            $serverArguments+=@('--multi',$catalogPath,$configFile,"$LocalCacheMiB",$(if($ParallelExperts){'parallel'}else{'serial'}))
        }else{
        $worker=Start-Child -Label expert -Ready $true -Executable $workerBinary -Arguments @($sourcePath,$catalogPath,$expertIdentity,$serverCert,'serve',$expertEndpoint,$ExpertTransport)
        }
        if(-not $TwoProviders){$serverArguments+=@($catalogPath,$serverIdentity,(Join-Path $expertIdentity 'cert.der'),$expertEndpoint,$ExpertTransport)}
    }
    if($ParallelExperts -and -not $TwoProviders){$serverArguments+='parallel'}
    $server=Start-Child -Label server -Ready $true -Arguments $serverArguments
    $one=Start-Child -Label client-a -Ready $true -Arguments @('check',(Join-Path $outPath 'a'),$serverCert,$endpoint,$startFile)
    $two=Start-Child -Label client-b -Ready $true -Arguments @('check',(Join-Path $outPath 'b'),$serverCert,$endpoint,$startFile)
    $capacity=Start-Child -Label capacity -Arguments @('capacity',(Join-Path $outPath 'c'),$serverCert,$endpoint)
    $capacityResult=Complete-Child $capacity
    $unknown=Start-Child -Label untrusted -Arguments @('untrusted',(Join-Path $outPath 'unknown'),$serverCert,$endpoint)
    $unknownResult=Complete-Child $unknown
    $clock=[Diagnostics.Stopwatch]::StartNew();'start' | Set-Content $startFile
    $first=Complete-Child $one;$second=Complete-Child $two;$generationWall=$clock.Elapsed.TotalMilliseconds
    $abandon=Start-Child -Label abandoned -Arguments @('abandon',(Join-Path $outPath 'c'),$serverCert,$endpoint)
    $abandonedResult=Complete-Child $abandon
    $leaseClock=[Diagnostics.Stopwatch]::StartNew()
    while($leaseClock.Elapsed.TotalSeconds -lt 6){Sample-Lab;Start-Sleep -Milliseconds 100}
    $idleWaitMs=$leaseClock.Elapsed.TotalMilliseconds
    $probe=Start-Child -Label probe -Arguments @('probe',(Join-Path $outPath 'c'),$serverCert,$endpoint)
    $probeResult=Complete-Child $probe
    $faultResults=@()
    if($Catalog){
        $worker.Process.Kill();$worker.Process.WaitForExit()
        if($TwoProviders){$worker2.Process.Kill();$worker2.Process.WaitForExit()}
        foreach($name in 'a','b'){
            $fault=Start-Child -Label ('fault-'+$name) -Arguments @('fault',(Join-Path $outPath $name),$serverCert,$endpoint)
            $faultResults+=Complete-Child $fault
        }
    }
    'stop' | Set-Content $stopFile;$serverResult=Complete-Child $server
    if($serverResult.events.Count -ne 4 -or $serverResult.final_sessions -ne 0 -or $serverResult.final_kv_bytes -ne 0 -or $serverResult.stats.replayed -ne 2 -or $serverResult.stats.expired -lt 1 -or $serverResult.stats.tls_failures -lt 1){throw 'Incomplete server evidence.'}
    if($Catalog -and ($serverResult.failed_steps -ne 2 -or $serverResult.remote_calls -le 0 -or @($serverResult.events | Where-Object remote_calls -le 0).Count)){throw 'Remote experts unexercised.'}
    if($Catalog -and -not $TwoProviders -and $serverResult.remote_calls -ne (($serverResult.events | Measure-Object remote_calls -Sum).Sum + 2)){throw 'Worker loss did not reach exactly two remote attempts.'}
    if($ParallelExperts -and @($serverResult.events | Where-Object {$_.group_dispatch.groups -ne 16 -or $_.group_dispatch.parallel_groups -le 0}).Count){throw 'Parallel path unexercised.'}
    if($TwoProviders -and (@($serverResult.multi_workers).Count -ne 2 -or @($serverResult.multi_workers | Where-Object calls -le 0).Count)){throw 'Both remote providers must execute.'}
    $summary=@{two_providers=[bool]$TwoProviders;local_cache_mib=$LocalCacheMiB;worker_cache_mib=$WorkerCacheMiB;parallel_experts=[bool]$ParallelExperts;worker_failure_checks=$faultResults;expert_transport=$(if($Catalog){$ExpertTransport}else{'local'});schema='authenticated-session-trial-v1';scope='one Windows host; two authenticated control clients, shared CPU model and optional separate expert process, fixed two-step trace; loopback only';generation_wall_ms=$generationWall;sampled_combined_peak_working_set_bytes=$peak;resident_sample_interval_ms=100;idle_wait_ms=$idleWaitMs;clients=@($first,$second);capacity=$capacityResult;untrusted=$unknownResult;abandoned=$abandonedResult;probe=$probeResult;server=$serverResult;queue_timing_scope='after authenticated decode until serial backend dispatch';kernel_preemption=$false}
    $summary | ConvertTo-Json -Depth 50 | Set-Content (Join-Path $outPath 'summary.json');$summary | ConvertTo-Json -Depth 50
} finally {
    foreach($child in $children){if(-not $child.Process.HasExited){$child.Process.Kill();$child.Process.WaitForExit()};if($child.Out){$child.Out.GetAwaiter().GetResult() | Set-Content (Join-Path $outPath ($child.Label+'.stdout.txt'))};$child.Err.GetAwaiter().GetResult() | Set-Content (Join-Path $outPath ($child.Label+'.stderr.txt'));$child.Process.Dispose()}
}
