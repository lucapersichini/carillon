param([ValidateRange(1,3)][int]$Trials=3)
$ErrorActionPreference='Stop'
$repo=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$root=Join-Path $repo ('target/runtime-etw-'+[guid]::NewGuid().ToString('N'));New-Item -ItemType Directory -Path $root|Out-Null
$watch=[Diagnostics.Stopwatch]::StartNew()
$r=[ordered]@{utc=[DateTime]::UtcNow.ToString('o');source_head=(git -C $repo rev-parse HEAD);source_dirty=(@(git -C $repo status --porcelain).Count -gt 0);rust=(& rustc --version);cpu=@(Get-CimInstance Win32_Processor|Select-Object Name,NumberOfCores,NumberOfLogicalProcessors);ram_bytes=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory;os=[Environment]::OSVersion.VersionString;trials=$Trials;artifact_root=$root;runs=[Collections.Generic.List[object]]::new();failed=$false;error=$null;builds=[Collections.Generic.List[object]]::new()}
function Run-Example($exe,$arguments){
    $p=[Diagnostics.Process]::new();$w=[Diagnostics.Stopwatch]::StartNew();$peak=0L;$started=$false;$timedOut=$false
    $p.StartInfo.FileName=$exe;$p.StartInfo.Arguments=(@($arguments|ForEach-Object {'"'+[string]$_+'"'}) -join ' ')
    $p.StartInfo.UseShellExecute=$false;$p.StartInfo.CreateNoWindow=$true;$p.StartInfo.WindowStyle='Hidden';$p.StartInfo.RedirectStandardOutput=$true;$p.StartInfo.RedirectStandardError=$true
    try{
        $null=$p.Start();$started=$true;$out=$p.StandardOutput.ReadToEndAsync();$err=$p.StandardError.ReadToEndAsync()
        try{$p.PriorityClass='BelowNormal';$p.ProcessorAffinity=[IntPtr]1}catch{if(-not $p.HasExited){throw}}
        while(-not $p.WaitForExit(20)){
            try{$p.Refresh();if(-not $p.HasExited){$peak=[Math]::Max($peak,$p.WorkingSet64)}}catch{if(-not $p.HasExited){throw}}
            if($w.ElapsedMilliseconds -ge 180000){$timedOut=$true;$p.Kill();$p.WaitForExit();break}
        }
        $w.Stop();@{exit_code=$p.ExitCode;timed_out=$timedOut;wall_ms=$w.Elapsed.TotalMilliseconds;sampled_peak_working_set_bytes=$peak;stdout=$out.Result;stderr=$err.Result}
    }finally{if($started -and -not $p.HasExited){$p.Kill();$p.WaitForExit()};$p.Dispose()}
}


$r.source_sha256=@{};foreach($relative in @('apps/mesh-peer/src/telemetry.rs','apps/mesh-peer/src/lib.rs','apps/mesh-peer/src/batching.rs','apps/mesh-peer/src/main.rs','apps/mesh-peer/examples/runtime-etw-client.rs')){$r.source_sha256[$relative]=(Get-FileHash (Join-Path $repo $relative)).Hash}
$provider=$null;$providerStarted=$false;$created=$false;$session=$null
try {
    foreach($kind in @('baseline','feature')) {
        $w=[Diagnostics.Stopwatch]::StartNew();$buildArgs=@('build','-p','mesh-peer','--bin','mesh-peer','--example','runtime-etw-client','--release','--offline');if($kind -eq 'feature'){$buildArgs+=@('--features','windows-etw')}
        & cargo @buildArgs *> (Join-Path $root "$kind-build.log");$code=$LASTEXITCODE;$w.Stop();$r.builds.Add(@{kind=$kind;exit_code=$code;wall_ms=$w.Elapsed.TotalMilliseconds;log=(Get-Content (Join-Path $root "$kind-build.log") -Raw)})
        if($code -ne 0){throw 'Build failed'}
        Copy-Item -LiteralPath (Join-Path $repo 'target/release/mesh-peer.exe') -Destination (Join-Path $root "$kind.exe")
    }
    $client=Join-Path $repo 'target/release/examples/runtime-etw-client.exe'
    $r.hashes=@{baseline=(Get-FileHash (Join-Path $root 'baseline.exe')).Hash;feature=(Get-FileHash (Join-Path $root 'feature.exe')).Hash;client=(Get-FileHash $client).Hash}
    $modes=@('baseline','feature-off','registered','active-1','active-8','active-16')
    foreach($trial in 0..($Trials-1)) {foreach($offset in 0..5) {
        $mode=$modes[($offset+$trial)%6];$active=$mode.StartsWith('active-');$prefix="$trial-$mode"
        $run=[ordered]@{trial=$trial;mode=$mode};$r.runs.Add($run)
        try {
            if($active){
                $session='MeshMoE-Runtime-'+[guid]::NewGuid().ToString('N');$etl=Join-Path $root "$prefix.etl"
                $output=@(& logman create trace $session -o $etl -p '{91e04e56-ee7a-4204-9724-442563e0a509}' 0x3 4 -bs 64 -nb 2 8 -f bincirc -max 16 -ets 2>&1);$code=$LASTEXITCODE
                $run.session=@{name=$session;start_code=$code;start_output=$output -join "`n"}
                if($code -ne 0){throw 'ETW session start failed'};$created=$true
            }
            $exe=Join-Path $root $(if($mode -eq 'baseline'){'baseline.exe'}else{'feature.exe'})
            $arguments=@();if($mode -eq 'registered' -or $active){$arguments+='--etw';if($mode -ne 'active-16'){$arguments+=@('--etw-sample-every',$(if($mode -eq 'active-8'){8}else{1}))}}
            $arguments+=@('serve','127.0.0.1:0','1','all','42','--persistent','--expert-batches')
            $provider=[Diagnostics.Process]::new();$provider.StartInfo.FileName=$exe;$provider.StartInfo.Arguments=$arguments -join ' ';$provider.StartInfo.UseShellExecute=$false;$provider.StartInfo.CreateNoWindow=$true;$provider.StartInfo.WindowStyle='Hidden';$provider.StartInfo.RedirectStandardOutput=$true;$provider.StartInfo.RedirectStandardError=$true
            $null=$provider.Start();$providerStarted=$true;$provider.PriorityClass='BelowNormal';$provider.ProcessorAffinity=[IntPtr]1
            $stderr=$provider.StandardError.ReadToEndAsync();$ready=$provider.StandardOutput.ReadLineAsync();if(-not $ready.Wait(10000)){throw 'Provider readiness timeout'}
            if($ready.Result -notmatch '^READY (127\.0\.0\.1:\d+)$'){throw 'Invalid readiness'};$address=$Matches[1];$remaining=$provider.StandardOutput.ReadToEndAsync()
            $run.client=Run-Example $client @($address)
            if($run.client.exit_code -ne 0 -or $run.client.timed_out){throw "Probe failed: $($run.client.stderr)"}
            $run.provider_forced_stop=-not $provider.WaitForExit(5000)
            if($run.provider_forced_stop){$provider.Kill();$provider.WaitForExit()}
            $run.provider=@{exit_code=$provider.ExitCode;stdout=$remaining.Result;stderr=$stderr.Result;exited=$provider.HasExited}
            if($run.provider.exit_code -ne 0 -or $run.provider_forced_stop){throw 'Provider did not stop cleanly'}
        } finally {
            if($null -ne $provider){if($providerStarted -and -not $provider.HasExited){$provider.Kill();$provider.WaitForExit()};$provider.Dispose();$provider=$null;$providerStarted=$false}
            if($created){
                $output=@(& logman stop $session -ets 2>&1);$code=$LASTEXITCODE;$run.session.stop_code=$code;$run.session.stop_output=$output -join "`n"
                if($code -ne 0){throw 'ETW stop failed'};$created=$false
                $run.session.etl_bytes=(Get-Item $etl).Length;$run.session.etl_sha256=(Get-FileHash $etl).Hash
                $xml=Join-Path $root "$prefix.xml";$summary=Join-Path $root "$prefix-summary.txt"
                $output=@(& tracerpt $etl -o $xml -of XML -summary $summary -y 2>&1);$run.session.decode_code=$LASTEXITCODE;$run.session.decode_output=$output -join "`n";$run.session.xml=$xml;$run.session.summary=Get-Content $summary -Raw
            }
        }
    }}
} catch {$r.failed=$true;$r.error=$_.ToString()} finally {
    if($created){$null=& logman stop $session -ets 2>&1;$r.emergency_stop_code=$LASTEXITCODE}
    foreach($name in @('baseline.exe','feature.exe')){$path=Join-Path $root $name;if(Test-Path -LiteralPath $path){if([IO.Path]::GetFullPath((Split-Path $path -Parent)) -ne [IO.Path]::GetFullPath($root)){throw 'Unsafe cleanup target'};Remove-Item -LiteralPath $path -Force}}
    $watch.Stop();$r.harness_wall_ms=$watch.Elapsed.TotalMilliseconds
    $file=Join-Path $repo 'docs/benchmarks/runtime-etw-results.json';$history=@();if(Test-Path $file){$history=@((Get-Content $file -Raw|ConvertFrom-Json).attempts)}
    @{format_version=1;attempts=@($history)+@($r)}|ConvertTo-Json -Depth 14|Set-Content -LiteralPath $file -Encoding utf8
    Write-Output "Evidence: $file"
}
if($r.failed){throw $r.error}
