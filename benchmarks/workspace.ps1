param([ValidateRange(5,100)][int]$Iterations=20,[ValidateRange(3,9)][int]$Trials=5)
$ErrorActionPreference='Stop'
$repo=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$root=[IO.Path]::GetFullPath((Join-Path $repo ('target/workspace-'+[guid]::NewGuid().ToString('N'))))
New-Item -ItemType Directory -Path $root|Out-Null
$watch=[Diagnostics.Stopwatch]::StartNew()
$report=[ordered]@{format_version=1;utc=[DateTime]::UtcNow.ToString('o');source_head=(git -C $repo rev-parse HEAD);source_dirty=(@(git -C $repo status --porcelain).Count -gt 0);failed=$false;error=$null;iterations=$Iterations;trials=$Trials;rust=(& rustc --version);cpu=@(Get-CimInstance Win32_Processor|Select-Object Name,NumberOfCores,NumberOfLogicalProcessors);ram_bytes=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory;os=[Environment]::OSVersion.VersionString;storage=@(Get-PhysicalDisk|Select-Object FriendlyName,MediaType,BusType);builds=[Collections.Generic.List[object]]::new();runs=[Collections.Generic.List[object]]::new();limitations='Single caller, one affinity bit/BelowNormal; synthetic f32 resident weights,16experts/top2/seed42,8 precomputed varying inputs, candidate order rotates by trial/iteration. Three shapes, three backends, owned/workspace/fused. Timing executable has no allocation wrapper; a separate instrumented build counts successful Rust GlobalAlloc requests only, not native malloc/OS pages/RSS peaks. Model/validation/prewarm/JSON outside per-call times. Cache/thermal/power/background state uncontrolled. Not tensor batching, network, SSD, quantization or real model. Working-set samples cover whole process incl initialization, not hard memory enforcement.'}
function Build-Example([string]$kind,[bool]$instrumented){
    $log=Join-Path $root "$kind-build.log";$w=[Diagnostics.Stopwatch]::StartNew()
    $cargoArgs=@('build','--release','-p','mesh-engine','--example','workspace-bench','--offline')
    if($instrumented){$cargoArgs+=@('--features','bench-allocation-metrics')}else{$cargoArgs+='--no-default-features'}
    & cargo @cargoArgs *> $log
    $code=$LASTEXITCODE;$w.Stop()
    $report.builds.Add(@{kind=$kind;exit_code=$code;wall_ms=$w.Elapsed.TotalMilliseconds;log=(Get-Content -LiteralPath $log -Raw)})
    if($code -ne 0){throw 'Example build failed'}
    $binary=Join-Path $root "$kind.exe"
    Copy-Item -LiteralPath (Join-Path $repo 'target/release/examples/workspace-bench.exe') -Destination $binary
    $binary
}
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
$binaries=@()
try{
    $latency=Build-Example 'latency' $false;$binaries+=$latency
    $alloc=Build-Example 'allocations' $true;$binaries+=$alloc
    $report.binary_hashes=@{latency=(Get-FileHash -LiteralPath $latency).Hash;allocations=(Get-FileHash -LiteralPath $alloc).Hash}
    foreach($shape in @(@(32,128),@(256,1024),@(1024,4096))){
        foreach($kind in @('latency','allocations')){
            Write-Output "Running $kind $($shape[0])/$($shape[1])"
            $arguments=@('--input-size',$shape[0],'--hidden-size',$shape[1],'--iterations',$(if($kind -eq 'latency'){$Iterations}else{8}),'--trials',$(if($kind -eq 'latency'){$Trials}else{1}))
            $result=Run-Example $(if($kind -eq 'latency'){$latency}else{$alloc}) $arguments
            $report.runs.Add(@{kind=$kind;input_size=$shape[0];hidden_size=$shape[1];result=$result})
            if($result.exit_code -ne 0 -or $result.timed_out){throw "Example failed: $($result.stderr)"}
        }
    }
}catch{$report.failed=$true;$report.error=$_.ToString()}finally{
    foreach($binary in $binaries){
        $path=[IO.Path]::GetFullPath($binary)
        if((Split-Path $path -Parent) -ne $root -or (((Get-Item -LiteralPath $path -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0)){throw 'Refuse binary cleanup outside owned root'}
        Remove-Item -LiteralPath $path -Force
    }
    $report.copied_binaries_removed=(@($binaries|Where-Object {Test-Path -LiteralPath $_}).Count -eq 0)
    $watch.Stop();$report.harness_wall_ms=$watch.Elapsed.TotalMilliseconds
    $file=Join-Path $repo 'docs/benchmarks/workspace-results.json';$history=@()
    if(Test-Path -LiteralPath $file){$history=@((Get-Content -LiteralPath $file -Raw|ConvertFrom-Json).attempts)}
    @{format_version=1;attempts=@($history)+@($report)}|ConvertTo-Json -Depth 16|Set-Content -LiteralPath $file -Encoding utf8
    Write-Output "Evidence: $file"
}
if($report.failed){throw $report.error}
