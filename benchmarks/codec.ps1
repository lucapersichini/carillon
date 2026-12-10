param()
$ErrorActionPreference='Stop'
$repo=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$root=[IO.Path]::GetFullPath((Join-Path $repo ('target/codec-'+[guid]::NewGuid().ToString('N'))))
New-Item -ItemType Directory -Path $root|Out-Null
$watch=[Diagnostics.Stopwatch]::StartNew()
$report=[ordered]@{format_version=1;utc=[DateTime]::UtcNow.ToString('o');source_head=(git -C $repo rev-parse HEAD);source_dirty=(@(git -C $repo status --porcelain).Count -gt 0);failed=$false;error=$null;iterations=40;trials=5;rust=(& rustc --version);cpu=@(Get-CimInstance Win32_Processor|Select-Object Name,NumberOfCores,NumberOfLogicalProcessors);ram_bytes=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory;os=[Environment]::OSVersion.VersionString;storage=@(Get-PhysicalDisk|Select-Object FriendlyName,MediaType,BusType);builds=[Collections.Generic.List[object]]::new();runs=[Collections.Generic.List[object]]::new();limitations='CPU-only v2 codec microbenchmark, no network/TLS/inference.3sizes32/1024/32768,3message kinds,5candidates. Timing5trials*40iterations, allocation1*8; output buffered. Single affinity bit/BelowNormal, uncontrolled frequency/background state. GlobalAlloc only, not live/peak memory. RSS covers entire process.'}
function Build-Example([string]$kind,[bool]$instrumented){
    $log=Join-Path $root "$kind-build.log";$w=[Diagnostics.Stopwatch]::StartNew()
    $cargoArgs=@('build','--release','-p','mesh-protocol','--example','codec-bench','--offline')
    if($instrumented){$cargoArgs+=@('--features','bench-allocation-metrics')}else{$cargoArgs+='--no-default-features'}
    & cargo @cargoArgs *> $log
    $code=$LASTEXITCODE;$w.Stop()
    $report.builds.Add(@{kind=$kind;exit_code=$code;wall_ms=$w.Elapsed.TotalMilliseconds;log=(Get-Content -LiteralPath $log -Raw)})
    if($code -ne 0){throw 'Example build failed'}
    $binary=Join-Path $root "$kind.exe"
    Copy-Item -LiteralPath (Join-Path $repo 'target/release/examples/codec-bench.exe') -Destination $binary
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
    foreach($kind in @('latency','allocations')){
        Write-Output "Running codec $kind"
        $result=Run-Example $(if($kind -eq 'latency'){$latency}else{$alloc}) @()
        $report.runs.Add(@{kind=$kind;result=$result})
        if($result.exit_code -ne 0 -or $result.timed_out){throw "Example failed: $($result.stderr)"}
    }
}catch{$report.failed=$true;$report.error=$_.ToString()}finally{
    foreach($binary in $binaries){
        $path=[IO.Path]::GetFullPath($binary)
        if((Split-Path $path -Parent) -ne $root -or (((Get-Item -LiteralPath $path -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0)){throw 'Refuse binary cleanup outside owned root'}
        Remove-Item -LiteralPath $path -Force
    }
    $report.copied_binaries_removed=(@($binaries|Where-Object {Test-Path -LiteralPath $_}).Count -eq 0)
    $watch.Stop();$report.harness_wall_ms=$watch.Elapsed.TotalMilliseconds
    $file=Join-Path $repo 'docs/benchmarks/codec-results.json';$history=@()
    if(Test-Path -LiteralPath $file){$history=@((Get-Content -LiteralPath $file -Raw|ConvertFrom-Json).attempts)}
    @{format_version=1;attempts=@($history)+@($report)}|ConvertTo-Json -Depth 16|Set-Content -LiteralPath $file -Encoding utf8
    Write-Output "Evidence: $file"
}
if($report.failed){throw $report.error}

