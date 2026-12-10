param([ValidateRange(1,3)][int]$Pairs=3)
$ErrorActionPreference='Stop'
$repo=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$root=Join-Path $repo ('target/etw-'+[guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $root|Out-Null
$watch=[Diagnostics.Stopwatch]::StartNew()
$r=[ordered]@{format_version=1;utc=[DateTime]::UtcNow.ToString('o');source_head=(git -C $repo rev-parse HEAD);source_dirty=(@(git -C $repo status --porcelain).Count -gt 0);rust=(& rustc --version);cpu=@(Get-CimInstance Win32_Processor|Select-Object Name,NumberOfCores,NumberOfLogicalProcessors);ram_bytes=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory;os=[Environment]::OSVersion.VersionString;administrator=([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator);pairs=$Pairs;runs=[Collections.Generic.List[object]]::new();sessions=[Collections.Generic.List[object]]::new();failed=$false;error=$null}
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

$session=$null;$created=$false;$activeAvailable=$true
try {
    $build=[Diagnostics.Stopwatch]::StartNew()
    & cargo build -p mesh-peer --example etw-bench --release --offline *> (Join-Path $root 'build.log')
    $code=$LASTEXITCODE;$build.Stop();$r.build=@{exit_code=$code;wall_ms=$build.Elapsed.TotalMilliseconds;log=(Get-Content (Join-Path $root 'build.log') -Raw)}
    if($code -ne 0){throw 'ETW example build failed'}
    $exe=Join-Path $repo 'target/release/examples/etw-bench.exe'
    $r.binary_sha256=(Get-FileHash -LiteralPath $exe).Hash
    foreach($pair in 0..($Pairs-1)) {
        $order=@('disabled','enabled');if($pair%2 -eq 1){$order=@('enabled','disabled')}
        foreach($mode in $order) {
            if($mode -eq 'enabled' -and -not $activeAvailable){continue}
            $etl=Join-Path $root "pair-$pair.etl"
            if($mode -eq 'enabled') {
                $session='MeshMoE-ETW-'+[guid]::NewGuid().ToString('N')
                $log=@(& logman create trace $session -o $etl -p '{f3b7288f-637b-4623-94a9-523cf7f8d3be}' 0x1 4 -bs 64 -nb 2 8 -f bincirc -max 16 -ets 2>&1)
                $startCode=$LASTEXITCODE
                $s=[ordered]@{name=$session;pair=$pair;start_code=$startCode;start_output=($log -join "`n");stopped=$false}
                $r.sessions.Add($s)
                if($startCode -ne 0){$activeAvailable=$false;continue}
                $created=$true
            }
            try {
                $result=Run-Example $exe @($mode,(Join-Path $root "pair-$pair-$mode.log"))
                $r.runs.Add(@{pair=$pair;mode=$mode;result=$result})
                if($result.exit_code -ne 0 -or $result.timed_out){throw "ETW example failed: $($result.stderr)"}
            } finally {
                if($created) {
                    $stop=@(& logman stop $session -ets 2>&1);$stopCode=$LASTEXITCODE
                    $s.stop_code=$stopCode;$s.stop_output=$stop -join "`n";$s.stopped=($stopCode -eq 0)
                    if($stopCode -ne 0){throw 'Owned ETW session stop failed'}
                    $created=$false
                    $s.etl_bytes=(Get-Item -LiteralPath $etl).Length;$s.etl_sha256=(Get-FileHash -LiteralPath $etl).Hash
                    $xml=Join-Path $root "pair-$pair.xml";$summary=Join-Path $root "pair-$pair-summary.txt"
                    $decode=@(& tracerpt $etl -o $xml -of XML -summary $summary -y 2>&1);$s.decode_code=$LASTEXITCODE;$s.decode_output=$decode -join "`n"
                    if($s.decode_code -eq 0){$s.summary=Get-Content -LiteralPath $summary -Raw;$s.decoded_xml=$xml}
                }
            }
        }
    }
    $r.active_capture_available=$activeAvailable
} catch {$r.failed=$true;$r.error=$_.ToString()} finally {
    if($created){$null=& logman stop $session -ets 2>&1;$r.emergency_stop_code=$LASTEXITCODE}
    $watch.Stop();$r.harness_wall_ms=$watch.Elapsed.TotalMilliseconds
    $r.artifact_root=$root
    $file=Join-Path $repo 'docs/benchmarks/etw-results.json';$history=@()
    if(Test-Path -LiteralPath $file){$history=@((Get-Content -LiteralPath $file -Raw|ConvertFrom-Json).attempts)}
    @{format_version=1;attempts=@($history)+@($r)}|ConvertTo-Json -Depth 14|Set-Content -LiteralPath $file -Encoding utf8
    Write-Output "Evidence: $file"
}
if($r.failed){throw $r.error}
