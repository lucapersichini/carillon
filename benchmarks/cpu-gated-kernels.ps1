#requires -Version 7.0
param([Parameter(Mandatory)][string]$Source,[Parameter(Mandatory)][string]$Output,
    [ValidateRange(1,20)][int]$Rounds=6,[ValidateRange(1,100)][int]$Iterations=5,
    [switch]$SkipGeneration)
$ErrorActionPreference='Stop'
$repo=Split-Path $PSScriptRoot -Parent
$sourcePath=(Resolve-Path -LiteralPath $Source).Path
$outPath=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
$owned=[IO.Path]::GetFullPath((Join-Path $repo '.local-lab'))+[IO.Path]::DirectorySeparatorChar
if(-not $outPath.StartsWith($owned,[StringComparison]::OrdinalIgnoreCase) -or (Test-Path -LiteralPath $outPath)){throw 'Use a new output directory under ignored .local-lab.'}
$bin=Join-Path $repo 'target/release/examples'
foreach($name in 'cpu-kernel-bench.exe','compare-generation.exe'){if(-not(Test-Path -LiteralPath (Join-Path $bin $name))){throw 'Build both release examples first.'}}
$null=New-Item -ItemType Directory -Path $outPath
$summary=[ordered]@{schema='cpu-gated-campaign-v1';status='starting';source_commit=(& git -C $repo rev-parse HEAD);rounds=$Rounds;iterations=$Iterations;quantization='none; f32 execution of BF16-derived pretrained weights';os_file_cache_flushed=$false;external_rustflags_present=($null -ne $env:RUSTFLAGS);binaries=@(foreach($name in 'cpu-kernel-bench.exe','compare-generation.exe'){@{name=$name;sha256=(Get-FileHash -LiteralPath (Join-Path $bin $name) -Algorithm SHA256).Hash}});generation=@();error=$null}
function Save {$summary | ConvertTo-Json -Depth 30 | Set-Content -LiteralPath (Join-Path $outPath 'summary.json')}
function Run-Native([string]$Name,[string]$Label,[string[]]$Arguments){
    $info=[Diagnostics.ProcessStartInfo]::new();$info.FileName=Join-Path $bin $Name;$info.UseShellExecute=$false;$info.CreateNoWindow=$true;$info.RedirectStandardOutput=$true;$info.RedirectStandardError=$true
    foreach($arg in $Arguments){$info.ArgumentList.Add($arg)}
    $p=[Diagnostics.Process]::Start($info);$null=$p.Handle
    $stdout=$p.StandardOutput.ReadToEndAsync();$stderr=$p.StandardError.ReadToEndAsync();$watch=[Diagnostics.Stopwatch]::StartNew();$peak=0L
    try {
        while(-not $p.HasExited){if($watch.Elapsed.TotalSeconds -gt 600){throw 'Native benchmark watchdog.'};$p.Refresh();$peak=[Math]::Max($peak,$p.WorkingSet64);Start-Sleep -Milliseconds 100}
        $p.WaitForExit();$text=$stdout.GetAwaiter().GetResult();$errorText=$stderr.GetAwaiter().GetResult()
        $text | Set-Content -LiteralPath (Join-Path $outPath ($Label+'.json'))
        $errorText | Set-Content -LiteralPath (Join-Path $outPath ($Label+'.stderr'))
        if($p.ExitCode){throw ('Native check failed: '+$Label+'; inspect retained stderr.')}
        return [pscustomobject]@{text=$text;process_wall_ms=$watch.Elapsed.TotalMilliseconds;sampled_peak_working_set_bytes=$peak}
    } finally {if(-not $p.HasExited){$p.Kill();$p.WaitForExit()};$p.Dispose()}
}
try {
    Save
    $hot=Run-Native cpu-kernel-bench.exe hot @($sourcePath,"$Rounds","$Iterations")
    $records=@($hot.text -split "`n" | Where-Object {$_.Trim()} | ForEach-Object {$_ | ConvertFrom-Json})
    if($records[0].schema -ne 'gated-cpu-kernel-v1' -or $records[-1].kind -ne 'complete' -or -not $records[-1].all_numeric_checks_passed -or $records[-1].cases -ne 7 -or $records[-1].windows -ne 7*$Rounds*4){throw 'Incomplete hot-kernel evidence.'}
    $summary.hot=@{records=$records;process_wall_ms=$hot.process_wall_ms;sampled_peak_working_set_bytes=$hot.sampled_peak_working_set_bytes}
    $summary.status='hot-passed';Save
    if(-not $SkipGeneration){
        $i=0
        foreach($kernel in 'reference','matrix','matrix','reference'){
            $check=Run-Native compare-generation.exe ('generation-'+$i+'-'+$kernel) @($sourcePath,$kernel)
            $report=$check.text | ConvertFrom-Json
            if($report.schema -ne 'full-generation-check-v1' -or $report.expert_kernel -ne $kernel -or ($report.generated_ids -join ',') -ne '510,806,2181' -or $report.runs.Count -ne 2){throw 'Generation oracle incomplete.'}
            $summary.generation+=@{order=$i;kernel=$kernel;process_wall_ms=$check.process_wall_ms;sampled_peak_working_set_bytes=$check.sampled_peak_working_set_bytes;report=$report};Save;$i++
        }
    }
    $summary.status='passed';Save
}catch{$summary.status='failed';$summary.error=$_.Exception.Message;Save;throw}
