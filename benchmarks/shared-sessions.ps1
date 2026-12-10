#requires -Version 7.0
param(
    [Parameter(Mandatory)][string]$Source,
    [Parameter(Mandatory)][string]$Output,
    [ValidateRange(1,4)][int]$Trials=2
)
$ErrorActionPreference='Stop'
$repo=Split-Path $PSScriptRoot -Parent
$binary=Join-Path $repo 'target/release/examples/shared-sessions.exe'
if (-not (Test-Path -LiteralPath $binary)) {throw 'Build shared-sessions release example first.'}
$sourcePath=(Resolve-Path -LiteralPath $Source).Path
$outPath=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
$privateRoot=[IO.Path]::GetFullPath((Join-Path $repo '.local-lab'))+[IO.Path]::DirectorySeparatorChar
if (-not $outPath.StartsWith($privateRoot,[StringComparison]::OrdinalIgnoreCase) -or (Test-Path -LiteralPath $outPath)) {throw 'Output must be a new directory within ignored .local-lab.'}
New-Item -ItemType Directory -Path $outPath | Out-Null
$cases=@(@{mode='shared';users=1;label='baseline-before'})
for ($trial=0;$trial -lt $Trials;$trial++) {
    $order=if($trial%2 -eq 0){@('isolated','shared')}else{@('shared','isolated')}
    foreach($mode in $order){$cases+=@{mode=$mode;users=2;label=($mode+'-'+$trial)}}
}
$cases+=@{mode='shared';users=1;label='baseline-after'}
$results=@()
foreach($case in $cases) {
    $info=[Diagnostics.ProcessStartInfo]::new()
    $info.FileName=$binary;$info.UseShellExecute=$false;$info.CreateNoWindow=$true
    $info.RedirectStandardOutput=$true;$info.RedirectStandardError=$true
    foreach($argument in @($sourcePath,$case.mode,[string]$case.users)){$info.ArgumentList.Add($argument)}
    $watch=[Diagnostics.Stopwatch]::StartNew();$process=[Diagnostics.Process]::Start($info)
    $stdout=$process.StandardOutput.ReadToEndAsync();$stderr=$process.StandardError.ReadToEndAsync()
    $peak=0L
    try {
        while(-not $process.HasExited) {
            if($watch.Elapsed.TotalSeconds -gt 180){throw 'Trial exceeded 180 seconds.'}
            $process.Refresh();$peak=[Math]::Max($peak,$process.WorkingSet64)
            Start-Sleep -Milliseconds 100
        }
        $wall=$watch.Elapsed.TotalMilliseconds
        $text=$stdout.GetAwaiter().GetResult();$errors=$stderr.GetAwaiter().GetResult()
        $text | Set-Content (Join-Path $outPath ($case.label+'.json'))
        $errors | Set-Content (Join-Path $outPath ($case.label+'.stderr.txt'))
        if($process.ExitCode){throw ('Failed trial '+$case.label+'; retained output.')}
        $report=$text | ConvertFrom-Json
        if($report.users -ne $case.users -or $report.mode -ne $case.mode){throw 'Unexpected trial identity.'}
        $results+=@{label=$case.label;process_wall_ms=$wall;sampled_peak_working_set_bytes=$peak;report=$report}
    } finally {
        if(-not $process.HasExited){$process.Kill();$process.WaitForExit()}
        $stdout.GetAwaiter().GetResult() | Set-Content (Join-Path $outPath ($case.label+'.stdout.txt'))
        $stderr.GetAwaiter().GetResult() | Set-Content (Join-Path $outPath ($case.label+'.stderr.txt'))
        $process.Dispose()
    }
}
$summary=@{schema='shared-session-trials-v1';scope='Windows CPU, fresh processes, local fixed two-step trace, serial token-round-robin';resident_sample_interval_ms=100;trials=$results;rotation='isolated/shared then shared/isolated; singleton before/after';controlled_page_cache=$false;queue_wait_scope='ready token until its explicit serial turn, including coordinator work';os_memory_limit_enforced=$false}
$summary | ConvertTo-Json -Depth 50 | Set-Content (Join-Path $outPath 'summary.json')
$summary | ConvertTo-Json -Depth 50
