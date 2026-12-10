[CmdletBinding()]
param()
$ErrorActionPreference='Stop'
$url='https://software-static.download.prss.microsoft.com/dbazure/26300.9457.260913-1737.26h2_ge_release_svc_refresh_CLIENTENTERPRISEEVAL_OEMRET_x64FRE_en-us.iso'
$size=8225329152L
$hash='BC3F24086EBADC94489066B5AD78089E2CF5C3491E90E790BB81A2B199C10E38'
$media=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\.local-lab\media'))
$null=New-Item -ItemType Directory -Path $media -Force
$output=Join-Path $media 'windows11-enterprise-eval-en-us.iso'
if ((Test-Path -LiteralPath $output) -and (Get-Item -LiteralPath $output).Length -eq $size) {
    if ((Get-FileHash -LiteralPath $output -Algorithm SHA256).Hash -ne $hash) { throw 'Existing ISO hash mismatch.' }
    Write-Output 'Existing official ISO verified.'; return
}
$work=Join-Path $media ('download-'+[guid]::NewGuid().ToString('N'))
$null=New-Item -ItemType Directory -Path $work
$parts=@(); $jobs=@(); $prefix=0L
if (Test-Path -LiteralPath $output) {
    $prefix=(Get-Item -LiteralPath $output).Length
    if ($prefix -ge $size) { throw 'Unexpected existing ISO size.' }
    $first=Join-Path $work 'prefix.bin'
    Move-Item -LiteralPath $output -Destination $first
    $parts+= $first
}
$watch=[Diagnostics.Stopwatch]::StartNew()
try {
    $chunk=[long][Math]::Ceiling(($size-$prefix)/4.0)
    for ($i=0; $i -lt 4; $i++) {
        $start=$prefix+$i*$chunk; $end=[Math]::Min($size-1,$start+$chunk-1)
        if ($start -gt $end) { continue }
        $part=Join-Path $work "$i.bin"; $headers=Join-Path $work "$i.headers"
        $arguments="--location --fail --silent --show-error --retry 2 --max-time 1800 --range $start-$end --dump-header `"$headers`" --output `"$part`" `"$url`""
        $process=Start-Process curl.exe -ArgumentList $arguments -WindowStyle Hidden -PassThru -RedirectStandardError (Join-Path $work "$i.stderr")
        $jobs+= [pscustomobject]@{ process=$process; path=$part; headers=$headers; start=$start; end=$end }
        $parts+=$part
    }
    foreach ($job in $jobs) {
        $job.process.WaitForExit()
        if ($job.process.ExitCode -ne 0) { throw "Range download failed: $($job.path)" }
        if ((Get-Item -LiteralPath $job.path).Length -ne ($job.end-$job.start+1)) { throw 'Range length mismatch.' }
        $expected="Content-Range: bytes $($job.start)-$($job.end)/$size"
        if (-not (Get-Content -LiteralPath $job.headers | Where-Object { $_.Trim() -ieq $expected })) { throw 'Server did not confirm the requested byte range.' }
    }
    $destination=[IO.File]::Open($output,[IO.FileMode]::CreateNew)
    try {
        foreach ($part in $parts) {
            $source=[IO.File]::OpenRead($part)
            try { $source.CopyTo($destination) } finally { $source.Dispose() }
        }
    } finally { $destination.Dispose() }
    if ((Get-Item -LiteralPath $output).Length -ne $size -or (Get-FileHash -LiteralPath $output -Algorithm SHA256).Hash -ne $hash) { throw 'Final ISO integrity/authenticity check failed; fragments retained.' }
    # Non-recursive deletion of exact files created/moved by this invocation only.
    foreach ($part in $parts) {
        if (-not ([IO.Path]::GetFullPath($part)).StartsWith($work+'\',[StringComparison]::OrdinalIgnoreCase)) { throw 'Unexpected fragment path.' }
        Remove-Item -LiteralPath $part
    }
    [ordered]@{ source=$url; bytes=$size; sha256=$hash; reused_prefix_bytes=$prefix; seconds=$watch.Elapsed.TotalSeconds; connections=4 } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $media 'download-result.json') -Encoding utf8
    Write-Output "Official ISO verified: $output"
} finally {
    foreach ($job in $jobs) { if (-not $job.process.HasExited) { $job.process.Kill() } }
}
