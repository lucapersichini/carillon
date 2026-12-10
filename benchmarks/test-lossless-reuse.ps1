param(
    [Parameter(Mandatory)][string]$OutputDirectory,
    [ValidateRange(1, 600)][int]$TimeoutSeconds = 180,
    [switch]$Smoke
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$binary = Join-Path $root 'target/release/examples/lossless-reuse-bench.exe'
if (-not (Test-Path -LiteralPath $binary)) { throw 'Build lossless-reuse-bench first.' }
$directory = [IO.Path]::GetFullPath($OutputDirectory)
if (Test-Path -LiteralPath $directory) { throw 'Use a new output directory; prior evidence is preserved.' }
New-Item -ItemType Directory -Path $directory | Out-Null
$stdout = Join-Path $directory 'results.json'
$stderr = Join-Path $directory 'stderr.log'
$self = [Diagnostics.Process]::GetCurrentProcess()
$previousAffinity = $self.ProcessorAffinity
$peak = 0L
$process = $null
$clock = [Diagnostics.Stopwatch]::StartNew()
try {
    # Only this launcher and its child are restricted. Host scheduling settings
    # and every unrelated process remain untouched. Restore in finally.
    $self.ProcessorAffinity = [IntPtr]1
    $options = @{
        FilePath = $binary; WorkingDirectory = $root; WindowStyle = 'Hidden'
        RedirectStandardOutput = $stdout; RedirectStandardError = $stderr; PassThru = $true
    }
    if ($Smoke) { $options.ArgumentList = @('--smoke') }
    $process = Start-Process @options
    while (-not $process.WaitForExit(250)) {
        $process.Refresh()
        $peak = [Math]::Max($peak, $process.PeakWorkingSet64)
        if ($clock.Elapsed.TotalSeconds -gt $TimeoutSeconds) {
            $process.Kill()
            $process.WaitForExit()
            throw 'Owned benchmark exceeded its deadline; retained partial files.'
        }
    }
    $process.WaitForExit()
    $result = @{
        exit_code = $process.ExitCode; supervisor_seconds = $clock.Elapsed.TotalSeconds
        observed_peak_working_set_bytes = $peak; affinity_mask = 1; polling_ms = 250
        smoke = [bool]$Smoke; binary_sha256 = (Get-FileHash -LiteralPath $binary -Algorithm SHA256).Hash.ToLowerInvariant()
    }
    $result | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $directory 'supervisor.json')
    $report = Get-Content -LiteralPath $stdout -Raw | ConvertFrom-Json
    $main = Get-Content -LiteralPath (Join-Path $root 'crates/mesh-model/examples/lossless-reuse-bench.rs') -Raw
    $simd = Get-Content -LiteralPath (Join-Path $root 'crates/mesh-model/examples/stack_support/lossless_simd.rs') -Raw
    $source = ($main + "`n" + $simd).Replace("`r`n", "`n")
    $sha = [Security.Cryptography.SHA256]::Create()
    try { $fingerprint = [BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($source))).Replace('-', '').ToLowerInvariant() }
    finally { $sha.Dispose() }
    if ($fingerprint -ne $report.source_sha256) { throw 'Binary/source fingerprint mismatch; rebuild before measuring.' }
    if ($report.schema -ne 'mesh-authored-lossless-reuse-v1') { throw 'Unexpected result schema.' }
    if (($process.ExitCode -eq 0) -ne [bool]$report.accuracy_passed) { throw 'Exit code/numerical result disagree.' }
    $result | ConvertTo-Json
    if ($process.ExitCode -ne 0) { throw 'Numerical checks failed; complete timings and failures are retained.' }
}
finally {
    if ($null -ne $process -and -not $process.HasExited) { $process.Kill(); $process.WaitForExit() }
    $self.ProcessorAffinity = $previousAffinity
}
