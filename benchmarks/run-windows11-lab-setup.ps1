[CmdletBinding()]
param([string]$ResumeManifestPath)
$ErrorActionPreference='Stop'
$identity=[Security.Principal.WindowsIdentity]::GetCurrent()
if (-not ([Security.Principal.WindowsPrincipal]::new($identity)).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { throw 'Elevation required.' }
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\.local-lab'))
$null=New-Item -ItemType Directory -Path $root -Force
$null=New-Item -ItemType Directory -Path (Join-Path $root 'media') -Force
$lockPath=Join-Path $root 'setup.lock'
$lock=[IO.File]::Open($lockPath,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
$reportPath=Join-Path $root 'setup-report.json'
$watch=[Diagnostics.Stopwatch]::StartNew()
$report=[ordered]@{ started_utc=[DateTime]::UtcNow.ToString('o'); status='downloading'; manifest=$null; phases=@(); error=$null }
function Save-Report { $report.elapsed_seconds=$watch.Elapsed.TotalSeconds; $report | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $reportPath -Encoding utf8 }
try {
    if ($ResumeManifestPath) {
        foreach ($name in 'setup-report.json','deployment.log') {
            $old=Join-Path $root $name
            if (Test-Path -LiteralPath $old) { Copy-Item -LiteralPath $old -Destination ($old+'.before-recovery-'+[DateTime]::UtcNow.ToString('yyyyMMddHHmmss')) }
        }
    }
    Save-Report
    $iso=Join-Path $root 'media\windows11-enterprise-eval-en-us.iso'
    $downloadWatch=[Diagnostics.Stopwatch]::StartNew()
    if (-not (Test-Path -LiteralPath $iso) -or (Get-Item -LiteralPath $iso).Length -ne 8225329152L) {
        & curl.exe --location --fail --retry 2 --continue-at - --silent --show-error --max-time 7200 --output $iso 'https://go.microsoft.com/fwlink/?LinkId=2382600&clcid=0x409&country=us&culture=en-us' 2> (Join-Path $root 'download.stderr')
        if ($LASTEXITCODE -ne 0) { throw "Official ISO download failed: curl exit $LASTEXITCODE" }
    }
    $report.phases+=@{ name='download'; seconds=$downloadWatch.Elapsed.TotalSeconds }
    $report.status='validating-and-provisioning'; Save-Report
    $pointer=Join-Path $root 'deployment-pointer.json'
    $deployArgs=@{ IsoPath=$iso; ResultPath=$pointer }
    if ($ResumeManifestPath) { $deployArgs.ResumeManifestPath=$ResumeManifestPath }
    & (Join-Path $PSScriptRoot 'deploy-windows11-lab.ps1') @deployArgs *> (Join-Path $root 'deployment.log')
    $report.manifest=(Get-Content -LiteralPath $pointer -Raw | ConvertFrom-Json).manifest
    $manifest=Get-Content -LiteralPath $report.manifest -Raw | ConvertFrom-Json
    $report.status='waiting-for-guest-setup'; Save-Report
    $sessions=@()
    try {
        foreach ($guest in $manifest.guests) {
            $credential=Import-Clixml -LiteralPath (Join-Path (Split-Path $report.manifest) $guest.credential_file)
            $readyWatch=[Diagnostics.Stopwatch]::StartNew(); $session=$null
            do {
                try { $session=New-PSSession -VMId ([guid]$guest.id) -Credential $credential -ErrorAction Stop }
                catch { Start-Sleep -Seconds 5 }
            } while (-not $session -and $readyWatch.Elapsed.TotalSeconds -lt 900)
            if (-not $session) { throw "Guest readiness deadline: $($guest.name)" }
            $sessions+=$session
            $info=Invoke-Command -Session $session -ScriptBlock {
                $ErrorActionPreference='Stop'
                # Exact installation answer file only, inside this disposable guest.
                $answer='C:\Windows\Panther\Unattend.xml'
                if (Test-Path -LiteralPath $answer) { Remove-Item -LiteralPath $answer }
                Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,BuildNumber
            }
            $report.phases+=@{ name='guest-ready'; guest=$guest.name; seconds=$readyWatch.Elapsed.TotalSeconds; os=@($info | Select-Object Caption,Version,BuildNumber) }
            Save-Report
        }
        $report.status='guests-ready-network-tests-pending'; Save-Report
    } finally { foreach ($session in $sessions) { Remove-PSSession $session } }
    & (Join-Path $PSScriptRoot 'test-hyperv-lab.ps1') -ManifestPath $report.manifest *> (Join-Path $root 'network-test.log')
    & (Join-Path $PSScriptRoot 'test-hyperv-lab-faults.ps1') -ManifestPath $report.manifest *> (Join-Path $root 'fault-test.log')
    $report.status='ready-network-tests-passed'; Save-Report
} catch {
    $report.status='failed'; $report.error=$_.Exception.Message; Save-Report
    throw
} finally {
    Save-Report
    $lock.Dispose()
    Remove-Item -LiteralPath $lockPath
}
