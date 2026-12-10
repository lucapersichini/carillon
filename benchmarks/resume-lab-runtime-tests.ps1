param([Parameter(Mandatory)][string]$ManifestPath,[switch]$FaultsOnly)
$ErrorActionPreference='Stop'
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\.local-lab'))
$file=(Get-Item -LiteralPath $ManifestPath).FullName
if ((Split-Path (Split-Path $file)) -ne $root) { throw 'Outside owned lab.' }
$lockPath=Join-Path $root 'setup.lock'
$lock=[IO.File]::Open($lockPath,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
$reportPath=Join-Path $root 'setup-report.json'
$old=Get-Content -LiteralPath $reportPath -Raw | ConvertFrom-Json
if ($old.status -ne 'failed') { $lock.Dispose(); Remove-Item -LiteralPath $lockPath; throw 'Resume requires a stopped failed setup.' }
Copy-Item -LiteralPath $reportPath -Destination ($reportPath+'.before-runtime-'+[DateTime]::UtcNow.ToString('yyyyMMddHHmmss'))
$watch=[Diagnostics.Stopwatch]::StartNew()
$report=[ordered]@{ status='installing-guest-vc-runtime'; manifest=$file; process_id=$PID; error=$null }
function Save-Resume { $report.elapsed_seconds=$watch.Elapsed.TotalSeconds; $report | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $reportPath -Encoding utf8 }
try {
    Save-Resume
    if (-not $FaultsOnly) {
    & (Join-Path $PSScriptRoot 'prepare-lab-vc-runtime.ps1') -ManifestPath $file -PackagePath (Join-Path $root 'media\vc_redist.x64.exe') *> (Join-Path $root 'vc-runtime-install.log')
    $report.status='running-guest-network-tests'; Save-Resume
    & (Join-Path $PSScriptRoot 'test-hyperv-lab.ps1') -ManifestPath $file -ResumeExistingSetup *> (Join-Path $root 'network-test-resumed.log')
    }
    $report.status='running-guest-fault-tests'; Save-Resume
    & (Join-Path $PSScriptRoot 'test-hyperv-lab-faults.ps1') -ManifestPath $file *> (Join-Path $root 'fault-test.log')
    $report.status='ready-network-and-fault-tests-passed'; Save-Resume
} catch { $report.status='failed'; $report.error=$_.Exception.Message; Save-Resume; throw }
finally { $lock.Dispose(); Remove-Item -LiteralPath $lockPath }
