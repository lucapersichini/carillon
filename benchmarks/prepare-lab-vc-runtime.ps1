param([Parameter(Mandatory)][string]$ManifestPath,[Parameter(Mandatory)][string]$PackagePath)
$ErrorActionPreference='Stop'
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\.local-lab'))
$file=(Get-Item -LiteralPath $ManifestPath).FullName; $lab=Split-Path $file
if ((Split-Path $lab) -ne $root) { throw 'Outside owned lab.' }
$manifest=Get-Content -LiteralPath $file -Raw | ConvertFrom-Json
$package=(Get-Item -LiteralPath $PackagePath).FullName
$signature=Get-AuthenticodeSignature -LiteralPath $package
if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch 'O=Microsoft Corporation(?:,|$)') { throw 'Valid Microsoft package signature required.' }
$hash=(Get-FileHash -LiteralPath $package -Algorithm SHA256).Hash
$report=[ordered]@{ source='https://aka.ms/vc14/vc_redist.x64.exe'; package_sha256=$hash; package_version=(Get-Item -LiteralPath $package).VersionInfo.FileVersion; host_installed=$false; guests=@() }
if (Test-Path -LiteralPath (Join-Path $lab 'vc-runtime-install.json')) { Copy-Item -LiteralPath (Join-Path $lab 'vc-runtime-install.json') -Destination (Join-Path $lab ('vc-runtime-before-resume-'+[DateTime]::UtcNow.ToString('yyyyMMddHHmmss')+'.json')) }
foreach ($guest in $manifest.guests) {
    $vm=Get-VM -Id ([guid]$guest.id)
    if ($vm.Name -ne $guest.name) { throw 'Guest ownership mismatch.' }
    $credential=Import-Clixml -LiteralPath (Join-Path $lab $guest.credential_file)
    $session=New-PSSession -VMId $vm.Id -Credential $credential
    try {
        Invoke-Command -Session $session -ScriptBlock { if (-not (Test-Path -LiteralPath C:\MeshLab)) { $null=New-Item -ItemType Directory -Path C:\MeshLab } }
        Copy-Item -LiteralPath $package -Destination C:\MeshLab\vc_redist.x64.exe -ToSession $session
        $result=Invoke-Command -Session $session -ArgumentList $hash,$report.package_version -ScriptBlock {
            param($hash,$requiredVersion)
            $ErrorActionPreference='Stop'
            if ((Get-FileHash C:\MeshLab\vc_redist.x64.exe -Algorithm SHA256).Hash -ne $hash) { throw 'Guest installer hash mismatch.' }
            $watch=[Diagnostics.Stopwatch]::StartNew()
            if (Test-Path C:\Windows\System32\vcruntime140.dll) {
                $version=(Get-Item C:\Windows\System32\vcruntime140.dll).VersionInfo.FileVersion
                if ([version]($version.Split(' ')[0]) -ge [version]($requiredVersion.Split(' ')[0])) {
                    return [pscustomobject]@{ exit_code=$null; already_present=$true; reboot_required=$false; elapsed_ms=$watch.Elapsed.TotalMilliseconds; vcruntime140_version=$version }
                }
            }
            $p=Start-Process C:\MeshLab\vc_redist.x64.exe -ArgumentList '/install /quiet /norestart /log C:\MeshLab\vc-redist-install.log' -WindowStyle Hidden -Wait -PassThru
            if ($null -eq $p.ExitCode -or $p.ExitCode -notin @(0,3010)) { throw "VC runtime installer failed: $($p.ExitCode)" }
            if (-not (Test-Path C:\Windows\System32\vcruntime140.dll)) { throw 'Required runtime DLL still absent.' }
            [pscustomobject]@{ exit_code=$p.ExitCode; already_present=$false; reboot_required=($p.ExitCode -eq 3010); elapsed_ms=$watch.Elapsed.TotalMilliseconds; vcruntime140_version=(Get-Item C:\Windows\System32\vcruntime140.dll).VersionInfo.FileVersion }
        }
        $report.guests+=@{ guest=$guest.name; result=$result | Select-Object exit_code,already_present,reboot_required,elapsed_ms,vcruntime140_version }
        $report | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath (Join-Path $lab 'vc-runtime-install.json') -Encoding utf8
        if ($result.reboot_required) { throw 'Guest runtime installed but reboot required before tests.' }
    } finally { Remove-PSSession $session }
}
