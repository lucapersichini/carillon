param([Parameter(Mandatory)][string]$ManifestPath,[ValidateRange(0,1)][int]$GuestIndex=0)
$ErrorActionPreference='Stop'
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\.local-lab'))
$file=(Get-Item -LiteralPath $ManifestPath).FullName; $lab=Split-Path $file
if ((Split-Path $lab) -ne $root) { throw 'Outside owned lab.' }
$manifest=Get-Content -LiteralPath $file -Raw | ConvertFrom-Json
$guest=$manifest.guests[$GuestIndex]; $vm=Get-VM -Id ([guid]$guest.id)
if ($vm.Name -ne $guest.name) { throw 'Guest ownership mismatch.' }
$credential=Import-Clixml -LiteralPath (Join-Path $lab $guest.credential_file)
$session=New-PSSession -VMId $vm.Id -Credential $credential
try {
    $result=Invoke-Command -Session $session -ScriptBlock {
        $ErrorActionPreference='Stop'
        $prefix='C:\MeshLab\diagnostic-'+[guid]::NewGuid().ToString('N').Substring(0,8)
        $p=Start-Process C:\MeshLab\mesh-peer.exe -ArgumentList '--help' -WindowStyle Hidden -PassThru -RedirectStandardOutput ($prefix+'.out') -RedirectStandardError ($prefix+'.err')
        $completed=$p.WaitForExit(10000)
        if (-not $completed) { $p.Kill(); $p.WaitForExit() }
        [pscustomobject]@{
            exit_code=$p.ExitCode
            watchdog_killed=(-not $completed)
            stdout=(Get-Content -LiteralPath ($prefix+'.out') -Raw)
            stderr=(Get-Content -LiteralPath ($prefix+'.err') -Raw)
            vcruntime140=(Test-Path C:\Windows\System32\vcruntime140.dll)
            vcruntime140_1=(Test-Path C:\Windows\System32\vcruntime140_1.dll)
            msvcp140=(Test-Path C:\Windows\System32\msvcp140.dll)
            binary_sha256=(Get-FileHash C:\MeshLab\mesh-peer.exe -Algorithm SHA256).Hash
            identity_files=@(Get-ChildItem C:\MeshLab\identity -ErrorAction SilentlyContinue | Select-Object Name,Length)
        }
    }
    $result | Select-Object exit_code,watchdog_killed,stdout,stderr,vcruntime140,vcruntime140_1,msvcp140,binary_sha256,identity_files | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $lab "guest$GuestIndex-runtime-diagnostic.json") -Encoding utf8
} finally { Remove-PSSession $session }
