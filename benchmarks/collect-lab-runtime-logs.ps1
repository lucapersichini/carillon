param([Parameter(Mandatory)][string]$ManifestPath)
$ErrorActionPreference='Stop'
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\.local-lab'))
$file=(Get-Item -LiteralPath $ManifestPath).FullName; $lab=Split-Path $file
if ((Split-Path $lab) -ne $root) { throw 'Outside owned lab.' }
$manifest=Get-Content -LiteralPath $file -Raw | ConvertFrom-Json
foreach ($guest in $manifest.guests) {
    $vm=Get-VM -Id ([guid]$guest.id)
    if ($vm.Name -ne $guest.name) { throw 'Guest ownership mismatch.' }
    $credential=Import-Clixml -LiteralPath (Join-Path $lab $guest.credential_file)
    $session=New-PSSession -VMId $vm.Id -Credential $credential
    try {
        $logs=Invoke-Command -Session $session -ScriptBlock {
            Get-ChildItem -LiteralPath C:\MeshLab -File | Where-Object Name -Match '^(tls|persistent-tls|quic)-(server|client)\.(err|out|jsonl)$' | Select-Object Name,FullName
        }
        foreach ($log in $logs) { Copy-Item -LiteralPath $log.FullName -Destination (Join-Path $lab ($guest.name+'-'+$log.Name)) -FromSession $session }
    } finally { Remove-PSSession $session }
}
