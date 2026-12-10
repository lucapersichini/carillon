param([Parameter(Mandatory)][string]$ManifestPath)
$ErrorActionPreference='Stop'
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\.local-lab'))
$file=(Get-Item -LiteralPath $ManifestPath).FullName; $lab=Split-Path $file
if ((Split-Path $lab) -ne $root) { throw 'Not an owned lab.' }
$manifest=Get-Content -LiteralPath $file -Raw | ConvertFrom-Json
$repair=Get-Content -LiteralPath (Join-Path $lab 'winpe-repair-result.json') -Raw | ConvertFrom-Json
if ($repair.status -ne 'winpe-running' -or $repair.base_disk -ne $manifest.base_disk) { throw 'Not an active repair.' }
$vm=Get-VM -Id ([guid]$repair.repair_vm_id)
$expected=@($manifest.base_disk,(Join-Path $lab 'repair-answer.vhdx'))
$disks=@(Get-VMHardDiskDrive -VM $vm)
if ($vm.Name -ne ($manifest.id+'-Repair') -or $vm.State -ne 'Running' -or $disks.Count -ne 2 -or @($disks | Where-Object Path -NotIn $expected).Count -or @(Get-VMNetworkAdapter -VM $vm).Count) { throw 'Repair VM ownership/topology mismatch.' }
$computer=Get-CimInstance -Namespace root\virtualization\v2 -ClassName Msvm_ComputerSystem -Filter "Name='$($vm.Id)'"
$keyboard=Get-CimAssociatedInstance -InputObject $computer -Association Msvm_SystemDevice -ResultClassName Msvm_Keyboard
function Send-Key([string]$Method,[uint32]$Code) {
    $result=Invoke-CimMethod -InputObject $keyboard -MethodName $Method -Arguments @{keyCode=$Code}
    if ($result.ReturnValue -ne 0) { throw "Guest keyboard method failed: $Method" }
}
try { Send-Key PressKey 16; Send-Key PressKey 121 }
finally { Send-Key ReleaseKey 121; Send-Key ReleaseKey 16 }
Start-Sleep -Seconds 2
$command='for %d in (C D E F G H I J K L M N O P Q R S T U V W Y Z) do if exist %d:\mesh-repair.cmd call %d:\mesh-repair.cmd'
$result=Invoke-CimMethod -InputObject $keyboard -MethodName TypeText -Arguments @{asciiText=($command+"`r")}
if ($result.ReturnValue -ne 0) { throw 'Guest repair command injection failed.' }
