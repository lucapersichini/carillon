[CmdletBinding()]
param([Parameter(Mandatory)][string]$ManifestPath,[switch]$ResumeExistingRepair)
$ErrorActionPreference='Stop'
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\.local-lab'))
$manifestFile=(Get-Item -LiteralPath $ManifestPath).FullName
$lab=Split-Path $manifestFile; $id=Split-Path $lab -Leaf
$identity=[Security.Principal.WindowsIdentity]::GetCurrent()
if (-not ([Security.Principal.WindowsPrincipal]::new($identity)).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { throw 'Elevation required.' }
if ((Split-Path $lab) -ne $root -or $id -notmatch '^MeshMoE-W11-[0-9a-f]{8}$') { throw 'Not an owned lab path.' }
$manifest=Get-Content -LiteralPath $manifestFile -Raw | ConvertFrom-Json
if ($manifest.id -ne $id -or $manifest.owner_sid -ne $identity.User.Value -or $manifest.guests.Count -ne 0 -or $manifest.switch_id -or $manifest.base_disk -ne (Join-Path $lab 'base.vhdx') -or $manifest.status -ne 'partial-failure') { throw 'Only pre-guest failed base images can be repaired.' }
$previous=$null
if ($ResumeExistingRepair) {
    $previous=Get-Content -LiteralPath (Join-Path $lab 'winpe-repair-result.json') -Raw | ConvertFrom-Json
    $previousVM=Get-VM -Id ([guid]$previous.repair_vm_id)
    if ($previous.status -ne 'failed' -or $previous.base_disk -ne $manifest.base_disk -or $previousVM.Name -ne "$id-Repair" -or $previousVM.State -ne 'Off') { throw 'Existing repair is not stopped/owned.' }
    $existingDisks=@(Get-VMHardDiskDrive -VM $previousVM)
    $expectedPaths=@($manifest.base_disk,(Join-Path $lab 'repair-answer.vhdx'))
    if ($existingDisks.Count -ne 2 -or @($existingDisks | Where-Object Path -NotIn $expectedPaths).Count -or @(Get-VMNetworkAdapter -VM $previousVM).Count) { throw 'Existing repair topology changed.' }
}
$references=@(Get-VM | Get-VMHardDiskDrive | Where-Object Path -EQ $manifest.base_disk)
if ((-not $ResumeExistingRepair -and $references.Count) -or ($ResumeExistingRepair -and @($references | Where-Object VMId -NE $previousVM.Id).Count)) { throw 'Base attached to an unrelated registered VM.' }
if (((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory*1KB) -lt 7GB) { throw 'Need 4GiB repair guest plus3GiB available headroom.' }
$lockPath=Join-Path $root 'setup.lock'
$lock=[IO.File]::Open($lockPath,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
$state=[ordered]@{ status='preparing-winpe-repair'; process_id=$PID; base_disk=$manifest.base_disk; repair_vm_id=$null; exit_code=$null; error=$null }
$statePath=Join-Path $lab 'winpe-repair-result.json'
if ($previous) {
    Copy-Item -LiteralPath $statePath -Destination (Join-Path $lab ('winpe-repair-before-retry-'+[DateTime]::UtcNow.ToString('yyyyMMddHHmmss')+'.json'))
    $state.repair_vm_id=$previous.repair_vm_id
}
function Save-Repair { $state | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $statePath -Encoding utf8 }
$attached=$null
$scratch=Join-Path $lab 'repair-answer.vhdx'
$vm=$null
$success=$false
try {
    Save-Repair
    $oldReport=Join-Path $root 'setup-report.json'
    Copy-Item -LiteralPath $oldReport -Destination ($oldReport+'.before-winpe-'+[DateTime]::UtcNow.ToString('yyyyMMddHHmmss'))
    [ordered]@{ status='repairing-base-in-guest'; manifest=$manifestFile; process_id=$PID; error=$null } | ConvertTo-Json | Set-Content -LiteralPath $oldReport -Encoding utf8
    $null=Mount-VHD -Path $manifest.base_disk -ReadOnly; $attached=$manifest.base_disk
    $vhd=Get-VHD -Path $attached; $disk=Get-Disk -Number $vhd.DiskNumber
    if ($disk.IsBoot -or $disk.IsSystem -or $disk.Size -ne 64GB) { throw 'Invalid base disk.' }
    $efi=@(Get-Partition -DiskNumber $disk.Number | Where-Object GptType -EQ '{c12a7328-f81f-11d2-ba4b-00a0c93ec93b}')
    $windows=@(Get-Partition -DiskNumber $disk.Number | Where-Object { $_.Type -eq 'Basic' -and $_.Size -gt 50GB })
    if ($efi.Count -ne 1 -or $windows.Count -ne 1) { throw 'Ambiguous base partitions.' }
    $efiNumber=$efi[0].PartitionNumber; $windowsNumber=$windows[0].PartitionNumber
    Dismount-VHD -Path $attached; $attached=$null
    if (-not $ResumeExistingRepair) {
        if (Test-Path -LiteralPath $scratch) { throw 'Repair media already exists; refusing overwrite.' }
        $null=New-VHD -Path $scratch -SizeBytes 64MB -Dynamic
    }
    $null=Mount-VHD -Path $scratch; $attached=$scratch
    $vhd=Get-VHD -Path $scratch; $disk=Get-Disk -Number $vhd.DiskNumber
    if ($disk.IsBoot -or $disk.IsSystem -or $disk.Size -ne 64MB) { throw 'Not an owned scratch disk.' }
    if (-not $ResumeExistingRepair) {
    if ($disk.PartitionStyle -ne 'RAW') { throw 'New scratch disk must be RAW.' }
    $disk | Initialize-Disk -PartitionStyle GPT | Out-Null
    $partition=New-Partition -DiskNumber $disk.Number -UseMaximumSize -AssignDriveLetter
    $partition | Format-Volume -FileSystem FAT32 -NewFileSystemLabel MeshRepair -Confirm:$false | Out-Null
    } else {
        $partition=@(Get-Partition -DiskNumber $disk.Number | Where-Object Type -EQ Basic)
        if ($partition.Count -ne 1) { throw 'Ambiguous existing scratch partition.' }
        if (-not $partition[0].DriveLetter) { $partition[0] | Add-PartitionAccessPath -AssignDriveLetter }
        $partition=Get-Partition -DiskNumber $disk.Number -PartitionNumber $partition[0].PartitionNumber
    }
    $media="$($partition.DriveLetter):\"
    @"
select disk 0
select partition $efiNumber
assign letter=S
select partition $windowsNumber
assign letter=W
exit
"@ | Set-Content -LiteralPath (Join-Path $media 'assign.txt') -Encoding ascii
    @'
@echo off
diskpart /s "%~dp0assign.txt" > "%~dp0diskpart.log" 2>&1
if not exist W:\Windows\System32\config\BCD-Template exit /b 91
bcdboot W:\Windows /s S: /f UEFI /c /v > "%~dp0bcdboot.log" 2>&1
set RESULT=%ERRORLEVEL%
> "%~dp0repair-exit.txt" echo %RESULT%
wpeutil shutdown
'@ | Set-Content -LiteralPath (Join-Path $media 'mesh-repair.cmd') -Encoding ascii
    $command='cmd.exe /c for %d in (C D E F G H I J K L M N O P Q R S T U V W Y Z) do if exist %d:\mesh-repair.cmd call %d:\mesh-repair.cmd'
    $escaped=[Security.SecurityElement]::Escape($command)
    $answer=@"
<unattend xmlns="urn:schemas-microsoft-com:unattend" xmlns:wcm="http://schemas.microsoft.com/WMIConfig/2002/State"><settings pass="windowsPE"><component name="Microsoft-Windows-Setup" processorArchitecture="amd64" publicKeyToken="31bf3856ad364e35" language="neutral" versionScope="nonSxS"><UserData><AcceptEula>true</AcceptEula></UserData><RunSynchronous><RunSynchronousCommand wcm:action="add"><Order>1</Order><Path>$escaped</Path><Description>Repair only the dedicated guest boot files</Description></RunSynchronousCommand></RunSynchronous></component></settings></unattend>
"@
    $null=[xml]$answer
    $answer | Set-Content -LiteralPath (Join-Path $media 'Autounattend.xml') -Encoding utf8
    Dismount-VHD -Path $attached; $attached=$null
    if (-not $ResumeExistingRepair) {
    $vm=New-VM -Name "$id-Repair" -Generation 2 -MemoryStartupBytes 4GB -VHDPath $manifest.base_disk -Path $lab
    $state.repair_vm_id=$vm.Id.ToString(); Save-Repair
    Get-VMNetworkAdapter -VM $vm | Remove-VMNetworkAdapter
    Set-VMProcessor -VM $vm -Count 2
    Set-VM -VM $vm -AutomaticStartAction Nothing -AutomaticStopAction ShutDown -AutomaticCheckpointsEnabled $false
    Add-VMHardDiskDrive -VM $vm -Path $scratch -ControllerType SCSI -ControllerNumber 0 -ControllerLocation 1
    $dvd=Add-VMDvdDrive -VM $vm -Path (Join-Path $root 'media\windows11-enterprise-eval-en-us.iso') -Passthru
    Set-VMFirmware -VM $vm -EnableSecureBoot On -SecureBootTemplate MicrosoftWindows -FirstBootDevice $dvd
    Set-VMKeyProtector -VM $vm -NewLocalKeyProtector
    Enable-VMTPM -VM $vm
    } else { $vm=Get-VM -Id ([guid]$state.repair_vm_id) }
    $disks=@(Get-VMHardDiskDrive -VM $vm)
    if ($disks.Count -ne 2 -or @($disks | Where-Object { $_.Path -notin @($manifest.base_disk,$scratch) }).Count -or @($disks | Where-Object { $_.ControllerLocation -eq 0 -and $_.Path -eq $manifest.base_disk }).Count -ne 1) { throw 'Repair VM disk topology mismatch.' }
    $state.status='winpe-running'; Save-Repair
    Start-VM -VM $vm
    $computer=Get-CimInstance -Namespace root\virtualization\v2 -ClassName Msvm_ComputerSystem -Filter "Name='$($vm.Id)'"
    $keyboard=Get-CimAssociatedInstance -InputObject $computer -Association Msvm_SystemDevice -ResultClassName Msvm_Keyboard
    for ($i=0; $i -lt 20; $i++) {
        if ((Get-VM -Id $vm.Id).State -eq 'Off') { break }
        $null=Invoke-CimMethod -InputObject $keyboard -MethodName TypeText -Arguments @{asciiText=' '}
        Start-Sleep -Milliseconds 500
    }
    Start-Sleep -Seconds 45
    if ((Get-VM -Id $vm.Id).State -ne 'Off') {
        & (Join-Path $PSScriptRoot 'start-lab-winpe-repair-command.ps1') -ManifestPath $manifestFile
    }
    $wait=[Diagnostics.Stopwatch]::StartNew()
    while ((Get-VM -Id $vm.Id).State -ne 'Off' -and $wait.Elapsed.TotalSeconds -lt 600) { Start-Sleep -Seconds 2 }
    if ((Get-VM -Id $vm.Id).State -ne 'Off') { throw 'WinPE repair deadline; dedicated repair VM retained for inspection.' }
    $null=Mount-VHD -Path $scratch -ReadOnly; $attached=$scratch
    $vhd=Get-VHD -Path $scratch
    $partition=@(Get-Partition -DiskNumber $vhd.DiskNumber | Where-Object Type -EQ Basic)
    if ($partition.Count -ne 1) { throw 'Ambiguous repair log partition.' }
    if (-not $partition[0].DriveLetter) { $partition[0] | Add-PartitionAccessPath -AssignDriveLetter }
    $partition=Get-Partition -DiskNumber $vhd.DiskNumber -PartitionNumber $partition[0].PartitionNumber
    $media="$($partition.DriveLetter):\"
    foreach ($file in 'diskpart.log','bcdboot.log','repair-exit.txt') { Copy-Item -LiteralPath (Join-Path $media $file) -Destination (Join-Path $lab "winpe-$file") }
    $state.exit_code=[int](Get-Content -LiteralPath (Join-Path $media 'repair-exit.txt') -Raw).Trim()
    Dismount-VHD -Path $attached; $attached=$null
    if ($state.exit_code -ne 0) { throw 'WinPE guest boot repair failed; logs retained.' }
    $owned=Get-VM -Id $vm.Id
    if ($owned.Name -ne "$id-Repair" -or $owned.State -ne 'Off') { throw 'Repair VM ownership/state changed.' }
    $owned | Remove-VM -Force
    $state.status='passed'; Save-Repair
    $success=$true
} catch {
    $state.status='failed'; $state.error=$_.Exception.Message; Save-Repair
    [ordered]@{ status='failed'; manifest=$manifestFile; error=$state.error; repair_report=$statePath } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $root 'setup-report.json') -Encoding utf8
    throw
}
finally {
    if ($attached) { Dismount-VHD -Path $attached }
    $lock.Dispose(); Remove-Item -LiteralPath $lockPath
}
if ($success) { & (Join-Path $PSScriptRoot 'run-windows11-lab-setup.ps1') -ResumeManifestPath $manifestFile }
