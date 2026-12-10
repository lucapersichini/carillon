[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$IsoPath,
    [string]$ExpectedSha256 = 'BC3F24086EBADC94489066B5AD78089E2CF5C3491E90E790BB81A2B199C10E38',
    [string]$ResultPath,
    [string]$ResumeManifestPath
)

# Dedicated Windows11 Evaluation lab. Never selects a physical disk by number.
# Partitions are created only on a brand-new VHDX after verifying its mapping.
$ErrorActionPreference = 'Stop'
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
if (-not ([Security.Principal.WindowsPrincipal]::new($identity)).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { throw 'Elevation required.' }
Import-Module Hyper-V
Import-Module Dism
$iso = (Get-Item -LiteralPath $IsoPath).FullName
if ((Get-FileHash -LiteralPath $iso -Algorithm SHA256).Hash -ne $ExpectedSha256) { throw 'ISO SHA256 does not match the pinned Microsoft evaluation image.' }
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\.local-lab'))
$drive = Get-CimInstance Win32_LogicalDisk | Where-Object DeviceID -EQ ([IO.Path]::GetPathRoot($root).TrimEnd('\'))
$requiredFree = if ($ResumeManifestPath) { 15GB } else { 35GB }
if ($drive.FreeSpace -lt $requiredFree) { throw 'Insufficient free disk space for the requested deployment stage.' }
# Eight GiB reserved by guests plus at least three GiB currently available headroom.
if (((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory * 1KB) -lt 11GB) { throw 'Need 11 GiB free host RAM (8 GiB guests + 3 GiB headroom).' }
$null = @(Get-VM -ErrorAction Stop)
$null = @(Get-VMSwitch -ErrorAction Stop)
if ($ResumeManifestPath) {
    $resumeFile=(Get-Item -LiteralPath $ResumeManifestPath).FullName
    $lab=Split-Path $resumeFile
    $id=Split-Path $lab -Leaf
    if ((Split-Path $lab) -ne $root -or $id -notmatch '^MeshMoE-W11-[0-9a-f]{8}$' -or (Split-Path $resumeFile -Leaf) -ne 'manifest.json') { throw 'Resume path outside owned lab.' }
    $manifest=Get-Content -LiteralPath $resumeFile -Raw | ConvertFrom-Json
    if ($manifest.id -ne $id -or $manifest.owner_sid -ne $identity.User.Value -or $manifest.base_disk -ne (Join-Path $lab 'base.vhdx') -or $manifest.guests.Count -ne 0 -or $manifest.switch_id -or $manifest.status -ne 'partial-failure') { throw 'Resume is limited to a failed base image with no guests/switch.' }
    Copy-Item -LiteralPath $resumeFile -Destination (Join-Path $lab ('manifest-before-recovery-'+[DateTime]::UtcNow.ToString('yyyyMMddHHmmss')+'.json'))
} else {
    $id = 'MeshMoE-W11-' + [guid]::NewGuid().ToString('N').Substring(0,8)
    $lab = Join-Path $root $id
    if (Test-Path -LiteralPath $lab) { throw 'Lab path already exists.' }
    $null = New-Item -ItemType Directory -Path $lab
}
# Restrict local credential/answer-file storage to this administrator, SYSTEM and administrators.
$acl = Get-Acl -LiteralPath $lab
$acl.SetAccessRuleProtection($true,$false)
foreach ($sid in @($identity.User.Value,'S-1-5-18','S-1-5-32-544') | Select-Object -Unique) {
    $rule = [Security.AccessControl.FileSystemAccessRule]::new([Security.Principal.SecurityIdentifier]::new($sid),'FullControl','ContainerInherit,ObjectInherit','None','Allow')
    $acl.AddAccessRule($rule)
}
Set-Acl -LiteralPath $lab -AclObject $acl
if (-not $ResumeManifestPath) {
    $manifest = [ordered]@{ schema=1; id=$id; guest_os='Windows11 Enterprise Evaluation'; owner_sid=$identity.User.Value; iso_sha256=$ExpectedSha256; status='preparing'; guests=@(); switch_id=$null; base_disk=(Join-Path $lab 'base.vhdx'); created_utc=[DateTime]::UtcNow.ToString('o') }
}
$manifestPath = Join-Path $lab 'manifest.json'
function Save-State { $manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $manifestPath -Encoding utf8 }
function Get-OwnedDisk([string]$Path) {
    $resolved = [IO.Path]::GetFullPath($Path)
    if (-not $resolved.StartsWith($lab + '\',[StringComparison]::OrdinalIgnoreCase)) { throw 'Disk outside owned lab.' }
    $vhd = Get-VHD -Path $resolved
    if (-not $vhd.Attached) { throw 'VHD not attached.' }
    $disk = Get-Disk -Number $vhd.DiskNumber
    if ($disk.IsBoot -or $disk.IsSystem -or $disk.Size -ne 64GB) { throw 'Unexpected or protected disk.' }
    return $disk
}
Save-State
$mountedIso = $false
$attached = $null
try {
    if (-not $ResumeManifestPath) {
    $diskImage = Get-DiskImage -ImagePath $iso
    if (-not $diskImage.Attached) { $null = Mount-DiskImage -ImagePath $iso; $mountedIso=$true }
    $isoVolume = Get-DiskImage -ImagePath $iso | Get-Volume
    $wim = "$($isoVolume.DriveLetter):\sources\install.wim"
    if (-not (Test-Path -LiteralPath $wim)) { throw 'Expected install.wim absent.' }
    $images = @(Get-WindowsImage -ImagePath $wim | Where-Object ImageName -Match 'Enterprise.*Evaluation')
    if ($images.Count -ne 1) { throw 'Expected exactly one Enterprise Evaluation WIM image.' }
    $manifest.image_name=$images[0].ImageName
    $manifest.image_index=$images[0].ImageIndex
    $null = New-VHD -Path $manifest.base_disk -SizeBytes 64GB -Dynamic
    $null = Mount-VHD -Path $manifest.base_disk
    $attached=$manifest.base_disk
    $disk = Get-OwnedDisk $attached
    if ($disk.PartitionStyle -ne 'RAW') { throw 'New virtual disk is not RAW.' }
    $disk | Initialize-Disk -PartitionStyle GPT
    $efi = New-Partition -DiskNumber $disk.Number -Size 300MB -GptType '{c12a7328-f81f-11d2-ba4b-00a0c93ec93b}' -AssignDriveLetter
    $efi | Format-Volume -FileSystem FAT32 -NewFileSystemLabel 'MeshEFI' -Confirm:$false | Out-Null
    $null = New-Partition -DiskNumber $disk.Number -Size 16MB -GptType '{e3c9e316-0b5c-4db8-817d-f92df00215ae}'
    $windows = New-Partition -DiskNumber $disk.Number -UseMaximumSize -AssignDriveLetter
    $windows | Format-Volume -FileSystem NTFS -NewFileSystemLabel 'MeshWindows' -Confirm:$false | Out-Null
    $apply = "$($windows.DriveLetter):\"
    $manifest.status='applying-windows-image'; Save-State
    Expand-WindowsImage -ImagePath $wim -Index $images[0].ImageIndex -ApplyPath $apply -CheckIntegrity -LogPath (Join-Path $lab 'dism.log') | Out-Null
    } else {
        $null=Mount-VHD -Path $manifest.base_disk
        $attached=$manifest.base_disk
        $disk=Get-OwnedDisk $attached
        $efi=@(Get-Partition -DiskNumber $disk.Number | Where-Object GptType -EQ '{c12a7328-f81f-11d2-ba4b-00a0c93ec93b}')
        $windows=@(Get-Partition -DiskNumber $disk.Number | Where-Object { $_.Type -eq 'Basic' -and $_.Size -gt 50GB })
        if ($efi.Count -ne 1 -or $windows.Count -ne 1) { throw 'Ambiguous resume partitions.' }
        foreach ($partition in @($efi[0],$windows[0])) { if (-not $partition.DriveLetter) { $partition | Add-PartitionAccessPath -AssignDriveLetter } }
        $efi=Get-Partition -DiskNumber $disk.Number -PartitionNumber $efi[0].PartitionNumber
        $windows=Get-Partition -DiskNumber $disk.Number -PartitionNumber $windows[0].PartitionNumber
        $apply="$($windows.DriveLetter):\"
    }
    $manifest.status='creating-guest-boot-files'; Save-State
    $repairPath=Join-Path $lab 'winpe-repair-result.json'
    $guestBootRepaired=$false
    if (Test-Path -LiteralPath $repairPath) {
        $repair=Get-Content -LiteralPath $repairPath -Raw | ConvertFrom-Json
        if ($repair.status -eq 'passed' -and $repair.exit_code -eq 0 -and $repair.base_disk -eq $manifest.base_disk) {
            if (-not (Test-Path -LiteralPath "$($efi.DriveLetter):\EFI\Microsoft\Boot\BCD")) { throw 'WinPE proof exists but guest BCD is absent.' }
            $guestBootRepaired=$true
        }
    }
    if (-not $guestBootRepaired) {
    # Explicit guest EFI destination: /s prevents creating a host NVRAM entry.
    # Fresh guest BCD (/c), installed host utility, native exit code and separate stderr.
    $bootArgs=@(($apply+'Windows'),'/s',"$($efi.DriveLetter):",'/f','UEFI','/c','/v','/offline')
    [ordered]@{ disk_number=$disk.Number; efi_partition=$efi.PartitionNumber; efi_drive=[string]$efi.DriveLetter; windows_partition=$windows.PartitionNumber; windows_drive=[string]$windows.DriveLetter; arguments=$bootArgs } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $lab 'boot-parameters.json') -Encoding utf8
    $boot=Start-Process -FilePath "$env:SystemRoot\System32\bcdboot.exe" -ArgumentList $bootArgs -WindowStyle Hidden -Wait -PassThru -RedirectStandardOutput (Join-Path $lab 'bcdboot-host-recovery.log') -RedirectStandardError (Join-Path $lab 'bcdboot-host-recovery.stderr')
    if ($boot.ExitCode -ne 0) { throw "Guest boot-file creation failed: exit $($boot.ExitCode); see guest bcdboot logs." }
    }
    Dismount-VHD -Path $attached; $attached=$null
    $switch=New-VMSwitch -Name $id -SwitchType Private
    $manifest.switch_id=$switch.Id.ToString(); Save-State
    foreach ($suffix in 'A','B') {
        $name="$id-$suffix"
        $child=Join-Path $lab "$name.vhdx"
        $null=New-VHD -Path $child -ParentPath $manifest.base_disk -Differencing
        $null=Mount-VHD -Path $child; $attached=$child
        $disk=Get-OwnedDisk $child
        $partition=@(Get-Partition -DiskNumber $disk.Number | Where-Object { $_.Type -eq 'Basic' -and $_.Size -gt 50GB })
        if ($partition.Count -ne 1) { throw 'Ambiguous guest OS partition.' }
        if (-not $partition[0].DriveLetter) { $partition[0] | Add-PartitionAccessPath -AssignDriveLetter }
        $partition=Get-Partition -DiskNumber $disk.Number -PartitionNumber $partition[0].PartitionNumber
        $guestRoot="$($partition.DriveLetter):\"
        $rng=[Security.Cryptography.RandomNumberGenerator]::Create(); $random=New-Object byte[] 24; $rng.GetBytes($random); $rng.Dispose()
        $password='Mm!9'+[Convert]::ToBase64String($random)
        $credential=[pscredential]::new('mesh-lab',(ConvertTo-SecureString $password -AsPlainText -Force))
        $credential | Export-Clixml -LiteralPath (Join-Path $lab "$name.credential.xml")
        $escaped=[Security.SecurityElement]::Escape($password)
        $answer=@"
<?xml version="1.0" encoding="utf-8"?>
<unattend xmlns="urn:schemas-microsoft-com:unattend" xmlns:wcm="http://schemas.microsoft.com/WMIConfig/2002/State">
<settings pass="specialize"><component name="Microsoft-Windows-Shell-Setup" processorArchitecture="amd64" publicKeyToken="31bf3856ad364e35" language="neutral" versionScope="nonSxS"><ComputerName>MESHLAB-$suffix</ComputerName><TimeZone>W. Europe Standard Time</TimeZone></component></settings>
<settings pass="oobeSystem"><component name="Microsoft-Windows-International-Core" processorArchitecture="amd64" publicKeyToken="31bf3856ad364e35" language="neutral" versionScope="nonSxS"><InputLocale>0409:00000409</InputLocale><SystemLocale>en-US</SystemLocale><UILanguage>en-US</UILanguage><UserLocale>en-US</UserLocale></component>
<component name="Microsoft-Windows-Shell-Setup" processorArchitecture="amd64" publicKeyToken="31bf3856ad364e35" language="neutral" versionScope="nonSxS"><OOBE><HideEULAPage>true</HideEULAPage><HideOnlineAccountScreens>true</HideOnlineAccountScreens><HideWirelessSetupInOOBE>true</HideWirelessSetupInOOBE><ProtectYourPC>3</ProtectYourPC></OOBE><UserAccounts><LocalAccounts><LocalAccount wcm:action="add"><Name>mesh-lab</Name><DisplayName>Mesh lab administrator</DisplayName><Group>Administrators</Group><Password><Value>$escaped</Value><PlainText>true</PlainText></Password></LocalAccount></LocalAccounts></UserAccounts></component></settings>
</unattend>
"@
        $null=[xml]$answer
        $panther=Join-Path $guestRoot 'Windows\Panther'
        $null=New-Item -ItemType Directory -Path $panther -Force
        $answer | Set-Content -LiteralPath (Join-Path $panther 'Unattend.xml') -Encoding utf8
        $password=$null; $answer=$null; $escaped=$null
        Dismount-VHD -Path $attached; $attached=$null
        $vm=New-VM -Name $name -Generation 2 -MemoryStartupBytes 4GB -Path $lab -VHDPath $child -SwitchName $id
        $manifest.guests+= [ordered]@{ name=$name; id=$vm.Id.ToString(); disk=$child; credential_file="$name.credential.xml" }
        Save-State
        Set-VMProcessor -VM $vm -Count 2
        Set-VMMemory -VM $vm -DynamicMemoryEnabled $false
        Set-VM -VM $vm -AutomaticStartAction Nothing -AutomaticStopAction ShutDown -AutomaticCheckpointsEnabled $false
        Set-VMFirmware -VM $vm -EnableSecureBoot On -SecureBootTemplate MicrosoftWindows
        Set-VMKeyProtector -VM $vm -NewLocalKeyProtector
        Enable-VMTPM -VM $vm
    }
    $manifest.status='first-boot-in-progress'; Save-State
    if (((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory * 1KB) -lt 11GB) { throw 'Insufficient RAM before starting the two guests.' }
    foreach ($guest in $manifest.guests) { Get-VM -Id ([guid]$guest.id) | Start-VM }
    if ($ResultPath) { [ordered]@{ manifest=$manifestPath } | ConvertTo-Json | Set-Content -LiteralPath $ResultPath -Encoding utf8 }
    Write-Output "Lab manifest: $manifestPath"
} catch {
    $manifest.status='partial-failure'; $manifest.error=$_.Exception.Message; Save-State
    throw
} finally {
    if ($attached) { Dismount-VHD -Path $attached }
    if ($mountedIso) { Dismount-DiskImage -ImagePath $iso }
}
