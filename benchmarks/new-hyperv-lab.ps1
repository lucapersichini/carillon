[CmdletBinding(SupportsShouldProcess)]
param(
    [Parameter(Mandatory)][string]$IsoPath,
    [ValidateSet('Windows11','Linux')][string]$GuestOS = 'Windows11',
    [switch]$Start
)

# Provision new resources only; OS installation remains an explicit console step.
$ErrorActionPreference = 'Stop'
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = [Security.Principal.WindowsPrincipal]::new($identity)
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run this script in an elevated PowerShell session.'
}
Import-Module Hyper-V -ErrorAction Stop
$iso = Get-Item -LiteralPath $IsoPath
if ($iso.PSIsContainer -or $iso.Extension -ne '.iso') { throw 'An existing installation ISO is required.' }
$labRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\.local-lab'))
$diskRoot = [IO.Path]::GetPathRoot($labRoot)
$drive = Get-CimInstance Win32_LogicalDisk | Where-Object DeviceID -EQ $diskRoot.TrimEnd('\')
if (-not $drive -or $drive.FreeSpace -lt 32GB) { throw 'At least 32 GiB of actual free disk space is required.' }
$os = Get-CimInstance Win32_OperatingSystem
if (($os.FreePhysicalMemory * 1KB) -lt 12GB) { throw 'At least 12 GiB of free host RAM is required.' }
# Refuse provisioning if the management API cannot enumerate existing resources.
$null = @(Get-VM -ErrorAction Stop)
$null = @(Get-VMSwitch -ErrorAction Stop)
$labId = 'MeshMoE-' + [guid]::NewGuid().ToString('N').Substring(0,12)
$labPath = Join-Path $labRoot $labId
$plan = [ordered]@{
    id = $labId
    directory = $labPath
    guest_os = $GuestOS
    iso = $iso.FullName
    switch_type = 'Private'
    guest_count = 2
    ram_per_guest_bytes = 4GB
    vcpus_per_guest = 2
    max_dynamic_disk_per_guest_bytes = 64GB
    start_guests = [bool]$Start
    note = 'Private virtual Ethernet, no physical NIC binding; not a physical LAN benchmark'
}
$plan | ConvertTo-Json
if (-not $PSCmdlet.ShouldProcess($labId, 'Create private switch and two new dedicated VMs')) { return }
if (Test-Path -LiteralPath $labPath) { throw 'Lab directory already exists.' }
$null = New-Item -ItemType Directory -Path $labPath
$manifestPath = Join-Path $labPath 'manifest.json'
$manifest = [ordered]@{
    schema = 1
    plan = $plan
    iso_sha256 = (Get-FileHash -LiteralPath $iso.FullName -Algorithm SHA256).Hash
    switch_id = $null
    guests = @()
    status = 'provisioning'
}
function Save-Manifest {
    $manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $manifestPath -Encoding utf8
}
Save-Manifest
try {
    $switch = New-VMSwitch -Name $labId -SwitchType Private
    $manifest.switch_id = $switch.Id.ToString()
    Save-Manifest
    foreach ($suffix in 'A','B') {
        $name = "$labId-$suffix"
        $disk = Join-Path $labPath "$name.vhdx"
        $vm = New-VM -Name $name -Generation 2 -MemoryStartupBytes 4GB -Path $labPath -NewVHDPath $disk -NewVHDSizeBytes 64GB -SwitchName $labId
        $manifest.guests += [ordered]@{ name=$name; id=$vm.Id.ToString(); disk=$disk }
        Save-Manifest
        Set-VMProcessor -VM $vm -Count 2
        Set-VMMemory -VM $vm -DynamicMemoryEnabled $false
        Set-VM -VM $vm -AutomaticStartAction Nothing -AutomaticStopAction ShutDown -AutomaticCheckpointsEnabled $false
        $dvd = Add-VMDvdDrive -VM $vm -Path $iso.FullName -Passthru
        $template = if ($GuestOS -eq 'Windows11') { 'MicrosoftWindows' } else { 'MicrosoftUEFICertificateAuthority' }
        Set-VMFirmware -VM $vm -EnableSecureBoot On -SecureBootTemplate $template -FirstBootDevice $dvd
        if ($GuestOS -eq 'Windows11') {
            Set-VMKeyProtector -VM $vm -NewLocalKeyProtector
            Enable-VMTPM -VM $vm
        }
        if ($Start) { Start-VM -VM $vm }
    }
    $manifest.status = 'hardware-ready-os-installation-pending'
    Save-Manifest
    Write-Output "Manifest: $manifestPath"
} catch {
    $manifest.status = 'partial-failure'
    $manifest.error = $_.Exception.Message
    Save-Manifest
    throw
}
