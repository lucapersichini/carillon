param([Parameter(Mandatory)][string]$ManifestPath,[Parameter(Mandatory)][guid]$VMId)
$ErrorActionPreference='Stop'
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\.local-lab'))
$file=(Get-Item -LiteralPath $ManifestPath).FullName; $lab=Split-Path $file
if ((Split-Path $lab) -ne $root) { throw 'Outside owned lab.' }
$manifest=Get-Content -LiteralPath $file -Raw | ConvertFrom-Json
trap { $_ | Out-String | Set-Content -LiteralPath (Join-Path $lab 'thumbnail-error.txt'); exit 1 }
$allowed=@($manifest.guests | ForEach-Object id)
$repairFile=Join-Path $lab 'winpe-repair-result.json'
if (Test-Path -LiteralPath $repairFile) { $allowed+= (Get-Content -LiteralPath $repairFile -Raw | ConvertFrom-Json).repair_vm_id }
if ($VMId.ToString() -notin $allowed) { throw 'VM not recorded by this lab.' }
$vm=Get-VM -Id $VMId
if (-not $vm.Name.StartsWith($manifest.id+'-')) { throw 'Unexpected VM name.' }
$vm | Select-Object Id,Name,State,Uptime,MemoryAssigned,CPUUsage | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $lab 'console-state.json') -Encoding utf8
$computer=Get-WmiObject -Namespace root\virtualization\v2 -Class Msvm_ComputerSystem -Filter "Name='$VMId'"
$settings=@($computer.GetRelated('Msvm_VirtualSystemSettingData')) | Where-Object VirtualSystemType -EQ 'Microsoft:Hyper-V:System:Realized' | Select-Object -First 1
if (-not $settings) { throw 'No realized VM settings.' }
$service=Get-WmiObject -Namespace root\virtualization\v2 -Class Msvm_VirtualSystemManagementService
$parameters=$service.GetMethodParameters('GetVirtualSystemThumbnailImage')
$parameters['TargetSystem']=$settings.Path.Path
$parameters['WidthPixels']=[uint16]640; $parameters['HeightPixels']=[uint16]480
$result=$service.InvokeMethod('GetVirtualSystemThumbnailImage',$parameters,$null)
[ordered]@{ return_value=$result.ReturnValue; image_bytes=$result.ImageData.Length; setting_type=$settings.VirtualSystemType } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $lab 'thumbnail-response.json') -Encoding utf8
# API documents raw RGB565. This provider also returns four trailing bytes;
# copy only the bounded frame payload rather than infer an undocumented header.
$offset=0
if ($result.ReturnValue -ne 0 -or $result.ImageData.Length -notin @((640*480*2),(640*480*2+4))) { throw 'Unexpected thumbnail response.' }
Add-Type -AssemblyName System.Drawing
$bitmap=New-Object Drawing.Bitmap(640,480,[Drawing.Imaging.PixelFormat]::Format16bppRgb565)
try {
    $bits=$bitmap.LockBits([Drawing.Rectangle]::new(0,0,640,480),[Drawing.Imaging.ImageLockMode]::WriteOnly,[Drawing.Imaging.PixelFormat]::Format16bppRgb565)
    try { [Runtime.InteropServices.Marshal]::Copy([byte[]]$result.ImageData,$offset,$bits.Scan0,640*480*2) } finally { $bitmap.UnlockBits($bits) }
    $bitmap.Save((Join-Path $lab 'console.png'),[Drawing.Imaging.ImageFormat]::Png)
} finally { $bitmap.Dispose() }
