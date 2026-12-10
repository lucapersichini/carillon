param([Parameter(Mandatory)][string]$ManifestPath,[switch]$Shutdown)
$ErrorActionPreference='Stop'
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\.local-lab'))
$file=(Get-Item -LiteralPath $ManifestPath).FullName; $lab=Split-Path $file
if ((Split-Path $lab) -ne $root) { throw 'Outside owned lab.' }
$manifest=Get-Content -LiteralPath $file -Raw | ConvertFrom-Json
$switch=Get-VMSwitch -Id ([guid]$manifest.switch_id)
if ($switch.Name -ne $manifest.id -or $switch.SwitchType -ne 'Private') { throw 'Unexpected switch.' }
$report=[ordered]@{ switch_type=[string]$switch.SwitchType; physical_adapter=$switch.NetAdapterInterfaceDescription; guests=@(); shutdown_requested=[bool]$Shutdown }
foreach ($guest in $manifest.guests) {
    $vm=Get-VM -Id ([guid]$guest.id)
    $disks=@(Get-VMHardDiskDrive -VM $vm)
    if ($vm.Name -ne $guest.name -or $disks.Count -ne 1 -or $disks[0].Path -ne $guest.disk -or @(Get-VMNetworkAdapter -VM $vm | Where-Object SwitchId -NE $switch.Id).Count) { throw 'Guest ownership/topology mismatch.' }
    $credential=Import-Clixml -LiteralPath (Join-Path $lab $guest.credential_file)
    $session=New-PSSession -VMId $vm.Id -Credential $credential
    try {
        $info=Invoke-Command -Session $session -ScriptBlock {
            [pscustomobject]@{
                os=(Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,BuildNumber,TotalVisibleMemorySize)
                cpu=(Get-CimInstance Win32_Processor | Select-Object Name,NumberOfLogicalProcessors)
                adapters=@(Get-NetAdapter | Select-Object Name,InterfaceDescription,MacAddress,Status)
                addresses=@(Get-NetIPAddress -AddressFamily IPv4 | Select-Object InterfaceAlias,IPAddress,PrefixLength)
                remaining_fault_rules=@(Get-NetFirewallRule -Name 'fault-*' -ErrorAction SilentlyContinue | Select-Object Name).Count
                remaining_test_listeners=@(Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Where-Object LocalPort -In @(17777,17879)).Count
                remaining_peer_processes=@(Get-Process -Name mesh-peer -ErrorAction SilentlyContinue).Count
            }
        }
        if ($info.remaining_fault_rules -or $info.remaining_test_listeners -or $info.remaining_peer_processes) { throw 'Owned test resources still active.' }
        $report.guests+=@{ name=$guest.name; memory_startup_bytes=$vm.MemoryStartup; processors=$vm.ProcessorCount; info=$info }
    } finally { Remove-PSSession $session }
}
if ($Shutdown) {
    foreach ($guest in $manifest.guests) { Get-VM -Id ([guid]$guest.id) | Stop-VM -Confirm:$false }
}
$report.final_vm_states=@(foreach ($guest in $manifest.guests) { Get-VM -Id ([guid]$guest.id) | Select-Object Name,@{n='state';e={[string]$_.State}} })
$report | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath (Join-Path $lab 'final-audit.json') -Encoding utf8
