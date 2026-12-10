param([Parameter(Mandatory)][string]$OutputPath)

# Read-only inventory. Does not start guests, capture packets, or change networking.
$ErrorActionPreference = 'Stop'
$checks = [ordered]@{}
function Read-Check([string]$Name, [scriptblock]$Action) {
    try {
        $checks[$Name] = @{ status = 'ok'; data = @(& $Action) }
    } catch {
        $checks[$Name] = @{ status = 'unavailable'; error = $_.Exception.Message }
    }
}
Read-Check 'host' { Get-CimInstance Win32_ComputerSystem | Select-Object Manufacturer,Model,HypervisorPresent }
Read-Check 'adapters' { Get-NetAdapter | Select-Object Name,InterfaceDescription,Status,LinkSpeed }
Read-Check 'addresses' { Get-NetIPAddress -AddressFamily IPv4 | Select-Object InterfaceAlias,IPAddress }
Read-Check 'hyperv_guests' { Get-VM -ErrorAction Stop | Select-Object Name,State,Generation,Version }
Read-Check 'hyperv_switches' { Get-VMSwitch -ErrorAction Stop | Select-Object Name,SwitchType,NetAdapterInterfaceDescription }
Read-Check 'vmware_running_guests' { Get-CimInstance Win32_Process -Filter "Name='vmware-vmx.exe'" | Select-Object Name,ProcessId }
Read-Check 'xdp_ebpf_drivers' { Get-CimInstance Win32_SystemDriver | Where-Object Name -Match '^(xdp|ebpf)' | Select-Object Name,State }
Read-Check 'local_address_routes' {
    foreach ($address in Get-NetIPAddress -AddressFamily IPv4 | Where-Object IPAddress -NotLike '127.*') {
        $route = @()
        $routeError = $null
        try { $route = @(Find-NetRoute -RemoteIPAddress $address.IPAddress -ErrorAction Stop) }
        catch { $routeError = $_.Exception.Message }
        [pscustomobject]@{
            destination = $address.IPAddress
            local_interface = $address.InterfaceAlias
            error = $routeError
            selection = @($route | Select-Object IPAddress,InterfaceAlias,InterfaceIndex,DestinationPrefix,NextHop,RouteMetric)
        }
    }
}
[ordered]@{
    captured_utc = [DateTime]::UtcNow.ToString('o')
    purpose = 'Read-only feasibility inventory; routes are not packet-path proof'
    checks = $checks
} | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $OutputPath -Encoding utf8
Write-Output "Inventory saved: $OutputPath"
