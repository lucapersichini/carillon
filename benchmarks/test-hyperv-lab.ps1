[CmdletBinding()]
param([Parameter(Mandatory)][string]$ManifestPath,[switch]$ResumeExistingSetup)
$ErrorActionPreference='Stop'
$labRoot=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\.local-lab'))
$manifestFile=(Get-Item -LiteralPath $ManifestPath).FullName
if (-not $manifestFile.StartsWith($labRoot+'\',[StringComparison]::OrdinalIgnoreCase)) { throw 'Manifest outside owned lab.' }
$lab=Split-Path $manifestFile
$manifest=Get-Content -LiteralPath $manifestFile -Raw | ConvertFrom-Json
if ($manifest.guests.Count -ne 2) { throw 'Expected two dedicated guests.' }
$switch=Get-VMSwitch -Id ([guid]$manifest.switch_id)
if ($switch.SwitchType -ne 'Private' -or $switch.Name -ne $manifest.id) { throw 'Unexpected switch.' }
$binary=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\target\release\mesh-peer.exe'))
if (-not (Test-Path -LiteralPath $binary)) { throw 'Release mesh-peer executable is required.' }
$result=[ordered]@{ topology='Two Windows11 guests on one private Hyper-V switch'; physical_lan=$false; xdp=$false; peer_sha256=(Get-FileHash $binary -Algorithm SHA256).Hash; cases=@(); failed=$false; error=$null }
if ($ResumeExistingSetup -and (Test-Path -LiteralPath (Join-Path $lab 'network-tests.json'))) { Copy-Item -LiteralPath (Join-Path $lab 'network-tests.json') -Destination (Join-Path $lab ('network-tests-before-resume-'+[DateTime]::UtcNow.ToString('yyyyMMddHHmmss')+'.json')) }
$sessions=@()
try {
    for ($i=0; $i -lt 2; $i++) {
        $guest=$manifest.guests[$i]
        $vm=Get-VM -Id ([guid]$guest.id)
        if ($vm.Name -ne $guest.name -or @(Get-VMNetworkAdapter -VM $vm | Where-Object SwitchId -NE $switch.Id).Count) { throw 'Guest/switch ownership mismatch.' }
        $credential=Import-Clixml -LiteralPath (Join-Path $lab $guest.credential_file)
        $session=New-PSSession -VMId $vm.Id -Credential $credential
        $sessions+=$session
        $address="192.168.231.$(10+$i)"; $other="192.168.231.$(11-$i)"
        Invoke-Command -Session $session -ArgumentList $address,$other,([bool]$ResumeExistingSetup),$result.peer_sha256 -ScriptBlock {
            param($address,$other,$resume,$hash)
            $ErrorActionPreference='Stop'
            if (Test-Path -LiteralPath 'C:\MeshLab') {
                if (-not $resume) { throw 'Guest test directory exists; refusing overwrite.' }
                if ((Test-Path -LiteralPath 'C:\MeshLab\mesh-peer.exe') -and (Get-FileHash C:\MeshLab\mesh-peer.exe -Algorithm SHA256).Hash -ne $hash) { throw 'Existing guest executable differs.' }
            } else { $null=New-Item -ItemType Directory -Path 'C:\MeshLab' }
            $nic=@(Get-NetAdapter | Where-Object Status -EQ Up)
            if ($nic.Count -ne 1) { throw 'Guest must have exactly one active interface.' }
            $existing=Get-NetIPAddress -IPAddress $address -ErrorAction SilentlyContinue
            if ($existing) { if (-not $resume -or $existing.InterfaceIndex -ne $nic[0].ifIndex -or $existing.PrefixLength -ne 24) { throw 'Unexpected existing address.' } }
            else {
                if (Get-NetRoute -DestinationPrefix '192.168.231.0/24' -ErrorAction SilentlyContinue) { throw 'Test subnet already configured.' }
                New-NetIPAddress -InterfaceIndex $nic[0].ifIndex -IPAddress $address -PrefixLength 24 | Out-Null
            }
            foreach ($protocol in 'TCP','UDP') {
                $rule=Get-NetFirewallRule -Name "MeshMoE-Lab-$protocol" -ErrorAction SilentlyContinue
                if ($rule) {
                    $addresses=$rule | Get-NetFirewallAddressFilter; $ports=$rule | Get-NetFirewallPortFilter
                    if (-not $resume -or $rule.Action -ne 'Allow' -or $rule.Direction -ne 'Inbound' -or $rule.Enabled -ne 'True' -or $addresses.LocalAddress -ne $address -or $addresses.RemoteAddress -ne $other -or $ports.LocalPort -ne '17777') { throw 'Existing guest firewall rule differs.' }
                } else { New-NetFirewallRule -Name "MeshMoE-Lab-$protocol" -DisplayName "MeshMoE dedicated lab $protocol" -Direction Inbound -Action Allow -Protocol $protocol -LocalAddress $address -LocalPort 17777 -RemoteAddress $other -Profile Any | Out-Null }
            }
        }
        Copy-Item -LiteralPath $binary -Destination 'C:\MeshLab\mesh-peer.exe' -ToSession $session
        Invoke-Command -Session $session -ScriptBlock {
            if ((Test-Path -LiteralPath 'C:\MeshLab\identity\cert.der') -and (Test-Path -LiteralPath 'C:\MeshLab\identity\key.der')) { return }
            if ((Test-Path -LiteralPath 'C:\MeshLab\identity') -and @(Get-ChildItem -LiteralPath 'C:\MeshLab\identity' -Force).Count -eq 0) { Remove-Item -LiteralPath 'C:\MeshLab\identity' }
            & C:\MeshLab\mesh-peer.exe init-identity C:\MeshLab\identity | Out-Null
            if ($LASTEXITCODE -ne 0) { throw 'Guest identity creation failed.' }
        }
        Copy-Item -LiteralPath 'C:\MeshLab\identity\cert.der' -Destination (Join-Path $lab "$i-public.der") -FromSession $session
    }
    for ($i=0; $i -lt 2; $i++) { Copy-Item -LiteralPath (Join-Path $lab "$(1-$i)-public.der") -Destination 'C:\MeshLab\other.der' -ToSession $sessions[$i] }
    foreach ($mode in 'tls','persistent-tls','quic') {
        foreach ($serverIndex in 0,1) {
            $clientIndex=1-$serverIndex
            $address="192.168.231.$(10+$serverIndex):17777"
            $serverPid=$null
            try {
                $serverPid=Invoke-Command -Session $sessions[$serverIndex] -ArgumentList $mode,$address -ScriptBlock {
                    param($mode,$address)
                    $ErrorActionPreference='Stop'
                    $argsList=@('serve',$address,'1000','all','--tls-cert','C:\MeshLab\identity\cert.der','--tls-key','C:\MeshLab\identity\key.der','--trust-cert','C:\MeshLab\other.der','--timeout-secs','5')
                    if ($mode -eq 'persistent-tls') { $argsList+='--persistent' }
                    if ($mode -eq 'quic') { $argsList+='--quic' }
                    $p=Start-Process C:\MeshLab\mesh-peer.exe -ArgumentList $argsList -WindowStyle Hidden -PassThru -RedirectStandardOutput "C:\MeshLab\$mode-server.out" -RedirectStandardError "C:\MeshLab\$mode-server.err"
                    $watch=[Diagnostics.Stopwatch]::StartNew()
                    do {
                        if ($p.HasExited) { throw 'Guest provider exited.' }
                        $ready=Get-Content "C:\MeshLab\$mode-server.out" -ErrorAction SilentlyContinue | Select-Object -First 1
                        if (-not $ready) { Start-Sleep -Milliseconds 50 }
                    } while (-not $ready -and $watch.Elapsed.TotalSeconds -lt 10)
                    if (-not $ready -or -not $ready.StartsWith('READY ')) { $p.Kill(); throw 'Guest provider readiness deadline.' }
                    $p.Id
                }
                Invoke-Command -Session $sessions[$clientIndex] -ArgumentList $mode,$address -ScriptBlock {
                    param($mode,$address)
                    $ErrorActionPreference='Stop'
                    $argsList=@('bench-peer',$address,'--tls-cert','C:\MeshLab\identity\cert.der','--tls-key','C:\MeshLab\identity\key.der','--trust-cert','C:\MeshLab\other.der','--iterations','20','--timeout-secs','5')
                    if ($mode -eq 'persistent-tls') { $argsList+='--persistent' }
                    if ($mode -eq 'quic') { $argsList+='--quic' }
                    $start=[Diagnostics.ProcessStartInfo]::new('C:\MeshLab\mesh-peer.exe',($argsList -join ' '))
                    $start.UseShellExecute=$false; $start.CreateNoWindow=$true; $start.RedirectStandardOutput=$true; $start.RedirectStandardError=$true
                    $p=[Diagnostics.Process]::Start($start)
                    $stdout=$p.StandardOutput.ReadToEndAsync(); $stderr=$p.StandardError.ReadToEndAsync()
                    $deadline=-not $p.WaitForExit(120000)
                    if ($deadline) { $p.Kill(); $p.WaitForExit() }
                    [IO.File]::WriteAllText("C:\MeshLab\$mode-client.jsonl",$stdout.GetAwaiter().GetResult())
                    [IO.File]::WriteAllText("C:\MeshLab\$mode-client.err",$stderr.GetAwaiter().GetResult())
                    if ($deadline) { throw 'Guest requester deadline.' }
                    if ($p.ExitCode -ne 0) { throw 'Guest requester failed; guest logs retained.' }
                }
                $raw=Join-Path $lab "$mode-server$serverIndex-client.jsonl"
                Copy-Item -LiteralPath "C:\MeshLab\$mode-client.jsonl" -Destination $raw -FromSession $sessions[$clientIndex]
                $rows=@(Get-Content -LiteralPath $raw | ForEach-Object { $_ | ConvertFrom-Json })
                if ($rows.Count -ne 20) { throw 'Unexpected benchmark sample count.' }
                if (@($rows | Where-Object { $_.command -ne 'bench-peer' -or $_.protocol_version -ne 2 -or $_.matched -ne $true -or $_.max_abs_error -ne 0 -or $_.remote_experts -ne 2 -or $_.input_size -ne 64 -or $_.hidden_size -ne 256 -or $_.seed -ne 42 }).Count -or @($rows.iteration | Select-Object -Unique).Count -ne 20 -or @($rows.iteration | Where-Object { $_ -lt 0 -or $_ -gt 19 }).Count) { throw 'Benchmark correctness/schema invariant failed.' }
                $result.cases+=@{ mode=$mode; server=$serverIndex; samples=$rows.Count; raw_file=(Split-Path $raw -Leaf) }
            } finally {
                if ($serverPid) {
                    Invoke-Command -Session $sessions[$serverIndex] -ArgumentList $serverPid -ScriptBlock {
                        param($ownedPid)
                        $p=Get-Process -Id $ownedPid -ErrorAction SilentlyContinue
                        if ($p -and $p.Path -eq 'C:\MeshLab\mesh-peer.exe') { Stop-Process -Id $ownedPid }
                    }
                }
            }
        }
    }
} catch { $result.failed=$true; $result.error=$_.Exception.Message; throw }
finally {
    foreach ($session in $sessions) { Remove-PSSession $session }
    $result | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $lab 'network-tests.json') -Encoding utf8
}
