param([Parameter(Mandatory)][string]$Address,[int]$Port=5985,[int]$Count=20,[int]$TimeoutMilliseconds=1000)
$ErrorActionPreference='Stop'
$null=[Net.IPAddress]::Parse($Address)
if($Count -lt 5 -or $Count -gt 50 -or $Port -lt 1 -or $Port -gt 65535 -or $TimeoutMilliseconds -lt 100 -or $TimeoutMilliseconds -gt 3000){throw 'Invalid bounded probe parameters'}
$report=[ordered]@{utc=[DateTime]::UtcNow.ToString('o');source_head=(git rev-parse HEAD);source_dirty=(@(git status --porcelain).Count -gt 0);address=$Address;tcp_port=$Port;count=$Count;timeout_ms=$TimeoutMilliseconds;source_route=@(Find-NetRoute -RemoteIPAddress $Address | Select-Object IPAddress,InterfaceAlias,NextHop);os=[Environment]::OSVersion.VersionString;failed=$false;limitations='Sequential ICMP and TCP-open probes, alternating order, 100ms between pairs. ICMP round-trip time is integer milliseconds; stopwatch wall includes scheduling. TCP-open includes only connect, no TLS/WinRM/application work. Port differs from inference and path/QoS may differ. No packet capture, link speed, one-way latency, bandwidth or network causality established.'}
$samples=[Collections.Generic.List[object]]::new();$whole=[Diagnostics.Stopwatch]::StartNew()
for($i=0;$i -lt $Count;$i++){
    $row=[ordered]@{iteration=$i;icmp_status=$null;icmp_rtt_ms=$null;icmp_wall_ms=$null;tcp_success=$false;tcp_wall_ms=$null;tcp_error=$null}
    $modes=if($i%2 -eq 0){@('icmp','tcp')}else{@('tcp','icmp')}
    foreach($mode in $modes){
        $watch=[Diagnostics.Stopwatch]::StartNew()
        if($mode -eq 'icmp'){
            $ping=[Net.NetworkInformation.Ping]::new()
            try{$reply=$ping.Send($Address,$TimeoutMilliseconds);$row.icmp_status=$reply.Status.ToString();if($reply.Status -eq [Net.NetworkInformation.IPStatus]::Success){$row.icmp_rtt_ms=$reply.RoundtripTime}}
            catch{$row.icmp_status=$_.Exception.GetBaseException().Message}
            finally{$watch.Stop();$row.icmp_wall_ms=$watch.Elapsed.TotalMilliseconds;$ping.Dispose()}
        }else{
            $client=[Net.Sockets.TcpClient]::new()
            try{$connect=$client.ConnectAsync($Address,$Port);$row.tcp_success=$connect.Wait($TimeoutMilliseconds) -and $client.Connected;if(-not $row.tcp_success){$row.tcp_error='timeout'}}
            catch{$row.tcp_error=$_.Exception.GetBaseException().Message}
            finally{$watch.Stop();$row.tcp_wall_ms=$watch.Elapsed.TotalMilliseconds;$client.Dispose()}
        }
    }
    $samples.Add($row);Start-Sleep -Milliseconds 100
}
$whole.Stop();$report.harness_wall_ms=$whole.Elapsed.TotalMilliseconds;$report.samples=$samples.ToArray()
$destination=Join-Path $PSScriptRoot '../docs/benchmarks/network-path-results.json';$history=@()
if(Test-Path -LiteralPath $destination){$history=@((Get-Content -LiteralPath $destination -Raw | ConvertFrom-Json).attempts)}
[ordered]@{format_version=1;attempts=@($history)+@($report)} | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $destination -Encoding utf8
Write-Output "Evidence: $destination"
