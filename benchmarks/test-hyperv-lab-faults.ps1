param([Parameter(Mandatory)][string]$ManifestPath)
$ErrorActionPreference='Stop'
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\.local-lab'))
$file=(Get-Item -LiteralPath $ManifestPath).FullName; $lab=Split-Path $file
if ((Split-Path $lab) -ne $root) { throw 'Outside owned lab.' }
$manifest=Get-Content -LiteralPath $file -Raw | ConvertFrom-Json
$baseline=Get-Content -LiteralPath (Join-Path $lab 'network-tests.json') -Raw | ConvertFrom-Json
if ($baseline.failed -or $baseline.cases.Count -ne 6 -or $manifest.guests.Count -ne 2) { throw 'Six successful ordinary TLS/QUIC cases required first.' }
$switch=Get-VMSwitch -Id ([guid]$manifest.switch_id)
if ($switch.Name -ne $manifest.id -or $switch.SwitchType -ne 'Private') { throw 'Unexpected switch.' }
$run='fault-'+[guid]::NewGuid().ToString('N').Substring(0,8)
$guestPath="C:\MeshLab\$run"
$port=17879
$sessions=@()
$report=[ordered]@{ run=$run; physical_lan=$false; cases=@(); failed=$false; error=$null; boundary='Guest requester process wall time; not pure transport'; rpc_timeout_seconds=1; process_watchdog_seconds=10 }
try {
    for ($i=0; $i -lt 2; $i++) {
        $guest=$manifest.guests[$i]; $vm=Get-VM -Id ([guid]$guest.id)
        if ($vm.Name -ne $guest.name -or @(Get-VMNetworkAdapter -VM $vm | Where-Object SwitchId -NE $switch.Id).Count) { throw 'Guest ownership/topology mismatch.' }
        $credential=Import-Clixml -LiteralPath (Join-Path $lab $guest.credential_file)
        $session=New-PSSession -VMId $vm.Id -Credential $credential
        $sessions+=$session
        Invoke-Command -Session $session -ArgumentList $guestPath,"192.168.231.$(10+$i)" -ScriptBlock {
            param($path,$ip)
            $ErrorActionPreference='Stop'
            if (-not (Get-NetIPAddress -IPAddress $ip -ErrorAction Stop)) { throw 'Expected lab address missing.' }
            $null=New-Item -ItemType Directory -Path $path
        }
    }
    foreach ($server in 0,1) {
        $client=1-$server; $serverIP="192.168.231.$(10+$server)"; $clientIP="192.168.231.$(10+$client)"
        foreach ($kind in 'tls-no-response','tls-disconnect','quic-no-response') {
            $tag="$run-$server-$kind"
            $jobId=$null
            try {
                $jobId=Invoke-Command -Session $sessions[$server] -ArgumentList $kind,$serverIP,$clientIP,$port,$guestPath,$tag -ScriptBlock {
                    param($kind,$ip,$remote,$port,$path,$tag)
                    $ErrorActionPreference='Stop'
                    $protocol=if ($kind -eq 'quic-no-response') { 'UDP' } else { 'TCP' }
                    $action=if ($kind -eq 'quic-no-response') { 'Block' } else { 'Allow' }
                    New-NetFirewallRule -Name $tag -DisplayName $tag -Direction Inbound -Action $action -Protocol $protocol -LocalAddress $ip -LocalPort $port -RemoteAddress $remote -Profile Any | Out-Null
                    if ($kind -eq 'quic-no-response') { return 0 }
                    $job=Start-Job -Name $tag -ArgumentList $kind,$ip,$port,$path,$tag -ScriptBlock {
                        param($kind,$ip,$port,$path,$tag)
                        $ErrorActionPreference='Stop'
                        $listener=[Net.Sockets.TcpListener]::new([Net.IPAddress]::Parse($ip),$port)
                        $socket=$null
                        try {
                            $listener.Start()
                            Set-Content -LiteralPath (Join-Path $path "$tag.ready") -Value ready
                            $socket=$listener.AcceptTcpClient()
                            Set-Content -LiteralPath (Join-Path $path "$tag.accepted") -Value accepted
                            if ($kind -eq 'tls-no-response') { Start-Sleep -Seconds 15 }
                        } finally { if ($socket) { $socket.Dispose() }; $listener.Stop() }
                    }
                    $watch=[Diagnostics.Stopwatch]::StartNew()
                    while (-not (Test-Path -LiteralPath (Join-Path $path "$tag.ready")) -and $watch.Elapsed.TotalSeconds -lt 30 -and $job.State -notin @('Failed','Stopped','Completed')) { Start-Sleep -Milliseconds 50 }
                    if (-not (Test-Path -LiteralPath (Join-Path $path "$tag.ready"))) {
                        $detail='State='+$job.State+'; errors='+($job.ChildJobs.Error | Out-String)
                        Set-Content -LiteralPath (Join-Path $path "$tag.job-error") -Value $detail
                        if ($job.State -eq 'Running') { Stop-Job $job }; Remove-Job $job
                        throw "Fault listener readiness failed: $detail"
                    }
                    $job.Id
                }
                $sample=Invoke-Command -Session $sessions[$client] -ArgumentList $kind,($serverIP+':'+$port),$guestPath,$tag -ScriptBlock {
                    param($kind,$address,$path,$tag)
                    $ErrorActionPreference='Stop'
                    $argsList=@('bench-peer',$address,'--tls-cert','C:\MeshLab\identity\cert.der','--tls-key','C:\MeshLab\identity\key.der','--trust-cert','C:\MeshLab\other.der','--iterations','1','--timeout-secs','1')
                    if ($kind -eq 'quic-no-response') { $argsList+='--quic' }
                    $stdout=Join-Path $path "$tag.jsonl"; $stderr=Join-Path $path "$tag.stderr"
                    $watch=[Diagnostics.Stopwatch]::StartNew()
                    $start=[Diagnostics.ProcessStartInfo]::new('C:\MeshLab\mesh-peer.exe',($argsList -join ' '))
                    $start.UseShellExecute=$false; $start.CreateNoWindow=$true; $start.RedirectStandardOutput=$true; $start.RedirectStandardError=$true
                    $p=[Diagnostics.Process]::Start($start)
                    $outTask=$p.StandardOutput.ReadToEndAsync(); $errTask=$p.StandardError.ReadToEndAsync()
                    $watchdog=-not $p.WaitForExit(10000)
                    if ($watchdog) { $p.Kill(); $p.WaitForExit() }
                    [IO.File]::WriteAllText($stdout,$outTask.GetAwaiter().GetResult())
                    [IO.File]::WriteAllText($stderr,$errTask.GetAwaiter().GetResult())
                    $errorText=Get-Content -LiteralPath $stderr -Raw
                    [pscustomobject]@{ elapsed_ms=$watch.Elapsed.TotalMilliseconds; exit_code=$p.ExitCode; watchdog_killed=$watchdog; stdout_bytes=(Get-Item -LiteralPath $stdout).Length; application_error=($errorText -match 'mesh-peer:') }
                }
                foreach ($extension in 'jsonl','stderr') { Copy-Item -LiteralPath (Join-Path $guestPath "$tag.$extension") -Destination (Join-Path $lab "$tag.$extension") -FromSession $sessions[$client] }
                $accepted=if ($kind -eq 'quic-no-response') { $null } else {
                    $acceptProof=Invoke-Command -Session $sessions[$server] -ArgumentList $guestPath,$tag -ScriptBlock { param($path,$tag); [pscustomobject]@{accepted=(Test-Path -LiteralPath (Join-Path $path "$tag.accepted"))} }
                    $acceptProof.accepted
                }
                $report.cases+=@{ kind=$kind; server=$server; requester=$sample; accepted_tcp=$accepted; stderr_file="$tag.stderr" }
                if ($sample.watchdog_killed -or $sample.exit_code -eq 0 -or $sample.stdout_bytes -ne 0 -or -not $sample.application_error -or ($kind -ne 'quic-no-response' -and -not $accepted)) { throw 'Fault did not produce a bounded verified application failure.' }
            } finally {
                Invoke-Command -Session $sessions[$server] -ArgumentList $tag,$jobId -ScriptBlock {
                    param($tag,$jobId)
                    if ($jobId) { $job=Get-Job -Id $jobId -ErrorAction SilentlyContinue; if ($job -and $job.Name -eq $tag) { if ($job.State -eq 'Running') { Stop-Job $job }; Remove-Job $job } }
                    Get-NetFirewallRule -Name $tag -ErrorAction SilentlyContinue | Remove-NetFirewallRule
                }
            }
        }
    }
} catch { $report.failed=$true; $report.error=$_.Exception.Message; throw }
finally {
    foreach ($session in $sessions) { Remove-PSSession $session }
    $report | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $lab "$run-report.json") -Encoding utf8
}
