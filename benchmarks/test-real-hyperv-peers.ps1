[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$ManifestPath,
    [Parameter(Mandatory)][string]$SourceLab,
    [Parameter(Mandatory)][string]$OutputDirectory,
    [ValidateSet('tls','quic')][string]$Transport='tls'
)
$ErrorActionPreference='Stop'
$Transport=$Transport.ToLowerInvariant()
$repository=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$ownedRoot=Join-Path $repository '.local-lab'
$manifestFile=(Get-Item -LiteralPath $ManifestPath).FullName
$source=(Get-Item -LiteralPath $SourceLab).FullName
$output=[IO.Path]::GetFullPath($OutputDirectory)
if ((Split-Path (Split-Path $manifestFile)) -ne $ownedRoot -or
    -not $source.StartsWith($ownedRoot+'\',[StringComparison]::OrdinalIgnoreCase) -or
    (Split-Path $output) -ne $ownedRoot) { throw 'Paths outside owned lab.' }
if (Test-Path -LiteralPath (Join-Path $ownedRoot 'setup.lock')) { throw 'Installation still locked.' }
if (Test-Path -LiteralPath $output) { throw 'Output already exists; preserve previous evidence.' }
$manifest=Get-Content -LiteralPath $manifestFile -Raw | ConvertFrom-Json
if ($manifest.owner_sid -ne [Security.Principal.WindowsIdentity]::GetCurrent().User.Value -or
    $manifest.guests.Count -ne 2 -or $manifest.id -notmatch '^MeshMoE-W11-[0-9a-f]{8}$') { throw 'Unexpected lab owner/guest count.' }
$switch=Get-VMSwitch -Id ([guid]$manifest.switch_id)
if ($switch.Name -ne $manifest.id -or $switch.SwitchType -ne 'Private' -or $switch.NetAdapterInterfaceDescription) { throw 'Unexpected shared/physical network.' }
$binary=Join-Path $repository 'target\release\examples\real-peer.exe'
$binaryHash=(Get-FileHash -LiteralPath $binary -Algorithm SHA256).Hash
$oracle=Get-Content -LiteralPath (Join-Path $source 'even\oracle.json') -Raw | ConvertFrom-Json
$faultIds=@($oracle.samples[0].routes | ForEach-Object { $_.expert } | Where-Object { $_ -is [int] -or $_ -is [long] } | Where-Object { $_ -ge 0 -and $_ -lt 64 -and $_%2 -eq 0 })
if (-not $faultIds.Count) { throw 'First sample needs an actual remote even expert for the missing-weight probe.' }
$missingFile='expert-'+$faultIds[0]+'.safetensors'
if (-not (Test-Path -LiteralPath (Join-Path $source ('even\'+$missingFile)) -PathType Leaf)) { throw 'Fault source expert missing before test.' }
$lockPath=Join-Path $ownedRoot 'real-peer-tests.lock'
$lock=[IO.File]::Open($lockPath,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
$sessions=@(); $vms=@(); $started=@(); $rules=@(); $watch=[Diagnostics.Stopwatch]::StartNew()
$runId='real-'+[guid]::NewGuid().ToString('N').Substring(0,12)
$guestRoot='C:\MeshLab\'+$runId
$ruleName='MeshMoE-'+$runId
$report=[ordered]@{status='validating';process_id=$PID;run_id=$runId;transport=$Transport;topology='two private Hyper-V Windows11 guests';physical_lan=$false;xdp=$false;binary_sha256=$binaryHash;guest_root=$guestRoot;cases=@();faults=@();stages=@();cleanup=@();error=$null}
function Save-Report {
    $report.elapsed_seconds=$watch.Elapsed.TotalSeconds
    $report | ConvertTo-Json -Depth 14 | Set-Content -LiteralPath (Join-Path $output 'report.json') -Encoding utf8
}
function Run-Client([int]$Index,[string]$Address,[string]$Label) {
    $value=Invoke-Command -Session $sessions[$Index] -ArgumentList $guestRoot,$Address,$Index,$Label,$Transport -ScriptBlock {
        param($root,$address,$index,$label,$transport)
        $ErrorActionPreference='Stop'
        $subset=if($index -eq 0){'even'}else{'odd'}
        $argsList=@($root,'C:\MeshLab\identity',($root+'\other.der'),'check',$address,$subset,$transport)
        $info=New-Object Diagnostics.ProcessStartInfo ($root+'\real-peer.exe'),($argsList -join ' ')
        $info.UseShellExecute=$false; $info.CreateNoWindow=$true
        $info.RedirectStandardOutput=$true; $info.RedirectStandardError=$true
        $timer=[Diagnostics.Stopwatch]::StartNew(); $p=[Diagnostics.Process]::Start($info)
        $stdout=$p.StandardOutput.ReadToEndAsync(); $stderr=$p.StandardError.ReadToEndAsync()
        $killed=-not $p.WaitForExit(30000)
        if ($killed) { $p.Kill(); $p.WaitForExit() }
        $out=$stdout.GetAwaiter().GetResult(); $err=$stderr.GetAwaiter().GetResult()
        [IO.File]::WriteAllText(($root+'\'+$label+'.stdout'),$out)
        [IO.File]::WriteAllText(($root+'\'+$label+'.stderr'),$err)
        [pscustomobject]@{exit_code=$p.ExitCode;watchdog_killed=$killed;process_seconds=$timer.Elapsed.TotalSeconds;stdout=$out;stderr=$err}
    }
    $value.stdout | Set-Content -LiteralPath (Join-Path $output ($Label+'.stdout')) -Encoding utf8
    $value.stderr | Set-Content -LiteralPath (Join-Path $output ($Label+'.stderr')) -Encoding utf8
    return $value
}
function Start-Provider([int]$Index,[string]$Label) {
    $address="192.168.231.$(10+$Index):17881"
    $ready=Invoke-Command -Session $sessions[$Index] -ArgumentList $guestRoot,$address,$Index,$Label,$Transport -ScriptBlock {
        param($root,$address,$index,$label,$transport)
        $ErrorActionPreference='Stop'
        $subset=if($index -eq 0){'even'}else{'odd'}
        $argsList=@($root,'C:\MeshLab\identity',($root+'\other.der'),'serve',$address,$subset,$transport)
        $p=Start-Process ($root+'\real-peer.exe') -ArgumentList $argsList -WindowStyle Hidden -PassThru -RedirectStandardOutput ($root+'\'+$label+'.stdout') -RedirectStandardError ($root+'\'+$label+'.stderr')
        $timer=[Diagnostics.Stopwatch]::StartNew()
        do {
            if ($p.HasExited) { throw ('Provider startup failed: '+(Get-Content ($root+'\'+$label+'.stderr') -Raw)) }
            $line=Get-Content ($root+'\'+$label+'.stdout') -ErrorAction SilentlyContinue | Select-Object -First 1
            if (-not $line) { Start-Sleep -Milliseconds 100 }
        } while (-not $line -and $timer.Elapsed.TotalSeconds -lt 30)
        if (-not $line -or ($line | ConvertFrom-Json).ready -ne $true) { $p.Kill(); throw 'Provider readiness deadline.' }
        [pscustomobject]@{id=$p.Id;address=($line | ConvertFrom-Json).address;startup_seconds=$timer.Elapsed.TotalSeconds}
    }
    return $ready
}
function Wait-Provider([int]$Index,[int]$OwnedPid) {
    Invoke-Command -Session $sessions[$Index] -ArgumentList $guestRoot,$OwnedPid -ScriptBlock {
        param($root,$ownedPid)
        $p=Get-Process -Id $ownedPid -ErrorAction SilentlyContinue
        if ($p) {
            if ($p.HasExited) { return }
            $actualPath=$p.Path
            # Path may become null when the owned provider exits between these
            # reads. Never treat a live process with a different path as owned.
            if ($p.HasExited) { return }
            if ($actualPath -ne ($root+'\real-peer.exe')) { throw 'Provider PID ownership changed.' }
            if (-not $p.WaitForExit(10000)) { throw 'Provider did not close its completed session.' }
        }
    }
}
try {
    $null=New-Item -ItemType Directory -Path $output
    Save-Report
    # Validate BOTH guests before starting either; disk paths and NICs must match.
    for ($i=0;$i -lt 2;$i++) {
        $g=$manifest.guests[$i]
        $suffix=if($i -eq 0){'A'}else{'B'}
        if ($g.name -ne ($manifest.id+'-'+$suffix) -or
            $g.disk -ne (Join-Path (Split-Path $manifestFile) ($g.name+'.vhdx')) -or
            $g.credential_file -ne ($g.name+'.credential.xml')) { throw 'Unexpected guest namespace/disk/credential path.' }
        $vm=Get-VM -Id ([guid]$g.id)
        $disks=@(Get-VMHardDiskDrive -VM $vm); $nics=@(Get-VMNetworkAdapter -VM $vm)
        if ($vm.Name -ne $g.name -or $disks.Count -ne 1 -or $disks[0].Path -ne $g.disk -or
            $nics.Count -ne 1 -or $nics[0].SwitchId -ne $switch.Id -or $vm.State -notin @('Off','Running')) { throw 'VM ownership/topology/state mismatch.' }
        $vms+=$vm
    }
    $report.status='starting-guests'; Save-Report
    for ($i=0;$i -lt 2;$i++) {
        $stage=[Diagnostics.Stopwatch]::StartNew()
        if ($vms[$i].State -eq 'Off') { Start-VM -VM $vms[$i] | Out-Null; $started+=$vms[$i].Id }
        $credential=Import-Clixml -LiteralPath (Join-Path (Split-Path $manifestFile) $manifest.guests[$i].credential_file)
        $session=$null
        do {
            try { $session=New-PSSession -VMId $vms[$i].Id -Credential $credential -ErrorAction Stop }
            catch {
                $report.boot_wait=@{guest=$i;seconds=$stage.Elapsed.TotalSeconds;last_error=$_.Exception.Message}
                Save-Report
                if ($_.Exception -is [Management.Automation.ParameterBindingException] -or $stage.Elapsed.TotalSeconds -ge 180) { throw }
                Start-Sleep -Seconds 2
            }
        } while (-not $session)
        $sessions+=$session
        $report.stages+=@{stage='boot-and-session';guest=$i;seconds=$stage.Elapsed.TotalSeconds}
    }
    for ($i=0;$i -lt 2;$i++) {
        $report.status="deploying-guest-$i"; Save-Report
        $stage=[Diagnostics.Stopwatch]::StartNew()
        $address="192.168.231.$(10+$i)"; $other="192.168.231.$(11-$i)"
        $inventory=Invoke-Command -Session $sessions[$i] -ArgumentList $guestRoot,$address -ScriptBlock {
            param($root,$address)
            $ErrorActionPreference='Stop'
            if (-not (Test-Path -LiteralPath 'C:\MeshLab\identity\key.der') -or
                -not (Get-NetIPAddress -IPAddress $address -ErrorAction SilentlyContinue)) { throw 'Expected identity/address missing.' }
            $null=New-Item -ItemType Directory -Path $root
            [pscustomobject]@{os=(Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,TotalVisibleMemorySize);cpu=(Get-CimInstance Win32_Processor | Select-Object Name,NumberOfLogicalProcessors);adapters=@(Get-NetAdapter | Select-Object InterfaceDescription,MacAddress,Status);addresses=@(Get-NetIPAddress -AddressFamily IPv4 | Select-Object IPAddress,PrefixLength)}
        }
        $inventory | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $output "guest-$i.json") -Encoding utf8
        Copy-Item -LiteralPath $binary -Destination ($guestRoot+'\real-peer.exe') -ToSession $sessions[$i]
        $subset=if($i -eq 0){'even'}else{'odd'}
        $files=@(Get-ChildItem -LiteralPath (Join-Path $source $subset) -File | Where-Object {$_.Name -in @('catalog.json','router.safetensors','oracle.json') -or $_.Name -match '^expert-\d+\.safetensors$'})
        $hashes=@{}
        foreach ($f in $files) {
            $hashes[$f.Name]=(Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash
            Copy-Item -LiteralPath $f.FullName -Destination ($guestRoot+'\'+$f.Name) -ToSession $sessions[$i]
        }
        Invoke-Command -Session $sessions[$i] -ArgumentList $guestRoot,$hashes,$binaryHash -ScriptBlock {
            param($root,$hashes,$binaryHash)
            if ((Get-FileHash -LiteralPath ($root+'\real-peer.exe') -Algorithm SHA256).Hash -ne $binaryHash) { throw 'Executable transfer mismatch.' }
            foreach ($name in $hashes.Keys) { if ((Get-FileHash -LiteralPath ($root+'\'+$name) -Algorithm SHA256).Hash -ne $hashes[$name]) { throw 'Data transfer mismatch.' } }
        }
        Copy-Item -LiteralPath 'C:\MeshLab\identity\cert.der' -Destination (Join-Path $output "$i-public.der") -FromSession $sessions[$i]
        Invoke-Command -Session $sessions[$i] -ArgumentList $ruleName,$address,$other,$Transport -ScriptBlock {
            param($name,$address,$other,$transport)
            $protocol=if($transport -eq 'quic'){'UDP'}else{'TCP'}
            New-NetFirewallRule -Name $name -DisplayName $name -Direction Inbound -Action Allow -Protocol $protocol -LocalAddress $address -LocalPort 17881 -RemoteAddress $other -Profile Any | Out-Null
        }
        $rules+=$i
        $report.stages+=@{stage='copy-hash-and-prepare';guest=$i;seconds=$stage.Elapsed.TotalSeconds;expert_ids=@($files.Name | Where-Object {$_ -like 'expert-*'});file_hashes=$hashes}
        Save-Report
    }
    for ($i=0;$i -lt 2;$i++) { Copy-Item -LiteralPath (Join-Path $output "$(1-$i)-public.der") -Destination ($guestRoot+'\other.der') -ToSession $sessions[$i] }
    $report.status='real-inference'; Save-Report
    foreach ($server in 0,1) {
        $ready=Start-Provider $server "provider-$server"
        $run=Run-Client (1-$server) $ready.address "client-$server"
        if ($run.exit_code -ne 0 -or $run.watchdog_killed) { throw ('Real client failed: '+$run.stderr) }
        Wait-Provider $server $ready.id
        $result=$run.stdout | ConvertFrom-Json
        if ($result.status -ne 'passed' -or $result.transport -ne $Transport -or $result.samples.Count -ne 2 -or $result.connections -ne 1 -or @($result.samples | Where-Object {$_.remote_experts -le 0 -or $_.output_elements -ne 2048}).Count) { throw 'Incomplete real inference verification.' }
        $report.cases+=@{server=$server;client=(1-$server);process_seconds=$run.process_seconds;provider_startup_seconds=$ready.startup_seconds;result=$result}
        Save-Report
    }
    # Real-model compatibility and missing expert faults in the guest network.
    $report.status='real-faults'; Save-Report
    foreach ($fault in 'catalog-mismatch','missing-remote-weights','disconnected-peer') {
        $ready=$null
        if ($fault -eq 'catalog-mismatch') {
            Invoke-Command -Session $sessions[1] -ArgumentList $guestRoot -ScriptBlock {
                param($root)
                Copy-Item -LiteralPath ($root+'\catalog.json') -Destination ($root+'\catalog.original')
                $v=Get-Content ($root+'\catalog.json') -Raw | ConvertFrom-Json
                $v.revision+='-mismatch-probe'
                [IO.File]::WriteAllText(($root+'\catalog.json'),($v | ConvertTo-Json -Depth 12),(New-Object Text.UTF8Encoding $false))
            }
        }
        if ($fault -eq 'missing-remote-weights') {
            Invoke-Command -Session $sessions[0] -ArgumentList $guestRoot,$missingFile -ScriptBlock {
                param($root,$file)
                Rename-Item -LiteralPath ($root+'\'+$file) -NewName ($file+'.held')
            }
        }
        try {
            if ($fault -ne 'disconnected-peer') { $ready=Start-Provider 0 ('provider-'+$fault) }
            $run=Run-Client 1 '192.168.231.10:17881' $fault
            if ($ready) { Wait-Provider 0 $ready.id }
            $expected=switch($fault){'catalog-mismatch'{'remote model mismatch'} 'missing-remote-weights'{'remote expert error 1'} 'disconnected-peer'{if($Transport -eq 'quic'){'QUIC request deadline'}else{'timed out|10060|10061|refused'}}}
            if ($run.exit_code -ne 2 -or $run.watchdog_killed -or $run.stdout -or $run.stderr -notmatch $expected -or $run.process_seconds -ge 10) { throw ('Wrong fault behavior: '+$fault+': '+$run.stderr) }
            $report.faults+=@{case=$fault;exit_code=$run.exit_code;watchdog_killed=$run.watchdog_killed;stdout_empty=(-not $run.stdout);seconds=$run.process_seconds;error=$run.stderr.Trim()}
            Save-Report
        } finally {
            if ($fault -eq 'catalog-mismatch') { Invoke-Command -Session $sessions[1] -ArgumentList $guestRoot -ScriptBlock {param($root) Copy-Item -LiteralPath ($root+'\catalog.original') -Destination ($root+'\catalog.json') -Force} }
            if ($fault -eq 'missing-remote-weights') { Invoke-Command -Session $sessions[0] -ArgumentList $guestRoot,$missingFile -ScriptBlock {param($root,$file) Rename-Item -LiteralPath ($root+'\'+$file+'.held') -NewName $file} }
        }
    }
    $report.status='passed'
} catch {
    $report.status='failed'; $report.error=$_.Exception.Message
} finally {
    foreach ($i in 0,1) {
        if ($i -lt $sessions.Count) {
            try {
                $cleanup=Invoke-Command -Session $sessions[$i] -ArgumentList $guestRoot,$ruleName,$Transport -ScriptBlock {
                    param($root,$rule,$transport)
                    $owned=@(Get-Process -Name real-peer -ErrorAction SilentlyContinue | Where-Object Path -EQ ($root+'\real-peer.exe'))
                    foreach ($p in $owned) { if (-not $p.WaitForExit(5000)) { Stop-Process -Id $p.Id } }
                    if (Get-NetFirewallRule -Name $rule -ErrorAction SilentlyContinue) { Remove-NetFirewallRule -Name $rule }
                    $listeners=if($transport -eq 'quic'){@(Get-NetUDPEndpoint -LocalPort 17881 -ErrorAction SilentlyContinue)}else{@(Get-NetTCPConnection -State Listen -LocalPort 17881 -ErrorAction SilentlyContinue)}
                    [pscustomobject]@{remaining_processes=@(Get-Process -Name real-peer -ErrorAction SilentlyContinue | Where-Object Path -EQ ($root+'\real-peer.exe')).Count;remaining_rules=@(Get-NetFirewallRule -Name $rule -ErrorAction SilentlyContinue).Count;remaining_listeners=@($listeners).Count}
                }
                $report.cleanup+=@{guest=$i;result=$cleanup}
                if ($cleanup.remaining_processes -or $cleanup.remaining_rules -or $cleanup.remaining_listeners) { throw 'Guest cleanup incomplete.' }
            } catch { $report.status='failed'; $report.error='Cleanup: '+$_.Exception.Message }
            Remove-PSSession $sessions[$i]
        }
    }
    foreach ($id in $started) { try { Get-VM -Id $id | Stop-VM -Confirm:$false } catch { $report.status='failed'; $report.error='Shutdown: '+$_.Exception.Message } }
    $report.final_vm_states=@(foreach ($vm in $vms) { Get-VM -Id $vm.Id | Select-Object Name,@{n='state';e={[string]$_.State}} })
    if (Test-Path -LiteralPath $output) { Save-Report }
    $lock.Dispose(); Remove-Item -LiteralPath $lockPath
}
if ($report.status -ne 'passed') { throw $report.error }
